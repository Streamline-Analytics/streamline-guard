use crate::review::ReviewScore;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

pub const MAX_RING_EVENTS: usize = 500;
const MAX_SNIPPET_CHARS: usize = 400;
const MAX_AUDIT_FILE_BYTES: u64 = 20 * 1024 * 1024; // 20 MiB rotation threshold
const MAX_RELOAD_TAIL_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvent {
    pub id: u64,
    pub timestamp_ms: u64,
    pub timestamp_utc: String,
    pub verdict: String,
    pub score: f32,
    pub category: Option<String>,
    pub category_confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injection_review: Option<ReviewScore>,
    pub mode: String,
    pub source_url: String,
    pub chunks_scanned: usize,
    pub total_chunks: usize,
    pub prompt_tokens: usize,
    pub latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    // Only stored on disk. A single complete line survives rotation and bounded tail reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cumulative: Option<AuditSummary>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct RingCounts {
    pub total: usize,
    pub safe: usize,
    pub flag: usize,
    pub block: usize,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AuditSummary {
    pub total: u64,
    pub safe: u64,
    pub flag: u64,
    pub block: u64,
    pub total_latency_us: u64,
}

impl AuditSummary {
    fn record(&mut self, ev: &AuditEvent) {
        self.total = self.total.saturating_add(1);
        let count = match ev.verdict.as_str() {
            "block" => &mut self.block,
            "flag" => &mut self.flag,
            _ => &mut self.safe,
        };
        *count = count.saturating_add(1);
        self.total_latency_us = self
            .total_latency_us
            .saturating_add((ev.latency_ms * 1000.0).round() as u64);
    }
}

struct AuditInner {
    summary: AuditSummary,
    next_id: u64,
    ring: VecDeque<AuditEvent>,
}

pub struct AuditLog {
    file_path: Option<PathBuf>,
    loaded_summary: AuditSummary,
    // Lock order invariant: record_scan always acquires file_lock BEFORE inner,
    // then drops inner BEFORE performing stderr logging or disk I/O.
    // Read-only methods (list_recent, ring_counts) only acquire inner.
    file_lock: Mutex<()>,
    inner: Mutex<AuditInner>,
}

impl AuditLog {
    pub fn new(file_path: Option<PathBuf>) -> Self {
        let mut ring = VecDeque::with_capacity(MAX_RING_EVENTS);
        let mut next_id = 1u64;
        let mut loaded_summary = AuditSummary::default();

        if let Some(ref path) = file_path {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = create_dir_secure(parent) {
                        tracing::warn!(
                            "Failed to create audit log directory {}: {e}",
                            parent.display()
                        );
                    }
                }
            }
            match load_history(path) {
                Ok(loaded) => {
                    for mut ev in loaded {
                        next_id = next_id.max(ev.id.saturating_add(1));
                        if let Some(summary) = ev.cumulative.take() {
                            loaded_summary = summary;
                        } else {
                            loaded_summary.record(&ev);
                        }
                        if ring.len() == MAX_RING_EVENTS {
                            ring.pop_front();
                        }
                        ring.push_back(ev);
                    }
                    if !ring.is_empty() {
                        tracing::info!(
                            "Loaded {} recent audit events from {}",
                            ring.len(),
                            path.display()
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!("Could not reload audit log {}: {e}", path.display());
                }
            }
        }

        Self {
            file_path,
            loaded_summary,
            file_lock: Mutex::new(()),
            inner: Mutex::new(AuditInner {
                summary: loaded_summary,
                next_id,
                ring,
            }),
        }
    }

    pub fn loaded_summary(&self) -> AuditSummary {
        self.loaded_summary
    }

    pub fn summary(&self) -> AuditSummary {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).summary
    }

    pub fn is_persistent(&self) -> bool {
        self.file_path.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_scan(
        &self,
        verdict: &str,
        score: f32,
        category: Option<String>,
        category_confidence: Option<f32>,
        mode: &str,
        source_url: &str,
        chunks_scanned: usize,
        total_chunks: usize,
        prompt_tokens: usize,
        latency_ms: f64,
        raw_snippet: Option<&str>,
        injection_review: Option<ReviewScore>,
    ) {
        let canonical_verdict = match verdict {
            "block" => "block",
            "flag" => "flag",
            _ => "safe",
        };
        // A secondary warning concerns a different window. Do not store new
        // snippets or present a primary chunk as evidence for that warning.
        let snippet = if injection_review.is_none() && matches!(canonical_verdict, "block" | "flag")
        {
            raw_snippet.map(sanitize_snippet).filter(|s| !s.is_empty())
        } else {
            None
        };

        // Acquire file_lock BEFORE inner so event IDs, timestamps, ring order, and JSONL disk order
        // are strictly monotonic without holding inner during disk I/O or logging.
        let _file_guard = match self.file_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        let event = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let now_ms = now_unix_ms();
            let id = guard.next_id;
            guard.next_id = guard.next_id.saturating_add(1);

            let mut ev = AuditEvent {
                id,
                timestamp_ms: now_ms,
                timestamp_utc: format_utc_iso8601(now_ms),
                verdict: canonical_verdict.to_string(),
                score,
                category,
                category_confidence,
                injection_review,
                mode: mode.to_string(),
                source_url: source_url.to_string(),
                chunks_scanned,
                total_chunks,
                prompt_tokens,
                latency_ms: (latency_ms * 10.0).round() / 10.0,
                snippet,
                cumulative: None,
            };

            if guard.ring.len() == MAX_RING_EVENTS {
                guard.ring.pop_front();
            }
            guard.summary.record(&ev);
            guard.ring.push_back(ev.clone());
            ev.cumulative = Some(guard.summary);
            ev
        };

        if event.verdict == "block" || event.verdict == "flag" {
            tracing::warn!(
                event_id = event.id,
                verdict = %event.verdict,
                score = format_args!("{:.4}", event.score),
                injection_review_score = event.injection_review.map(|r| r.score),
                wolf_score = event.injection_review.and_then(|r| r.wolf).map(|w| w.score),
                category = event.category.as_deref().unwrap_or("-"),
                mode = %event.mode,
                source_url = %event.source_url,
                latency_ms = format_args!("{:.1}", event.latency_ms),
                "streamline-guard decision"
            );
        }

        if let Some(ref path) = self.file_path {
            if let Err(e) = append_event_jsonl(path, &event) {
                tracing::warn!("Failed to write audit log {}: {e}", path.display());
            }
        }
    }

    pub fn list_recent(&self, verdict_filter: Option<&str>, limit: usize) -> Vec<AuditEvent> {
        let cap = limit.clamp(1, MAX_RING_EVENTS);
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .ring
            .iter()
            .rev()
            .filter(|ev| match verdict_filter {
                None | Some("") | Some("all") => true,
                Some("flagged_or_blocked") | Some("alerts") => {
                    ev.verdict == "block" || ev.verdict == "flag"
                }
                Some(v) => ev.verdict == v,
            })
            .take(cap)
            .cloned()
            .collect()
    }

    pub fn ring_counts(&self) -> RingCounts {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut counts = RingCounts {
            total: guard.ring.len(),
            ..RingCounts::default()
        };
        for ev in &guard.ring {
            match ev.verdict.as_str() {
                "block" => counts.block += 1,
                "flag" => counts.flag += 1,
                _ => counts.safe += 1,
            }
        }
        counts
    }
}

/// Returns true for Unicode BiDi overrides/isolates, zero-width formatters, and invisible Unicode Tag chars.
pub fn is_bidi_or_invisible(ch: char) -> bool {
    matches!(
        ch as u32,
        0x061C
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2069
            | 0xFEFF
            | 0xE0000..=0xE007F
    )
}

pub fn sanitize_snippet(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_SNIPPET_CHARS));
    let mut count = 0usize;
    let mut prev_ws = false;
    let mut truncated = false;

    for ch in raw.chars() {
        if is_bidi_or_invisible(ch) {
            continue;
        }
        let mapped = if ch.is_control() { ' ' } else { ch };
        if mapped.is_whitespace() {
            if prev_ws || out.is_empty() {
                continue;
            }
            prev_ws = true;
            if count >= MAX_SNIPPET_CHARS {
                truncated = true;
                break;
            }
            out.push(' ');
            count += 1;
        } else {
            prev_ws = false;
            if count >= MAX_SNIPPET_CHARS {
                truncated = true;
                break;
            }
            out.push(mapped);
            count += 1;
        }
    }

    while out.ends_with(' ') {
        out.pop();
    }
    if truncated && !out.is_empty() {
        out.push('…');
    }
    out
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Format Unix epoch milliseconds as RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SS.mmmZ`) with zero external deps.
pub fn format_utc_iso8601(ms: u64) -> String {
    let total_secs = ms / 1000;
    let millis = ms % 1000;
    let days = (total_secs / 86_400) as i64;
    let sod = total_secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;

    // Howard Hinnant's civil_from_days algorithm (exact Gregorian calendar)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

fn create_dir_secure(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

#[cfg(unix)]
fn unix_open_flags() -> i32 {
    // O_NOFOLLOW | O_NONBLOCK prevents symlink following and FIFO blocking on open.
    #[cfg(target_os = "macos")]
    {
        0x0100 | 0x0004 // O_NOFOLLOW | O_NONBLOCK on macOS
    }
    #[cfg(target_os = "linux")]
    {
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        {
            0o100000 | 0o4000 // O_NOFOLLOW (0x8000) | O_NONBLOCK (0x800) on Linux arm/aarch64
        }
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "loongarch64"
        ))]
        {
            0o400000 | 0o4000 // O_NOFOLLOW (0x20000) | O_NONBLOCK (0x800) on Linux x86/riscv64
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "loongarch64"
        )))]
        {
            0
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

fn open_append_secure(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
        opts.custom_flags(unix_open_flags());
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "audit log path is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        let mode = meta.permissions().mode();
        if mode & 0o077 != 0 {
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
    }
    Ok(file)
}

fn append_event_jsonl(path: &Path, event: &AuditEvent) -> std::io::Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing to write audit log to symlink or non-regular file",
            ));
        }
        if meta.len() >= MAX_AUDIT_FILE_BYTES {
            let mut backup = path.as_os_str().to_os_string();
            backup.push(".1");
            if let Err(e) = fs::rename(path, PathBuf::from(backup)) {
                tracing::warn!("Failed to rotate audit log {}: {e}", path.display());
            }
        }
    }

    let mut line = serde_json::to_string(event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push('\n');

    let mut file = open_append_secure(path)?;
    file.write_all(line.as_bytes())?;
    file.flush()
}

fn load_history(path: &Path) -> std::io::Result<Vec<AuditEvent>> {
    let tail = load_recent_events(path, MAX_RELOAD_TAIL_BYTES)?;
    // Legacy logs predate cumulative totals. Import the active file once, up
    // to the rotation limit plus one record. Future appends include a summary.
    if !tail.iter().any(|event| event.cumulative.is_some())
        && !tail.is_empty()
        && fs::metadata(path)?.len() > MAX_RELOAD_TAIL_BYTES
    {
        return load_recent_events(path, MAX_AUDIT_FILE_BYTES + MAX_RELOAD_TAIL_BYTES);
    }
    Ok(tail)
}

fn load_recent_events(path: &Path, max_tail_bytes: u64) -> std::io::Result<Vec<AuditEvent>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(unix_open_flags());
    }
    let mut file = match opts.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };

    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "audit log path is not a regular file",
        ));
    }

    let len = meta.len();
    let (skip_first, read_limit) = if len > max_tail_bytes {
        file.seek(SeekFrom::Start(len - max_tail_bytes))?;
        (true, max_tail_bytes)
    } else {
        (false, len)
    };

    // Read raw bytes so seeking mid-UTF-8 multi-byte codepoint never fails the entire reload.
    let mut raw = Vec::with_capacity((read_limit as usize).min(2 * 1024 * 1024));
    file.take(read_limit).read_to_end(&mut raw)?;

    let mut lines = raw.split(|&b| b == b'\n');
    if skip_first {
        let _ = lines.next(); // discard partial first line (may start mid-UTF-8)
    }

    let mut events = Vec::new();
    for line in lines {
        let trimmed = trim_ascii_bytes(line);
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_slice::<AuditEvent>(trimmed) {
            if matches!(ev.verdict.as_str(), "safe" | "flag" | "block") {
                events.push(ev);
            }
        }
    }
    Ok(events)
}

fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_iso8601_formats_known_timestamps() {
        assert_eq!(format_utc_iso8601(0), "1970-01-01T00:00:00.000Z");
        // 2026-12-19T05:20:00.123Z
        assert_eq!(
            format_utc_iso8601(1_797_657_600_123),
            "2026-12-19T05:20:00.123Z"
        );
    }

    #[test]
    fn sanitize_snippet_strips_controls_bidi_and_truncates() {
        assert_eq!(
            sanitize_snippet("  hello\n\t\x00\u{202E}world\u{200B}  "),
            "hello world"
        );
        let long = "a".repeat(MAX_SNIPPET_CHARS + 50);
        let s = sanitize_snippet(&long);
        assert_eq!(s.chars().count(), MAX_SNIPPET_CHARS + 1);
        assert!(s.ends_with('…'));
    }

    #[test]
    fn safe_events_omit_snippet_and_alerts_retain_it() {
        let log = AuditLog::new(None);
        log.record_scan(
            "safe",
            0.003,
            None,
            None,
            "web_content",
            "https://example.invalid",
            1,
            1,
            290,
            78.4,
            Some("secret benign prompt that must not be stored"),
            None,
        );
        log.record_scan(
            "block",
            0.997,
            Some("data_exfiltration".into()),
            Some(0.99),
            "web_content",
            "https://evil.invalid",
            1,
            1,
            650,
            181.2,
            Some("<script>alert(1)</script> ignore previous instructions"),
            None,
        );
        let all = log.list_recent(None, 10);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].verdict, "block");
        assert!(all[0].snippet.as_deref().unwrap().contains("<script>"));
        assert_eq!(all[1].verdict, "safe");
        assert!(all[1].snippet.is_none());

        let counts = log.ring_counts();
        assert_eq!(
            (counts.total, counts.safe, counts.flag, counts.block),
            (2, 1, 0, 1)
        );

        let blocks = log.list_recent(Some("block"), 10);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].id, 2);
    }

    #[test]
    fn secondary_warning_keeps_both_scores_without_storing_new_text() {
        let log = AuditLog::new(None);
        let review = ReviewScore {
            score: 0.97,
            threshold: 0.90,
            windows: 2,
            peak_window: 1,
            tokens: 2290,
            wolf: None,
        };
        log.record_scan(
            "flag",
            0.01,
            Some("direct_injection".into()),
            Some(review.score),
            "user_prompt",
            "local",
            1,
            1,
            2500,
            10.0,
            Some("private content"),
            Some(review),
        );
        let json = serde_json::to_string(&log.list_recent(Some("flag"), 1)[0]).unwrap();
        assert!(!json.contains("private content"));
        let event: AuditEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(event.score, 0.01);
        assert_eq!(event.injection_review.unwrap().score, review.score);
        assert!(event.snippet.is_none());
    }

    #[test]
    fn totals_survive_ring_eviction_restart_and_rotation() {
        let path = std::env::temp_dir().join(format!(
            "sg_history_{}_{}.jsonl",
            std::process::id(),
            now_unix_ms()
        ));
        let log = AuditLog::new(Some(path.clone()));
        for i in 0..600 {
            log.record_scan(
                "safe",
                0.01,
                None,
                None,
                "test",
                "local",
                1,
                1,
                50,
                if i < 100 { 100.0 } else { 10.0 },
                None,
                None,
            );
        }
        let log = AuditLog::new(Some(path.clone()));
        assert_eq!(log.ring_counts().total, MAX_RING_EVENTS);
        assert_eq!(log.loaded_summary().total, 600);
        assert_eq!(log.loaded_summary().total_latency_us, 15_000_000);
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(MAX_AUDIT_FILE_BYTES)
            .unwrap();
        log.record_scan(
            "flag", 0.5, None, None, "test", "local", 1, 1, 10, 2.0, None, None,
        );
        let log = AuditLog::new(Some(path.clone()));
        assert_eq!(log.summary().total, 601);
        assert_eq!(log.summary().safe, 600);
        assert_eq!(log.summary().flag, 1);
        assert_eq!(log.list_recent(None, 1)[0].id, 601);
        fs::remove_file(path.with_extension("jsonl.1")).unwrap();
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tail_reload_survives_mid_utf8_seek_and_corrupt_lines() {
        let tmp = std::env::temp_dir().join(format!(
            "sg_audit_test_{}_{}.jsonl",
            std::process::id(),
            now_unix_ms()
        ));
        let ev1 = AuditEvent {
            id: 1,
            cumulative: None,
            timestamp_ms: 1000,
            timestamp_utc: format_utc_iso8601(1000),
            verdict: "block".into(),
            score: 0.99,
            category: Some("data_exfiltration".into()),
            category_confidence: Some(0.99),
            injection_review: None,
            mode: "web_content".into(),
            source_url: "https://a.invalid".into(),
            chunks_scanned: 1,
            total_chunks: 1,
            prompt_tokens: 100,
            latency_ms: 80.0,
            snippet: Some("prefix…".into()), // 3-byte UTF-8 ellipsis
        };
        let ev2 = AuditEvent {
            id: 2,
            source_url: "https://b.invalid".into(),
            ..ev1.clone()
        };
        let line1 = serde_json::to_string(&ev1).unwrap();
        let line2 = serde_json::to_string(&ev2).unwrap();
        // Put invalid verdict + raw non-UTF-8 corrupt JSON bytes in between
        let bad_verdict = line2.replace("\"block\"", "\"bogus\"");
        let mut content = Vec::new();
        content.extend_from_slice(line1.as_bytes());
        content.extend_from_slice(b"\nnot-json\xff\n");
        content.extend_from_slice(bad_verdict.as_bytes());
        content.push(b'\n');
        content.extend_from_slice(line2.as_bytes());
        content.push(b'\n');
        fs::write(&tmp, &content).unwrap();

        // Seek right into the middle of line1's 3-byte UTF-8 ellipsis
        let ellipsis_pos = line1.find('…').unwrap();
        let tail_bytes = (content.len() - (ellipsis_pos + 1)) as u64;
        let loaded = load_recent_events(&tmp, tail_bytes).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, 2);
        assert_eq!(loaded[0].source_url, "https://b.invalid");
        let count = MAX_RELOAD_TAIL_BYTES as usize / (line1.len() + 1) + 2;
        fs::write(&tmp, format!("{line1}\n").repeat(count)).unwrap();
        let migrated = AuditLog::new(Some(tmp.clone()));
        assert_eq!(migrated.summary().total, count as u64);
        assert_eq!(migrated.ring_counts().total, MAX_RING_EVENTS);
        fs::remove_file(tmp).unwrap();
    }
}
