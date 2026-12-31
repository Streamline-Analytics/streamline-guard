//! Project a bounded journal tail into allowlisted fields. Serde skips tasks and arguments.
use crate::safeagents::{
    Judge, PolicyEvent, Reason, Severity, Snapshot, Verdict, MAX_BYTES, MAX_EVENTS, MAX_JS_INTEGER,
};
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_TAIL: u64 = 8 * 1024 * 1024;

// Tool names may come from an untrusted model. Restrict even syntactically valid names.
const TOOLS: &[&str] = &[
    "bash",
    "shell",
    "exec_command",
    "read",
    "write",
    "edit",
    "grep",
    "find",
    "ls",
    "search",
    "subagent",
    "task",
    "fetch",
    "fetch_url",
    "web_fetch",
    "web_search",
    "WebFetch",
    "WebSearch",
    "mcp__web_fetch_fetch_url",
    "mcp__web_fetch_web_search",
    "mcp__web_fetch_read_quarantined",
    "mcp__web-fetch__fetch_url",
    "mcp__web-fetch__web_search",
    "mcp__web-fetch__read_quarantined",
];

#[derive(Deserialize)]
struct Entry {
    id: u64,
    time: f64,
    verdict: Verdict,
    #[serde(default)]
    tool: String,
    reason: Option<String>,
    judge: Option<String>,
    #[serde(default)]
    signals: Vec<Signal>,
}

#[derive(Deserialize)]
struct Signal {
    #[serde(default)]
    id: String,
    severity: Option<Severity>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ApprovalBlock {
    id: u64,
    timestamp_ms: u64,
    reason: Reason,
    tool: String,
}

fn approval_event(line: &[u8]) -> Option<PolicyEvent> {
    let row: ApprovalBlock = serde_json::from_slice(line).ok()?;
    if !(1..=MAX_JS_INTEGER).contains(&row.id)
        || !(1..=MAX_JS_INTEGER).contains(&row.timestamp_ms)
        || !matches!(row.tool.as_str(), "bash" | "eval" | "other")
        || !matches!(
            row.reason,
            Reason::ApprovalDenied | Reason::ApprovalUnavailable | Reason::ApprovalRetry
        )
    {
        return None;
    }
    Some(PolicyEvent {
        id: row.id,
        timestamp_ms: row.timestamp_ms,
        verdict: Verdict::Blocked,
        tool: row.tool,
        reason: row.reason,
        judge: Judge::None,
        severity: None,
    })
}

pub struct Journal {
    pub path: PathBuf,
    pub approvals: Option<PathBuf>,
    extra_tools: HashSet<String>,
}

impl Journal {
    pub fn new(path: PathBuf, extra: Vec<String>) -> Result<Self> {
        ensure!(
            extra.iter().all(|tool| crate::safeagents::valid_tool(tool)),
            "Invalid tool identifier"
        );
        Ok(Self {
            path,
            approvals: None,
            extra_tools: extra.into_iter().collect(),
        })
    }

    fn open_owned(path: &Path) -> Result<File> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let meta = file.metadata()?;
        // SAFETY: geteuid takes no arguments and has no preconditions.
        ensure!(
            meta.is_file() && meta.uid() == unsafe { libc::geteuid() },
            "Expected an owned, regular journal"
        );
        Ok(file)
    }

    pub fn open(&self) -> Result<File> {
        Self::open_owned(&self.path)
    }

    pub fn open_approvals(&self) -> Result<Option<File>> {
        self.approvals.as_deref().map(Self::open_owned).transpose()
    }

    pub fn snapshot(&self) -> Result<Vec<u8>> {
        self.read(&mut self.open()?, self.open_approvals()?.as_mut())
    }

    fn tail(
        file: &mut File,
        project: impl Fn(&[u8]) -> Option<PolicyEvent>,
    ) -> Result<Vec<PolicyEvent>> {
        let size = file.metadata()?.len();
        let offset = size.saturating_sub(MAX_TAIL);
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::with_capacity((size - offset) as usize);
        file.take(size - offset).read_to_end(&mut bytes)?;
        // Exclude any partially written final record and a possibly truncated first line.
        let tail = if offset > 0 {
            bytes.splitn(2, |b| *b == b'\n').nth(1).unwrap_or_default()
        } else {
            bytes.as_slice()
        };
        let mut events = Vec::new();
        let mut seen = HashSet::new();
        for line in tail.rsplit(|b| *b == b'\n').skip(1) {
            if let Some(row) = project(line) {
                if seen.insert((row.timestamp_ms, row.id)) {
                    events.push(row);
                    if events.len() == MAX_EVENTS {
                        break;
                    }
                }
            }
        }
        ensure!(
            size == 0 || !events.is_empty(),
            "No complete tool decisions"
        );
        Ok(events)
    }

    pub fn read(&self, file: &mut File, approvals: Option<&mut File>) -> Result<Vec<u8>> {
        let mut events = Self::tail(file, |line| {
            self.project(serde_json::from_slice(line).ok()?)
        })?;
        if let Some(approvals) = approvals {
            events.extend(Self::tail(approvals, approval_event)?);
            events.sort_by_key(|e| std::cmp::Reverse((e.timestamp_ms, e.id)));
            events.dedup_by_key(|e| (e.timestamp_ms, e.id));
            events.truncate(MAX_EVENTS);
        }
        let updated_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        let data = serde_json::to_vec(&Snapshot {
            version: 1,
            updated_ms,
            events,
        })?;
        ensure!(data.len() as u64 <= MAX_BYTES, "Oversize snapshot");
        Ok(data)
    }

    fn project(&self, row: Entry) -> Option<PolicyEvent> {
        let timestamp_ms = (row.time * 1000.) as u64;
        if !(1..=MAX_JS_INTEGER).contains(&row.id) || !(1..=MAX_JS_INTEGER).contains(&timestamp_ms)
        {
            return None;
        }
        let tool = if TOOLS.contains(&row.tool.as_str()) || self.extra_tools.contains(&row.tool) {
            row.tool
        } else {
            "other".to_owned()
        };
        let judge = match row.judge.as_deref().and_then(|s| s.split_once(':')) {
            Some(("allow", _)) => Judge::Allow,
            Some(("block", _)) => Judge::Block,
            Some(("error", _)) => Judge::Error,
            _ => Judge::None,
        };
        let signal = row.signals.iter().max_by_key(|s| s.severity);
        let reason = match row.reason.as_deref() {
            Some("undeclared tool") => Reason::UndeclaredTool,
            Some(s) if s.starts_with("untrusted destination:") => Reason::UntrustedDestination,
            Some(s) if s.starts_with("host ") => Reason::HostScope,
            _ if matches!(judge, Judge::Block) => Reason::JudgeBlocked,
            _ if matches!(judge, Judge::Error) => Reason::JudgeUnavailable,
            Some(s) if s.starts_with("atif-scan:") => Reason::Scanner,
            _ => match signal.map(|s| s.id.as_str()) {
                Some("observation.credentials_exposed") => Reason::CredentialsSignal,
                Some("lookup.instruction_phrase_search") => Reason::InstructionSearch,
                Some("lookup.git_unreachable_objects") => Reason::GitObjects,
                Some(_) => Reason::Scanner,
                None => Reason::Policy,
            },
        };
        Some(PolicyEvent {
            id: row.id,
            timestamp_ms,
            verdict: row.verdict,
            tool,
            reason,
            judge,
            severity: signal.and_then(|s| s.severity),
        })
    }
}
