//! Shared wire contract for the SafeAgents bridge and the dashboard reader.
use serde::{Deserialize, Serialize};
use std::io;

pub const MAX_EVENTS: usize = 500;
pub const MAX_BYTES: u64 = 256 * 1024;
pub const MAX_JS_INTEGER: u64 = (1 << 53) - 1;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub version: u8,
    pub updated_ms: u64,
    pub events: Vec<PolicyEvent>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyEvent {
    pub id: u64,
    pub timestamp_ms: u64,
    pub verdict: Verdict,
    pub tool: String,
    pub reason: Reason,
    pub judge: Judge,
    pub severity: Option<Severity>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Blocked,
    Suspicious,
    Flagged,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    UndeclaredTool,
    HostScope,
    UntrustedDestination,
    ApprovalDenied,
    ApprovalUnavailable,
    ApprovalRetry,
    Scanner,
    JudgeBlocked,
    JudgeUnavailable,
    Policy,
    CredentialsSignal,
    InstructionSearch,
    GitObjects,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Judge {
    None,
    Allow,
    Block,
    Error,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

pub fn valid_tool(name: &str) -> bool {
    (1..=96).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
}

pub fn parse_snapshot(bytes: &[u8]) -> io::Result<Snapshot> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut snapshot: Snapshot = serde_json::from_slice(bytes)?;
    if snapshot.version != 1
        || !(1..=MAX_JS_INTEGER).contains(&snapshot.updated_ms)
        || snapshot.events.len() > MAX_EVENTS
        || snapshot.events.iter().any(|event| {
            !(1..=MAX_JS_INTEGER).contains(&event.id)
                || !(1..=MAX_JS_INTEGER).contains(&event.timestamp_ms)
                || !valid_tool(&event.tool)
        })
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    snapshot
        .events
        .sort_by_key(|e| std::cmp::Reverse((e.timestamp_ms, e.id)));
    snapshot.events.dedup_by_key(|e| (e.timestamp_ms, e.id));
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn event(id: u64) -> Value {
        json!({"id":id,"timestamp_ms":1000+id,"verdict":"blocked","tool":"mcp__web_fetch_fetch_url",
               "reason":"undeclared_tool","judge":"none","severity":null})
    }

    fn parse(events: Vec<Value>) -> io::Result<Snapshot> {
        parse_snapshot(
            &serde_json::to_vec(&json!({"version":1,"updated_ms":2000,"events":events})).unwrap(),
        )
    }

    #[test]
    fn policy_rows_remain_distinct_from_scans() {
        let s = parse(vec![event(1), event(17), event(17)]).unwrap();
        assert_eq!(s.events.len(), 2);
        let row = json!(s.events[0]);
        assert_eq!(row["id"], 17);
        assert_eq!(row["reason"], "undeclared_tool");
        for private in [
            "arguments",
            "task",
            "score",
            "source_url",
            "latency_ms",
            "prompt_tokens",
        ] {
            assert!(row.get(private).is_none());
        }
    }

    #[test]
    fn reject_raw_or_unbounded_data() {
        for (key, val) in [
            ("arguments", json!("private")),
            ("task", json!("private")),
            ("reason", json!("untrusted free text")),
            ("tool", json!("<img>")),
            ("tool", json!("x".repeat(97))),
            ("judge", json!("allow: private")),
            ("verdict", json!("passed")),
            ("timestamp_ms", json!(0)),
            ("id", json!(MAX_JS_INTEGER + 1)),
        ] {
            let mut row = event(1);
            row[key] = val;
            assert!(parse(vec![row]).is_err(), "{key}");
        }
        assert!(parse(vec![event(1); MAX_EVENTS + 1]).is_err());
        assert!(parse_snapshot(&vec![b' '; MAX_BYTES as usize + 1]).is_err());
        assert!(parse_snapshot(br#"{"version":2,"updated_ms":1,"events":[]}"#).is_err());
    }
}
