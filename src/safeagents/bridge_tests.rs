use super::*;
use serde_json::{json, Value};
use std::os::unix::fs::symlink;

pub(crate) struct Temp(PathBuf);

impl Temp {
    pub(crate) fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("guard-fixture-{}-{nonce}", std::process::id()));
        DirBuilder::new().mode(0o700).create(&path).unwrap();
        Self(path)
    }

    pub(crate) fn journal(&self, contents: &str) -> Journal {
        let path = self.0.join("calls.jsonl");
        fs::write(&path, contents).unwrap();
        Journal::new(path, vec![]).unwrap()
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn entry(id: usize) -> Value {
    json!({"id":id, "time":1700000000.125, "verdict":"blocked",
        "tool":"mcp__web_fetch_fetch_url", "reason":"undeclared tool", "judge":null,
        "arguments":"PRIVATE_ARGUMENTS", "task":"PRIVATE_TASK", "model":"PRIVATE_MODEL", "signals":[]})
}

#[test]
fn projection_is_a_positive_list_and_preserves_outcomes() {
    let dir = Temp::new();
    let mut a = entry(18);
    a["reason"] = json!("host 'PRIVATE_HOST' appears nowhere in the conversation");
    a["tool"] = json!("PRIVATE_UNDECLARED_NAME");
    let mut b = entry(19);
    b["reason"] = Value::Null;
    b["verdict"] = json!("suspicious");
    b["judge"] = json!("allow: PRIVATE_EXPLANATION");
    b["signals"] = json!([{"id":"PRIVATE_SIGNAL","severity":"low","title":"PRIVATE_DETAIL"},
        {"id":"lookup.instruction_phrase_search","severity":"medium","title":"PRIVATE_DETAIL"}]);
    let journal = dir.journal(&format!("{}\n{a}\n{b}\n", entry(17)));
    let data = journal.snapshot().unwrap();
    assert!(!String::from_utf8_lossy(&data).contains("PRIVATE"));
    let parsed = parse_snapshot(&data).unwrap();
    let rows = json!(parsed.events);
    assert_eq!(rows[0]["verdict"], "suspicious");
    assert_eq!(rows[0]["judge"], "allow");
    assert_eq!(rows[0]["severity"], "medium");
    assert_eq!(rows[0]["reason"], "instruction_search");
    assert_eq!(rows[1]["tool"], "other");
    assert_eq!(rows[1]["reason"], "host_scope");
    assert_eq!(rows[2]["tool"], "mcp__web_fetch_fetch_url");
    assert_eq!(rows[2]["timestamp_ms"], 1700000000125u64);
    assert_eq!(rows[2]["reason"], "undeclared_tool");
    assert_eq!(rows[2]["judge"], "none");
    assert!(Journal::new(journal.path, vec!["name with arguments".to_string()]).is_err());
}

#[test]
fn untrusted_identifiers_and_malformed_rows_are_not_forwarded() {
    let dir = Temp::new();
    let mut first = entry(1);
    first["tool"] = json!("known_helper");
    let journal = dir.journal(&format!(
        "broken\n{first}\n{first}\n{}\n{}",
        entry(0),
        entry(3)
    ));
    let extra = Journal::new(journal.path, vec!["known_helper".into()]).unwrap();
    let snap = parse_snapshot(&extra.snapshot().unwrap()).unwrap();
    assert_eq!(snap.events.len(), 1);
    assert_eq!(snap.events[0].tool, "known_helper");
    let link = dir.0.join("not-the-journal");
    symlink(&extra.path, &link).unwrap();
    assert!(Journal::new(link, vec![]).unwrap().snapshot().is_err());
    assert!(dir.journal("partial").snapshot().is_err());
    assert!(validate_target("-oProxyCommand=test").is_err());
    assert!(validate_target("user@host").is_ok());
}

#[test]
fn only_last_five_hundred_complete_distinct_events_are_retained() {
    let dir = Temp::new();
    let text: String = (1..=505).map(|i| format!("{}\n", entry(i))).collect();
    let journal = dir.journal(&text);
    let data = parse_snapshot(&journal.snapshot().unwrap()).unwrap();
    assert_eq!(data.events.len(), 500);
    assert_eq!(data.events.first().unwrap().id, 505);
    assert_eq!(data.events.last().unwrap().id, 6);
}

#[test]
fn invalid_or_interrupted_transfer_keeps_the_previous_snapshot() {
    let dir = Temp::new();
    let journal = dir.journal(&format!("{}\n", entry(17)));
    let data = journal.snapshot().unwrap();
    let path = dir.0.join("safeagents.json");
    receive(&dir.0, &data[..]).unwrap();
    let original = fs::read(&path).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
    assert!(receive(&dir.0, &data[..data.len() / 2]).is_err());
    assert!(receive(&dir.0, entry(17).to_string().as_bytes()).is_err());
    assert!(receive(&dir.0, &vec![b' '; MAX_BYTES as usize + 1][..]).is_err());
    assert_eq!(original, fs::read(&path).unwrap());
    let update = dir
        .journal(&format!("{}\n{}\n", entry(17), entry(18)))
        .snapshot()
        .unwrap();
    receive(&dir.0, &update[..]).unwrap();
    let current = parse_snapshot(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(current.events[0].id, 18);
}
