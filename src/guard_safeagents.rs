//! Native, opt-in SafeAgents journal bridge. No raw records cross the SSH connection.
#[cfg(test)]
#[path = "safeagents/bridge_tests.rs"]
mod bridge_tests;
#[path = "safeagents/journal.rs"]
mod journal;
mod safeagents;
#[cfg(target_os = "macos")]
#[path = "safeagents/watch.rs"]
mod watch;

use anyhow::{ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use journal::Journal;
use safeagents::{parse_snapshot, MAX_BYTES};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

#[derive(Parser)]
#[command(
    name = "guard-safeagents",
    version,
    about = "Redacted SafeAgents dashboard feed"
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Print the redacted JSON snapshot for local inspection.
    Snapshot(Options),
    /// Backfill the latest tool alerts over authenticated SSH.
    Send {
        #[command(flatten)]
        options: Options,
        /// Configured SSH host alias, optionally prefixed with user@.
        #[arg(long)]
        target: String,
        /// Follow new appends and rotations using native macOS notifications.
        #[cfg(target_os = "macos")]
        #[arg(long)]
        follow: bool,
    },
    /// Read one snapshot from stdin and atomically install it on the dashboard host.
    Receive,
}

#[derive(Args)]
struct Options {
    /// Defaults to ~/.safeagents/calls.jsonl.
    #[arg(long)]
    journal: Option<PathBuf>,
    /// Merge redacted blocks from the optional OMP approval extension.
    #[arg(long)]
    approvals: Option<PathBuf>,
    /// Permit an additional exact tool identifier in exported metadata. Repeatable.
    #[arg(long)]
    tool: Vec<String>,
}

fn home() -> Result<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("HOME").context("HOME is unset")?);
    ensure!(dir.is_absolute(), "HOME must be absolute");
    Ok(dir)
}

impl Options {
    fn open(self) -> Result<Journal> {
        let path = match self.journal {
            Some(path) => path,
            None => home()?.join(".safeagents/calls.jsonl"),
        };
        let mut journal = Journal::new(path, self.tool)?;
        journal.approvals = self.approvals;
        Ok(journal)
    }
}

fn validate_target(target: &str) -> Result<()> {
    ensure!(
        target.len() <= 128
            && target.starts_with(|c: char| c.is_ascii_alphanumeric())
            && target
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.@-".contains(&b)),
        "Use an SSH host alias"
    );
    Ok(())
}

async fn send(target: &str, data: &[u8]) -> Result<()> {
    // Always run the same receiver. The payload is never interpolated in a command.
    let mut child = Command::new("/usr/bin/ssh")
        .args([
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=6",
            "-oForwardAgent=no",
            "-oClearAllForwardings=yes",
            target,
            r#"exec "$HOME/.local/bin/guard-safeagents" receive"#,
        ])
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let status = timeout(Duration::from_secs(20), async {
        child
            .stdin
            .take()
            .context("SSH pipe unavailable")?
            .write_all(data)
            .await?;
        Ok::<_, anyhow::Error>(child.wait().await?)
    })
    .await??;
    ensure!(status.success(), "SSH delivery failed");
    Ok(())
}

fn receive(dir: &Path, input: impl Read) -> Result<()> {
    let mut bytes = Vec::new();
    input.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    // Re-encode a strictly typed record. Unknown fields or partial transfers leave the old file intact.
    let snapshot =
        parse_snapshot(&bytes).map_err(|_| anyhow::anyhow!("Invalid policy snapshot"))?;
    DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let metadata = fs::symlink_metadata(dir)?;
    // SAFETY: geteuid takes no arguments and has no preconditions.
    let uid = unsafe { libc::geteuid() };
    ensure!(
        metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o022 == 0,
        "Unsafe snapshot directory"
    );
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temp = dir.join(format!(".safeagents-{}-{nonce}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    let result = (|| -> Result<()> {
        file.write_all(&serde_json::to_vec(&snapshot)?)?;
        file.sync_all()?;
        fs::rename(&temp, dir.join("safeagents.json"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Snapshot(options) => {
            let mut out = io::stdout().lock();
            out.write_all(&options.open()?.snapshot()?)?;
            writeln!(out)?;
        }
        Action::Send {
            options,
            target,
            #[cfg(target_os = "macos")]
            follow,
        } => {
            validate_target(&target)?;
            let journal = options.open()?;
            #[cfg(target_os = "macos")]
            if follow {
                return watch::follow(&journal, &target).await;
            }
            send(&target, &journal.snapshot()?).await?;
        }
        Action::Receive => receive(
            &home()?.join(".local/share/streamline-guard"),
            io::stdin().lock(),
        )?,
    }
    Ok(())
}
