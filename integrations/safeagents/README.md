# SafeAgents decisions on the Guard dashboard

SafeAgents can stop a call on the client before any model runs. The optional `guard-safeagents` Rust binary projects the local journal into a separate dashboard feed. It uses the existing SSH client and a Rust receiver on the Guard host. The running proxy needs no plugin, configuration change or restart.

Select **SafeAgents** in `/dashboard`, search for a tool or `#17`, or open `/dashboard#safeagents-17`. The number belongs to the SafeAgents journal. Nemotron has its own IDs. The dashboard sorts both by time and shows scores and latency only for model scans.

## Data and access

- The reader keeps at most 500 distinct complete entries from the last 8 MiB of one journal. The receiver replaces a snapshot on successful validation. There is no central archive of earlier tool alerts.
- Only the ID, timestamp, verdict, allowed tool identifier, reason code, judge outcome and highest signal severity can cross SSH. Unknown tool names become `other`. Add a trusted name with a repeatable `--tool` flag. Raw arguments, tasks, URLs, free-text reasons, signal titles, model names and judge prose stay on the client.
- **Warnings** count suspicious and log-only flagged calls. A suspicious call can have a judge allowance. Ordinary passes are absent from the journal, so these counts cannot measure a block rate across all calls.
- Local alerts never increment inference counters. A real request to the model's judge endpoint is still recorded independently by the engine.
- The dashboard reads the last installed snapshot every five seconds. **Synced** records the last successful export, which can be old on a quiet client. If the client goes offline, the previous snapshot remains available. An unreadable or invalid file leaves Nemotron history available.
- `GET /v1/guard/events?include_safeagents=true` requires the normal API token if configured. It returns a separate `safeagents` object only on loopback or from the configured TCP peer. Forwarding headers are ignored. Everyone who can access the dashboard through that trusted proxy can see this redacted metadata. Restrict access at the proxy. The endpoint has no upload method.

## Guard host

Build both binaries on the CUDA host with the normal target architecture. A release built without the optional binary still includes the dashboard reader.

```sh
cargo build --locked --release --features safeagents
install -d -m 700 "$HOME/.local/share/streamline-guard"
install -m 700 target/release/guard-safeagents "$HOME/.local/bin/guard-safeagents"
```

Deploy the matching [Guard server](../../docs/rollout.md). Set the following in its service environment, using absolute paths. For a loopback reverse proxy omit the peer setting. For another proxy use its exact connecting IP.

```ini
STREAMLINE_GUARD_SAFEAGENTS_SNAPSHOT=/home/USER/.local/share/streamline-guard/safeagents.json
STREAMLINE_GUARD_SAFEAGENTS_PEER=192.0.2.10
```

Never point the dashboard at the unredacted SafeAgents journal. Only the dedicated snapshot format is accepted. The SSH account must use the same home directory as the Guard service. A restricted SSH key may use the fixed forced command `exec "$HOME/.local/bin/guard-safeagents" receive`.

## macOS client

Use a trusted, noninteractive SSH alias with a verified host key. Replace `guard-host` with the alias. The binary defaults to `~/.safeagents/calls.jsonl`. Supply `--journal PATH` after the subcommand for a nonstandard location.

```sh
cargo build --locked --release --features cpu_stub,safeagents --bin guard-safeagents
mkdir -p "$HOME/.local/bin"
install -m 700 target/release/guard-safeagents "$HOME/.local/bin/guard-safeagents"
"$HOME/.local/bin/guard-safeagents" snapshot
"$HOME/.local/bin/guard-safeagents" send --target guard-host
```

For live updates, run `send --target guard-host --follow` as a single user service. The reader registers a macOS vnode notification before reading, including during SSH delivery. It reopens the file after writes or rotation and retries delivery failures with backoff up to five minutes. With no changes it sleeps in the kernel. Only one client should publish to a given snapshot.

The [launchd template](com.streamline.guard-safeagents.plist) uses `__HOME__` and `__SSH_TARGET__` placeholders. Replace them with the absolute home directory and alias before loading the file under `~/Library/LaunchAgents/`. Use `plutil -lint` to check it and `launchctl bootstrap "gui/$(id -u)" PATH_TO_PLIST` for installation.

To stop publishing, run `launchctl bootout "gui/$(id -u)/com.streamline.guard-safeagents"`. To hide previously delivered history, unset the two snapshot settings and restart the Guard server. The original SafeAgents journal and Guard audit log are independent.

## OMP approval events

Install the [OMP execution gate and scoped proxy](../omp/README.md) to enforce approvals. An ordinary dashboard reader only displays decisions. Upgrade the server and receiver before enabling the new sender. Older readers reject unknown reason codes and keep their previous snapshot.

The scoped proxy records **Destination outside operator scope** when a destination passes the original check based on conversation context alone. OMP records **Execution approval declined**, **Execution approval unavailable** and **Execution retry blocked** in a separate private file. A retry means another execution request arrived while review was pending or stopped. It does not establish intent. Approved commands are absent from this file.

```sh
blocks="$HOME/.local/share/streamline-guard/approvals.jsonl"
"$HOME/.local/bin/guard-safeagents" snapshot --approvals "$blocks"
"$HOME/.local/bin/guard-safeagents" send --target guard-host --approvals "$blocks"
```

For live delivery, add `--approvals` and the absolute file path as separate arguments to the existing publisher before loading it. The macOS watcher follows both files, including rotations. The reader takes at most 8 MiB per file and merges at most 500 events in total. A configured file must exist and be readable. Omit the flag for the original single-journal behavior.

Filter **SafeAgents** and search for `OMP` or `retry`. OMP IDs are random and independent of SafeAgents journal numbers. The projection accepts only a timestamp, ID, fixed reason and one of `bash`, `eval` or `other` from the approval file. Commands, destinations and dialog contents never enter that file.
