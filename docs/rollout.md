# Upgrading a GB10 service from v0.1.3

For the first rollout, keep the checkpoint, token cap, caller thresholds and audit settings fixed. Run the faster core with independent scoring. Test [additional warnings](review.md) and short packing separately so a change in detection or latency has a clear cause.

## Prepare the candidate

Keep the previous executable, configuration and model files available. Build from a clean checkout of the intended release so the revision reported in `/health` identifies the source. Record the actual binary hash as well as the revision. [CUDA build metadata](latency.md#identify-the-build) can change between compilations.

```bash
export STREAMLINE_GUARD_MODEL_DIR="$HOME/models/nemotron-3.5-decision-8b-nvfp4"
export STREAMLINE_GUARD_CUDA_ARCH=sm_121a
export STREAMLINE_GUARD_BUILD_REVISION="$(git rev-parse HEAD)"
export STREAMLINE_GUARD_MAX_SEQ_LEN=8192
export STREAMLINE_GUARD_SCALING=checkpoint
export STREAMLINE_GUARD_PACK=false
export STREAMLINE_GUARD_WARMUP=128,320,384,2252
cargo build --release --locked
previous="$HOME/.local/bin/streamline-guard"
candidate="$PWD/target/release/streamline-guard"
sha256sum "$previous" "$candidate"
"$candidate" self-test --max-delta 0
python3 bench/check_upgrade.py --previous "$previous" --candidate "$candidate"
```

These commands assume the installed binary is still v0.1.3. The [test](../bench/check_upgrade.py) launches the two executables one at a time on temporary loopback ports. It uses an 8,192-token cap and a private, temporary audit log. The installed service stays in place. Run this on a host with room for a test instance. Check the [hardware and HTTP comparisons](latency.md#reproduce-the-measurements) on the target GPU and library versions.

Custom thresholds need a separate comparison. On [661 tool calls](latency.md#safeagents-judge-bench), the upgrade kept every binary decision at 0.50 but changed one decision at 0.60 and another at 0.70. The [prompt scanner](latency.md#what-changed-at-the-decision-boundary) also changed two warnings to blocks and lost one warning at its default thresholds.

For the optional checks, append `--review-dir "$review" --wolf-dir "$wolf"` using the [pinned model directories](review.md#enable-locally). The test deliberately uses very low thresholds on harmless text to generate audit events. Those thresholds are specific to the test.

## Rehearsal on GB10

The [rebuilt candidate](latency.md#identify-the-build) and a copy of the installed release completed six successive starts against one temporary audit log. Each stage made one single scan and twelve 16-item batches. Counts are for the 193 new scans at each stage.

| Stage | Safe | Warn | Block | Total log entries |
|---|---:|---:|---:|---:|
| v0.1.3 | 145 | 24 | 24 | 193 |
| Candidate, review off | 145 | 24 | 24 | 386 |
| Horizon, forced warnings | 72 | 97 | 24 | 579 |
| Horizon and Wolf | 145 | 24 | 24 | 772 |
| Roll back to v0.1.3 | 145 | 24 | 24 | 965 |
| Restore candidate, review off | 145 | 24 | 24 | 1,158 |

Before and after each stage, the test checked the file against the original decisions and verified contiguous IDs, cumulative counts, session counts and the most recent 500 events. The older dashboard omitted reviewer fields while the log retained them. Restoring the candidate made those fields visible again. The log formats 32-bit scores directly and the dashboard widens them before formatting. The test compares the original 32-bit values exactly. Both binaries repeated their earlier decisions after restart.

One earlier attempt to start a second v0.1.3 process failed in CUDA initialization with an allocation error. The shared host reported about 24 GiB available but less than 3 GiB free. After releasing cached copies of private test files, the full rehearsal passed. This observation gives no guaranteed minimum. Check actual startup and warmup with the other workloads present before directing traffic to a new instance. The live service stayed online throughout.

## Shutdown checks

An earlier test server exited with SIGSEGV on shutdown after completing 3,000 timed chat requests with both reviewers enabled. The original crash had no core dump. In two of three separate debugger runs, the main thread reached process exit while the inference thread was still freeing CUDA memory. A regression test reproduced the premature return without a GPU.

The [queue](../src/server/work.rs) now closes the channel and waits for the inference thread to finish before returning from its destructor. The regression test passed on the CPU and GB10 builds. All five follow-up debugger runs exited normally with no inference thread left at process exit. Both versions of the six-stage audit rehearsal gave the same counts.

The [audited chat replay](latency.md#chat-latency-with-audit-persistence) then completed 3,000 timed requests each with and without reviewers. All 6,000 response records matched the earlier run except for timing. Both test servers exited cleanly.

For a shutdown under load, add `--drain-rounds 4` to the upgrade command. With both review directories present this starts four more instances in each of three configurations, one at a time. Each gets a warmup and eight simultaneous scans. After the first response the test sends SIGTERM to its own server. In all 12 trials, seven requests were still outstanding when shutdown began. All 96 concurrent requests finished with the expected result, all 108 audit records including warmups were present, and all 12 processes exited normally. These trials used short documents that fit within the ten-second listener shutdown period.

## Start with a small share of traffic

1. Route a small, representative set of requests to a separate instance. Give each active instance its own audit file. Use the existing authentication and network restrictions. Verify the expected revision, model, maximum length, `scaling`, `attention` and `packing` in `/health`. On a GB10 the expected values for the last three are `checkpoint`, `mma` and `off`. Check that `injection_review` is null for a core-only rollout.
2. Check successful responses through the actual clients. Compare decisions on approved examples at the thresholds the clients use. The two chat adapters default to 0.50 for a warning and 0.80 for a block. The server defaults are 0.35 and 0.75. The source identifier can also affect scores. Include routine work, ambiguous messages, long attachments and representative tool calls.
3. Track client timeouts and errors as well as server `/metrics`. Compare p50, p95 and p99 with the same mix of workload and concurrency. Separate queue time from inference and audit time. A route's server latency window includes at most 2,048 recent successes. Check errors separately. Healthy probes alone cannot tell you how many messages were scanned.
4. Expand traffic only if the observed latency fits the client timeouts, the error and false alarm rates are acceptable, and the audit totals reconcile. Compare with your current service on the same workload. The public test mix is not an estimate of your production traffic.

The bundled chat adapters allow warnings through and default to continuing after transport errors. For sensitive operations, define how to handle a warning or a missing scan before allowing execution. Keep authorization checks at the tool boundary. Start the reviewers in monitoring mode and inspect benign warnings before changing any enforcement policy.

For a separate batch deployment, compare `STREAMLINE_GUARD_PACK=short` at one and two clients before increasing concurrency. On the [mixed GB10 test](latency.md#short-packing-favors-batches), two concurrent clients reached 5.74 requests per second, essentially the same rate as eight. At eight clients short packing more than doubled the median response time of a short scan relative to independent scoring. Include any time spent waiting at the caller when deciding where to limit concurrency.

## Require a completed scan in the chat clients

The default timeout is ten seconds per guard request. A timeout can allow the original message through even if the server eventually records a decision. Use the following optional settings where an outage should stop a request. Test them in a separate client instance first. Requests can become unavailable while the scanner is restarting, overloaded or unreachable.

On this GB10, [four simultaneous 32,000-character CSV windows](latency.md#concurrent-document-windows) exceeded ten seconds even without reviewers. For this workload start with one large scan at a time and measure the end-to-end budget. If the application can wait, test a longer guard timeout along with the upstream request deadline. Thirty seconds worked for four clients in this sample. Eight such clients took up to 34.95 seconds with both reviewers. A client that sends several windows in sequence needs time for all of them.

| Client | Require a complete scan | Per-window timeout in seconds |
|---|---|---|
| [LiteLLM](../integrations/litellm/guard_callback.py) | `STREAMLINE_GUARD_FAIL_CLOSED=true` | `STREAMLINE_GUARD_TIMEOUT_SECS` |
| [Open WebUI](../integrations/open-webui/streamline_guard_filter.py) | Enable the filter and its `fail_closed` valve | `timeout_seconds` |

This mode requires a recognized verdict and a valid numeric score. To proceed, the response must also confirm that every chunk in the window was scanned. The clients still stop on an early block and allow a completed warning through. A missing decision produces a 503 exception in the LiteLLM callback or an error in the Open WebUI filter. It does not count as an injection detection.

Open WebUI bypasses its in-memory clearance cache in this mode and rejects content beyond the full-coverage limit instead of sampling it. LiteLLM already rejects content beyond its limit. Both clients can split a window and retry if the server rejects the size. If either part cannot be checked, this mode stops the request. The option applies to the segments each client selects. Check your application's message extraction and tool permissions separately.

### Shell and SQL checks

The [command-line gate](../integrations/shell-gate/streamline-guard-gate.py) has its own `--fail-closed` option and an eight-second timeout. Pass that option for jobs that require a scan before execution. The new check also requires HTTP 200, a response no larger than 64 KiB, a valid numeric score and complete chunk counts before allowing a nonempty command. A block can still stop early. An older server that omits coverage fields cannot clear a command in this mode.

The gate never runs its input. A calling process can require exit status 0 to continue. A warning still returns 0. A block returns 2. With the option enabled a timeout, incomplete scan or invalid response returns 3. Handle that separately from a model block when counting false positives.

## Roll back

If readiness fails, scans are missing, latency exceeds client budgets or decisions regress, direct new traffic back to the previous service and let in-flight requests finish. For an in-place deployment, restore the previous executable and its matching environment before restarting the service. Preserve the audit files. Remove candidate-only settings, including `STREAMLINE_GUARD_REVIEW_*` and `STREAMLINE_GUARD_ATTENTION`. v0.1.3 accepts `true` or `false` for packing.

Check the previous revision in `/health`, repeat the client probes and confirm that `/metrics` and `/v1/guard/events` agree with the audit file. Restarting resets request counters. Persistent scan totals continue from the log. If the review policy changed, reload the Open WebUI filter to clear its in-memory decisions.
