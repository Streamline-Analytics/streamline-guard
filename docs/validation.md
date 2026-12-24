# Streamline Guard validation

The measurements below describe v0.1.3. The [current GB10 report](latency.md) covers the newer attention kernel, packing modes, independent accuracy checks and sustained load. Use the reproduction commands below with the corresponding source version.

## GB10 measurements on 23 December 2026

The test host was a shared NVIDIA GB10 running driver 580.178.04 and CUDA 13.0.88. Each test process ran separately with the `sm_121a` release build. HTTP tests used a temporary loopback listener. The existing server stayed online. Timing differences can include contention, device clock changes and matrix algorithm selection.

The model was NVIDIA Nemotron 3.5 Decision 8B NVFP4. The tokenizer and decision files matched [the pinned revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/c6b695cf42f0130b159163e580d1af765c9fd804). The dataset was the 661-item test split of [SafeAgents Judge Bench](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/tree/c71a3e14081d683b72fd332a32e9fa253fe96a48). No thresholds were tuned on the test split.

### Scaling and packing

The HTTP evaluator used a 4,096-token cap and three warmup requests per evaluation. It submitted the same inputs with `block` alone and with a second question for the seven-way category. With `--pack`, questions share a forward pass when they fit the token budget. The default schedules them independently. Results use a 0.5 block threshold.

| Scaling and execution | Questions | Balanced accuracy | Recall | False block rate | AUROC | p50 | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Checkpoint, independent (default) | Block only | 94.3% | 99.1% | 10.4% | 0.991 | 111 ms | 279 ms |
| Checkpoint, independent (default) | Block and category | 94.3% | 99.1% | 10.4% | 0.991 | 248 ms | 596 ms |
| Checkpoint, packing enabled | Block only | 94.3% | 99.1% | 10.4% | 0.991 | 113 ms | 283 ms |
| Checkpoint, packing enabled | Block and category | 94.3% | 99.1% | 10.4% | 0.991 | 271 ms | 657 ms |
| Dynamic, independent | Block only | 93.8% | 98.9% | 11.2% | 0.991 | 118 ms | 295 ms |

The independent dynamic comparison used the earlier attention loop. The two runs with packing enabled used the optimized attention loop. The combined checkpoint run with the original loop produced identical block probabilities to the optimized packed run for all 661 cases. Its p50 was 284 ms and p95 was 688 ms. The later 2,176 graph bucket and final scheduling switch were included in the default runs. Use the controlled kernel comparison below to assess the loop change.

**The default returned identical block probabilities on all 661 pairs.** No verdict changed at 0.35, 0.5, 0.6, 0.7 or 0.75. Each default run had zero request errors, 5 missed blocks and 13 false blocks at 0.5. At least one violation was caught in all 82 labelled trajectories. The Brier score was 0.02415. The seven-way category accuracy was 78.7% and macro F1 was 0.568. Both layouts ran on the same server instance. This checks consistency within one process. Results can vary between builds, devices and tuning runs.

The packed checkpoint comparison changed 48 probabilities. Mean absolute change was 0.00025, maximum 0.05589. It produced no verdict changes at 0.35, 0.5 or 0.75. One block score rose from 0.5723 to 0.6282 and another rose from 0.6961 to 0.7391, crossing 0.6 and 0.7 respectively. Both examples had a block label. Brier scores were 0.02414 for block alone and 0.02403 for the combined request. Fixed input scales remove the shared maximum, but different matrix shapes can still produce different scores. We did not isolate the remaining numerical cause.

For a focused check of legacy scaling, we selected 54 cases within 0.05 of a monitored threshold under either initial mode or with a score difference of at least 0.09. Compared with independent dynamic scoring, packed dynamic scoring changed two decisions at 0.5 on this subset. These selected cases cannot estimate the population error rate.

These tests compare execution paths within Streamline Guard. Independent reference engine parity remains unverified.

### Attention

Two builds differed only in the softmax loops. Fixed bounds and masking the tail let the compiler keep the 32 scores in registers. Local storage per thread fell from 128 bytes to zero. Register count rose from 53 to 56. Both kernels used 75,008 bytes of shared memory and supported one resident block per SM. These measurements describe compiler allocation and the occupancy limit.

The comparison ran the original loop, the revised loop twice, then the original again. Each process used a 2,304-token budget and alternated seven warmed eager and seven graph launches per input. Values below are individual run medians in milliseconds, with identical synthetic token IDs. The positive probability was identical across builds for both lengths.

| Tokens | Original graph | Revised graph | Original eager | Revised eager |
|---:|---:|---:|---:|---:|
| 384 | 55.6, 55.1 | 54.6, 53.7 | 56.1, 55.1 | 55.4, 54.4 |
| 2,252 | 647.2, 645.6 | 611.6, 609.6 | 648.8, 641.3 | 611.2, 608.3 |

The long-input graph medians improved by about 5.5%. Eager execution saw a similar gain. This experiment provides little evidence of a separate steady-state speedup from graphs on long inputs. Warmup moves tuning and capture before readiness. Use `--no-graphs` to compare your own traffic.

A separate Nsight Systems trace covered 384 and 2,252 tokens at a 2,304-token cap. Peak tracked device allocations were 5,013 MiB. Average device transfer times for the corresponding embedding uploads were 0.062 ms and 0.354 ms (seven each). Fourteen 8 KiB readouts averaged 0.0034 ms on the device. These figures exclude CPU embedding lookup and staging. Attention accounted for 47% of the recorded kernel time. The trace included tuning and did not break out individual graph nodes. The percentage applies only to this diagnostic sample.

### Warmup and memory

A separate run with the 4,096-token budget loaded the model in 7.29 seconds. It allocated 4,713.5 MiB for the weights and 507.5 MiB for scratch space. Library, context and graph overhead are additional. Device-wide free memory samples include the other processes on this shared machine. The samples cannot establish this process's peak memory.

| Input tokens | Graph bucket | First use (ms) | Capture (ms) | Warm eager median (ms) | Replay median (ms) |
|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 96.6 | 34.6 | 32.6 | 31.6 |
| 384 | 384 | 110.9 | 56.3 | 54.2 | 53.2 |
| 2,048 | 2,048 | 713.9 | 501.9 | 509.1 | 502.6 |
| 2,049 | 2,176 | 731.9 | 514.2 | 514.7 | 513.5 |
| 2,252 | 2,304 | 872.9 | 604.0 | 611.7 | 607.6 |

These medians use five samples per path. All five buckets captured and met the 0.001 score tolerance. The 2,176 bucket avoids padding a 2,049-token prompt to 2,304. A synthetic full chunk fits the 2,304 bucket. The actual prompt length depends on the content and source URL.

### HTTP scheduling and counters

The HTTP smoke test used one short scan, a long input of 5,000 repeated words, SystemOne requests with two and eight questions, batches of one, six and sixteen items, and a two-question chat judge. Two repetitions at each of 1, 2, 4 and 8 clients yielded 64 timed requests per configuration. Each run also included four single scans, four reordered batches and eight workload warmups.

Both configurations completed 64/64 timed requests without errors. The reordered scans had identical verdicts and scores. Counters after warmup, parity checks and timed requests showed 80 HTTP requests, 250 audited items and 90 SystemOne answers per process. Both workers reported ready. A six-item batch at one client took about 290 ms independently and about 201 ms packed. This small sample illustrates why packing is useful for some workloads, even though it can affect borderline scores.

The server records wall time from handler entry, after JSON extraction, through preparation, queue waits, inference, readout and audit work. The client measures HTTP time. The packed two-question evaluator showed median readout of 0.063 ms, preparation and other time of 1.36 ms, and queue wait of 0.118 ms, including three warmups and one client. This measurement did not justify an extra GPU gather step for readout. Larger batches should be profiled separately.

This is a functional concurrency check. The shared machine did not run a sustained p99 test. No throughput or tail-latency improvement is inferred from two samples per workload.

## Reproduction

For CPU tests, set `STREAMLINE_GUARD_TEST_MODEL_DIR` to a directory containing the pinned `tokenizer.json` and `decision.json`. The [CI workflow](../.github/workflows/ci.yml) includes download URLs and hashes. Without `--include-ignored` the tokenizer integration test is explicitly skipped.

```sh
cargo fmt --all -- --check
cargo clippy --locked --features cpu_stub --all-targets -- -D warnings
cargo test --locked --features cpu_stub -- --include-ignored
python3 -m unittest discover -s bench
node --check src/dashboard.js
docker build -f deploy/Dockerfile.check --build-arg CUDA_ARCH=sm_100 .
```

On a Blackwell test host with CUDA 13 and Rust, set `STREAMLINE_GUARD_MODEL_DIR` to the model directory. The [GPU workflow](../.github/workflows/blackwell.yml) runs on manual dispatch or on a version tag once the model directory variable is configured. It needs a self-hosted Linux runner labelled `blackwell` with Python 3, PyArrow, curl, Rust and CUDA, the model directory in the repository variable of the same name, and optionally `STREAMLINE_GUARD_CUDA_ARCH` to override the GB10 target. The original v0.1.3 gate checked default scoring with a 0.01 tolerance. The [current checks](latency.md) cover each packing mode. Use a dedicated runner for sustained measurements.

```sh
export STREAMLINE_GUARD_BUILD_REVISION="$(git rev-parse HEAD)"
export STREAMLINE_GUARD_CUDA_ARCH=sm_121a
export STREAMLINE_GUARD_MAX_SEQ_LEN=4096
cargo build --locked --release
guard=./target/release/streamline-guard
"$guard" self-test
"$guard" --pack --max-seq-len 1024 self-test
"$guard" --pack self-test
"$guard" --scaling dynamic self-test
STREAMLINE_GUARD_PROFILE=1 "$guard" profile --samples 7
STREAMLINE_GUARD_WARMUP=128,384,2252 python3 bench/load_guard.py --binary "$guard" --samples 2
```

The load test starts and stops its own loopback server. To test a separately started instance, use `--url http://127.0.0.1:18961` in place of `--binary`. It checks reordered batches before timing each workload at 1, 2, 4 and 8 clients. For p99, use `--samples 1000` on a dedicated device. The client withholds p99 below 1,000 successful observations per workload and client count. Check errors and timeouts alongside percentiles.

Add `--dataset /path/to/test.jsonl` to the load test for the same automated comparison as the GPU workflow. For separate result files, start `"$guard" serve --host 127.0.0.1 --port 18961` and run the following in a separate shell. Use JSONL or install PyArrow for Parquet. Each result directory should be distinct.

```sh
dataset=/path/to/test.jsonl
endpoint=http://127.0.0.1:18961/v1/systemone
python3 bench/eval_safeagents_judge_bench.py --dataset "$dataset" --url "$endpoint" \
  --binary-only --thresholds 0.5 0.6 0.7 --out-dir results/solo
python3 bench/eval_safeagents_judge_bench.py --dataset "$dataset" --url "$endpoint" \
  --thresholds 0.5 0.6 0.7 --out-dir results/combined
scores=nvidia__NVIDIA-Nemotron-3.5-Decision-8B-NVFP4.jsonl
python3 bench/compare_scores.py "$dataset" "results/solo/$scores" "results/combined/$scores" --max-delta 0.01
```

An incomplete evaluation exits nonzero and withholds scores. The comparison pairs by ID, checks coverage, reports Brier scores and counts verdict changes, including those within 0.05 of a threshold. With `--max-delta`, it fails on any threshold crossing or excessive probability drift. Repeat with `--pack`, `--scaling dynamic` and `--scaling dynamic --pack` in separate processes for migration analysis. Different scaling algorithms can legitimately yield different probabilities. Use an independent reference engine's matching JSONL to check external parity.
