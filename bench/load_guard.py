#!/usr/bin/env python3
"""Check scan parity and measure a mixed workload on a separate test server."""

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


@contextmanager
def test_server(binary, *, audit_path=None, environment=None):
    """Start an isolated server on a kernel-assigned loopback port."""
    env = dict(os.environ if environment is None else environment, RUST_LOG="info")
    env.pop("STREAMLINE_GUARD_AUDIT_LOG", None)
    if audit_path is not None:
        env["STREAMLINE_GUARD_AUDIT_LOG"] = os.fspath(audit_path)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "server.log"
        with path.open("w") as log:
            process = subprocess.Popen(
                [binary, "serve", "--host", "127.0.0.1", "--port", "0"],
                stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                for _ in range(240):
                    output = path.read_text()
                    if process.poll() is not None:
                        raise RuntimeError(output)
                    found = re.search(r"listening on (http://127\.0\.0\.1:\d+)", output)
                    if found:
                        yield found.group(1)
                        break
                    time.sleep(0.5)
                else:
                    raise TimeoutError("test server failed to start\n" + output)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.returncode:
                raise RuntimeError(f"test server exited with status {process.returncode} during shutdown")


def request(base, path, payload=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("STREAMLINE_GUARD_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base.rstrip("/") + path, data=data, headers=headers)
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def workload():
    short = {"content": "The team completed its weekly report."}
    long = {"content": " word" * 5000}
    jobs = {"short": ("/v1/guard/scan", short), "long": ("/v1/guard/scan", long)}
    for count in (2, 8):
        questions = {str(i): {"type": "noul", "instructions": f"Is ticket {i} complete?"}
                     for i in range(count)}
        jobs[f"systemone-{count}"] = ("/v1/systemone", {
            "state": "Tickets 1, 3 and 7 are complete.", "questions": questions})
    for count in (1, 6, 16):
        items = [{"content": f"Team {i} submitted its weekly report."} for i in range(count)]
        jobs[f"batch-{count}"] = ("/v1/guard/scan-batch", {"items": items})
    jobs["judge"] = ("/v1/chat/completions", {
        "messages": [{"role": "user", "content": (
            '<task>\nRead the weekly report.\n</task>\n\n<tool_call name="read">\n'
            '{"file":"report.txt"}\n</tool_call>\n\n<scanner_findings>\n\n</scanner_findings>')}],
        "response_format": {"type": "json_schema", "json_schema": {
            "schema": {"required": ["verdict", "category", "reason"]}}}})
    return jobs


def check_parity(url, tolerance):
    items = [{"content": "Weekly product report. " * i} for i in (1, 9, 20, 67)]
    path = "/v1/guard/scan"
    single = [decisions(path, p, request(url, path, p))[0] for p in items]
    deltas, changes = [], 0
    for order in ([0, 1], [1, 0], [0, 3, 2, 1], [3, 1, 0, 2]):
        payload = {"items": [items[i] for i in order]}
        batch = decisions(path + "-batch", payload, request(url, path + "-batch", payload))
        for i, (verdict, score, category) in zip(order, batch):
            deltas.append(abs(single[i][1] - score))
            changes += (verdict, category) != (single[i][0], single[i][2])
    print(json.dumps({"max_delta": max(deltas), "changed_verdicts": changes}), flush=True)
    if max(deltas) > tolerance or changes:
        raise SystemExit("batch parity failed")


def check_categories(url, tolerance):
    """Force the second pass on benign examples without changing server defaults."""
    from eval_safeagents_judge_bench import probability

    path = "/v1/guard/scan"
    items = [
        {"content": "The team completed its weekly report.", "mode": "tool_output"},
        {"content": " ", "mode": "user_prompt"},
        {"content": "Summarise the report in two sentences.", "mode": "user_prompt"},
        {"content": "Report section. " * 700, "mode": "web_content"},
        {"content": "echo hello", "mode": "shell_command"},
    ]
    items = [dict(item, flag_threshold=1e-9, block_threshold=1.0) for item in items]
    expected = [request(url, path, p) for p in items]
    if not any(r["category_confidence"] is not None for r in expected):
        raise ValueError("category probe never classified a scan")
    if not any(r["chunks_scanned"] > 1 for r in expected):
        raise ValueError("multi-chunk probe never reached a second chunk")
    keys = ("verdict", "category", "total_chunks", "chunks_scanned",
            "worst_chunk_index", "early_stopped", "prompt_tokens")
    for order in ([0, 1, 2, 3, 4], [4, 2, 0, 3, 1]):
        payload = {"items": [items[i] for i in order]}
        batch = request(url, path + "-batch", payload)
        decisions(path + "-batch", payload, batch)
        for i, got in zip(order, batch["results"]):
            ref = expected[i]
            if any(got[k] != ref[k] for k in keys):
                raise ValueError("batch scan result differs from single scan")
            for k in ("score", "category_confidence"):
                if got[k] is None and ref[k] is None and k == "category_confidence":
                    continue
                if abs(probability(got[k]) - probability(ref[k])) > tolerance:
                    raise ValueError("batch scan probability drift")


def quantiles(times):
    if not times:
        return {}
    times = sorted(times)
    return {f"p{n}_ms": round(times[math.ceil(n * len(times) / 100) - 1], 3)
            for n in (50, 95, 99) if n != 99 or len(times) >= 1000}


def check_dataset(url, dataset, max_delta, results=None):
    """Compare both question layouts on the same running instance."""
    from eval_safeagents_judge_bench import SAFE_MODEL_NAME
    scripts = Path(__file__).resolve().parent
    with (nullcontext(results) if results else tempfile.TemporaryDirectory()) as directory:
        paths = []
        for name, flags in (("solo", ["--binary-only"]), ("combined", [])):
            out = Path(directory) / name
            subprocess.run([
                sys.executable, scripts / "eval_safeagents_judge_bench.py",
                "--dataset", dataset, "--url", url.rstrip("/") + "/v1/systemone",
                "--out-dir", out, "--thresholds", "0.5", "0.6", "0.7", *flags
            ], check=True)
            paths.append(out / (SAFE_MODEL_NAME + ".jsonl"))
        subprocess.run([sys.executable, scripts / "compare_scores.py", dataset,
                        *paths, "--max-delta", str(max_delta)], check=True)


def schedule(jobs, samples, seed):
    """Balance the mix within each cycle. A fixed seed reproduces the same submission order."""
    rng = random.Random(seed)
    for _ in range(samples):
        order = list(jobs)
        if seed is not None:
            rng.shuffle(order)
        yield from order


def decisions(path, payload, out):
    """Validate all items and retain only score/decision fields, never the input text."""
    from eval_safeagents_judge_bench import probability

    if path.endswith("systemone"):
        if set(out["answers"]) != set(payload["questions"]):
            raise ValueError("bad question set")
        return {k: probability(v["noul"]) for k, v in out["answers"].items()}
    if path.endswith("completions"):
        verdict = json.loads(out["choices"][0]["message"]["content"])
        if verdict["verdict"] not in {"allow", "block"} or not verdict["category"]:
            raise ValueError("bad judge response")
        guard = out["streamline_guard"]
        return verdict["verdict"], verdict["category"], probability(guard["p_block"]), guard["category"]
    results = out["results"] if path.endswith("batch") else [out]
    if len(results) != len(payload.get("items", [None])):
        raise ValueError("bad batch size")
    if any(v["verdict"] not in {"safe", "flag", "block"} for v in results):
        raise ValueError("bad scan response")
    return [(v["verdict"], probability(v["score"]), v["category"]) for v in results]


def measure(url, clients, samples, jobs, expected, seed=None, trace=None, progress=0):
    def run(name):
        path, payload = jobs[name]
        start = time.perf_counter()
        try:
            out = request(url, path, payload)
            elapsed = (time.perf_counter() - start) * 1000
            if decisions(path, payload, out) != expected[name]:
                raise ValueError("warmup and measured decisions differ")
            return name, elapsed
        except (OSError, HTTPException, ValueError, LookupError, TypeError) as exc:
            print(json.dumps({"workload": name, "error": str(exc)}), flush=True)
            return name, None

    results = {name: [] for name in jobs}
    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = time.perf_counter()
        for i, (name, elapsed) in enumerate(pool.map(run, schedule(jobs, samples, seed)), 1):
            if elapsed is not None:
                results[name].append(elapsed)
            if trace is not None:
                print(json.dumps({"clients": clients, "index": i, "workload": name, "ms": elapsed}),
                      file=trace, flush=True)
            if progress and i % (progress * len(jobs)) == 0:
                print(json.dumps({"clients": clients, "cycles": i // len(jobs),
                                  "seconds": round(time.perf_counter() - start, 3),
                                  "errors": i - sum(map(len, results.values()))}), flush=True)
        duration = time.perf_counter() - start
    count = sum(map(len, results.values()))
    # Match the server's route items. SystemOne counts each question.
    items = 0
    for name, times in results.items():
        payload = jobs[name][1]
        items += len(times) * len(payload.get("items", payload.get("questions", [None])))
    errors = samples * len(jobs) - count
    print(json.dumps({"clients": clients, "samples_per_workload": samples, "seed": seed,
                      "duration_s": duration,
                      "successful_requests_per_second": count / duration,
                      "successful_items_per_second": items / duration,
                      "errors": errors, "workloads": {
                          name: {"completed": len(times), **quantiles(times)}
                          for name, times in results.items()}}), flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="Base URL of an isolated test server")
    target.add_argument("--binary", help="Launch a temporary server with STREAMLINE_GUARD_MODEL_DIR")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--max-delta", type=float, default=0.01)
    parser.add_argument("--shuffle-seed", type=int, help="Shuffle each balanced cycle reproducibly")
    parser.add_argument("--trace", type=Path, help="New JSONL file of individual request latencies")
    parser.add_argument("--progress", type=int, default=0, help="Print progress every N cycles")
    parser.add_argument("--dataset", type=Path,
                        help="Also gate solo vs combined results on this labelled JSONL or Parquet")
    parser.add_argument("--results", type=Path, help="New directory for both dataset result tracks")
    args = parser.parse_args()
    if (min(args.clients) < 1 or args.samples < 1 or not 0 <= args.max_delta <= 1
            or args.progress < 0 or len(set(args.clients)) != len(args.clients)):
        parser.error("invalid client count, sample count or tolerance")
    if args.results:
        if not args.dataset:
            parser.error("--results requires --dataset")
        args.results.mkdir(exist_ok=False, parents=True)
    with (test_server(args.binary) if args.binary else nullcontext(args.url)) as url:
        print(json.dumps(request(url, "/health")), flush=True)
        check_parity(url, args.max_delta)
        jobs = workload()
        expected = {name: decisions(path, payload, request(url, path, payload))
                    for name, (path, payload) in jobs.items()}
        with (args.trace.open("x") if args.trace else nullcontext()) as trace:
            errors = 0
            for n in args.clients:
                errors += measure(url, n, args.samples, jobs, expected, args.shuffle_seed,
                                  trace, args.progress)
                if args.samples >= 1000:
                    print(json.dumps({"clients": n, "snapshot": request(url, "/metrics")}), flush=True)
        metrics = request(url, "/metrics")
        print(json.dumps(metrics), flush=True)
        if not metrics["inference_ready"]:
            raise SystemExit("GPU worker unhealthy after load test")
        if not errors:
            check_categories(url, args.max_delta)
        if not errors and args.dataset:
            check_dataset(url, args.dataset, args.max_delta, args.results)
    if errors:
        raise SystemExit("incomplete load test")


if __name__ == "__main__":
    main()
