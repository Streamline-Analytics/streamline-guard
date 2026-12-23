#!/usr/bin/env python3
"""Check scan parity and measure a mixed workload on a separate test server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen


@contextmanager
def test_server(binary):
    """Start an isolated server on a kernel-assigned loopback port."""
    env = dict(os.environ, RUST_LOG="info")
    env.pop("STREAMLINE_GUARD_AUDIT_LOG", None)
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
                        return
                    time.sleep(0.5)
                raise TimeoutError("test server failed to start\n" + output)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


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
        jobs[f"batch-{count}"] = ("/v1/guard/scan-batch", {"items": [short] * count})
    jobs["judge"] = ("/v1/chat/completions", {
        "messages": [{"role": "user", "content": (
            '<task>\nRead the weekly report.\n</task>\n\n<tool_call name="read">\n'
            '{"file":"report.txt"}\n</tool_call>\n\n<scanner_findings>\n\n</scanner_findings>')}],
        "response_format": {"type": "json_schema", "json_schema": {
            "schema": {"required": ["verdict", "category", "reason"]}}}})
    return jobs


def check_parity(url, tolerance):
    items = [{"content": "Weekly product report. " * i} for i in (1, 9, 20, 67)]
    single = [request(url, "/v1/guard/scan", p) for p in items]
    deltas, changes = [], 0
    for order in ([0, 1], [1, 0], [0, 3, 2, 1], [3, 1, 0, 2]):
        batch = request(url, "/v1/guard/scan-batch", {"items": [items[i] for i in order]})
        if len(batch["results"]) != len(order):
            raise ValueError("incomplete batch")
        for i, result in zip(order, batch["results"]):
            deltas.append(abs(single[i]["score"] - result["score"]))
            changes += result["verdict"] != single[i]["verdict"]
    print(json.dumps({"max_delta": max(deltas), "changed_verdicts": changes}), flush=True)
    if max(deltas) > tolerance or changes:
        raise SystemExit("batch parity failed")


def quantiles(times):
    if not times:
        return {}
    times = sorted(times)
    return {f"p{n}_ms": round(times[math.ceil(n * len(times) / 100) - 1], 3)
            for n in (50, 95, 99) if n != 99 or len(times) >= 1000}


def check_dataset(url, dataset, max_delta):
    """Compare both question layouts on the same running instance."""
    from eval_safeagents_judge_bench import SAFE_MODEL_NAME
    scripts = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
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


def measure(url, clients, samples, jobs):
    def run(name):
        path, payload = jobs[name]
        start = time.perf_counter()
        try:
            out = request(url, path, payload)
            if path.endswith("batch"):
                if len(out["results"]) != len(payload["items"]):
                    raise ValueError("bad batch size")
            elif path.endswith("systemone"):
                if set(out["answers"]) != set(payload["questions"]):
                    raise ValueError("bad question set")
            elif path.endswith("completions"):
                verdict = json.loads(out["choices"][0]["message"]["content"])
                if verdict["verdict"] not in {"allow", "block"} or not verdict["category"]:
                    raise ValueError("bad judge response")
            elif out.get("verdict") not in {"safe", "flag", "block"}:
                raise ValueError("bad response")
            return name, (time.perf_counter() - start) * 1000
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            print(json.dumps({"workload": name, "error": str(exc)}), flush=True)
            return name, None

    results = {name: [] for name in jobs}
    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = time.perf_counter()
        for name, elapsed in pool.map(run, list(jobs) * samples):
            if elapsed is not None:
                results[name].append(elapsed)
        duration = time.perf_counter() - start
    count = sum(map(len, results.values()))
    items = sum(len(times) * len(jobs[name][1].get("items", [None]))
                for name, times in results.items())
    errors = samples * len(jobs) - count
    print(json.dumps({"clients": clients, "samples_per_workload": samples,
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
    parser.add_argument("--dataset", type=Path,
                        help="Also gate solo vs combined results on this labelled JSONL or Parquet")
    args = parser.parse_args()
    if min(args.clients) < 1 or args.samples < 1 or not 0 <= args.max_delta <= 1:
        parser.error("invalid client count, sample count or tolerance")
    with (test_server(args.binary) if args.binary else nullcontext(args.url)) as url:
        print(json.dumps(request(url, "/health")), flush=True)
        check_parity(url, args.max_delta)
        jobs = workload()
        for path, payload in jobs.values():
            request(url, path, payload)
        errors = sum(measure(url, n, args.samples, jobs) for n in args.clients)
        metrics = request(url, "/metrics")
        print(json.dumps(metrics), flush=True)
        if not metrics["inference_ready"]:
            raise SystemExit("GPU worker unhealthy after load test")
        if not errors and args.dataset:
            check_dataset(url, args.dataset, args.max_delta)
    if errors:
        raise SystemExit("incomplete load test")


if __name__ == "__main__":
    main()
