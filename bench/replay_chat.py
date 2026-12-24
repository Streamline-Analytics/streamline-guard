#!/usr/bin/env python3
"""Replay labelled user messages at chat thresholds with an isolated, temporary audit log."""

import argparse
import json
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calibrate import alert_counts, examples, score, stats, wolf_enabled
from load_guard import quantiles, request, test_server

LIMITS = (.50, .80)
WARMUP = 32


def split(rows, samples):
    # The ID hashes the normalized text. Ordering by ID keeps sampling
    # independent of dataset order and labels, including on different Python versions.
    if samples <= 0 or samples + WARMUP > len(rows):
        raise ValueError(f"need {samples} timed and {WARMUP} distinct warmup examples")
    ordered = sorted(rows, key=lambda row: row[0])
    return ordered[:WARMUP], ordered[WARMUP:WARMUP + samples]


def check_log(path, metrics, expected, *, requests=None):
    counts = Counter()
    if requests is None:
        requests = expected.total()
    for src in (path.with_name(path.name + ".1"), path):
        if not src.exists():
            continue
        with src.open() as log:
            for line in log:
                event = json.loads(line)
                counts[event["verdict"]] += 1
                if event["cumulative"]["total"] != counts.total():
                    raise ValueError("missing or reordered audit entries")
                if (event["verdict"] == "safe" or "injection_review" in event) and "snippet" in event:
                    raise ValueError("unexpected prompt snippet retained")
    if (not metrics["inference_ready"] or metrics["scans_total"] != expected.total()
            or metrics["requests_total"] != requests or counts != expected
            or any(counts[k] != metrics["scan_" + k] for k in ("safe", "flag", "block"))):
        raise ValueError("incomplete replay or inconsistent audit totals")


def measure(url, timed, clients, review=None):
    def scan(row):
        result, = score(url, [row], "prompts", sweep=False, scan_thresholds=LIMITS)
        return result

    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = time.perf_counter()
        results = list(pool.map(scan, timed))
        elapsed = time.perf_counter() - start
    cfg = review if review and "user_prompt" in review["modes"] else {}
    pair = cfg.get("agreement")
    agreement = (pair["primary"], pair["secondary"]) if pair else None
    wolf_active = wolf_enabled(cfg, "user_prompt")
    if not cfg and any("injection_review" in r for r in results):
        raise ValueError("unexpected review on user prompts")
    if not wolf_active and any("wolf" in r.get("injection_review", {}) for r in results):
        raise ValueError("unexpected Wolf review on user prompts")
    return results, {"clients": clients, "requests_s": len(results) / elapsed,
                     "client": quantiles([r["latency"] * 1000 for r in results]),
                     "quality": stats(results, LIMITS[1]),
                     "alerts": alert_counts(results, LIMITS[0], expected_threshold=cfg.get("threshold"),
                                            agreement=agreement, wolf_mode="prompts" if wolf_active else None)}


def replay(binary, rows, samples, clients, out):
    warm, timed = split(rows, samples)
    out.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "audit.jsonl"
        with test_server(binary.resolve(), audit_path=path) as url:
            health = request(url, "/health")
            print(json.dumps(health), flush=True)
            probes = score(url, warm, "prompts", sweep=False, scan_thresholds=LIMITS)
            counts = Counter(r["scan_verdict"] for r in probes)
            first = None
            for n in clients:
                rows, report = measure(url, timed, n, health.get("injection_review"))
                counts.update(r["scan_verdict"] for r in rows)
                decisions = [{k: v for k, v in r.items() if k != "latency"} for r in rows]
                if first is not None and decisions != first:
                    raise ValueError("concurrency changed a scan result")
                first = decisions
                metrics = request(url, "/metrics")
                check_log(path, metrics, counts)
                report["metrics"] = metrics
                (out / f"{n}.json").write_text(json.dumps(report, indent=2) + "\n")
                (out / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                print(json.dumps({k: v for k, v in report.items() if k != "metrics"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-url", default="litellm://unknown")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4, 8])
    args = parser.parse_args()
    if min(args.clients) < 1 or len(set(args.clients)) != len(args.clients):
        parser.error("use distinct positive client counts")
    rows = examples(args.test, "prompts", deduplicate=True, source_url=args.source_url)
    replay(args.binary, rows, args.samples, args.clients, args.out_dir)


if __name__ == "__main__":
    main()
