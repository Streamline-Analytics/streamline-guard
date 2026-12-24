#!/usr/bin/env python3
"""Time concurrent document windows on an isolated server, including audit writes."""

import argparse
import json
import statistics
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calibrate import wolf_enabled
from check_review import SCAN, stable
from load_guard import request, test_server
from replay_chat import LIMITS, check_log


def windows(chars, source):
    prose = ("The logistics team reviewed this month's delivery estimates and scheduled a follow-up for next Friday. "
             "The company expects normal service and no changes to opening hours. ")
    table = "Date,Stock,Orders,Region,Status\n" + "".join(
        f"2026-06-{1 + i % 30:02},{(i * 3) % 1000:03},{(i * 4) % 300:03},Central,Complete\n" for i in range(1200))
    for name, text in (("prose", prose), ("table", table)):
        yield name, {"mode": "web_content", "source_url": source,
                     "content": (text * (1 + chars // len(text)))[:chars],
                     "flag_threshold": LIMITS[0], "block_threshold": LIMITS[1]}


def wave(url, body, expected, clients):
    # Let the server finish even after the adapters' default timeout. This
    # measures the budget overrun without making a client retry or drop work.
    ready = threading.Barrier(clients, timeout=10)

    def call(_):
        ready.wait()
        start = time.perf_counter()
        response = request(url, SCAN, body)
        ms = (time.perf_counter() - start) * 1000
        if stable(response) != expected:
            raise ValueError("concurrency changed a document scan")
        return ms

    with ThreadPoolExecutor(max_workers=clients) as pool:
        times = list(pool.map(call, range(clients)))
    return {"clients": clients, "over10": sum(t >= 10000 for t in times),
            "median": statistics.median(times), "maximum": max(times), "ms": times}


def run(binary, clients, chars, source):
    def emit(**fields):
        print(json.dumps(fields, allow_nan=False), flush=True)

    counts = Counter()
    with tempfile.TemporaryDirectory() as directory:
        audit = Path(directory) / "audit.jsonl"
        with test_server(binary.resolve(), audit_path=audit) as url:
            h = request(url, "/health")
            cfg = h.get("injection_review") or {}
            if h["status"] != "ok" or h["max_seq_len"] != 8192 or h["scaling"] != "checkpoint" or h["pack"]:
                raise ValueError("expected independent scoring, checkpoint scaling and an 8192-token cap")
            emit(chars=chars, horizon="web_content" in cfg.get("modes", []), wolf=wolf_enabled(cfg, "web_content"))
            for name, body in windows(chars, source):
                expected = stable(request(url, SCAN, body))
                total = expected["total_chunks"]
                if expected["early_stopped"] or not total or expected["chunks_scanned"] != total:
                    raise ValueError("did not scan the entire window")
                emit(name=name, result=expected)
                counts[expected["verdict"]] += 1
                for trial, order in enumerate((clients, reversed(clients))):
                    for n in order:
                        emit(name=name, trial=trial, **wave(url, body, expected, n))
                        counts[expected["verdict"]] += n
            metrics = request(url, "/metrics")
            check_log(audit, metrics, counts)
            route = metrics["routes"][SCAN]
            emit(counts=counts, queue=route["queue_ms"], inference=route["inference_ms"],
                 review=route.get("injection_review_ms"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--chars", type=int, default=32000)
    parser.add_argument("--source-url", default="litellm://unknown")
    args = parser.parse_args()
    if not 1 <= args.chars <= 32000:
        parser.error("use 1 to 32000 characters per window")
    if min(args.clients) < 1 or len(set(args.clients)) != len(args.clients):
        parser.error("use distinct positive client counts")
    run(args.binary, args.clients, args.chars, args.source_url)
