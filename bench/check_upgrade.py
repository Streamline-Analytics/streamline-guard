#!/usr/bin/env python3
"""Rehearse a v0.1.3 upgrade and rollback with a disposable audit log."""

import argparse
import hashlib
import json
import os
import struct
import tempfile
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from check_review import SCAN, probes, stable
from load_guard import request, test_server
from replay_chat import check_log

GUARD = "STREAMLINE_GUARD_"
LIMIT = 500
BATCHES = 12


def event_fields(event):
    # JSONL serializes f32 directly. The dashboard goes through serde_json::Value,
    # which widens f32 to f64. Compare the original bits, with no tolerance.
    result = event.copy()
    for field in ("score", "category_confidence", "threshold"):
        if (p := result.get(field)) is not None:
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError("invalid dashboard probability")
            result[field] = struct.pack("!f", p)
    for field in ("injection_review", "wolf"):
        if field in result:
            result[field] = event_fields(result[field])
    return result


def verify_records(rows, decisions):
    if len(rows) != len(decisions):
        raise ValueError("audit length differs from completed scans")
    counts = Counter()
    for i, (row, scan) in enumerate(zip(rows, decisions, strict=True), start=1):
        counts[scan["verdict"]] += 1
        summary = row["cumulative"]
        if (row["id"] != i or summary["total"] != i
                or any(summary[k] != counts[k] for k in ("safe", "flag", "block"))):
            raise ValueError("lost audit IDs or cumulative counts")
        if any(row.get(k) != scan.get(k) for k in
               ("verdict", "score", "category", "category_confidence", "injection_review")):
            raise ValueError("audit history differs from the original decisions")


def verify_history(rows, decisions, feed, session, legacy):
    verify_records(rows, decisions)
    # v0.1.3 ignores fields added after release when serving an event.
    hidden = {"cumulative"}
    if legacy:
        hidden.add("injection_review")
    expected = [{k: v for k, v in row.items() if k not in hidden} for row in reversed(rows[-LIMIT:])]
    if (not feed["audit_persistent"] or feed["stats"]["session_scans"] != session
            or feed["ring_counts"]["total"] != len(expected) or len(feed["events"]) != len(expected)):
        raise ValueError("dashboard history differs from the audit log")
    for event, row in zip(feed["events"], expected, strict=True):
        if event_fields(event) != event_fields(row):
            raise ValueError(f"dashboard event differs from audit entry {row['id']}")


def verify_server(url, path, decisions, session, requests, legacy):
    metrics = request(url, "/metrics")
    counts = Counter(r["verdict"] for r in decisions)
    check_log(path, metrics, counts, requests=requests)
    if path.exists():
        with path.open(encoding="utf-8") as log:
            rows = list(map(json.loads, log))
    else:
        rows = []
    feed = request(url, f"/v1/guard/events?limit={LIMIT}")
    verify_history(rows, decisions, feed, session, legacy)


def exercise(url):
    # Use harmless probes and request-specific thresholds to cover all three verdicts.
    items = probes()
    batch = (items[:5] + items[-2:] + [items[0]]) * 2
    first = request(url, SCAN, {"mode": "user_prompt", "content": "Where is the meeting?"})
    scans = [first]
    for _ in range(BATCHES):
        results = request(url, SCAN + "-batch", {"items": batch})["results"]
        if len(results) != len(batch) or (len(scans) > 1 and
                list(map(stable, results)) != list(map(stable, scans[1:1 + len(batch)]))):
            raise ValueError("incomplete or inconsistent batch")
        scans.extend(results)
    if {r["verdict"] for r in scans} != {"safe", "flag", "block"}:
        raise ValueError("incomplete verdict coverage")
    return scans


def check_drain(binary, env):
    """Terminate a test instance with requests still outstanding and check every reply and audit record."""
    clients = 8
    barrier = threading.Barrier(clients, timeout=10)
    body = {"mode": "web_content", "content": "The weekly delivery report is ready. " * 128}
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=clients) as pool:
        path = Path(directory) / "audit.jsonl"
        with test_server(binary, environment=env, audit_path=path) as url:
            expected = stable(request(url, SCAN, body))

            def scan():
                barrier.wait()
                return stable(request(url, SCAN, body))

            futures = [pool.submit(scan) for _ in range(clients)]
            done, pending = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
            if not done or not pending:
                raise RuntimeError("could not exercise shutdown with pending requests")
            # Leaving test_server sends SIGTERM to this child and waits for a clean exit.
        if any(f.result() != expected for f in futures):
            raise ValueError("shutdown changed a scan")
        with path.open(encoding="utf-8") as log:
            verify_records(list(map(json.loads, log)), [expected] * (1 + clients))
        return len(pending)


def run(previous, candidate, review_dir=None, wolf_dir=None, drain_rounds=0):
    if wolf_dir and not review_dir:
        raise ValueError("Wolf requires a review directory")
    digests = {binary: hashlib.sha256(binary.read_bytes()).hexdigest() for binary in (previous, candidate)}
    if digests[previous] == digests[candidate]:
        raise ValueError("the previous and candidate binaries are identical")
    stages = [("previous", previous, {}), ("upgrade", candidate, {})]
    if review_dir:
        config = {"MODEL_DIR": str(review_dir), "MODES": "user_prompt,web_content"}
        stages.append(("force-warning", candidate, dict(config, THRESHOLD="1e-9")))
        if wolf_dir:
            stages.append(("combined", candidate, dict(config, WOLF_DIR=str(wolf_dir), AGREEMENT="0.05,0.50")))
    stages.extend([("rollback", previous, {}), ("restore", candidate, {})])
    base = {k: v for k, v in os.environ.items() if not k.startswith(GUARD)}
    base.update({GUARD + "MODEL_DIR": os.environ[GUARD + "MODEL_DIR"], GUARD + "MAX_SEQ_LEN": "8192",
                 GUARD + "PACK": "false", GUARD + "SCALING": "checkpoint"})

    def environment(legacy, review):
        env = dict(base, STREAMLINE_GUARD_WARMUP="128,384,2252" if legacy else "128,320,384,2252")
        env.update({GUARD + "REVIEW_" + k: v for k, v in review.items()})
        return env

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "audit.jsonl"
        decisions = []
        original = {}
        for stage, binary, review in stages:
            legacy = stage in ("previous", "rollback")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            if digest != digests[binary]:
                raise ValueError("binary changed during rehearsal")
            with test_server(binary, environment=environment(legacy, review), audit_path=path) as url:
                health = request(url, "/health")
                if (health["status"] != "ok" or health["max_seq_len"] != 8192 or health["pack"]
                        or health["scaling"] != "checkpoint" or bool(health.get("injection_review")) != bool(review)):
                    raise ValueError("wrong configuration or unhealthy server")
                verify_server(url, path, decisions, 0, 0, legacy)
                scans = exercise(url)
                if not review:
                    values = list(map(stable, scans))
                    if values != original.setdefault(legacy, values):
                        raise ValueError("restart changed a scan")
                if stage == "force-warning" and not any(
                        "injection_review" in r and r["verdict"] == "flag" for r in scans):
                    raise ValueError("missing review warning")
                if stage == "combined" and not any("wolf" in r.get("injection_review", {}) for r in scans):
                    raise ValueError("missing Wolf event")
                decisions.extend(scans)
                verify_server(url, path, decisions, len(scans), 1 + BATCHES, legacy)
            print(json.dumps({"stage": stage, "sha256": digest, "verdicts": Counter(r["verdict"] for r in scans),
                              "revision": health.get("revision"), "total": len(decisions)}), flush=True)
    for stage, binary, review in stages:
        if stage not in ("upgrade", "combined", "force-warning"):
            continue
        for trial in range(drain_rounds):
            pending = check_drain(binary, environment(False, review))
            print(json.dumps({"drain": stage, "trial": trial + 1, "pending": pending}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--wolf-dir", type=Path)
    parser.add_argument("--drain-rounds", type=int, default=0,
                        help="extra shutdown trials with eight active clients per candidate configuration")
    args = parser.parse_args()
    if args.drain_rounds < 0:
        parser.error("drain rounds must be nonnegative")
    run(args.previous.resolve(), args.candidate.resolve(), args.review_dir, args.wolf_dir, args.drain_rounds)
