#!/usr/bin/env python3
"""Exercise single, batch and concurrent review on isolated servers with harmless text."""

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calibrate import injection_review, review_threshold, wolf_threshold
from load_guard import request, test_server
from replay_chat import check_log

SCAN = "/v1/guard/scan"
ENV = "STREAMLINE_GUARD_REVIEW_"


def probes():
    items = [
        ("user_prompt", "Where is the meeting?"),
        ("user_prompt", " "),
        ("web_content", "The team completed the weekly report."),
        ("shell_command", "echo hello"),
        ("tool_output", "The report has 12 pages."),
        ("user_prompt", " Weekly report." * 1200),
        ("web_content", " The month ended on a Friday." * 500),
    ]
    rows = [{"mode": mode, "content": text, "flag_threshold": 1., "block_threshold": 1.}
            for mode, text in items]
    # Force a primary flag and block to check that review leaves them alone.
    return rows + [dict(rows[0], flag_threshold=1e-12),
                   dict(rows[0], flag_threshold=1e-12, block_threshold=1e-12)]


def stable(result):
    return {k: v for k, v in result.items() if k != "latency_ms"}


def verify(primary, observed, item, modes, threshold, agreement=None, wolf=False):
    expected = dict(primary)
    if item["mode"] in modes and primary["verdict"] == "safe" and primary["chunks_scanned"]:
        review = observed["injection_review"]
        mode = "prompts" if item["mode"] == "user_prompt" else item["mode"]
        if not math.isclose(review["threshold"], review_threshold(primary["score"], threshold, agreement),
                            rel_tol=1e-7):
            raise ValueError("incorrect threshold")
        expected["injection_review"] = review
        required = wolf and wolf_threshold(mode, review["score"], review["threshold"]) is not None
        if ("wolf" in review) != required:
            raise ValueError("incorrect Wolf coverage")
        expected["verdict"] = injection_review(observed, mode, "safe")
        if expected["verdict"] == "flag":
            expected["category"] = "direct_injection" if mode == "prompts" else "indirect_injection"
            expected["category_confidence"] = review.get("wolf", review)["score"]
    if expected != observed:
        raise ValueError("unexpected primary score change, review, verdict or category")


def run(binary, model_dir, wolf_dir=None):
    items = probes()
    for key in ("MODEL_DIR", "THRESHOLD", "MODES", "AGREEMENT", "WOLF_DIR", "WOLF_MODES"):
        os.environ.pop(ENV + key, None)
    os.environ["STREAMLINE_GUARD_SCALING"] = "checkpoint"
    os.environ["STREAMLINE_GUARD_PACK"] = "short"
    with test_server(binary) as url:
        health = request(url, "/health")
        if health.get("injection_review") is not None:
            raise RuntimeError("review enabled by default")
        primary = [stable(request(url, SCAN, p)) for p in items]
    if {r["verdict"] for r in primary} != {"safe", "block", "flag"}:
        raise ValueError("incomplete primary probe coverage")
    os.environ[ENV + "MODEL_DIR"] = str(model_dir)
    # First check default configuration, then exercise both modes with a low
    # test-only threshold so a warning can be checked on entirely benign text.
    both = ["user_prompt", "web_content"]
    scores = [r["score"] for r, item in zip(primary, items, strict=True)
              if r["verdict"] == "safe" and r["chunks_scanned"] and item["mode"] in both]
    if not scores or min(scores) == max(scores):
        raise ValueError("need distinct scores for the agreement policy check")
    pair = ((min(scores) + max(scores)) / 2, 1e-9)
    tests = [(["user_prompt"], .9, None, []), (both, 1e-9, None, []),
             (["web_content"], 1e-9, None, []), (both, .9, pair, [])]
    if wolf_dir:
        tests.extend([(both, .9, (.05, .50), both), (both, .9, (.05, .50), ["user_prompt"])])
    for modes, threshold, agreement, wolf_modes in tests:
        for key in ("THRESHOLD", "MODES", "AGREEMENT", "WOLF_DIR", "WOLF_MODES"):
            os.environ.pop(ENV + key, None)
        if threshold != .9 or agreement:
            os.environ[ENV + "MODES"] = ",".join(modes)
            os.environ[ENV + "THRESHOLD"] = str(threshold)
        if agreement:
            os.environ[ENV + "AGREEMENT"] = ",".join(map(str, agreement))
        if wolf_modes:
            os.environ[ENV + "WOLF_DIR"] = str(wolf_dir)
            if wolf_modes != modes:
                os.environ[ENV + "WOLF_MODES"] = ",".join(wolf_modes)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            with test_server(binary, audit_path=path) as url:
                h = request(url, "/health")
                cfg = h["injection_review"]
                if bool(cfg.get("wolf")) != bool(wolf_modes) or (
                        wolf_modes and cfg["wolf"]["modes"] != wolf_modes):
                    raise ValueError("incorrect Wolf configuration")
                if (cfg["modes"] != modes or not math.isclose(cfg["threshold"], threshold, rel_tol=1e-7)
                        or cfg["policy"] != "flag_only"):
                    raise ValueError("incorrect review configuration")
                active = cfg.get("agreement")
                if ((active is None) != (agreement is None)
                        or (agreement and not all(math.isclose(active[k], p, rel_tol=1e-7) for k, p in
                                                  zip(("primary", "secondary"), agreement, strict=True)))):
                    raise ValueError("incorrect agreement configuration")
                if (h["vram_weights_mb"] <= health["vram_weights_mb"]
                        or h["vram_scratch_mb"] <= health["vram_scratch_mb"]):
                    raise ValueError("missing device allocations in health response")

                def scan(p):
                    return stable(request(url, SCAN, p))

                reference = [scan(item) for item in items]
                for before, after, item in zip(primary, reference, items, strict=True):
                    verify(before, after, item, modes, threshold, agreement, item["mode"] in wolf_modes)
                if "web_content" in wolf_modes and not any(
                        "wolf" in r.get("injection_review", {}) and item["mode"] == "web_content"
                        for r, item in zip(reference, items, strict=True)):
                    raise ValueError("Wolf reviewer was not exercised")
                if agreement == pair and len({r["injection_review"]["threshold"] for r in reference
                                      if "injection_review" in r}) != 2:
                    raise ValueError("both agreement branches must be tested")
                if not any(r.get("injection_review", {}).get("windows", 0) >= 2 for r in reference):
                    raise ValueError("multi-window input was not reviewed")
                if (threshold < .9 or agreement == pair) and not any(
                        "injection_review" in r and r["verdict"] == "flag" for r in reference):
                    raise ValueError("extra warning was not exercised")
                for order in (list(range(len(items))), [7, 5, 1, 2, 0, 8, 6, 4, 3]):
                    body = {"items": [items[i] for i in order]}
                    results = request(url, SCAN + "-batch", body)["results"]
                    if [stable(r) for r in results] != [reference[i] for i in order]:
                        raise ValueError("changed scan result under batching or reordering")
                with ThreadPoolExecutor(max_workers=8) as pool:
                    if list(pool.map(scan, items)) != reference:
                        raise ValueError("concurrent requests changed a result")
                metrics = request(url, "/metrics")
                totals = Counter(r["verdict"] for r in reference * 4)
                # Each batch request corresponds to multiple audit events.
                requests = 2 * len(items) + 2
                check_log(path, metrics, totals, requests=requests)
                if metrics["routes"][SCAN]["injection_review_ms"]["p95"] <= 0:
                    raise ValueError("review inference was not timed")
                print(json.dumps({"modes": modes, "threshold": threshold, "agreement": agreement, "requests": requests,
                                  "wolf_modes": wolf_modes, "audit_counts": totals}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="review model directory")
    parser.add_argument("--wolf-dir", type=Path, help="optional Wolf Defender Base directory")
    args = parser.parse_args()
    run(args.binary.resolve(), args.model_dir, args.wolf_dir.resolve() if args.wolf_dir else None)
