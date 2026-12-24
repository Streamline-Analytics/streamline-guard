#!/usr/bin/env python3
"""Time reordered multi-question requests on a private server with the same checkpoint."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

from load_guard import decisions, request, test_server


def cases():
    for count, lengths in (
            (2, (0, 64, 128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792)),
            (4, (0, 64, 128, 256, 384, 512, 640, 768)),
            (8, (0, 64, 128, 256, 384)),
            (16, (0, 64, 128)),
            (32, (0,))):
        for length in lengths:
            questions = {f"q{i}": {"type": "noul", "instructions": f"Is ticket {i} complete?"}
                         for i in range(count)}
            yield (count, length), {"state": "Tickets 1, 3 and 7 are complete." + " word" * length,
                                    "questions": questions}


def reorder(payload, scores):
    # Reassign content to IDs. Reversing insertion order alone would be a no-op
    # for servers that sort their question IDs.
    ids = sorted(payload["questions"])
    permutation = dict(zip(ids, reversed(ids)))
    questions = {k: payload["questions"][old] for k, old in permutation.items()}
    return {**payload, "questions": questions}, {k: scores[old] for k, old in permutation.items()}


def measure(url, samples):
    result = {}
    for key, payload in cases():
        path = "/v1/systemone"
        warm = request(url, path, payload)
        tokens = warm["usage"]["prompt_tokens"]
        expected = decisions(path, payload, warm)
        # Exercise startup, a changed question order and the replay path.
        for trial, reference in (reorder(payload, expected), (payload, expected)):
            if decisions(path, trial, request(url, path, trial)) != reference:
                raise RuntimeError(f"warmup score drift at {key}")
        times = []
        for _ in range(samples):
            t = time.perf_counter()
            answer = request(url, path, payload)
            times.append((time.perf_counter() - t) * 1000.0)
            if decisions(path, payload, answer) != expected:
                raise RuntimeError(f"repeated score drift at {key}")
        result[key] = (tokens, expected, statistics.median(times))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("positive sample count required")
    os.environ["STREAMLINE_GUARD_SCALING"] = "checkpoint"
    tracks = {}
    for pack in ("off", "short", "all"):
        os.environ["STREAMLINE_GUARD_PACK"] = pack
        with test_server(args.binary.resolve()) as url:
            health = request(url, "/health")
            print(json.dumps(health), flush=True)
            if health["packing"] != pack or health["scaling"] != "checkpoint":
                raise RuntimeError("unexpected server configuration")
            tracks[pack] = measure(url, args.samples)
    mismatches = 0
    for key, (tokens, solo, a) in tracks["off"].items():
        row = {"questions": key[0], "words": key[1], "tokens": tokens, "solo_ms": round(a, 3)}
        for mode in ("short", "all"):
            other_tokens, packed, b = tracks[mode][key]
            if tokens != other_tokens:
                raise RuntimeError("inconsistent token counts")
            changes = sum(solo[k] != packed[k] for k in solo)
            mismatches += changes
            row[mode] = {"ms": round(b, 3), "speedup": round(a / b, 3), "changes": changes}
        print(json.dumps(row), flush=True)
    if mismatches:
        raise SystemExit(f"{mismatches} score changes")


if __name__ == "__main__":
    main()
