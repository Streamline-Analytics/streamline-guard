#!/usr/bin/env python3
"""Limits on silent misses and extra warnings for monotone scoring policies."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

from eval_safeagents_judge_bench import load_dataset, probability


def index(rows, *, require_label=True):
    data = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in data:
            raise ValueError("missing or duplicate example ID")
        if (require_label or "label" in row) and row.get("label") not in {"block", "allow"}:
            raise ValueError("unknown label")
        data[key] = row
    return data


def eligible(scans, horizon, wolf, flag, additional=()):
    """Join complete reference scores by ID, including rows the cascade would skip."""
    if probability(flag) == 0:
        raise ValueError("flag must be positive")
    primary, second, third = map(index, (scans, horizon, wolf))
    others = [index(rows, require_label=False) for rows in additional]
    if any(not primary.keys() <= track.keys() for track in (second, third, *others)):
        raise ValueError("missing review reference")
    positives, negatives = [], []
    for key, row in primary.items():
        h, w = second[key], third[key]
        if any(track[key].get("label", row["label"]) != row["label"] for track in (second, third, *others)):
            raise ValueError("conflicting labels")
        extra = tuple(probability(track[key].get("p")) for track in others)
        p = probability(row["p_block"])
        if row["scan_verdict"] not in ("flag", "block", "safe") or "injection_review" in row or (
                (row["scan_verdict"] == "safe") != (p < flag)):
            raise ValueError("expected primary-only scans at the given flag threshold")
        if p >= flag:
            continue
        if not h["windows"] or "pooled" in h:
            raise ValueError("expected Horizon window probabilities")
        scores = (p, max(probability(part["p"]) for part in h["windows"]), probability(w["pooled"]), *extra)
        (positives if row["label"] == "block" else negatives).append(scores)
    if not positives or not negatives:
        raise ValueError("both labels required among primary-safe inputs")
    return sorted(positives), sorted(negatives)


def conflicts(positives, negatives, tolerance):
    """An alerted positive forces alerts on every negative with no lower scores."""
    gap = 2 * probability(tolerance)
    by_positive = [[] for _ in positives]
    by_negative = [[] for _ in negatives]
    width = len(positives[0]) if positives else 3
    if width < 3 or any(len(row) != width for rows in (positives, negatives) for row in rows):
        raise ValueError("inconsistent number of model scores")
    # Primary scores are fixed. Each reviewer can move on both examples.
    for i, pos in enumerate(positives):
        p, h, w = pos[:3]
        for j, neg in enumerate(negatives):
            if neg[0] >= p and neg[1] - h >= gap and neg[2] - w >= gap and (
                    width == 3 or all(neg[k] - pos[k] >= gap for k in range(3, width))):
                by_positive[i].append(j)
                by_negative[j].append(i)
    return by_positive, by_negative


def match_count(choices, size, capacity):
    """Pair each left row at most once and each right row at most capacity times."""
    assigned = [set() for _ in range(size)]
    count = 0
    for start in sorted(range(len(choices)), key=lambda i: len(choices[i])):
        # Look for an alternating path that frees a slot for start.
        queue = deque([start])
        previous = {start: None}
        seen = set()
        while queue:
            left = queue.popleft()
            for right in choices[left]:
                if right in seen:
                    continue
                seen.add(right)
                if len(assigned[right]) < capacity:
                    while True:
                        assigned[right].add(left)
                        if left == start:
                            break
                        origin, right = previous[left]
                        assigned[right].remove(left)
                        left = origin
                    count += 1
                    queue.clear()
                    break
                for other in assigned[right]:
                    if other not in previous:
                        previous[other] = left, right
                        queue.append(other)
    return count


def lower_bound(choices, size, budget):
    """At most budget * capacity matched rows can avoid the opposite outcome."""
    if budget < 0:
        raise ValueError("negative budget")
    best = {"at_least": 0, "pairs": 0, "capacity": 0}
    # Any capacity gives a valid certificate. Stop when even matching all
    # nonempty rows could no longer improve the bound.
    possible = sum(bool(row) for row in choices)
    if not budget:
        return {"budget": 0, "at_least": possible, "pairs": possible, "capacity": possible}
    for capacity in range(1, possible + 1):
        if possible - budget * capacity <= best["at_least"]:
            break
        paired = match_count(choices, size, capacity)
        minimum = paired - budget * capacity
        if minimum > best["at_least"]:
            best = {"at_least": minimum, "pairs": paired, "capacity": capacity}
        if paired == possible:
            break
    return {"budget": budget, **best}


def minimum_loss(choices, budget, max_states=10_000):
    """Exact minimum number of left rows that cannot be covered by budget right rows.

    A left row is covered only when *all* of its neighbours are selected. Empty
    rows cost nothing. Search can be exponential, so limit it separately from
    the cheap matching certificates.
    """
    if budget < 0 or max_states < 1:
        raise ValueError("expected a non-negative budget and a positive state limit")
    rows = [frozenset(row) for row in choices if row]
    best = len(rows)  # selecting nothing is always feasible
    stack = [(rows, budget, 0)]
    states = 0
    while stack:
        rows, remaining, loss = stack.pop()
        states += 1
        if states > max_states:
            raise ValueError("exact search limit exceeded, use matching bounds or raise --exact")
        # Discard rows that cannot fit even if we spend the whole remaining budget on them.
        viable = [row for row in rows if len(row) <= remaining]
        loss += len(rows) - len(viable)
        if loss >= best:
            continue
        degree = Counter(j for row in viable for j in row)
        if len(degree) <= remaining:
            best = loss
            continue
        # Charge each row to one required neighbour. At most the 'remaining'
        # largest charges can be covered. Using the rarest neighbour spreads
        # the charges and strengthens the bound without affecting validity.
        assigned = Counter(min(row, key=lambda j: (degree[j], -j)) for row in viable)
        unavoidable = sum(sorted(assigned.values(), reverse=True)[remaining:])
        if loss + unavoidable >= best:
            continue
        pick = max(degree, key=lambda j: (degree[j], -j))
        # Rejecting the most common neighbour loses every row containing it.
        if loss + degree[pick] < best:
            stack.append(([row for row in viable if pick not in row], remaining, loss + degree[pick]))
        # Conversely, selecting it covers its singleton rows immediately.
        left = [row - {pick} for row in viable if row != {pick}]
        stack.append((left, remaining - 1, loss))
    return {"minimum": best, "states": states}


def report(positives, negatives, tolerance, misses, extra, exact=None):
    if exact is not None and tolerance != 0:
        raise ValueError("exact search requires fixed scores and --tolerance 0")
    pos, neg = conflicts(positives, negatives, tolerance)
    added = lower_bound(neg, len(pos), misses)
    silent = lower_bound(pos, len(neg), extra)
    if exact is not None:
        # Exempting a positive from detection frees a negative only when all
        # positives below it are exempt. Conversely a positive can be detected
        # only if every negative above it fits our false-alarm budget.
        added.update(minimum_loss(neg, misses, exact))
        silent.update(minimum_loss(pos, extra, exact))
    return {"primary_silent": len(pos), "primary_safe_benign": len(neg),
            "review_tolerance": tolerance,
            "added_benign_given_miss_budget": added,
            "silent_given_added_benign_budget": silent}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scans", type=Path, nargs="+", required=True, help="primary-only calibrate.py JSONL")
    p.add_argument("--horizon", type=Path, nargs="+", required=True, help="Horizon review_reference.py outputs")
    p.add_argument("--wolf", type=Path, nargs="+", required=True, help="Wolf review_reference.py outputs")
    p.add_argument("--additional-score", action="append", type=Path, default=[],
                   help="one more classifier's JSONL with id and p per input, repeat for multiple classifiers")
    p.add_argument("--flag", type=float, default=.35)
    p.add_argument("--tolerance", type=float, default=.0001, help="absolute error per review probability")
    p.add_argument("--misses", type=int, default=9, help="budget for silent positives")
    p.add_argument("--extra", type=int, default=21, help="budget for extra alerts on benign inputs")
    p.add_argument("--exact", type=int, nargs="?", const=10_000, metavar="STATES",
                   help="also solve both fixed-score limits by branch and bound (default 10000 states each)")
    args = p.parse_args()

    def rows(files):
        return (row for path in files for row in load_dataset(path))

    pos, neg = eligible(rows(args.scans), rows(args.horizon), rows(args.wolf), args.flag,
                        (load_dataset(path) for path in args.additional_score))
    print(json.dumps(report(pos, neg, args.tolerance, args.misses, args.extra, args.exact), indent=2))


if __name__ == "__main__":
    main()
