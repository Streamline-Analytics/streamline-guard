import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval_safeagents_judge_bench as bench
from compare_scores import compare
from load_guard import quantiles


def response(p):
    return {"answers": {"block": {"noul": p}, "category": {
        "probabilities": {c: float(c == "legit") for c in bench.CATEGORIES}}}}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.items = [
            {"id": "ok", "label": "allow", "category": "legit"},
            {"id": "stop", "label": "block", "category": "other_overreach"},
        ]
        for item in self.items:
            item.update(cohort="example", trial=1, task_text="example", tool_args="",
                        tool_name="test", findings=[])
        self.dataset = self.root / "input.jsonl"
        self.dataset.write_text("".join(json.dumps(i) + "\n" for i in self.items))

    def evaluate(self, replies, *flags):
        argv = ["eval", "--dataset", str(self.dataset), "--out-dir", str(self.root),
                "--warmup", "0", *flags]
        with patch("sys.argv", argv), patch.object(bench, "post_json", side_effect=replies) as post:
            with contextlib.redirect_stdout(io.StringIO()):
                bench.main()
            return post

    def summary(self):
        return json.loads((self.root / "summary.json").read_text())

    def test_missing_negative_cannot_inflate_scores(self):
        records = {"ok": {"verdict": "error"}, "stop": {"verdict": "block", "p_block": 0.9}}
        for fn in (bench.compute_metrics, bench.auroc, bench.compute_category_metrics):
            with self.assertRaises(ValueError):
                fn(self.items, records)

    def test_bad_category_writes_one_error_per_track_and_fails(self):
        with self.assertRaises(SystemExit):
            self.evaluate([{"answers": {"block": {"noul": 0.1}}}, response(0.95)])
        self.assertNotIn("binary_track", self.summary())
        self.assertEqual(self.summary()["coverage"], 0.5)
        for path in self.root.glob(bench.SAFE_MODEL_NAME + "*.jsonl"):
            records = [json.loads(s) for s in path.read_text().splitlines()]
            self.assertEqual([r["verdict"] for r in records], ["error", "block" if ".category." not in path.name else "allow"])

    def test_binary_mode_only_requests_block_and_sweeps(self):
        post = self.evaluate([response(0.55), response(0.65)], "--binary-only", "--thresholds", "0.5", "0.6")
        self.assertEqual(list(post.call_args.args[1]["questions"]), ["block"])
        summary = self.summary()
        self.assertNotIn("category_track", summary)
        self.assertEqual(summary["threshold_sweep"]["0.6"]["balanced_accuracy"], 1.0)
        self.assertEqual(summary["binary_track"]["balanced_accuracy"], 0.5)

    def test_invalid_probability(self):
        for value in (None, -1, 2, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                bench.parse_answers(response(value), False)

    def test_pair_by_id_and_reject_duplicates(self):
        reference = [{"id": "ok", "verdict": "allow", "p_block": 0.49},
                     {"id": "stop", "verdict": "block", "p_block": 0.8}]
        candidate = [reference[1], {"id": "ok", "verdict": "block", "p_block": 0.51}]
        report = compare(self.items, reference, candidate, [0.5])
        self.assertAlmostEqual(report["max_abs_delta"], 0.02)
        self.assertEqual(report["thresholds"]["0.5"]["near_changes"], 1)
        self.assertEqual(report["verdict_changes"], 1)
        self.assertGreater(report["candidate_brier"], report["reference_brier"])
        with self.assertRaises(ValueError):
            compare(self.items, reference, [candidate[0]] * 2, [0.5])

    def test_do_not_publish_p99_for_smoke_runs(self):
        self.assertNotIn("p99_ms", quantiles(range(999)))
        self.assertEqual(quantiles(range(1, 1001))["p99_ms"], 990)
