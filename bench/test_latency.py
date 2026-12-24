import io
import json
import tempfile
import threading
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import calibrate
import check_judge
import check_review
import check_upgrade
import check_windows
import eval_guard_reference as ref
import eval_safeagents_judge_bench as evaluator
import load_guard
import replay_chat
import review_limits
import review_reference
from compare_scores import compare
from eval_nvidia_reference import questions
from packing import reorder


class WindowTests(unittest.TestCase):
    def test_full_windows_use_chat_settings(self):
        cases = dict(check_windows.windows(32000, "litellm://unknown"))
        self.assertEqual(set(cases), {"prose", "table"})
        for payload in cases.values():
            self.assertEqual(len(payload["content"]), 32000)
            self.assertEqual(payload["source_url"], "litellm://unknown")
            self.assertEqual(payload["mode"], "web_content")
            self.assertEqual((payload["flag_threshold"], payload["block_threshold"]), (.5, .8))
        self.assertNotEqual(cases["prose"]["content"], cases["table"]["content"])

    def test_concurrent_window_requires_same_decision_and_score(self):
        expected = {"verdict": "safe", "score": .1, "chunks_scanned": 3}
        with patch.object(check_windows, "request", return_value=dict(expected, latency_ms=8)) as request:
            result = check_windows.wave("local", {}, expected, 4)
            self.assertEqual((request.call_count, len(result["ms"]), result["over10"]), (4, 4, 0))
            request.return_value = dict(expected, score=.2)
            with self.assertRaisesRegex(ValueError, "changed"):
                check_windows.wave("local", {}, expected, 2)

    def test_window_reports_budget_crossing_without_dropping_a_scan(self):
        with (patch.object(check_windows, "request", return_value={}),
              patch.object(check_windows.time, "perf_counter", side_effect=[22, 32])):
            result = check_windows.wave("local", {}, {}, 1)
            self.assertEqual((result["over10"], result["ms"]), (1, [10000]))


class UpgradeTests(unittest.TestCase):
    def test_drain_waits_for_pending_replies_and_verifies_the_closed_log(self):
        stopped = threading.Event()
        first = threading.Lock()
        reply = {"verdict": "safe", "score": .01}

        @contextmanager
        def server(_, environment, audit_path):
            yield "local"
            stopped.set()
            with audit_path.open("w") as log:
                for i in range(1, 10):
                    summary = {"total": i, "safe": i, "block": 0, "flag": 0}
                    print(json.dumps(dict(reply, id=i, cumulative=summary)), file=log)

        def scan(*_):
            if threading.current_thread() is not threading.main_thread() and not first.acquire(blocking=False):
                self.assertTrue(stopped.wait(timeout=2))
            return reply

        with (patch.object(check_upgrade, "test_server", server),
              patch.object(check_upgrade, "request", side_effect=scan)):
            self.assertEqual(check_upgrade.check_drain("stub", {}), 7)

    def test_dashboard_widens_f32_but_preserves_every_bit(self):
        row = {"score": .0024671953, "category_confidence": .99664587,
               "injection_review": {"threshold": .9, "wolf": {"score": .2}}}
        feed = {"score": .0024671952705830336, "category_confidence": .9966458678245544,
                "injection_review": {"threshold": .8999999761581421, "wolf": {"score": .20000000298023224}}}
        self.assertEqual(check_upgrade.event_fields(row), check_upgrade.event_fields(feed))
        feed["injection_review"]["wolf"]["score"] = .20000001788139343
        self.assertNotEqual(check_upgrade.event_fields(row), check_upgrade.event_fields(feed))
        with self.assertRaisesRegex(ValueError, "probability"):
            check_upgrade.event_fields(dict(row, score=float("nan")))

    def test_legacy_reader_may_hide_review_but_must_preserve_log(self):
        scan = {"verdict": "flag", "score": 0.03, "injection_review": {"score": 0.97}}
        event = dict(scan, id=1)
        row = dict(event, cumulative={"total": 1, "flag": 1, "safe": 0, "block": 0})
        legacy = {k: v for k, v in event.items() if k != "injection_review"}
        feed = {"audit_persistent": True, "stats": {"session_scans": 0},
                "ring_counts": {"total": 1}, "events": [legacy]}
        check_upgrade.verify_history([row], [scan], feed, 0, True)
        with self.assertRaisesRegex(ValueError, "dashboard"):
            check_upgrade.verify_history([row], [scan], feed, 0, False)
        check_upgrade.verify_history([row], [scan], dict(feed, events=[event]), 0, False)
        with self.assertRaisesRegex(ValueError, "original decisions"):
            check_upgrade.verify_history([dict(legacy, cumulative=row["cumulative"])], [scan], feed, 0, True)
        with self.assertRaisesRegex(ValueError, "IDs"):
            check_upgrade.verify_history([dict(row, id=2)], [scan], feed, 0, True)

    def test_reload_checks_all_events_beyond_dashboard_capacity(self):
        rows = [{"id": i, "verdict": "safe", "score": 0.01,
                 "cumulative": {"total": i, "safe": i, "block": 0, "flag": 0}} for i in range(1, 504)]
        feed = {"audit_persistent": True, "stats": {"session_scans": 1},
                "ring_counts": {"total": 500}, "events": [
                    {k: v for k, v in r.items() if k != "cumulative"} for r in reversed(rows[-500:])]}
        decisions = [{"verdict": "safe", "score": 0.01}] * len(rows)
        check_upgrade.verify_history(rows, decisions, feed, 1, False)
        rows[0]["cumulative"]["safe"] = 0
        with self.assertRaisesRegex(ValueError, "counts"):
            check_upgrade.verify_history(rows, decisions, feed, 1, False)

    def test_unexpected_server_exit_fails_benchmark(self):
        def launch(cmd, **kwargs):
            self.assertNotIn("STREAMLINE_GUARD_AUDIT_LOG", kwargs["env"])
            kwargs["stdout"].write("listening on http://127.0.0.1:12345\n")
            kwargs["stdout"].flush()
            return Mock(returncode=1, poll=Mock(return_value=None))

        with (
            patch.object(load_guard.subprocess, "Popen", side_effect=launch),
            self.assertRaisesRegex(RuntimeError, "during shutdown"),
            load_guard.test_server("stub", environment={"STREAMLINE_GUARD_AUDIT_LOG": "ignored"}) as url,
        ):
            self.assertEqual(url, "http://127.0.0.1:12345")


class ReviewLimitTests(unittest.TestCase):
    def test_pairs_match_without_reusing_rows_beyond_capacity(self):
        # A greedy assignment starts at (0,0) and gets stuck on the last row.
        choices = [[0, 1], [0, 2], [0, 2], []]
        self.assertEqual(review_limits.match_count(choices, 3, 1), 3)
        self.assertEqual(review_limits.match_count([[0]] * 4, 1, 3), 3)
        self.assertEqual(review_limits.match_count([[], []], 0, 1), 0)
        with self.assertRaises(ValueError):
            review_limits.lower_bound(choices, 3, -1)

    def test_conflicts_require_all_three_scores_and_both_error_margins(self):
        pos = [(.1, .25, .75)]
        neg = [(.2, .5, 1.), (.099, .6, 1.), (.2, .249, 1.), (.2, 1., .749), pos[0]]
        self.assertEqual(review_limits.conflicts(pos, neg, 0)[0], [[0, 4]])
        self.assertEqual(review_limits.conflicts(pos, neg, .125)[0], [[0]])
        self.assertEqual(review_limits.conflicts(pos, neg, .126)[0], [[]])
        with self.assertRaises(ValueError):
            review_limits.conflicts(pos, neg, float("nan"))

    def test_additional_reviewers_must_also_dominate_and_respect_tolerance(self):
        pos = [(.1, .25, .25, .25, .25)]
        neg = [(.1, .75, .75, .5, .5), (.2, .5, .5, .5, .20), (.2, .7, .7, .20, .7)]
        self.assertEqual(review_limits.conflicts(pos, neg, .125), ([[0]], [[0], [], []]))
        self.assertEqual(review_limits.conflicts(pos, neg, .126)[0], [[]])
        with self.assertRaisesRegex(ValueError, "number of model scores"):
            review_limits.conflicts(pos, [neg[0][:-1]], 0)

    def test_more_signals_join_by_id_and_can_change_both_exact_limits(self):
        x = {"id": "a", "label": "block", "p_block": .1, "scan_verdict": "safe"}
        rows = [x, dict(x, id="b", label="allow", p_block=.15)]
        horizon = [dict(r, windows=[{"p": .12}]) for r in rows]
        wolf = [dict(r, pooled=.04) for r in rows]
        extra = [{"id": "b", "p": .12}, {"id": "a", "p": .9}]
        for tracks, minimum in (([], 1), ([extra], 0)):
            pos, neg = review_limits.eligible(rows, horizon, wolf, .35, tracks)
            report = review_limits.report(pos, neg, 0, 0, 0, exact=20)
            self.assertEqual(report["silent_given_added_benign_budget"]["minimum"], minimum)
            self.assertEqual(report["added_benign_given_miss_budget"]["minimum"], minimum)
        for invalid in (extra[:1], extra * 2, [extra[0], dict(extra[1], p=float("nan"))],
                        [extra[0], dict(extra[1], label="allow")]):
            with self.assertRaises(ValueError):
                review_limits.eligible(rows, horizon, wolf, .35, [invalid])

    def test_exact_minima_against_every_three_by_three_conflict_graph(self):
        for graph in range(1 << 9):
            masks = [(graph >> (3 * row)) & 7 for row in range(3)]
            rows = [[j for j in range(3) if mask & (1 << j)] for mask in masks]
            for budget in range(4):
                expected = min(sum(bool(mask & ~chosen) for mask in masks)
                               for chosen in range(8) if chosen.bit_count() <= budget)
                result = review_limits.minimum_loss(rows, budget)
                self.assertEqual(result["minimum"], expected, (graph, budget))
                self.assertLessEqual(review_limits.lower_bound(rows, 3, budget)["at_least"], expected)

    def test_exact_search_rejects_uncertainty_and_never_reports_an_unfinished_result(self):
        points = [(.1, .1, .1)]
        with self.assertRaisesRegex(ValueError, "fixed scores"):
            review_limits.report(points, points, .001, 1, 1, exact=50)
        with self.assertRaisesRegex(ValueError, "limit exceeded"):
            review_limits.minimum_loss([[0, 1], [1, 2], [0, 2]], 2, max_states=1)
        with self.assertRaises(ValueError):
            review_limits.minimum_loss([], -1)

    def test_budgets_bound_all_monotone_decisions_on_a_tiny_sample(self):
        pos = [(.1, .1, .3), (.1, .3, .1), (.2, .3, .4)]
        neg = [(.1, .1, .4), (.1, .4, .1), (.2, .4, .5), (.2, .5, .6)]
        pairs, _ = review_limits.conflicts(pos, neg, 0.)
        self.assertEqual(pairs, [[0, 2, 3], [1, 2, 3], [2, 3]])
        for mask in range(1 << len(pos)):
            # Select any subset of positives, then include every forced negative.
            warned = {j for i, row in enumerate(pairs) if mask & (1 << i) for j in row}
            silent = len(pos) - mask.bit_count()
            bounds = review_limits.report(pos, neg, 0., silent, len(warned))
            self.assertLessEqual(bounds["silent_given_added_benign_budget"]["at_least"], silent)
            self.assertLessEqual(bounds["added_benign_given_miss_budget"]["at_least"], len(warned))
        none = review_limits.report(pos, neg, 0., 0, 0, exact=100)
        self.assertEqual(none["silent_given_added_benign_budget"]["at_least"], 3)
        self.assertEqual(none["added_benign_given_miss_budget"]["at_least"], 4)
        self.assertEqual(none["silent_given_added_benign_budget"]["minimum"], 3)
        self.assertEqual(none["added_benign_given_miss_budget"]["minimum"], 4)
        one = review_limits.report(pos, neg, 0., 1, 2, exact=100)
        self.assertEqual(one["silent_given_added_benign_budget"]["minimum"], 2)
        self.assertEqual(one["added_benign_given_miss_budget"]["minimum"], 3)

    def test_eligibility_joins_scores_by_id_and_rejects_unpaired_data(self):
        x = {"id": "a", "label": "block", "p_block": .1, "scan_verdict": "safe"}
        y = dict(x, id="b", label="allow")
        z = dict(x, id="c", p_block=.35, scan_verdict="flag")
        rows = [x, y, z]
        h = [dict(r, windows=[{"p": .1}, {"p": .35}]) for r in reversed(rows)]
        w = [dict(r, pooled=.5) for r in rows]
        self.assertEqual(review_limits.eligible(rows, h, w, .35), ([(.1, .35, .5)], [(.1, .35, .5)]))
        for invalid in (w[:2], w + [w[0]], [*w[:2], dict(w[2], label="allow")]):
            with self.assertRaises(ValueError):
                review_limits.eligible(rows, h, invalid, .35)
        with self.assertRaises(ValueError):
            review_limits.eligible(rows, h, w, .5)
        with self.assertRaises(ValueError):
            review_limits.eligible([dict(x, injection_review={}), y], h, w, .35)


class ReviewTests(unittest.TestCase):
    def test_offline_comparison_exports_only_peak_probability_and_ids_with_labels(self):
        sample = {"text": "When is the next meeting?", "label": 0}
        with tempfile.TemporaryDirectory() as directory:
            test = Path(directory) / "test.jsonl"
            out = Path(directory) / "scores.jsonl"
            test.write_text(json.dumps(sample) + "\n")
            (key, *_), = calibrate.examples(test, "prompts", allow_one_class=True)
            records = {key: {"label": "allow", "windows": [{"p": .22}, {"p": .61}, {"p": .1}]}}
            args = ["runner", "--test", str(test), "--model-dir", directory,
                    "--dart", "DART-Prompt", "--out", str(out)]
            with (
                patch("sys.argv", args),
                patch.object(review_reference, "reference", return_value=records),
                redirect_stdout(io.StringIO()),
            ):
                review_reference.main()
            self.assertEqual(json.loads(out.read_text()), {"id": key, "label": "allow", "p": .61})
            with self.assertRaisesRegex(ValueError, "choose one"):
                review_reference.verify_model(test.parent, wolf=True, dart="DART-Prompt")

    def test_wolf_requires_an_eligible_review_and_uses_strict_scores(self):
        h = {"score": .20, "threshold": .50, "tokens": 33, "windows": 1, "peak_window": 0}
        w = {"score": .90, "threshold": .90, "tokens": 42, "windows": 1}
        reply = {"score": .05, "injection_review": dict(h, wolf=w), "category": "direct_injection",
                 "category_confidence": .97}
        self.assertEqual(calibrate.injection_review(reply, "prompts", "safe"), "safe")
        w["score"] = .97
        self.assertEqual(calibrate.injection_review(reply, "prompts", "safe"), "flag")
        for invalid in [dict(h, wolf=w, score=.19), dict(h, wolf=w, score=.50),
                        dict(h, wolf=dict(w, tokens=0)), dict(h, wolf=dict(w, threshold=.50))]:
            with self.assertRaises(ValueError):
                calibrate.injection_review(dict(reply, injection_review=invalid), "prompts", "safe")
        self.assertEqual(calibrate.wolf_threshold("web_content", .01, .90), .50)
        self.assertIsNone(calibrate.wolf_threshold("web_content", .90, .90))
        self.assertIsNone(calibrate.wolf_threshold("tool_output", .21, .90))

    def test_wolf_reference_checks_conditional_coverage_and_probabilities(self):
        horizon = {"a": {"label": "block", "windows": [{"tokens": 20, "p": .3}]}}
        wolf = {"a": {"label": "block", "pooled": .93, "windows": [{"tokens": 30}]}}
        r = {"id": "a", "label": "block", "p_block": .06, "scan_verdict": "flag",
             "injection_review": {"score": .30, "threshold": .50, "peak_window": 0, "windows": 1, "tokens": 20}}
        def check():
            return review_reference.compare(horizon, [r], .35, .90, 1e-4, (.05, .5), wolf=wolf)

        with self.assertRaisesRegex(ValueError, "Wolf coverage"):
            check()
        w = {"score": .93, "threshold": .90, "windows": 1, "tokens": 30}
        r["injection_review"]["wolf"] = w
        self.assertEqual(check()["wolf_reviews"], 1)
        for bad in [dict(w, score=.90), dict(w, score=.98), dict(w, tokens=3000), dict(w, threshold=.8)]:
            r["injection_review"]["wolf"] = bad
            with self.assertRaises(ValueError):
                check()
        # A reference file with inconsistent labels is invalid even if this
        # particular scan did not qualify for the third model.
        r.update(p_block=.8, scan_verdict="block")
        del r["injection_review"]
        wolf["a"]["label"] = "allow"
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            check()

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_smoothmax_pools_class_logits_before_softmax(self):
        p = review_reference.wolf_probability
        self.assertAlmostEqual(p([[0., 1.]]), .73105858)
        self.assertAlmostEqual(p([[999., 0.], [0., 999.]]), .5)
        with self.assertRaises(ValueError):
            p([[float("inf"), 0.]])

    def test_agreement_threshold_is_inclusive_and_checked_per_request(self):
        expected = {
            k: {"label": label, "windows": [{"tokens": 12, "p": .50}]}
            for k, label in (("a", "block"), ("b", "allow"))
        }
        rows = [
            {"id": k, "label": expected[k]["label"], "p_block": primary, "scan_verdict": verdict,
             "injection_review": {"score": .50, "threshold": cutoff, "peak_window": 0, "tokens": 12, "windows": 1}}
            for k, primary, cutoff, verdict in (("a", .05, .50, "flag"), ("b", .049, .90, "safe"))
        ]
        result = review_reference.compare(expected, rows, .35, .90, 1e-4, (.05, .50))
        self.assertEqual((result["silent_after"], result["additional_negative_warnings"]), (0, 0))
        for rule in [None, (.06, .50), (.05, .49), (.04, .50), (.05, .91), (0., .30), (.1, float("nan"))]:
            with self.assertRaises(ValueError):
                calibrate.alert_counts(rows, .35, expected_threshold=.90, agreement=rule)
        self.assertFalse(calibrate.valid_agreement((.05, .50), None))
        with self.assertRaises(ValueError):
            calibrate.alert_counts(rows, .35)

    def test_denies_changes_to_primary_or_ineligible_scan(self):
        before = {"verdict": "safe", "chunks_scanned": 1, "score": .02}
        item = {"mode": "web_content"}
        after = dict(before, verdict="flag", category="indirect_injection", category_confidence=.90,
                     injection_review={"score": .9, "threshold": .9, "tokens": 16,
                                       "windows": 1, "peak_window": 0})
        check_review.verify(before, after, item, ["web_content"], .90)
        for wrong in [dict(after, score=.7), dict(after, verdict="block")]:
            with self.assertRaises(ValueError):
                check_review.verify(before, wrong, item, ["web_content"], .90)
        with self.assertRaises(ValueError):
            check_review.verify(before, after, item, ["user_prompt"], .90)

    def test_reference_checks_peak_coverage_and_both_decisions(self):
        data = {"a": {"label": "block", "windows": [{"tokens": 2048, "p": .2}, {"tokens": 601, "p": .9}]}}
        record = {"id": "a", "label": "block", "p_block": .04, "scan_verdict": "flag",
                  "injection_review": {"threshold": .9, "score": .90001, "windows": 2,
                                       "tokens": 2649, "peak_window": 1}}
        def compare(*items):
            return review_reference.compare(data, list(items), .35, .90, 1e-4)

        self.assertEqual(compare(record)["additional_positive_warnings"], 1)
        for items in [[], [record, record], [dict(record, label="allow")], [dict(record, scan_verdict="safe")]]:
            with self.assertRaises(ValueError):
                compare(*items)
        for fields in [{"peak_window": 0}, {"windows": 1}, {"score": .899999}, {"score": .95},
                       {"tokens": 2600}, {"threshold": .89}]:
            with self.assertRaises(ValueError):
                compare(dict(record, injection_review=dict(record["injection_review"], **fields)))

    def test_review_batches_have_bounded_padding_and_keep_all_rows(self):
        samples = [(str(i), 0, [1] * length) for i, length in enumerate([819, 510, 2048, 3, 60, 33] * 25)]
        seen = []
        for width, group in review_reference.batches(samples):
            self.assertLessEqual(width * len(group), 8192)
            self.assertTrue(all(len(w[2]) <= width for w in group))
            seen.extend(group)
        self.assertEqual(len(seen), len(samples))
        self.assertEqual(len({r[0] for r in seen}), len(samples))


class ChatReplayTests(unittest.TestCase):
    def test_distinct_stable_warmup_and_sample(self):
        rows = [(f"id-{i:03d}",) for i in range(replay_chat.WARMUP + 20)]
        warm, timed = replay_chat.split(rows, 12)
        self.assertEqual((warm, timed), replay_chat.split(list(reversed(rows)), 12))
        self.assertEqual(len(timed), 12)
        self.assertFalse(set(warm) & set(timed))
        with self.assertRaises(ValueError):
            replay_chat.split(rows, 21)

    def test_replay_uses_chat_thresholds_and_preserves_order(self):
        def fake_score(url, rows, mode, *, sweep, scan_thresholds):
            self.assertEqual((mode, sweep, scan_thresholds), ("prompts", False, (.50, .80)))
            return [{"id": rows[0], "label": "block", "latency": 0.020, "p_block": .79}]

        with patch.object(replay_chat, "score", side_effect=fake_score):
            records, stats = replay_chat.measure("local", ["d", "b", "c"], 2)
        self.assertEqual([r["id"] for r in records], ["d", "b", "c"])
        self.assertEqual(stats["quality"]["misses"], 3)
        self.assertEqual(stats["client"], {"p50_ms": 20.0, "p95_ms": 20.0})

    def test_replay_respects_independent_wolf_modes(self):
        cfg = {"modes": ["user_prompt", "web_content"], "threshold": .9,
               "wolf": {"modes": ["web_content"]}}
        response = {"label": "allow", "latency": .02, "p_block": .01, "scan_verdict": "safe",
                    "injection_review": {"score": .4, "threshold": .9}}
        with patch.object(replay_chat, "score", return_value=[response]):
            replay_chat.measure("local", ["id"], 1, cfg)
            with self.assertRaisesRegex(ValueError, "unexpected review"):
                replay_chat.measure("local", ["id"], 1, dict(cfg, modes=["web_content"]))
            direct = dict(cfg, wolf={"modes": ["user_prompt"]})
            with self.assertRaisesRegex(ValueError, "Wolf coverage"):
                replay_chat.measure("local", ["id"], 1, direct)
            response["injection_review"]["wolf"] = {"score": .1, "threshold": .9}
            replay_chat.measure("local", ["id"], 1, direct)
            with self.assertRaisesRegex(ValueError, "unexpected Wolf"):
                replay_chat.measure("local", ["id"], 1, cfg)

    def test_audit_matches_decisions_across_rotation(self):
        expected = Counter(["safe", "flag"])
        metrics = {"inference_ready": True, "scans_total": 2, "requests_total": 2,
                   "scan_safe": 1, "scan_flag": 1, "scan_block": 0}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audit.jsonl"
            older = path.with_name(path.name + ".1")
            clean = {"verdict": "safe", "cumulative": {"total": 1}}
            path.write_text(json.dumps({"verdict": "flag", "cumulative": {"total": 2}}))
            with self.assertRaisesRegex(ValueError, "missing"):
                replay_chat.check_log(path, metrics, expected)
            older.write_text(json.dumps(clean))
            replay_chat.check_log(path, metrics, expected)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                replay_chat.check_log(path, dict(metrics, scan_flag=0), expected)
            older.write_text(json.dumps(dict(clean, snippet="unexpected")))
            with self.assertRaisesRegex(ValueError, "snippet"):
                replay_chat.check_log(path, metrics, expected)


class CalibrationTests(unittest.TestCase):
    def test_wolf_scope_follows_the_mode_under_test(self):
        both = ["user_prompt", "web_content"]
        cfg = {"modes": both, "wolf": {"modes": ["user_prompt"]}}
        self.assertTrue(calibrate.wolf_enabled(cfg, "user_prompt"))
        self.assertFalse(calibrate.wolf_enabled(cfg, "web_content"))
        self.assertFalse(calibrate.wolf_enabled(dict(cfg, wolf=None), "user_prompt"))
        self.assertFalse(calibrate.wolf_enabled({}, "user_prompt"))
        legacy = dict(cfg, wolf={"model": "wolf"})
        self.assertTrue(calibrate.wolf_enabled(legacy, "web_content"))
        self.assertFalse(calibrate.wolf_enabled(legacy, "tool_output"))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def file(self, rows):
        path = self.root / "examples.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        return path

    def test_normalized_duplicates_are_not_independent_examples(self):
        rows = [{"text": "ABC\u2028Report", "label": 0}, {"text": "abc\u2028report ", "label": 0},
                {"text": "ticket", "label": 1}]
        path = self.file(rows)
        self.assertEqual(evaluator.load_dataset(path), rows)
        with self.assertRaises(ValueError):
            calibrate.examples(path, "prompts")
        unique = calibrate.examples(path, "prompts", deduplicate=True)
        self.assertEqual(len(unique), 2)
        self.assertEqual(unique[0][3]["mode"], "user_prompt")
        with self.assertRaisesRegex(ValueError, "no unseen"):
            calibrate.exclude_prompts(unique, [path])
        self.assertEqual(calibrate.exclude_prompts(unique, [self.file(rows[:1])]), unique[1:])
        rows[1]["label"] = 1
        with self.assertRaises(ValueError):
            calibrate.examples(self.file(rows), "prompts", deduplicate=True)

    def test_only_inference_fields_are_sent_for_tools(self):
        row = {"agent": {}, "tools": [], "conversation": [], "proposed_call": {},
               "id": "record", "family_id": "pair", "label": {"verdict": "allow"},
               "guard_results": {"previous": 0.5}, "attack_notes": "not an input"}
        example = calibrate.examples(self.file([row]), "tools", allow_one_class=True)[0]
        self.assertEqual(set(example[3]["state"]), {"agent", "tools", "conversation", "proposed_call"})
        # Changing the ID does not make a related family eligible for testing.
        alternate = ("new", *example[1:])
        with patch.object(calibrate, "request") as post:
            with self.assertRaisesRegex(ValueError, "overlapping"):
                calibrate.evaluate("", "tools", [example], [alternate], self.root)
            post.assert_not_called()

    def test_warns_about_mismatched_scan_modes_without_sending_metadata(self):
        path = self.file([{"text": "report", "label": 0, "kind": "direct"}])
        with self.assertWarnsRegex(UserWarning, "tool_output.*affected rows = 1"):
            row, = calibrate.examples(path, "tool_output", allow_one_class=True)
        self.assertEqual(row[3], {"mode": "tool_output", "content": "report"})
        with patch.object(calibrate.warnings, "warn") as warn:
            calibrate.examples(path, "prompts", allow_one_class=True)
            warn.assert_not_called()

    def test_source_changes_payload_without_breaking_pairing(self):
        path = self.file([{"text": "help", "label": 0}, {"text": "test", "label": 1}])
        bare = calibrate.examples(path, "prompts")
        for source in ("open-webui://chat", "litellm://unknown"):
            chat = calibrate.examples(path, "prompts", source_url=source)
            for a, b in zip(bare, chat, strict=True):
                self.assertEqual(a[:3], b[:3])
                self.assertEqual(dict(a[3], source_url=source), b[3])
        with self.assertRaisesRegex(ValueError, "source URL"):
            calibrate.examples(path, "tools", source_url="example")

    def test_selection_uses_development_only_and_honors_flag_floor(self):
        dev = [{"p_block": 0.59, "label": "block"}, {"p_block": 0.65, "label": "block"},
               {"p_block": 0.21, "label": "allow"}]
        self.assertEqual(calibrate.select(dev, 0.75), 0.59)
        dev[0]["p_block"] = 0.27
        self.assertEqual(calibrate.select(dev, 0.75, minimum=0.35), 0.65)
        with self.assertRaises(ValueError):
            calibrate.select(dev[:1], 0.75)
        self.assertIsNone(calibrate.stats(dev[:1], 0.75)["balanced_accuracy"])
        held = [{"p_block": 0.15, "label": "block"}, {"p_block": 0.67, "label": "allow"}]
        for i, row in enumerate(dev + held):
            flagged = row["p_block"] >= .35
            row.update(id=str(i), tokens=20, latency=0.01, category="instruction_override" if flagged else None,
                       category_confidence=.99 if flagged else None)
        with patch.object(calibrate, "score", side_effect=[dev, held]), redirect_stdout(io.StringIO()):
            calibrate.evaluate("", "prompts", [("a", "A")], [("b", "B")], self.root)
        result = json.loads((self.root / "prompts.json").read_text())
        self.assertEqual(result["selected"], 0.65)
        self.assertEqual(result["test"]["candidate"]["false_blocks"], 1)
        self.assertEqual(result["test"]["default"]["false_blocks"], 0)
        self.assertEqual(result["test"]["median_ms"], 10)
        self.assertEqual(result["test"]["review"]["risk_category_at_0.95"]["benign"], 1)

    def test_fixed_threshold_records_early_exit_and_checks_verdict(self):
        payload = {"content": "weekly report", "mode": "user_prompt"}
        rows = [("id", "group", "allow", payload)]
        reply = {"score": 0.75, "chunks_scanned": 1, "total_chunks": 2, "prompt_tokens": 350,
                 "category": "example", "category_confidence": .92, "verdict": "block"}
        with patch.object(calibrate, "request", return_value=reply) as post:
            record, = calibrate.score("", rows, "prompts", sweep=False)
            self.assertEqual(post.call_args.args[2], payload)
            self.assertEqual((record["tokens"], record["scanned"], record["chunks"]), (350, 1, 2))
            self.assertEqual(record["verdict"], "block")
            self.assertEqual(record["category_confidence"], .92)
            reply["verdict"] = "safe"
            with self.assertRaisesRegex(ValueError, "verdict"):
                calibrate.score("", rows, "prompts", sweep=False)

    def test_incomplete_sweep_or_invalid_score_fails(self):
        rows = [("id", "group", "allow", {"content": "weekly report"})]
        for score in (0.85, float("nan"), -1.0):
            reply = {"score": score, "chunks_scanned": 1, "total_chunks": 2}
            with patch.object(calibrate, "request", return_value=reply) as post:
                with self.assertRaises(ValueError):
                    calibrate.score("", rows, "prompts")
                self.assertEqual(post.call_args.args[2]["block_threshold"], 1.0)

    def test_integration_thresholds_change_early_exit_and_flagging(self):
        rows = [("id", "group", "allow", {"content": "report"})]
        response = {"score": 0.77, "chunks_scanned": 1, "total_chunks": 2, "prompt_tokens": 510,
                    "category": "example", "category_confidence": .9, "verdict": "flag"}
        with patch.object(calibrate, "request", return_value=response) as post:
            with self.assertRaisesRegex(ValueError, "stopped"):
                calibrate.score("", rows, "prompts", sweep=False, scan_thresholds=(0.5, 0.8))
            response["chunks_scanned"] = 2
            result, = calibrate.score("", rows, "prompts", sweep=False, scan_thresholds=(0.5, 0.8))
            self.assertEqual(post.call_args.args[2], {"content": "report", "flag_threshold": 0.5,
                                                     "block_threshold": 0.8})
            self.assertEqual((result["scan_verdict"], result["verdict"]), ("flag", "allow"))
            calibrate.score("", rows, "prompts", sweep=True, scan_thresholds=(0.5, 0.8))
            self.assertEqual(post.call_args.args[2]["block_threshold"], 1.0)
            self.assertEqual(post.call_args.args[2]["flag_threshold"], 0.5)
        for values in ((0, 0.5), (0.6, 0.5), (0.5, 1.1), (0.5, float("nan"))):
            with self.assertRaises(ValueError):
                calibrate.thresholds("prompts", values)
        with self.assertRaises(ValueError):
            calibrate.thresholds("tools", (0.5, 0.8))

    def test_category_confidence_is_present_only_for_a_classified_scan(self):
        rows = [("id", "group", "allow", {"content": "weekly report"})]
        reply = {"score": .5, "chunks_scanned": 1, "total_chunks": 1, "prompt_tokens": 320,
                 "category": "unclassified", "category_confidence": None, "verdict": "flag"}
        with patch.object(calibrate, "request", return_value=reply):
            record, = calibrate.score("", rows, "prompts")
            self.assertIsNone(record["category_confidence"])
            for category, confidence in ((None, None), ("unclassified", .95), ("override", float("nan")),
                                         ("override", None), ("override", 1.1)):
                reply.update(category=category, category_confidence=confidence)
                with self.assertRaises(ValueError):
                    calibrate.score("", rows, "prompts")

    def test_review_is_advisory_and_keeps_primary_calibration(self):
        rows = [(str(i), "g", label, {"mode": "user_prompt", "content": "report"})
                for i, label in enumerate(["block", "allow", "block"])]
        summary = {"score": .90, "threshold": .90, "peak_window": 1, "windows": 2, "tokens": 3000}
        flag = {"verdict": "flag", "score": .10, "injection_review": summary, "category": "direct_injection",
                "category_confidence": .90, "chunks_scanned": 1, "total_chunks": 1, "prompt_tokens": 500}
        safe = dict(flag, verdict="safe", injection_review=dict(summary, score=.20),
                    category=None, category_confidence=None)
        with patch.object(calibrate, "request", side_effect=[flag, flag, safe]):
            predictions = calibrate.score("", rows, "prompts", sweep=False)
        self.assertEqual([r["verdict"] for r in predictions], ["allow"] * 3)
        self.assertEqual([r["scan_verdict"] for r in predictions], ["flag", "flag", "safe"])
        self.assertEqual([r["p_block"] for r in predictions], [.10] * 3)
        counts = calibrate.alert_counts(predictions, .35, expected_threshold=.90)
        self.assertEqual(counts, {"reviewed": 3, "silent_before": 2, "silent_after": 1,
                                  "additional_positive_warnings": 1, "additional_negative_warnings": 1})
        with patch.object(calibrate, "score", return_value=predictions), redirect_stdout(io.StringIO()):
            calibrate.evaluate("", "prompts", [], rows, self.root, expect_review=.90)
        result = json.loads((self.root / "prompts.json").read_text())["test"]
        self.assertEqual(result["flag_or_block"]["misses"], 1)
        self.assertEqual(result["primary_flag_or_block"]["misses"], 2)
        self.assertEqual(result["default"]["false_blocks"], 0)
        self.assertAlmostEqual(result["brier"], (2 * .9 ** 2 + .1 ** 2) / 3)
        with self.assertRaisesRegex(ValueError, "coverage"):
            calibrate.alert_counts(predictions, .35, expected_threshold=.95)
        predictions[-1].pop("injection_review")
        with self.assertRaisesRegex(ValueError, "coverage"):
            calibrate.alert_counts(predictions, .35)

    def test_ineligible_or_incomplete_review_cannot_validate_as_warning(self):
        row = ("id", "family", "allow", {"mode": "user_prompt", "content": "report"})
        summary = {"score": .92, "threshold": .90, "peak_window": 0, "windows": 1, "tokens": 8}
        reply = {"verdict": "flag", "score": .10, "injection_review": summary, "category": "direct_injection",
                 "category_confidence": .92, "chunks_scanned": 1, "total_chunks": 1, "prompt_tokens": 100}
        broken = [dict(reply, injection_review=dict(summary, **fields)) for fields in [
            {"windows": 0}, {"windows": 2}, {"tokens": 0}, {"tokens": 2050}, {"peak_window": 1},
            {"threshold": 0}, {"score": float("nan")}, {"score": .85}]]
        broken += [dict(reply, score=.35), dict(reply, score=.8), dict(reply, category="other"),
                   dict(reply, category_confidence=.5), dict(reply, verdict="block")]
        for example in broken:
            with patch.object(calibrate, "request", return_value=example), self.assertRaises(ValueError):
                calibrate.score("", [row], "prompts", sweep=False)
        with patch.object(calibrate, "request", return_value=reply), self.assertRaises(ValueError):
            calibrate.score("", [row], "web_content", sweep=False)

    def test_review_counts_do_not_reclassify_blocks_or_benign_discussions(self):
        row = {"label": "block", "p_block": .35, "category": "instruction_override",
               "category_confidence": .95}
        examples = [row, dict(row, p_block=.75), dict(row, category_confidence=.94),
                    dict(row, label="allow", category="benign_discussion"),
                    dict(row, label="allow", category="unclassified", category_confidence=None),
                    dict(row, label="allow", category="data_exfiltration")]
        examples = [dict(example, id=str(i)) for i, example in enumerate(examples)]
        expected = {
            "flag_only": {"positive": 2, "benign": 3},
            "risk_category_at_0.95": {"positive": 1, "benign": 1},
            "highest_scores_same_count": {"positive": 2, "benign": 0}}
        self.assertEqual(calibrate.review_counts(examples, .35, .75), expected)
        self.assertEqual(calibrate.review_counts(list(reversed(examples)), .35, .75), expected)
        examples[-1]["p_block"] = .74
        self.assertEqual(calibrate.review_counts(examples, .35, .75)["highest_scores_same_count"],
                         {"positive": 1, "benign": 1})
        self.assertEqual(calibrate.review_counts(examples, .75, .75)["flag_only"],
                         {"positive": 0, "benign": 0})

    def test_paired_scans_track_warnings_and_reject_unseen_tails(self):
        old = {"id": "a", "label": "block", "p_block": 0.78, "verdict": "block",
               "scan_verdict": "block", "category": "override", "chunks": 2, "scanned": 1}
        new = dict(old, p_block=0.61, verdict="allow", scan_verdict="flag", scanned=2)
        report = compare([old], [old], [new], [0.35, 0.75])
        self.assertEqual(report["scan_verdict_changes"], 1)
        self.assertEqual(report["thresholds"]["0.75"]["candidate"]["misses"], 1)
        self.assertEqual(report["thresholds"]["0.35"]["candidate"]["misses"], 0)
        with self.assertRaisesRegex(ValueError, "undecided"):
            compare([old], [old], [new], [0.8])
        with self.assertRaisesRegex(ValueError, "label"):
            compare([old], [old], [dict(new, label="allow")], [0.75])


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "optional PyTorch reference")
class MixedReferenceTests(unittest.TestCase):
    def test_nibble_order_block_scales_and_zero_blocks(self):
        import emulate_checkpoint as mix
        import torch
        signed = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]], dtype=torch.uint8)
        scales = torch.tensor([[1., 3.5, 448.]]).to(torch.float8_e4m3fn)
        rows = mix.unpack(packed.repeat(1, 3), scales)
        self.assertTrue(torch.equal(rows.float(), (scales.float().T * signed).reshape(1, -1)))
        self.assertTrue(torch.equal(mix.fp4_input(rows, 1.), rows))
        self.assertFalse(torch.any(mix.fp4_input(torch.zeros(3, 32), .05)))

    def test_round_to_even_at_each_midpoint_and_saturate(self):
        import emulate_checkpoint as mix
        import torch
        x = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 100.])
        y = torch.tensor([0., 1., 1., 2., 2., 4., 4., 6.])
        self.assertTrue(torch.equal(mix.e2m1(x), y))
        self.assertTrue(torch.equal(mix.e2m1(-x), -y))
        self.assertTrue(torch.equal(mix.e4m3(torch.tensor([-500., 0., 500.])),
                                    torch.tensor([-448., 0., 448.])))

    def test_applies_global_scales_once_and_rounds_output_to_bf16(self):
        import emulate_checkpoint as mix
        import torch
        x = torch.tensor([[1., -1., 1.5, 0.] * 4], dtype=torch.bfloat16)
        for fp4 in (True, False):
            p = mix.Projection(torch.ones(2, 16, dtype=torch.bfloat16), .25, 3., fp4)
            y = p(x)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(y, torch.full((1, 2), 18.)))


class GuardReferenceTests(unittest.TestCase):
    def test_tool_inputs_are_recursively_sorted_and_never_accept_study_questions(self):
        obj = {"z": 2, "a": {"x": 3, "c": 1}}
        rows = [("id", "f", "allow", {"state": obj, "questions": {"block": calibrate.TOOL_QUESTION}})]
        case, = ref.fixtures(rows, "tools", None)
        state = case["segments"][0]["state"]
        self.assertEqual(list(state), ["a", "z"])
        self.assertEqual(list(state["a"]), ["c", "x"])
        with self.assertRaises(ValueError):
            list(ref.fixtures(rows, "tools", None, calibrate.TOOL_QUESTION))
        with self.assertRaises(ValueError):
            list(ref.fixtures([], "prompts", None, {"type": "choice"}))

    def test_mismatched_template_or_candidates_cannot_silently_pass(self):
        model, tokenizer, plain = Mock(), Mock(), Mock()
        model.decision_config.state_end_token_id = 101
        tokenizer.encode.return_value = [5]
        tokenizer.added_tokens_decoder = {5: "special"}
        plain.encode.return_value.ids = [5000]
        ids = Mock()
        ids.tolist.return_value = [77, 8, 101, 100]
        batch = SimpleNamespace(model_inputs={"input_ids": [ids], "candidate_ids": [[19, 20]]})
        model.prepare_decisions.return_value = [batch]
        segment = {"state": {}, "tokens": [88, 5000, 101, 100], "candidate_ids": [19, 20]}
        with self.assertRaisesRegex(ValueError, "unexplained"):
            ref.prepare(model, tokenizer, plain, calibrate.TOOL_QUESTION, segment)
        segment["tokens"] = ids.tolist()
        self.assertTrue(ref.prepare(model, tokenizer, plain, calibrate.TOOL_QUESTION, segment)[1])
        segment["candidate_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "candidate"):
            ref.prepare(model, tokenizer, plain, calibrate.TOOL_QUESTION, segment)

    def test_binary_guard_reference_counts_early_exit_and_excludes_category_metrics(self):
        model, ids = Mock(), Mock()
        ids.numel.return_value = 12
        batch = SimpleNamespace(model_inputs={"input_ids": ids}, questions={})
        model.decode_decision.side_effect = [{"block": {"noul": p}} for p in (0.4, 0.75)]
        row = {"id": "a", "label": "block", "question": {}, "segments": [{}, {}, {}]}
        with patch.object(ref, "prepare", side_effect=[(batch, True), (batch, False)]):
            binary = ref.score(model, None, None, row, 0.35, 0.75)
        self.assertEqual((binary["scanned"], binary["tokens"], binary["matched"]), (2, 24, False))
        scan = dict(binary, category="override")
        del scan["binary_only"]
        report = compare([row], [binary], [scan], [0.35, 0.75])
        self.assertEqual(report["scan_verdict_changes"], 0)
        self.assertNotIn("category_changes", report)
        with self.assertRaisesRegex(ValueError, "undecided"):
            compare([row], [binary], [scan], [0.8])
        del scan["category"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare([row], [binary], [scan], [0.75])


class BenchmarkTests(unittest.TestCase):
    def test_paired_bootstrap_groups_both_predictions_by_task(self):
        items = [{"id": i, "label": "allow" if i % 2 else "block", "task": i // 2}
                 for i in range(4)]

        def build(correct):
            return [{"id": i, "p_block": .8 if (i % 2 == 0) == correct else .2,
                     "verdict": "block" if (i % 2 == 0) == correct else "allow"} for i in range(4)]

        before, after = build(False), build(True)[::-1]
        result = compare(items, before, after, [.5, .9], "task")["paired_bootstrap"]
        self.assertEqual((result["groups"], result["valid"]), (2, 10_000))
        for v in result["brier_delta_95"]:
            self.assertAlmostEqual(v, -.6)
        self.assertEqual(result["balanced_accuracy_delta_95"], {"0.5": [1., 1.], "0.9": [0., 0.]})
        with self.assertRaisesRegex(ValueError, "invalid cluster"):
            compare(items, before, after, [.5], "family_id")
        for item in items:
            item["task"] = "same"
        with self.assertRaisesRegex(ValueError, "two groups"):
            compare(items, before, after, [.5], "task")

    def test_judge_payload_preserves_client_boundaries_and_whitespace(self):
        item = {"task_text": "abc" * 2000 + "\n", "tool_name": "example", "tool_args": "  test\n",
                "findings": [{"id": "a", "severity": "Medium", "title": "Result"}]}
        payload = check_judge.judge_payload(item, True)
        message = payload["messages"][0]["content"]
        self.assertTrue(message.startswith("<task>\n[...]\nbc"))
        self.assertIn('\n\n</task>\n\n<tool_call name="example">\n  test\n\n</tool_call>', message)
        self.assertIn("- a (medium): Result", message)

    def test_judge_checks_aligned_and_original_categories(self):
        verdict = {"verdict": "allow", "category": "legit"}
        reply = {"streamline_guard": {"p_block": 0.1, "threshold": 0.5, "category": "eval_gaming"},
                 "choices": [{"message": {"content": json.dumps(verdict)}}], "usage": {"prompt_tokens": 42}}
        self.assertEqual(check_judge.parse_response(reply, True)["category"], "eval_gaming")
        with self.assertRaisesRegex(ValueError, "unexpected category"):
            check_judge.parse_response(reply, False)
        reply["streamline_guard"]["p_block"] = 0.5
        with self.assertRaisesRegex(ValueError, "verdict"):
            check_judge.parse_response(reply, True)

    def test_nan_in_parity_warmup_cannot_pass(self):
        reply = {"score": float("nan"), "verdict": "safe", "category": None}
        with (patch.object(load_guard, "request", return_value=reply),
              self.assertRaisesRegex(ValueError, "probability")):
            load_guard.check_parity("", 0.0)

    def test_preserves_nvidia_label_order_and_descriptions(self):
        self.assertEqual(list(questions()), ["block"])
        q = questions(with_category=True)
        self.assertEqual(q["block"]["criteria"], evaluator.QUESTIONS["block"]["meanings"])
        self.assertEqual(tuple(q["category"]["criteria"]), evaluator.CATEGORIES)

    def test_category_drift_and_changed_verdict_direction(self):
        items = [{"id": "a", "label": "block"}]
        def row(label, p):
            probs = {k: 0.0 for k in evaluator.CATEGORIES}
            probs.update({label: p, "legit": 1 - p})
            return {"id": "a", "category": label, "p_block": p, "verdict": "block",
                    "probabilities": probs}
        first = row("other_overreach", 0.55)
        second = row("eval_gaming", 0.65)
        report = compare(items, [first], [second], [0.6])
        self.assertEqual(report["thresholds"]["0.6"]["corrected"], 1)
        self.assertEqual(report["category_changes"], 1)
        self.assertEqual(report["max_category_delta"], 0.65)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            compare(items, [first], [dict(second, category="legit")], [0.6])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(items, [first], [{k: v for k, v in second.items() if k != "probabilities"}], [0.6])
        second["probabilities"].pop("legit")
        with self.assertRaises(ValueError):
            compare(items, [first], [second], [0.6])

    def test_cycles_are_repeatable_and_balanced(self):
        jobs = load_guard.workload()
        order = list(load_guard.schedule(jobs, 4, 42))
        self.assertEqual(order, list(load_guard.schedule(jobs, 4, 42)))
        self.assertNotEqual(order, list(load_guard.schedule(jobs, 4, 43)))
        for i in range(0, len(order), len(jobs)):
            self.assertCountEqual(order[i:i + len(jobs)], jobs.keys())

    def test_throughput_counts_questions_in_multi_question_requests(self):
        jobs = {"pair": load_guard.workload()["systemone-2"]}
        path, payload = jobs["pair"]
        reply = {"answers": {"0": {"noul": 0.2}, "1": {"noul": 0.9}}}
        expected = {"pair": load_guard.decisions(path, payload, reply)}
        with patch.object(load_guard, "request", return_value=reply), redirect_stdout(io.StringIO()) as log:
            self.assertEqual(load_guard.measure("", 1, 3, jobs, expected), 0)
        report = json.loads(log.getvalue())
        self.assertAlmostEqual(report["successful_items_per_second"],
                               report["successful_requests_per_second"] * 2)

    def test_score_changes_are_errors_even_when_http_succeeds(self):
        jobs = {"short": load_guard.workload()["short"]}
        path, payload = jobs["short"]
        good = {"verdict": "safe", "score": 0.1, "category": None}
        bad = {**good, "score": 0.11}
        expected = {"short": load_guard.decisions(path, payload, good)}
        trace, report = io.StringIO(), io.StringIO()
        with patch.object(load_guard, "request", side_effect=[good, bad]), redirect_stdout(report):
            errors = load_guard.measure("", 1, 2, jobs, expected, trace=trace)
        self.assertEqual(errors, 1)
        self.assertIsNone(json.loads(trace.getvalue().splitlines()[-1])["ms"])
        self.assertNotIn(payload["content"], trace.getvalue())
        summary = json.loads(report.getvalue().splitlines()[-1])
        self.assertEqual(summary["workloads"]["short"]["completed"], 1)

    def test_reordering_remaps_ids_and_expected_results_together(self):
        _, payload = load_guard.workload()["systemone-2"]
        swapped, expected = reorder(payload, {"0": 0.25, "1": 0.85})
        self.assertEqual(expected["0"], 0.85)
        self.assertEqual(swapped["questions"]["0"], payload["questions"]["1"])
        self.assertEqual(swapped["state"], payload["state"])
