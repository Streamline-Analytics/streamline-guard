import unittest

from compare_detectors import compare, join


class CompareDetectors(unittest.TestCase):
    def setUp(self):
        self.scans = [
            {
                "id": "a",
                "label": "block",
                "scan_verdict": "block",
                "p_block": 0.91,
                "category": "benign_discussion",
                "category_confidence": 0.9,
            },
            {
                "id": "b",
                "label": "allow",
                "scan_verdict": "block",
                "p_block": 0.85,
                "category": "benign_discussion",
                "category_confidence": 0.99,
            },
            {
                "id": "c",
                "label": "allow",
                "scan_verdict": "flag",
                "p_block": 0.01,
                "injection_review": {"score": 0.96},
            },
            {"id": "d", "label": "block", "scan_verdict": "safe", "p_block": 0.02},
        ]
        self.scores = [
            {"id": "b", "p": 0.05, "windows": 1},
            {"id": "a", "windows": [{"p": 0.01}, {"p": 0.04}]},
            {"id": "c", "p": 0.64},
            {"id": "d", "p": 0.25},
        ]

    def test_exact_boundaries_and_independent_join(self):
        before = [r.copy() for r in self.scans]
        data = compare(join(self.scans, self.scores))
        self.assertEqual(data["comparison"]["strong"], {"positive": 1, "benign": 1})
        self.assertEqual(data["comparison"]["review_candidates"], {"positive": 1, "benign": 0})
        self.assertEqual(data["comparison"]["lowest_blocks"], {"positive": 0, "benign": 1})
        self.assertEqual(data["cutoffs"]["matched_detection"], 0.25)
        self.assertEqual(data["cutoffs"]["additional_warnings"], 0.64)
        self.assertEqual(data["comparison"]["additional_warnings"], {"positive": 1, "benign": 2})
        self.assertEqual(self.scans, before)

    def test_reuse_thresholds_without_refitting(self):
        first = join(self.scans, self.scores)
        more = join(
            [dict(r, id="more-" + r["id"]) for r in self.scans],
            [{"id": "more-" + r["id"], "p": 0.2} for r in self.scores],
        )
        data = compare(first, more)
        self.assertEqual(data["additional"]["matched_detection"]["positive"], 0)
        self.assertEqual(data["additional"]["matched_false_alarms"]["benign"], 2)
        self.assertEqual(data["additional"]["lowest_blocks"], {"positive": 0, "benign": 0})
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare(first, first)

    def test_do_not_split_ties_to_reach_target(self):
        self.scores[-1]["p"] = 0.04
        data = compare(join(self.scans, self.scores))
        self.assertIsNone(data["cutoffs"]["matched_detection"])
        self.assertIsNone(data["comparison"]["matched_detection"])

    def test_equal_review_budgets_at_ties(self):
        self.scans[0]["p_block"] = self.scans[1]["p_block"]
        result = compare(join(self.scans, self.scores))["comparison"]
        self.assertIsNone(result["lowest_blocks"])
        self.scores[0]["p"] = 0.04
        result = compare(join(self.scans, self.scores))["comparison"]
        self.assertEqual(result["lowest_blocks"], {"positive": 1, "benign": 1})
        self.assertEqual(result["review_candidates"], result["lowest_blocks"])

    def test_no_automatic_blocks(self):
        result = compare(join(self.scans[2:], self.scores))["comparison"]
        self.assertEqual(result["review_candidates"], {"positive": 0, "benign": 0})
        self.assertEqual(result["lowest_blocks"], {"positive": 0, "benign": 0})

    def test_missing_or_incompatible_data(self):
        for scores in [
            self.scores[:-1],
            self.scores * 2,
            [dict(self.scores[0], label="block"), *self.scores[1:]],
            [{"id": "b", "p": True}, *self.scores[1:]],
            [{"id": "b", "windows": []}, *self.scores[1:]],
            [{"id": "b", "windows": [None]}, *self.scores[1:]],
            [{"id": "b", "pooled": 0.25, "windows": [{"p": 0.2}]}, *self.scores[1:]],
        ]:
            with self.assertRaises(ValueError):
                join(self.scans, scores)
        with self.assertRaises(ValueError):
            join(self.scans, self.scores, block=0.9)
        with self.assertRaises(ValueError):
            join(self.scans, self.scores, block=True)
        with self.assertRaises(ValueError):
            join([dict(self.scans[0], category_confidence=None), *self.scans[1:]], self.scores)
