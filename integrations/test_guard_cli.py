"""Exercise the bundled command-line clients against recorded response shapes."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import MagicMock, patch


def client(name):
    spec = spec_from_file_location("client", Path(__file__).parent / name)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reply(content, status=200):
    response = MagicMock()
    response.__enter__.return_value = response
    response.status = status
    raw = content if isinstance(content, bytes) else json.dumps(content).encode()
    response.read.side_effect = io.BytesIO(raw).read
    return response


class ShellGate(unittest.TestCase):
    def setUp(self):
        self.gate = client("shell-gate/streamline-guard-gate.py")
        self.valid = {
            "verdict": "safe",
            "score": 0.01,
            "chunks_scanned": 1,
            "total_chunks": 1,
            "early_stopped": False,
        }

    def run_gate(self, body, *options, status=200):
        argv = ["guard", *options, "private test input"]
        err, out = io.StringIO(), io.StringIO()
        with (
            patch.object(self.gate._OPENER, "open", return_value=reply(body, status)) as post,
            patch.dict(os.environ, {}, clear=True),
            patch.object(sys, "argv", argv),
            redirect_stderr(err),
            redirect_stdout(out),
        ):
            code = self.gate.main()
        self.assertEqual(post.call_count, 1)
        self.assertEqual(json.loads(post.call_args.args[0].data)["mode"], "shell_command")
        self.assertNotIn("private test input", err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def test_require_complete_score_and_coverage_to_pass(self):
        for name in self.valid:
            with self.subTest(missing=name):
                body = self.valid.copy()
                del body[name]
                self.assertEqual(self.run_gate(body, "--fail-closed")[0], 3)
        for fields in [
            {"score": False},
            {"score": "0.01"},
            {"score": float("nan")},
            {"total_chunks": True},
            {"chunks_scanned": 1.0},
            {"total_chunks": 2},
            {"total_chunks": 0, "chunks_scanned": 0},
            {"early_stopped": True},
            {"verdict": "flag", "total_chunks": 2},
        ]:
            with self.subTest(fields=fields):
                self.assertEqual(self.run_gate(self.valid | fields, "--fail-closed")[0], 3)

    def test_reject_partial_status_and_oversized_reply(self):
        self.assertEqual(self.run_gate(self.valid, "--fail-closed", status=206)[0], 3)
        payload = json.dumps(self.valid).encode()
        self.assertEqual(self.run_gate(payload.ljust(65_536), "--fail-closed")[0], 0)
        self.assertEqual(self.run_gate(payload.ljust(65_537), "--fail-closed")[0], 3)

    def test_invalid_strict_thresholds_rejected_before_request(self):
        with patch.object(self.gate._OPENER, "open") as post:
            for flag, block in [(0.4, 0.3), (0, 0.9), (0.4, float("nan")), (0.2, 1.1)]:
                with self.assertRaisesRegex(ValueError, "thresholds"):
                    self.gate.scan_command(
                        "test",
                        guard_url="http://localhost",
                        flag_threshold=flag,
                        block_threshold=block,
                        fail_closed=True,
                    )
            post.assert_not_called()

    def test_blocks_can_stop_early(self):
        partial = self.valid | {"total_chunks": 4, "early_stopped": True}
        for fields in [{"verdict": "block"}, {"score": 0.75}]:
            for opts in [(), ("--fail-closed",)]:
                self.assertEqual(self.run_gate(partial | fields, *opts)[0], 2)

    def test_complete_scan_and_legacy_defaults(self):
        self.assertEqual(self.run_gate(self.valid, "--fail-closed")[0], 0)
        self.assertEqual(self.run_gate({"verdict": "safe", "score": 0.01})[0], 0)
        flagged = self.valid | {"verdict": "flag", "score": 0.36}
        self.assertIn("WARNING", self.run_gate(flagged, "--fail-closed")[2])
        status, body, errors = self.run_gate(flagged, "--fail-closed", "--json")
        self.assertEqual((status, json.loads(body), errors), (0, flagged, ""))


class Triage(unittest.TestCase):
    def test_only_complete_responses_succeed(self):
        api = client("hermes/slack_triage.py")
        answers = {"urgent_incident": {"choice": "false"}, "needs_agent_reply": {"choice": "true"}}
        for options in [[], ["a", "a"], ["a", "b"]]:
            all_answers = answers | ({"project": {"choice": "a"}} if len(set(options)) > 1 else {})
            with patch.object(api._OPENER, "open", return_value=reply({"answers": all_answers})):
                self.assertEqual(
                    api.triage_message(
                        "test", projects=options, guard_url="http://localhost", api_key=""
                    )["answers"],
                    all_answers,
                )
            for name in all_answers:
                partial = {k: v for k, v in all_answers.items() if k != name}
                for bad in [partial, partial | {name: {"choice": "unknown"}}, partial | {name: None}]:
                    with (
                        patch.object(api._OPENER, "open", return_value=reply({"answers": bad})),
                        self.assertRaisesRegex(ValueError, "malformed"),
                    ):
                        api.triage_message(
                            "test", projects=options, guard_url="http://localhost", api_key=""
                        )
