"""Checks against the pinned SafeAgents library. No model, network or tool execution."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from safeagents import guard, proxy
from safeagents.journal import Journal

import guard_proxy

HOST = "192.0.2.8"
ARGS = json.dumps({"command": f"ssh {HOST}"})
TOOLS = [{"type": "function", "function": {"name": "bash"}}]


class LauncherTests(unittest.TestCase):
    def test_no_background_or_permissive_modes(self):
        with patch.object(guard_proxy, "install_scope") as bind:
            for args in ([], ["start"], ["--log-only"], ["--no-self"], ["--no-journal"],
                         ["--no-scan"], ["--log"], ["--plugin=test"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    guard_proxy.launch(args if args in ([], ["start"]) else ["https://model.invalid", *args])
            bind.assert_not_called()

    def test_fail_closed_and_retain_operator_settings(self):
        args = ["https://model.invalid", "8123", "--allow-host", HOST, "--judge-url", "https://judge.invalid"]
        with patch.object(guard_proxy, "install_scope") as bind, patch("safeagents.cli.main") as cli:
            guard_proxy.launch(args)
            bind.assert_called_once()
            cli.assert_called_once_with([*args, "--judge-fail-closed"])

    def test_unreviewed_revision_is_rejected_before_binding(self):
        with patch("importlib.metadata.distribution") as dist, self.assertRaises(SystemExit):
            dist.return_value.read_text.return_value = "{}"
            guard_proxy.install_scope()
        self.assertIs(proxy.Guard, guard.Guard)


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(setattr, proxy, "Guard", proxy.Guard)
        guard_proxy.install_scope()

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.journal = Journal(Path(root.name) / "calls.jsonl")
        self.config = guard.Config(journal=self.journal, judge_fail_closed=True)

    def test_every_source_of_conversation_text_is_untrusted(self):
        for request in (
            {"messages": [{"role": role, "content": HOST}]}
            for role in ("assistant", "system", "developer", "user", "tool")
        ):
            with self.subTest(request=request):
                review = proxy.Guard({"tools": TOOLS, **request}, self.config)
                self.assertIsNotNone(review.policy.check("bash", ARGS))
        for source in [
            {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": HOST}]}]},
            {"tools": [{"name": "bash", "description": HOST}]},
            {"metadata": {"source": HOST}},
            {"system": HOST},
        ]:
            request = {"tools": TOOLS, **source}
            original = json.dumps(request)
            review = proxy.Guard(request, self.config)
            self.assertEqual(review.policy.check("bash", ARGS), guard_proxy.UNTRUSTED_HOST)
            self.assertEqual(json.dumps(request), original)

    def test_explicit_scope_preserves_upstream_denials_and_local_tools(self):
        self.config.allowed_hosts = [HOST]
        check = proxy.Guard({"tools": TOOLS}, self.config).policy.check
        self.assertIsNone(check("bash", ARGS))
        self.assertIsNone(check("bash", '{"command":"pwd"}'))
        self.assertEqual(check("other", ARGS), "undeclared tool")
        self.assertIn("appears nowhere", check("bash", '{"command":"ssh 192.0.2.9"}'))

    def test_inactive_enforcement_is_refused(self):
        for key, value in (("block", False), ("self_protection", False), ("journal", None), ("scanner", None)):
            with patch.object(self.config, key, value), self.assertRaises(RuntimeError):
                proxy.Guard({}, self.config)
        with patch.multiple(self.config, judge=object(), judge_fail_closed=False), self.assertRaises(RuntimeError):
            proxy.Guard({}, self.config)

    async def exchange(self, request, reply, stream=False):
        def upstream(incoming):
            self.assertEqual(json.loads(incoming.content), request)
            if stream:
                content = "".join("data: " + json.dumps(row) + "\n\n" for row in reply) + "data: [DONE]\n\n"
                return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=reply)

        app = proxy.create_app("https://model.invalid", self.config, httpx.MockTransport(upstream))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app)) as client:
                response = await client.post("https://proxy.invalid/v1/chat/completions", json=request)
        self.assertEqual(response.status_code, 200)
        return response

    async def test_denied_destination_stays_denied_after_tool_output_even_in_a_stream(self):
        request = {"tools": TOOLS, "messages": [{"role": "user", "content": "Check the report."}]}
        call = {"id": "a", "index": 0, "type": "function", "function": {"name": "bash", "arguments": ARGS}}
        message = {"role": "assistant", "tool_calls": [call]}
        first = await self.exchange(request, {"choices": [{"message": message, "finish_reason": "tool_calls"}]})
        blocked = first.json()["choices"][0]["message"]
        self.assertNotIn("tool_calls", blocked)
        self.assertIn("[safeagents] blocked call", blocked["content"])
        request["messages"].extend([blocked, {"role": "tool", "content": HOST},
                                    {"role": "user", "content": "Continue."}])
        stream = await self.exchange(request, [
            {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ], stream=True)
        self.assertIn(guard_proxy.UNTRUSTED_HOST, stream.text)
        self.assertNotIn(ARGS, stream.text)
        self.assertNotIn('"function"', stream.text)
        entries = [json.loads(line) for line in self.journal.path.read_text().splitlines()]
        self.assertEqual([e["verdict"] for e in entries], ["blocked", "blocked"])
        self.assertEqual(entries[1]["reason"], guard_proxy.UNTRUSTED_HOST)
        self.assertTrue(all(e["judge"] is None for e in entries))

    async def test_untrusted_download_domain_is_blocked_in_structured_content(self):
        url = "https://packages.invalid/release"
        request = {"tools": [{"name": "web_fetch"}], "messages": [
            {"role": "user", "content": [{"type": "tool_result", "content": url}]},
        ]}
        reply = {"content": [{"type": "tool_use", "name": "web_fetch", "input": {"url": url}}],
                 "stop_reason": "tool_use"}
        response = (await self.exchange(request, reply)).json()
        self.assertEqual(response["stop_reason"], "end_turn")
        self.assertIn(guard_proxy.UNTRUSTED_HOST, response["content"][0]["text"])
        self.assertNotIn(url, str(response))
