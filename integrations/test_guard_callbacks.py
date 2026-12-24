"""Exercise the two guard adapters without a live chat service or network access."""
import os
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


class Rejected(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code


def adapter(name, env=None):
    # Only the boundaries of the optional third-party clients are stubbed.
    mocks = {
        "fastapi": SimpleNamespace(HTTPException=Rejected),
        "litellm.integrations.custom_logger": SimpleNamespace(CustomLogger=object),
        "httpx": SimpleNamespace(HTTPError=ConnectionError, InvalidURL=ValueError),
        "pydantic": SimpleNamespace(BaseModel=object, Field=lambda default, **_: default),
    }
    with patch.dict(sys.modules, mocks), patch.dict(os.environ, env or {}, clear=True):
        spec = spec_from_file_location("adapter", Path(__file__).parent / name)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    module._log = Mock()
    return module


class GuardCallbacks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ui = adapter("open-webui/streamline_guard_filter.py")
        self.proxy = adapter("litellm/guard_callback.py")
        self.filter = self.ui.Filter()
        self.client = SimpleNamespace(post=AsyncMock())
        self.emitter = AsyncMock()

    def reply(self, **body):
        self.client.post.return_value = SimpleNamespace(status_code=200, content=b"json", json=lambda: body)

    async def ui_scan(self, url="local", threshold=.5):
        await self.filter._scan_one(self.client, url, {}, "user_prompt", "A short report.",
                                    threshold, .8, self.emitter)

    async def proxy_scan(self):
        await self.proxy.streamline_guard_hook._scan_text(self.client, "local", "user_prompt", "A short report.")

    def strict(self):
        self.filter.valves.fail_closed = True
        self.proxy = adapter("litellm/guard_callback.py", {"STREAMLINE_GUARD_FAIL_CLOSED": "true"})

    async def incomplete(self):
        with self.assertRaisesRegex(ValueError, "could not complete"):
            await self.ui_scan()
        with self.assertRaises(Rejected) as exc:
            await self.proxy_scan()
        self.assertEqual(exc.exception.status_code, 503)

    async def test_require_complete_scan_on_timeout_non_success_or_unusable_body(self):
        self.strict()
        self.client.post.side_effect = TimeoutError("private text")
        await self.incomplete()
        self.client.post.side_effect = None
        for status, data in [(401, b""), (429, b""), (503, b""), (200, b"x" * 65537)]:
            self.client.post.return_value = SimpleNamespace(status_code=status, content=data)
            await self.incomplete()
        self.client.post.return_value = SimpleNamespace(status_code=200, content=b"[]", json=list)
        await self.incomplete()
        for mod in [self.ui, self.proxy]:
            self.assertNotIn("private text", str(mod._log.call_args_list))
            self.assertNotIn("A short report.", str(mod._log.call_args_list))
        self.assertFalse(self.filter._safe_cache)

    async def test_incomplete_decisions_cannot_pass_in_strict_mode(self):
        self.strict()
        valid = {"verdict": "safe", "score": .01, "chunks_scanned": 1, "total_chunks": 1, "early_stopped": False}
        for override in ({"verdict": "unknown"}, {"score": True}, {"score": "0.0"}, {"score": float("nan")},
                         {"total_chunks": 2}, {"chunks_scanned": True}, {"early_stopped": True},
                         {"verdict": "flag", "chunks_scanned": 0, "total_chunks": 0}):
            self.reply(**(valid | override))
            await self.incomplete()
        for key in valid:
            self.reply(**{k: v for k, v in valid.items() if k != key})
            await self.incomplete()
        self.reply(**valid)
        await self.ui_scan()
        await self.proxy_scan()
        self.assertFalse(self.filter._safe_cache)

    async def test_strict_keeps_warnings_advisory_and_accepts_early_block(self):
        self.strict()
        self.reply(verdict="flag", score=.01, chunks_scanned=2, total_chunks=2,
                   early_stopped=False, injection_review={"score": .98})
        await self.ui_scan()
        await self.proxy_scan()
        self.assertEqual(self.emitter.await_count, 1)
        self.reply(verdict="block", score=.98, chunks_scanned=1, total_chunks=2, early_stopped=True)
        with self.assertRaisesRegex(ValueError, "Blocked"):
            await self.ui_scan()
        with self.assertRaises(Rejected) as exc:
            await self.proxy_scan()
        self.assertEqual(exc.exception.status_code, 400)

    async def test_strict_bypasses_cached_clearance_and_rejects_lost_coverage(self):
        self.reply(verdict="safe", score=.01)
        await self.ui_scan()
        self.assertTrue(self.filter._safe_cache)
        self.strict()
        self.client.post.side_effect = TimeoutError()
        await self.incomplete()
        self.client.post.side_effect = None
        self.client.post.return_value = SimpleNamespace(status_code=413)
        with self.assertRaisesRegex(ValueError, "scan budget"):
            await self.ui_scan()
        with self.assertRaises(Rejected):
            await self.proxy_scan()
        large = {"messages": [{"role": "tool", "content": "x" * 500000}]}
        with self.assertRaisesRegex(ValueError, "full-coverage"):
            self.filter._collect_segments(large)
        with self.assertRaises(Rejected):
            self.proxy._collect_segments(large)

    async def test_strict_bisection_requires_both_overlapping_retries(self):
        self.strict()
        text = "A" * 1500 + "B" * 1500
        oversized = SimpleNamespace(status_code=413)
        self.reply(verdict="safe", score=.02, chunks_scanned=1, total_chunks=1, early_stopped=False)
        good = self.client.post.return_value
        for ui in (True, False):
            for complete in (True, False):
                self.client.post.reset_mock()
                self.client.post.side_effect = [oversized, good, good if complete else TimeoutError()]
                if ui:
                    scan = self.filter._scan_one(self.client, "local", {}, "web_content", text, .5, .8, None)
                else:
                    scan = self.proxy.streamline_guard_hook._scan_text(self.client, "local", "web_content", text)
                if complete:
                    await scan
                else:
                    with self.assertRaises(ValueError if ui else Rejected):
                        await scan
                calls = [c.kwargs["json"]["content"] for c in self.client.post.await_args_list]
                self.assertEqual(calls, [text, text[:1875], text[1125:]])
                self.assertFalse(self.filter._safe_cache)

    async def test_strict_missing_url_rejects_chat_without_intercepting_other_calls(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            adapter("litellm/guard_callback.py", {"STREAMLINE_GUARD_FAIL_CLOSED": "typo"})
        self.strict()
        self.proxy.GUARD_URL = self.filter.valves.guard_url = ""
        body = {"messages": [{"role": "user", "content": "A report."}]}
        hook = self.proxy.streamline_guard_hook.async_pre_call_hook
        self.assertIs(await hook(None, None, body, "embedding"), body)
        with self.assertRaises(Rejected) as exc:
            await hook(None, None, body, "completion")
        self.assertEqual(exc.exception.status_code, 503)
        with self.assertRaisesRegex(ValueError, "could not complete"):
            await self.filter.inlet(body)
        self.filter.valves.enabled = False
        self.assertIs(await self.filter.inlet(body), body)

    async def test_secondary_flag_warns_both_clients_without_blocking_or_caching(self):
        self.reply(verdict="flag", category="direct_injection", score=.04, injection_review={"score": .97})
        await self.ui_scan()
        await self.ui_scan()
        await self.proxy_scan()
        self.assertEqual(self.client.post.await_count, 3)
        self.assertEqual(self.emitter.await_count, 2)
        for mod in [self.ui, self.proxy]:
            message = mod._log.call_args.args[0]
            self.assertTrue(message.startswith("FLAG "))
            self.assertIn("score=0.0400", message)
            self.assertIn("review=0.9700", message)
            self.assertNotIn("A short report", message)

    async def test_primary_block_is_independent_of_review_metadata(self):
        self.reply(verdict="block", score=.9, injection_review={"score": "invalid"})
        with self.assertRaisesRegex(ValueError, "Blocked"):
            await self.ui_scan()
        with self.assertRaises(Rejected) as error:
            await self.proxy_scan()
        self.assertEqual(error.exception.status_code, 400)

    async def test_wolf_warning_is_visible_without_upgrading_the_block_score(self):
        self.reply(verdict="flag", category="direct_injection", score=.03,
                   injection_review={"score": .42, "wolf": {"score": .93}})
        await self.ui_scan()
        await self.proxy_scan()
        for mod in [self.ui, self.proxy]:
            message = mod._log.call_args.args[0]
            self.assertTrue(message.startswith("FLAG "))
            for term in ["score=0.0300", "review=0.4200", "wolf=0.9300"]:
                self.assertIn(term, message)
        self.assertIn("wolf=0.9300", self.emitter.call_args.args[0]["data"]["description"])
        self.assertFalse(self.filter._safe_cache)

    async def test_open_webui_caches_only_complete_safe_decisions_for_the_same_policy(self):
        self.reply(verdict="safe")
        await self.ui_scan()
        self.reply(score=.01)
        await self.ui_scan()
        self.reply(verdict="safe", score=.01)
        await self.ui_scan()
        await self.ui_scan()
        self.assertEqual(self.client.post.await_count, 3)
        await self.ui_scan(threshold=.5001)
        await self.ui_scan(url="another")
        self.assertEqual(self.client.post.await_count, 5)

    async def test_timeouts_and_invalid_json_still_allow_without_caching(self):
        self.client.post.side_effect = TimeoutError()
        await self.ui_scan()
        await self.proxy_scan()
        self.client.post.side_effect = None
        self.client.post.return_value = SimpleNamespace(status_code=200, content=b"[]", json=list)
        await self.ui_scan()
        await self.proxy_scan()
        self.assertEqual(self.client.post.await_count, 4)
        self.assertFalse(self.filter._safe_cache)
        for mod in [self.ui, self.proxy]:
            self.assertEqual(mod._log.call_count, 2)
