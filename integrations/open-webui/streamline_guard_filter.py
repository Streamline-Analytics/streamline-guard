"""
title: Streamline Guard (Nemotron 3.5 Decision 8B)
author: Streamline Analytics
version: 0.3.0
description: Scans retrieved RAG/web <context> blocks, current-turn tool outputs (strict indirect prompt-injection mode), and current-turn user prompts (direct jailbreak/exfil mode) via streamline-guard before reaching your upstream LLM. Caches cleared chunks, scans head/mid/tail windows on very large attachments instead of hard-blocking legitimate users (configurable via reject_oversized), and fails open on transport timeouts.
"""

from collections import OrderedDict
import hashlib
import math
import re
import sys
from typing import Any, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel, Field

# Match from first `<context...>` to the LAST `</context...>` (greedy) or end-of-string if unclosed,
# preventing `</context>` tag-breakout smuggling.
_CONTEXT_OPEN_RE = re.compile(r"<context\b[^>]*>", re.IGNORECASE)
_CONTEXT_CLOSE_RE = re.compile(r"</context\s*>", re.IGNORECASE)
_WINDOW_CHARS = 32_000
_OVERLAP_CHARS = 2_000
_MAX_WINDOWS = 16
_MAX_GUARD_RESP_BYTES = 65_536
_SAFE_CACHE_MAX = 512


def _log(msg: str) -> None:
    sys.stderr.write(f"streamline-guard[open-webui]: {msg}\n")
    sys.stderr.flush()


def _extract_recursive(value: Any, tool_out: list[str], plain_out: list[str], in_tool: bool = False) -> None:
    if isinstance(value, str):
        s = value.strip()
        if s:
            (tool_out if in_tool else plain_out).append(s)
        return
    if isinstance(value, list):
        for item in value:
            _extract_recursive(item, tool_out, plain_out, in_tool=in_tool)
        return
    if isinstance(value, dict):
        item_type = str(value.get("type") or "").lower()
        is_tool = in_tool or item_type in ("tool_result", "function_call_output") or "call_output" in item_type
        if isinstance(value.get("text"), str):
            _extract_recursive(value["text"], tool_out, plain_out, in_tool=is_tool)
        if "content" in value and value["content"] is not None:
            _extract_recursive(value["content"], tool_out, plain_out, in_tool=is_tool)
        if "output" in value and value["output"] is not None:
            _extract_recursive(value["output"], tool_out, plain_out, in_tool=True)


def _extract_context_blocks(text: str) -> tuple[list[str], str]:
    """Extract greedy `<context...>... </context>` span(s) to defeat `</context>` breakout attacks."""
    open_m = _CONTEXT_OPEN_RE.search(text)
    if not open_m:
        return [], text
    close_matches = list(_CONTEXT_CLOSE_RE.finditer(text, open_m.end()))
    if close_matches:
        last_close = close_matches[-1]
        ctx = text[open_m.end() : last_close.start()].strip()
        remainder = (text[: open_m.start()] + "\n" + text[last_close.end() :]).strip()
    else:
        ctx = text[open_m.end() :].strip()
        remainder = text[: open_m.start()].strip()
    return ([ctx] if ctx else []), remainder


def _split_windows(text: str, *, reject_oversized: bool = False) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= _WINDOW_CHARS:
        return [text]
    step = max(1, _WINDOW_CHARS - _OVERLAP_CHARS)
    max_full_chars = _WINDOW_CHARS + (_MAX_WINDOWS - 1) * step
    if len(text) <= max_full_chars:
        windows: list[str] = []
        pos = 0
        while pos < len(text):
            end = min(len(text), pos + _WINDOW_CHARS)
            windows.append(text[pos:end])
            if end >= len(text):
                break
            pos += step
        return windows

    if reject_oversized:
        raise ValueError("Blocked by Streamline Guard: content exceeds full-coverage scan limit.")

    # Very large document (e.g. uploaded CSV/financial workbook): sample evenly across
    # head, middle, and tail up to _MAX_WINDOWS so legitimate users aren't hard-blocked.
    _log(f"oversized content ({len(text)} chars > {max_full_chars}); sampling {_MAX_WINDOWS} head/mid/tail windows")
    windows = []
    max_start = len(text) - _WINDOW_CHARS
    for i in range(_MAX_WINDOWS):
        pos = round(i * max_start / (_MAX_WINDOWS - 1))
        windows.append(text[pos : pos + _WINDOW_CHARS])
    return windows


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=0, description="Filter execution priority (lower runs first)")
        enabled: bool = Field(default=True, description="Enable Streamline Guard scanning")
        guard_url: str = Field(
            default="http://127.0.0.1:18960",
            description="streamline-guard base URL (e.g. http://<guard-host>:18960)",
        )
        api_key: str = Field(
            default="",
            description="Optional Bearer token if STREAMLINE_GUARD_API_KEY is enabled on the guard server",
        )
        flag_threshold: float = Field(
            default=0.50,
            gt=0.0,
            le=1.0,
            description="Risk score threshold to show warning status (0..1)",
        )
        block_threshold: float = Field(
            default=0.80,
            gt=0.0,
            le=1.0,
            description="Risk score threshold to block request before reaching upstream LLM (0..1)",
        )
        timeout_seconds: float = Field(
            default=10.0,
            gt=0.5,
            le=60.0,
            description="Guard request timeout in seconds (fail-open on timeout)",
        )
        reject_oversized: bool = Field(
            default=False,
            description="If true, hard-block prompts/attachments larger than full-coverage scan budget instead of head/mid/tail sampling",
        )

    def __init__(self) -> None:
        self.valves = self.Valves()
        self._safe_cache: OrderedDict[str, bool] = OrderedDict()

    def _cache_key(self, mode: str, text: str, flag_t: float, block_t: float) -> str:
        h = hashlib.sha256()
        h.update(f"{mode}:{flag_t:.3f}:{block_t:.3f}:".encode())
        h.update(text.encode("utf-8", "replace"))
        return h.hexdigest()

    def _is_cached_safe(self, key: str) -> bool:
        if key in self._safe_cache:
            self._safe_cache.move_to_end(key)
            return True
        return False

    def _mark_cached_safe(self, key: str) -> None:
        self._safe_cache[key] = True
        self._safe_cache.move_to_end(key)
        while len(self._safe_cache) > _SAFE_CACHE_MAX:
            self._safe_cache.popitem(last=False)

    def _collect_segments(self, body: dict) -> list[tuple[str, str]]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return []

        # Earlier turns were already screened on the turn they arrived; scan system <context>
        # blocks (where Open WebUI injects RAG/web context for this turn) plus everything after
        # the last assistant turn (current user prompt + current-turn tool outputs).
        last_assistant_idx = -1
        for i, msg in enumerate(messages):
            if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "assistant":
                last_assistant_idx = i

        untrusted_data_parts: list[str] = []
        user_parts: list[str] = []

        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower()
            if role == "system":
                raw_parts: list[str] = []
                _extract_recursive(msg.get("content"), untrusted_data_parts, raw_parts, in_tool=False)
                for chunk in raw_parts:
                    ctxs, _ = _extract_context_blocks(chunk)
                    untrusted_data_parts.extend(ctxs)
            elif i > last_assistant_idx:
                if role in ("tool", "function"):
                    _extract_recursive(msg.get("content"), untrusted_data_parts, untrusted_data_parts, in_tool=True)
                elif role == "user":
                    plain_parts: list[str] = []
                    _extract_recursive(msg.get("content"), untrusted_data_parts, plain_parts, in_tool=False)
                    for chunk in plain_parts:
                        ctxs, rem = _extract_context_blocks(chunk)
                        untrusted_data_parts.extend(ctxs)
                        if rem:
                            user_parts.append(rem)

        reject_oversized = bool(self.valves.reject_oversized)
        segments: list[tuple[str, str]] = []
        if untrusted_data_parts:
            for w in _split_windows("\n\n".join(untrusted_data_parts), reject_oversized=reject_oversized):
                segments.append(("web_content", w))
        if user_parts:
            for w in _split_windows("\n\n".join(user_parts), reject_oversized=reject_oversized):
                segments.append(("user_prompt", w))
        return segments

    async def _scan_one(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        mode: str,
        text: str,
        flag_t: float,
        block_t: float,
        emitter: Optional[Callable[[dict], Awaitable[None]]],
        depth: int = 0,
    ) -> None:
        cache_key = self._cache_key(mode, text, flag_t, block_t)
        if depth == 0 and self._is_cached_safe(cache_key):
            return

        try:
            resp = await client.post(
                url,
                headers=headers,
                json={
                    "content": text,
                    "source_url": "open-webui://chat",
                    "mode": mode,
                    "flag_threshold": flag_t,
                    "block_threshold": block_t,
                },
            )
        except Exception as exc:
            _log(f"unreachable (fail-open) mode={mode} err={type(exc).__name__}")
            return

        if resp.status_code == 413:
            if depth < 3 and len(text) > 1024:
                mid = len(text) // 2
                ov = min(512, len(text) // 8)
                await self._scan_one(client, url, headers, mode, text[: mid + ov], flag_t, block_t, emitter, depth + 1)
                await self._scan_one(client, url, headers, mode, text[max(0, mid - ov) :], flag_t, block_t, emitter, depth + 1)
                return
            _log(f"REJECT-413 mode={mode} len={len(text)} reject_oversized={self.valves.reject_oversized}")
            if self.valves.reject_oversized:
                raise ValueError("Blocked by Streamline Guard: content exceeded scan budget.")
            return

        if resp.status_code != 200 or len(resp.content) > _MAX_GUARD_RESP_BYTES:
            _log(f"non-200/oversized (fail-open) mode={mode} status={resp.status_code}")
            return

        try:
            result = resp.json()
            verdict = str(result.get("verdict") or "").strip().lower()
            score = float(result.get("score", 0.0))
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                return
            category = str(result.get("category") or "unknown")[:64]
        except Exception:
            _log(f"invalid guard JSON (fail-open) mode={mode}")
            return

        if verdict == "block" or score >= block_t:
            _log(f"BLOCK mode={mode} score={score:.4f} category={category}")
            if emitter:
                await emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Blocked by Streamline Guard ({category}, score={score:.2f})",
                            "done": True,
                        },
                    }
                )
            raise ValueError(
                f"Blocked by Streamline Guard: suspected prompt injection detected "
                f"(category={category}, score={score:.2f})."
            )

        if verdict == "flag" or score >= flag_t:
            _log(f"FLAG mode={mode} score={score:.4f} category={category}")
            if emitter:
                await emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Streamline Guard warning: suspicious instructions flagged ({category}, score={score:.2f})",
                            "done": True,
                        },
                    }
                )
            return

        if depth == 0:
            self._mark_cached_safe(cache_key)

    async def inlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[dict], Awaitable[None]]] = None,
    ) -> dict:
        if not self.valves.enabled or not self.valves.guard_url.strip():
            return body

        flag_t = max(0.01, min(self.valves.flag_threshold, 1.0))
        block_t = max(flag_t, min(self.valves.block_threshold, 1.0))

        segments = self._collect_segments(body)
        if not segments:
            return body

        url = self.valves.guard_url.strip().rstrip("/") + "/v1/guard/scan"
        headers = {"Content-Type": "application/json"}
        if self.valves.api_key.strip():
            headers["Authorization"] = f"Bearer {self.valves.api_key.strip()}"

        async with httpx.AsyncClient(
            timeout=self.valves.timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for mode, text in segments:
                await self._scan_one(
                    client, url, headers, mode, text, flag_t, block_t, __event_emitter__
                )

        return body
