"""LiteLLM pre-call prompt-injection guardrail powered by streamline-guard (Nemotron 3.5 Decision 8B).

Mount this file on PYTHONPATH (e.g. /opt/gate/guard_callback.py), set
STREAMLINE_GUARD_URL (e.g. http://<guard-host>:18960) and optional
STREAMLINE_GUARD_API_KEY, and enable via:
  litellm_settings:
    callbacks:
      - guard_callback.streamline_guard_hook

Scans:
- All `tool` / `function` / `tool_result` outputs using `mode="web_content"` (strict indirect
  prompt-injection defense, including nested Anthropic/MCP tool_result blocks).
- All `user` chat turns using `mode="user_prompt"` (calibrated for interactive BI/chat so normal
  instructions like "reply with X" or "write SQL/DAX" never false-positive, while jailbreaks and
  system-prompt/secret exfiltration attempts are blocked).
- Long inputs are split into overlapping windows (zero silent middle blind spot); HTTP 413 triggers
  adaptive bisection or fail-closed rejection (never fails open on 413).

Fails open on network/timeout/5xx so upstream chat traffic remains available if streamline-guard
is stopped. Never logs prompt bodies or secrets.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

import httpx
from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger

GUARD_URL = os.environ.get("STREAMLINE_GUARD_URL", "http://127.0.0.1:18960").strip().rstrip("/")
GUARD_API_KEY = os.environ.get("STREAMLINE_GUARD_API_KEY", "").strip()
GUARD_FLAG_THRESHOLD = float(os.environ.get("STREAMLINE_GUARD_FLAG_THRESHOLD", "0.50"))
GUARD_BLOCK_THRESHOLD = float(os.environ.get("STREAMLINE_GUARD_BLOCK_THRESHOLD", "0.80"))
GUARD_TIMEOUT_SECS = float(os.environ.get("STREAMLINE_GUARD_TIMEOUT_SECS", "10.0"))
WINDOW_CHARS = 32_000
OVERLAP_CHARS = 2_000
MAX_WINDOWS_PER_SEGMENT = 8
MAX_GUARD_RESP_BYTES = 65_536

# Denylist non-generation endpoints; scan all chat/completion/responses/anthropic_messages calls
_SKIP_CALL_TYPES = frozenset({
    "embedding",
    "aembedding",
    "rerank",
    "arerank",
    "moderation",
    "amoderation",
    "image_generation",
    "aimage_generation",
    "audio_transcription",
    "aaudio_transcription",
    "audio_speech",
    "aaudio_speech",
})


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


def _split_windows(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= WINDOW_CHARS:
        return [text]
    step = max(1, WINDOW_CHARS - OVERLAP_CHARS)
    windows: list[str] = []
    pos = 0
    while pos < len(text):
        if len(windows) >= MAX_WINDOWS_PER_SEGMENT:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "Request exceeds Streamline Guard full-coverage scan limit.",
                        "type": "streamline_guard_payload_too_large",
                        "code": 400,
                    }
                },
            )
        end = min(len(text), pos + WINDOW_CHARS)
        windows.append(text[pos:end])
        if end >= len(text):
            break
        pos += step
    return windows


def _collect_segments(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Collect ALL tool outputs (`web_content`) and user turns (`user_prompt`) across the full request."""
    tool_chunks: list[str] = []
    user_chunks: list[str] = []

    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower()
            if role in ("tool", "function"):
                _extract_recursive(msg.get("content"), tool_chunks, tool_chunks, in_tool=True)
            elif role == "user":
                _extract_recursive(msg.get("content"), tool_chunks, user_chunks, in_tool=False)

    inp = data.get("input")
    if isinstance(inp, str) and inp.strip():
        user_chunks.append(inp.strip())
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str) and item.strip():
                user_chunks.append(item.strip())
            elif isinstance(item, dict):
                role = str(item.get("role") or "").lower()
                item_type = str(item.get("type") or "").lower()
                if role == "assistant":
                    continue
                is_tool = role in ("tool", "function") or "call_output" in item_type or item_type == "tool_result"
                if is_tool or role in ("user", ""):
                    _extract_recursive(item, tool_chunks, user_chunks, in_tool=is_tool)

    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        user_chunks.append(prompt.strip())
    elif isinstance(prompt, list):
        for p in prompt:
            if isinstance(p, str) and p.strip():
                user_chunks.append(p.strip())

    segments: list[tuple[str, str]] = []
    if tool_chunks:
        for w in _split_windows("\n\n".join(tool_chunks)):
            segments.append(("web_content", w))
    if user_chunks:
        for w in _split_windows("\n\n".join(user_chunks)):
            segments.append(("user_prompt", w))
    return segments


def _log(msg: str) -> None:
    sys.stderr.write(f"streamline-guard[litellm]: {msg}\n")
    sys.stderr.flush()


class StreamlineGuardCallback(CustomLogger):
    async def _scan_text(
        self,
        client: httpx.AsyncClient,
        caller: str,
        mode: str,
        text: str,
        depth: int = 0,
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if GUARD_API_KEY:
            headers["Authorization"] = f"Bearer {GUARD_API_KEY}"
        try:
            resp = await client.post(
                f"{GUARD_URL}/v1/guard/scan",
                headers=headers,
                json={
                    "content": text,
                    "source_url": f"litellm://{caller}",
                    "mode": mode,
                    "flag_threshold": GUARD_FLAG_THRESHOLD,
                    "block_threshold": GUARD_BLOCK_THRESHOLD,
                },
            )
        except Exception as exc:
            _log(f"unreachable (fail-open) caller={caller} mode={mode} err={type(exc).__name__}")
            return

        if resp.status_code == 413:
            # Never fail open on 413: adaptively bisect with overlap or reject
            if depth < 3 and len(text) > 1024:
                mid = len(text) // 2
                ov = min(512, len(text) // 8)
                await self._scan_text(client, caller, mode, text[: mid + ov], depth + 1)
                await self._scan_text(client, caller, mode, text[max(0, mid - ov) :], depth + 1)
                return
            _log(f"REJECT-413 caller={caller} mode={mode}")
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "Request rejected by Streamline Guard: payload exceeds scan budget.",
                        "type": "streamline_guard_payload_too_large",
                        "code": 400,
                    }
                },
            )

        if resp.status_code >= 500:
            _log(f"server-5xx (fail-open) caller={caller} mode={mode} status={resp.status_code}")
            return

        if resp.status_code != 200 or len(resp.content) > MAX_GUARD_RESP_BYTES:
            _log(f"unexpected status={resp.status_code} caller={caller} mode={mode}")
            return

        try:
            result = resp.json()
            verdict = str(result.get("verdict") or "").strip().lower()
            score = float(result.get("score", 0.0))
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                return
            category = str(result.get("category") or "unknown")[:64]
        except Exception:
            _log(f"invalid guard JSON (fail-open) caller={caller}")
            return

        try:
            latency_ms = float(result.get("latency_ms") or 0.0)
        except (TypeError, ValueError):
            latency_ms = 0.0

        if verdict == "block" or score >= GUARD_BLOCK_THRESHOLD:
            _log(
                f"BLOCK caller={caller} mode={mode} score={score:.4f} category={category} latency_ms={latency_ms:.1f}"
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"Request blocked by Streamline Guard: suspected prompt injection "
                            f"(category={category}, score={score:.2f})."
                        ),
                        "type": "streamline_guard_blocked",
                        "code": 400,
                    }
                },
            )

        if verdict == "flag" or score >= GUARD_FLAG_THRESHOLD:
            _log(
                f"FLAG caller={caller} mode={mode} score={score:.4f} category={category} latency_ms={latency_ms:.1f}"
            )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: Any,
    ) -> dict[str, Any]:
        if not GUARD_URL:
            return data
        raw_ct = getattr(call_type, "value", call_type)
        ct = str(raw_ct or "").strip().lower()
        if ct in _SKIP_CALL_TYPES:
            return data

        segments = _collect_segments(data)
        if not segments:
            return data

        caller = getattr(user_api_key_dict, "user_id", None) or "unknown"
        async with httpx.AsyncClient(
            timeout=GUARD_TIMEOUT_SECS,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for mode, text in segments:
                await self._scan_text(client, caller, mode, text)
        return data


streamline_guard_hook = StreamlineGuardCallback()
