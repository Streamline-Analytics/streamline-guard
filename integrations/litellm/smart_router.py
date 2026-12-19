"""LiteLLM calibrated smart-router callback backed by streamline-guard (/v1/systemone).

Routes incoming chat turns on a configured alias (default: "auto") in ~40 ms:
  - Simple factual lookups / formatting / short translations -> SMART_ROUTER_FAST_MODEL
  - Coding, multi-step analysis, architecture, or tool-heavy work -> SMART_ROUTER_HEAVY_MODEL

Only activates when SMART_ROUTER_FAST_MODEL and SMART_ROUTER_HEAVY_MODEL are both set.
Fails safely to SMART_ROUTER_HEAVY_MODEL (or the caller's requested model) on any error.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

logger = logging.getLogger("streamline_guard.smart_router")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, f"redirect refused ({code})", headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

GUARD_URL = os.environ.get("STREAMLINE_GUARD_URL", "").strip().rstrip("/")
GUARD_API_KEY = os.environ.get("STREAMLINE_GUARD_API_KEY", "").strip()
ROUTER_ALIAS = os.environ.get("SMART_ROUTER_ALIAS", "auto").strip()
FAST_MODEL = os.environ.get("SMART_ROUTER_FAST_MODEL", "").strip()
HEAVY_MODEL = os.environ.get("SMART_ROUTER_HEAVY_MODEL", "").strip()
FAST_CONFIDENCE_THRESHOLD = float(os.environ.get("SMART_ROUTER_FAST_THRESHOLD", "0.85"))
ROUTER_TIMEOUT = float(os.environ.get("SMART_ROUTER_TIMEOUT", "2.0"))


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported guard URL scheme: {parsed.scheme!r}")
    return url.rstrip("/")


def _has_non_text_content(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if "image_url" in part or "input_audio" in part or "file" in part:
                    return True
                ptype = str(part.get("type") or "").strip().lower()
                if ptype and ptype not in ("text", "input_text"):
                    return True
    return False


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role") or "").lower() != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict) and p.get("type") in ("text", "input_text")
            ]
            joined = "\n".join(x for x in parts if x).strip()
            if joined:
                return joined
    return ""


def _classify_prompt(prompt_text: str) -> tuple[str, float]:
    headers = {"Content-Type": "application/json"}
    if GUARD_API_KEY:
        headers["Authorization"] = f"Bearer {GUARD_API_KEY}"

    payload = {
        "state": {"user_prompt": prompt_text[:2000]},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": (
                    "Should this user request be handled by a lightweight fast model "
                    "(simple lookup, brief rewording, basic Q&A) or a heavy reasoning model "
                    "(coding, debugging, SQL/DAX authoring, multi-step analysis, architecture)?"
                ),
                "options": [
                    {
                        "label": "fast",
                        "meaning": "Simple factual lookup, short formatting, grammar fix, or trivial Q&A.",
                    },
                    {
                        "label": "heavy",
                        "meaning": "Code generation, debugging, SQL/DAX, complex reasoning, planning, or long synthesis.",
                    },
                ],
            }
        },
    }
    base = _validate_http_url(GUARD_URL)
    req = urllib.request.Request(
        f"{base}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with _OPENER.open(req, timeout=ROUTER_TIMEOUT) as resp:
        body = json.loads(resp.read(32_768).decode("utf-8"))

    answers = body.get("answers") if isinstance(body, dict) else None
    res = answers.get("route") if isinstance(answers, dict) else None
    if not isinstance(res, dict):
        return "heavy", 0.0
    choice = str(res.get("choice") or "heavy").strip().lower()
    conf = float(res.get("confidence", 0.0))
    if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        return "heavy", 0.0
    return choice, conf


class StreamlineSmartRouter(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data: dict, call_type):
        if not GUARD_URL or not FAST_MODEL or not HEAVY_MODEL:
            return data
        if str(data.get("model") or "").strip() != ROUTER_ALIAS:
            return data

        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            data["model"] = HEAVY_MODEL
            return data

        # Multi-turn tool chains or multimodal/image inputs always stay on the heavy model
        if data.get("tools") or len(messages) > 6 or _has_non_text_content(messages):
            data["model"] = HEAVY_MODEL
            return data

        user_text = _extract_last_user_text(messages)
        if not user_text or len(user_text) > 1500:
            data["model"] = HEAVY_MODEL
            return data

        try:
            choice, conf = await asyncio.to_thread(_classify_prompt, user_text)
            if choice == "fast" and conf >= FAST_CONFIDENCE_THRESHOLD:
                data["model"] = FAST_MODEL
                logger.info("smart_router: routed to %s (p_fast=%.4f)", FAST_MODEL, conf)
            else:
                data["model"] = HEAVY_MODEL
                logger.info("smart_router: routed to %s (choice=%s, conf=%.4f)", HEAVY_MODEL, choice, conf)
        except Exception as exc:  # noqa: BLE001
            logger.warning("smart_router: fallback to %s (%s)", HEAVY_MODEL, type(exc).__name__)
            data["model"] = HEAVY_MODEL

        return data


smart_router_hook = StreamlineSmartRouter()
