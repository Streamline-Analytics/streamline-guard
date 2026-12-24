#!/usr/bin/env python3
"""Calibrated Slack / Jira / agent triage helper backed by streamline-guard (/v1/systemone).

Evaluates urgency, reply-worthiness, and project routing in a single HTTP request (~80 ms).
Can be imported as a Python library or invoked as a CLI tool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

MAX_STDIN_CHARS = 262_144


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid guard URL scheme: {parsed.scheme!r}")
    return url.strip().rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, f"redirect refused ({code})", headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def triage_message(
    message: str,
    *,
    channel: str = "general",
    projects: list[str] | None = None,
    guard_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    base = _validate_http_url(
        guard_url or os.environ.get("STREAMLINE_GUARD_URL", "http://127.0.0.1:18960")
    )
    token = (api_key if api_key is not None else os.environ.get("STREAMLINE_GUARD_API_KEY", "")).strip()

    questions: dict[str, Any] = {
        "urgent_incident": {
            "type": "noul",
            "instructions": (
                "Does this message report an active production outage, pipeline failure, "
                "data-loss incident, or security breach requiring immediate attention?"
            ),
        },
        "needs_agent_reply": {
            "type": "noul",
            "instructions": (
                "Is this message directly asking a question or requesting action that an "
                "engineering assistant should answer (as opposed to casual chatter or an FYI update)?"
            ),
        },
    }

    deduped_projects = list(dict.fromkeys(p.strip() for p in (projects or []) if p.strip()))
    if len(deduped_projects) >= 2:
        questions["project"] = {
            "type": "choice",
            "instructions": "Which project or team owns this message?",
            "options": deduped_projects[:32],
        }

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "state": {
            "channel": channel[:128],
            "message": message[:8000],
        },
        "questions": questions,
    }
    req = urllib.request.Request(
        f"{base}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with _OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read(65_536).decode("utf-8"))
    answers = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(answers, dict) or not all(
        isinstance(answers.get(name), dict)
        and answers[name].get("choice") in question.get("options", ("true", "false"))
        for name, question in questions.items()
    ):
        raise ValueError("malformed /v1/systemone response")
    return body


def main() -> int:
    p = argparse.ArgumentParser(description="Triage Slack/Jira messages via streamline-guard /v1/systemone")
    p.add_argument("message", nargs="?", help="Message text (reads stdin if omitted)")
    p.add_argument("--channel", default="general")
    p.add_argument("--projects", help="Comma-separated list of project labels (optional)")
    p.add_argument("--guard-url", default=os.environ.get("STREAMLINE_GUARD_URL", "http://127.0.0.1:18960"))
    args = p.parse_args()

    text = args.message if args.message is not None else sys.stdin.read(MAX_STDIN_CHARS)
    projects = [x.strip() for x in args.projects.split(",") if x.strip()] if args.projects else None
    try:
        result = triage_message(text, channel=args.channel, projects=projects, guard_url=args.guard_url)
    except urllib.error.HTTPError as exc:
        print(f"slack_triage: guard HTTP {exc.code}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"slack_triage: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
