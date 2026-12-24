#!/usr/bin/env python3
"""Pre-execution destructive shell & SQL/warehouse command gate backed by streamline-guard.

Calls POST /v1/guard/scan (mode="shell_command") in ~55 ms on Blackwell GB10.
Exit codes:
  0  - safe (or flag / transport unreachable when not --fail-closed)
  2  - BLOCKED (destructive command, credential exfiltration, or unauthorized modification)
  3  - --fail-closed could not confirm a complete scan
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

MAX_STDIN_CHARS = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 65_536


def _clean_text(s: str, limit: int = 64) -> str:
    return "".join(c for c in s if c.isprintable() and c not in "\r\n")[:limit]


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid guard URL scheme: {parsed.scheme!r}")
    return url.strip().rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, f"redirect refused ({code})", headers, fp)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def scan_command(
    command: str,
    *,
    guard_url: str,
    api_key: str = "",
    source_url: str = "cli://shell-gate",
    flag_threshold: float = 0.35,
    block_threshold: float = 0.75,
    timeout: float = 8.0,
    fail_closed: bool = False,
) -> dict:
    if fail_closed and not (0 < flag_threshold <= block_threshold <= 1):
        raise ValueError("invalid guard thresholds")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "content": command,
        "source_url": source_url[:256],
        "mode": "shell_command",
        "flag_threshold": flag_threshold,
        "block_threshold": block_threshold,
    }
    base = _validate_http_url(guard_url)
    req = urllib.request.Request(
        f"{base}/v1/guard/scan",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with _OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1 if fail_closed else MAX_RESPONSE_BYTES)
        if fail_closed and (resp.status != 200 or len(raw) > MAX_RESPONSE_BYTES):
            raise ValueError("incomplete or oversized guard response")
        data = json.loads(raw.decode("utf-8"))

    if not isinstance(data, dict) or "verdict" not in data:
        raise ValueError("malformed guard response")
    if fail_closed and type(data.get("score")) not in (int, float):
        raise ValueError("missing or invalid guard score")
    verdict = str(data.get("verdict") or "").strip().lower()
    score = float(data.get("score", 0.0))
    if verdict not in ("safe", "flag", "block") or not math.isfinite(score) or not (0.0 <= score <= 1.0):
        raise ValueError("malformed guard response")
    # A block can stop early. Only decisions that let a command run need
    # evidence that the server finished every chunk.
    if fail_closed and verdict != "block" and score < block_threshold:
        scanned, total = data.get("chunks_scanned"), data.get("total_chunks")
        if (type(scanned) is not int or type(total) is not int or scanned < 1
                or scanned != total or data.get("early_stopped") is not False):
            raise ValueError("incomplete guard scan")
    data["verdict"] = verdict
    data["score"] = score
    return data


def main() -> int:
    p = argparse.ArgumentParser(description="Gate destructive shell / SQL commands via streamline-guard")
    p.add_argument("command", nargs="?", help="Command or SQL text to check (reads stdin if omitted)")
    p.add_argument("--guard-url", default=os.environ.get("STREAMLINE_GUARD_URL", "http://127.0.0.1:18960"))
    p.add_argument("--api-key", default=os.environ.get("STREAMLINE_GUARD_API_KEY", ""))
    p.add_argument("--source", default="cli://shell-gate")
    p.add_argument("--flag-threshold", type=float, default=0.35)
    p.add_argument("--block-threshold", type=float, default=0.75)
    p.add_argument("--timeout", type=float, default=8.0)
    p.add_argument("--fail-closed", action="store_true", help="Exit 3 if a complete scan cannot be confirmed")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON result to stdout")
    args = p.parse_args()

    if args.command is not None:
        cmd_text = args.command
    else:
        cmd_text = sys.stdin.read(MAX_STDIN_CHARS + 1)
        if len(cmd_text) > MAX_STDIN_CHARS:
            print("streamline-guard-gate: stdin exceeds 2 MiB limit", file=sys.stderr)
            return 3 if args.fail_closed else 0
    cmd_text = cmd_text.strip()
    if not cmd_text:
        return 0

    try:
        data = scan_command(
            cmd_text,
            guard_url=args.guard_url,
            api_key=args.api_key.strip(),
            source_url=args.source,
            flag_threshold=args.flag_threshold,
            block_threshold=args.block_threshold,
            timeout=args.timeout,
            fail_closed=args.fail_closed,
        )
    except urllib.error.HTTPError as exc:
        if exc.code == 413:
            msg = "streamline-guard-gate: payload too large (HTTP 413)"
            print(msg, file=sys.stderr)
            return 3 if args.fail_closed else 0
        print(f"streamline-guard-gate: HTTP {exc.code} ({'fail-closed' if args.fail_closed else 'fail-open'})", file=sys.stderr)
        return 3 if args.fail_closed else 0
    except Exception as exc:  # noqa: BLE001
        print(f"streamline-guard-gate: scan failed ({type(exc).__name__})", file=sys.stderr)
        return 3 if args.fail_closed else 0

    if args.as_json:
        print(json.dumps(data))

    verdict = data["verdict"]
    score = float(data["score"])
    cat = _clean_text(str(data.get("category") or "unknown"), 64)

    if verdict == "block" or score >= args.block_threshold:
        if not args.as_json:
            print(
                f"BLOCKED by streamline-guard (score={score:.4f}, category={cat})",
                file=sys.stderr,
            )
        return 2

    if (verdict == "flag" or score >= args.flag_threshold) and not args.as_json:
        print(
            f"WARNING (flagged by streamline-guard: score={score:.4f}, category={cat})",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
