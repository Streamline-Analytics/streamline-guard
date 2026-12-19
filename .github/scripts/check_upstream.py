#!/usr/bin/env python3
"""Check upstream model & architecture sources for updates and flag changes via GitHub Issues."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

STATE_PATH = Path(".github/upstream-state.json")
ISSUE_LABEL = "upstream-update"
ISSUE_TITLE = "[Upstream Watch] New upstream updates detected"

SOURCES = [
    {
        "id": "hf_nemotron_decision_8b",
        "name": "NVIDIA Nemotron 3.5 Decision 8B (Hugging Face)",
        "kind": "hf_model",
        "repo": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        "impact": "Model weights, config.json, decision.json, or tokenizer.json",
    },
    {
        "id": "sglang_nemotron_decision_py",
        "name": "SGLang — nemotron_decision.py",
        "kind": "gh_file_commit",
        "repo": "sgl-project/sglang",
        "path": "python/sglang/srt/models/nemotron_decision.py",
        "impact": "Decision readout, bidirectional mask, or Blackwell NVFP4/FP8 kernel changes",
    },
    {
        "id": "sglang_ministral3_py",
        "name": "SGLang — ministral3.py",
        "kind": "gh_file_commit",
        "repo": "sgl-project/sglang",
        "path": "python/sglang/srt/models/ministral3.py",
        "impact": "Ministral 3 backbone, YaRN RoPE, or query scaling changes",
    },
    {
        "id": "mistral_common_release",
        "name": "Mistral AI — mistral-common",
        "kind": "gh_release",
        "repo": "mistralai/mistral-common",
        "impact": "Tokenizer, control-token handling, or Tekken spec updates",
    },
    {
        "id": "nemo_automodel_release",
        "name": "NVIDIA NeMo Automodel",
        "kind": "gh_release",
        "repo": "NVIDIA-NeMo/Automodel",
        "impact": "SystemOne serving_prompt.py template & calibration updates",
    },
    {
        "id": "javierbits_lmswitch",
        "name": "Javier (@javierbits) — lmswitch",
        "kind": "gh_repo_commit",
        "repo": "javierbits/lmswitch",
        "impact": "Upstream SystemOne Decision workflows & local serving conventions",
    },
]


def http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> Any:
    headers = {
        "User-Agent": "streamline-guard-upstream-watch/1.0",
        "Accept": "application/vnd.github+json",
    }
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        # Some external GitHub orgs reject another repository's installation GITHUB_TOKEN with 403;
        # fall back to an unauthenticated public GET for read-only upstream checks.
        if e.code == 403 and method == "GET" and "Authorization" in headers:
            anon_headers = {k: v for k, v in headers.items() if k != "Authorization"}
            anon_req = urllib.request.Request(url, headers=anon_headers, method="GET")
            with urllib.request.urlopen(anon_req, timeout=20) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        raise


def fetch_source(src: dict[str, str], gh_token: str | None) -> dict[str, str]:
    kind = src["kind"]
    repo = src["repo"]

    if kind == "hf_model":
        data = http_json(f"https://huggingface.co/api/models/{repo}")
        sha = str(data["sha"])
        return {
            "ref": sha,
            "date": str(data.get("lastModified", "")),
            "summary": f"Model repo updated ({sha[:12]})",
            "url": f"https://huggingface.co/{repo}/commits/main",
        }

    if kind == "gh_file_commit":
        q = urllib.parse.urlencode({"path": src["path"], "per_page": "1"})
        items = http_json(
            f"https://api.github.com/repos/{repo}/commits?{q}",
            token=gh_token,
        )
        if not items:
            raise RuntimeError(f"No commits found for {repo}:{src['path']}")
        c = items[0]
        msg = str(c["commit"]["message"]).splitlines()[0][:120]
        return {
            "ref": str(c["sha"]),
            "date": str(c["commit"]["committer"]["date"]),
            "summary": msg,
            "url": str(c["html_url"]),
        }

    if kind == "gh_repo_commit":
        items = http_json(
            f"https://api.github.com/repos/{repo}/commits?per_page=1",
            token=gh_token,
        )
        if not items:
            raise RuntimeError(f"No commits found for {repo}")
        c = items[0]
        msg = str(c["commit"]["message"]).splitlines()[0][:120]
        return {
            "ref": str(c["sha"]),
            "date": str(c["commit"]["committer"]["date"]),
            "summary": msg,
            "url": str(c["html_url"]),
        }

    if kind == "gh_release":
        rel = http_json(
            f"https://api.github.com/repos/{repo}/releases/latest",
            token=gh_token,
        )
        tag = str(rel["tag_name"])
        title = str(rel.get("name") or tag).splitlines()[0][:120]
        return {
            "ref": tag,
            "date": str(rel.get("published_at", "")),
            "summary": title,
            "url": str(rel["html_url"]),
        }

    raise ValueError(f"Unknown source kind: {kind}")


def clean_md(text: str) -> str:
    # Neutralize markdown table/link characters in untrusted upstream commit titles
    return (
        text.replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("`", "'")
        .strip()
    )


def build_compare_url(src: dict[str, str], old_ref: str, new_ref: str, fallback_url: str) -> str:
    if src["kind"] in ("gh_file_commit", "gh_repo_commit", "gh_release") and old_ref:
        return f"https://github.com/{src['repo']}/compare/{old_ref}...{new_ref}"
    return fallback_url


def ensure_label(repo: str, token: str) -> None:
    try:
        http_json(
            f"https://api.github.com/repos/{repo}/labels",
            method="POST",
            token=token,
            payload={
                "name": ISSUE_LABEL,
                "color": "0e8a16",
                "description": "Automated alert when an upstream model or reference repo updates",
            },
        )
    except urllib.error.HTTPError as e:
        if e.code != 422:  # 422 = label already exists
            raise


def find_open_tracking_issue(repo: str, token: str) -> dict[str, Any] | None:
    q = urllib.parse.urlencode({"state": "open", "labels": ISSUE_LABEL, "per_page": "10"})
    issues = http_json(f"https://api.github.com/repos/{repo}/issues?{q}", token=token)
    for issue in issues:
        if issue.get("title") == ISSUE_TITLE and "pull_request" not in issue:
            return issue
    return None


def main() -> int:
    gh_token = os.environ.get("GITHUB_TOKEN") or None
    repo_slug = os.environ.get("GITHUB_REPOSITORY") or ""
    dry_run = os.environ.get("DRY_RUN", "0") == "1"

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    rows: list[str] = []
    changes: list[dict[str, str]] = []
    errors: list[str] = []

    for src in SOURCES:
        sid = src["id"]
        old_ref = str(state.get(sid, {}).get("ref", ""))
        try:
            latest = fetch_source(src, gh_token)
            new_ref = latest["ref"]
            changed = new_ref != old_ref
            status = "UPDATE AVAILABLE" if changed else "Up to date"
            rows.append(
                f"| {src['name']} | `{old_ref[:12]}` | `{new_ref[:12]}` | {status} |"
            )
            if changed:
                changes.append(
                    {
                        "id": sid,
                        "name": src["name"],
                        "old_ref": old_ref,
                        "new_ref": new_ref,
                        "date": latest["date"],
                        "summary": clean_md(latest["summary"]),
                        "url": latest["url"],
                        "compare_url": build_compare_url(src, old_ref, new_ref, latest["url"]),
                        "impact": src["impact"],
                    }
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"- **{src['name']}**: `{exc}`")
            rows.append(f"| {src['name']} | `{old_ref[:12]}` | `error` | Check failed |")

    summary_lines = [
        "## Upstream Watch Report",
        "",
        "| Source | Tracked Ref | Latest Ref | Status |",
        "|---|---|---|---|",
        *rows,
    ]
    if errors:
        summary_lines.extend(["", "### Errors", *errors])
    summary_md = "\n".join(summary_lines) + "\n"
    print(summary_md)

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(summary_md)

    if not changes:
        print("All tracked upstream sources are up to date.")
        return 1 if errors else 0

    body_lines = [
        "Automated upstream watch detected changes in one or more upstream sources used by `streamline-guard`:",
        "",
        "| Source | Tracked | Latest | Date | Details |",
        "|---|---|---|---|---|",
    ]
    for ch in changes:
        body_lines.append(
            f"| **{ch['name']}** | `{ch['old_ref'][:12]}` | [`{ch['new_ref'][:12]}`]({ch['url']}) "
            f"| {ch['date'][:10]} | {ch['summary']} ([compare]({ch['compare_url']})) |"
        )

    body_lines.extend(
        [
            "",
            "### Review Checklist",
        ]
    )
    for ch in changes:
        body_lines.append(
            f"- [ ] Review **{ch['name']}** (`{ch['new_ref'][:12]}`): {ch['impact']}"
        )
    body_lines.extend(
        [
            "- [ ] Update `.github/upstream-state.json` with verified refs once reviewed.",
            "",
            "<!-- refs:" + ",".join(f"{c['id']}={c['new_ref']}" for c in changes) + " -->",
        ]
    )
    issue_body = "\n".join(body_lines)

    if dry_run or not gh_token or not repo_slug:
        print("\n--- DRY RUN / NO GITHUB_TOKEN: Issue body preview ---\n")
        print(issue_body)
        return 0

    ensure_label(repo_slug, gh_token)
    existing = find_open_tracking_issue(repo_slug, gh_token)
    marker = "<!-- refs:" + ",".join(f"{c['id']}={c['new_ref']}" for c in changes) + " -->"

    if existing:
        existing_body = str(existing.get("body") or "")
        if marker in existing_body:
            print(f"Open issue #{existing['number']} already tracks these exact refs; skipping duplicate update.")
            return 0
        num = existing["number"]
        http_json(
            f"https://api.github.com/repos/{repo_slug}/issues/{num}",
            method="PATCH",
            token=gh_token,
            payload={"body": issue_body},
        )
        http_json(
            f"https://api.github.com/repos/{repo_slug}/issues/{num}/comments",
            method="POST",
            token=gh_token,
            payload={"body": "New upstream refs detected:\n\n" + "\n".join(
                f"- **{c['name']}**: `{c['old_ref'][:12]}` → [`{c['new_ref'][:12]}`]({c['url']}) — {c['summary']}"
                for c in changes
            )},
        )
        print(f"Updated existing tracking issue #{num}.")
    else:
        created = http_json(
            f"https://api.github.com/repos/{repo_slug}/issues",
            method="POST",
            token=gh_token,
            payload={
                "title": ISSUE_TITLE,
                "body": issue_body,
                "labels": [ISSUE_LABEL],
            },
        )
        print(f"Opened new tracking issue #{created['number']}: {created['html_url']}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
