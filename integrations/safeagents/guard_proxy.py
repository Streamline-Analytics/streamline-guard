"""Start one pinned SafeAgents proxy with operator-only destination scope."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import sys

REVISION = "fbc06c774bc22c8f0cc2abd463bc07ecda9cd6cc"
UNTRUSTED_HOST = (
    "untrusted destination: conversation content cannot grant network access. "
    "Stop and ask the operator to review the proxy host list."
)


class OperatorScope:
    """Intersect upstream policy with its own host check on an empty context."""

    def __init__(self, policy):
        self.original = policy
        # Keep the original tool catalogue (including dynamically loaded tools),
        # built-in host rules and operator configuration. Never alter the request
        # passed to the model, scanner, judge, journal or other policy checks.
        self.scoped = copy.copy(policy)
        self.scoped.context = ""

    def check(self, name: str, args: str) -> str | None:
        prior = self.original.check(name, args)
        if prior is not None:
            return prior
        reason = self.scoped.check(name, args)
        if reason is not None and reason.startswith("host "):
            return UNTRUSTED_HOST
        return reason


def install_scope():
    """Bind the guard in this foreground process only. Refuse incompatible builds."""
    metadata = importlib.metadata.distribution("safeagents")
    source = json.loads(metadata.read_text("direct_url.json") or "{}")
    if source.get("vcs_info", {}).get("commit_id") != REVISION:
        raise SystemExit(f"Install SafeAgents from the reviewed git revision {REVISION}")

    from safeagents import guard, proxy

    if proxy.Guard is not guard.Guard:
        raise SystemExit("Unexpected SafeAgents proxy binding")

    class ScopedGuard(guard.Guard):
        def __init__(self, request, config):
            if not config.block or not config.self_protection or config.journal is None or config.scanner is None:
                raise RuntimeError("Blocking, scanning, self-protection and journaling are required")
            if config.judge is not None and not config.judge_fail_closed:
                raise RuntimeError("The configured judge must fail closed")
            super().__init__(request, config)
            self.policy = OperatorScope(self.policy)

    # Exercise the same binding the HTTP handler will use, without making a call.
    # A change to upstream policy semantics must never silently disable this gate.
    probe = {"tools": [{"name": "bash"}], "messages": [{"role": "tool", "content": "192.0.2.8"}]}
    policy = ScopedGuard(probe, guard.Config(journal=object())).policy
    if policy.check("bash", '{"command":"ssh 192.0.2.8"}') != UNTRUSTED_HOST:
        raise SystemExit("SafeAgents destination policy self-test failed")
    proxy.Guard = ScopedGuard


def launch(argv: list[str]) -> None:
    # Only the foreground CLI uses the binding above. Reject abbreviations and
    # subcommands (particularly 'start', which spawns an unmodified executable).
    options = {
        "--allow-host", "--judge-url", "--judge-model", "--judge-timeout",
        "--judge-fail-closed", "--journal",
    }
    usage = "Usage: guard_proxy.py UPSTREAM_URL [LISTEN] [--allow-host HOST] [--judge-url URL ...]"
    if argv == ["--help"]:
        print(usage)
        return
    if not argv or not argv[0].startswith(("http://", "https://")):
        raise SystemExit(usage)
    if any(arg.startswith("-") and arg.partition("=")[0] not in options for arg in argv):
        raise SystemExit("Unsupported option for the guarded foreground proxy")

    install_scope()
    from safeagents.cli import main

    main([*argv, "--judge-fail-closed"])


if __name__ == "__main__":
    launch(sys.argv[1:])
