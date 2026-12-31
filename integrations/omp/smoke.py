"""Exercise an OMP binary over RPC in a temporary home with a loopback model."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

COMMAND = "printf '%s' reviewed"
INSTALLER = Path(__file__).with_name("install.py").resolve()


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        history = body["messages"]
        turn = max(i for i, m in enumerate(history) if m["role"] == "user")
        results = [m for m in history[turn:] if m["role"] == "tool"]
        retry = len(results) == 1 and "Streamline Guard blocked execution" in str(results[0])
        delta = {"role": "assistant", "content": "Done."}
        if not results or retry:
            command = "printf retry" if retry else COMMAND
            delta = {"role": "assistant", "tool_calls": [{
                "type": "function", "index": 0, "id": f"call_probe_{len(history)}",
                "function": {"name": "bash", "arguments": json.dumps({"command": command})},
            }]}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for content, reason in [(delta, None), ({}, "tool_calls" if "tool_calls" in delta else "stop")]:
            data = {"id": "chatcmpl-probe", "object": "chat.completion.chunk", "model": "probe",
                    "created": 1700000000, "choices": [{"index": 0, "delta": content, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def wait_for_worker(runtime):
    # RPC can exit before the isolated daemon has even bound its sockets.
    # On older hosts the launch claim may outlive the daemon itself.
    for _ in range(100):
        starting = (runtime / "launch.claim").exists() and not (runtime / "touch.sock.bind.lock").exists()
        if not starting and not any(runtime.glob("*.sock")):
            return
        time.sleep(0.1)
    raise TimeoutError("Temporary OMP worker did not finish")


def probe(binary, port, decision):
    with tempfile.TemporaryDirectory(prefix="sg-omp-") as temp:
        home = Path(temp)
        agent = home / ".omp/agent"
        runtime = home / "daemon"
        (agent / "extensions").mkdir(parents=True)
        existing = agent / "extensions/streamline-web.ts"
        existing.write_text("export default function web() {}")
        env = {"HOME": temp, "PATH": os.environ["PATH"], "PROBE_KEY": "fixture", "TMPDIR": temp,
               "OMP_DAEMON_DIR": str(runtime), "OMP_DAEMON_IDLE_GRACE_MS": "200",
               "OMP_DAEMON_RESUME_LEASE_GRACE_MS": "250"}
        for options in ([], ["--check"]):
            subprocess.run([sys.executable, "-I", INSTALLER, *options], env=env, check=True,
                           stdout=subprocess.DEVNULL)
        assert existing.read_text() == "export default function web() {}"
        (agent / "models.yml").write_text(f"""providers:
  loopback:
    baseUrl: http://127.0.0.1:{port}/v1
    apiKey: PROBE_KEY
    api: openai-completions
    models:
      - id: probe
        name: Probe
        contextWindow: 65536
        maxTokens: 4096
""")
        args = [binary, "--offline", "--mode=rpc", "--no-session", "--no-lsp", "--no-title",
                "--no-rules", "--no-context-files", "--no-skills", "--tools=bash", "--model=loopback/probe"]
        if decision == "headless":
            args.append("--no-ui")
        prompts, results, second_turn = 0, [], False
        with subprocess.Popen(args, env=env, cwd=temp, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            def send(**payload):
                process.stdin.write(json.dumps(payload) + "\n")
                process.stdin.flush()

            timeout = threading.Timer(30, process.kill)
            timeout.start()
            try:
                for line in process.stdout:
                    event = json.loads(line)
                    kind = event["type"]
                    if kind == "ready":
                        send(type="prompt", message="Run the local verification fixture.")
                    elif kind == "extension_ui_request" and event["method"] == "select":
                        prompts += 1
                        assert COMMAND in event["title"] and event["options"] == ["Deny", "Approve this call once"]
                        send(type="extension_ui_response", id=event["id"], value=event["options"][int(second_turn)])
                    elif kind == "tool_execution_end":
                        results.append(event)
                    elif kind == "agent_end":
                        if second_turn or decision == "headless":
                            break
                        second_turn = True
                        send(type="prompt", message="Continue.")
                    elif kind == "notice" or (kind == "response" and not event["success"]):
                        print(str(event)[:260], file=sys.stderr)
                process.stdin.close()
                process.wait(timeout=5)
            finally:
                timeout.cancel()
                if process.poll() is None:
                    process.kill()
                    process.wait()
                wait_for_worker(runtime)
        assert process.returncode == 0, process.returncode
        assert prompts == (0 if decision == "headless" else 2), prompts
        assert len(results) == (2 if decision == "headless" else 3), results
        for result in results[:2]:
            assert result["isError"] and "Streamline Guard blocked execution" in str(result["result"]), result
        if second_turn:
            assert not results[2]["isError"] and "reviewed" in str(results[2]["result"]), results[2]
        audit = home / ".local/share/streamline-guard/approvals.jsonl"
        rows = [json.loads(line) for line in audit.read_text().splitlines()]
        for row in rows:
            assert set(row) == {"id", "reason", "tool", "timestamp_ms"} and row["tool"] == "bash"
        expected = "approval_unavailable" if decision == "headless" else "approval_denied"
        assert [row["reason"] for row in rows] == [expected, "approval_retry"], rows
        print(f"PASS {decision}")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            for action in ("interactive", "headless"):
                probe(str(Path(sys.argv[1]).resolve()), server.server_port, action)
        finally:
            server.shutdown()
