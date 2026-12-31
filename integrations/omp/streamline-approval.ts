// Standalone OMP extension. Keep this file independent of the project being reviewed.
import { randomInt } from "node:crypto";
import { closeSync, constants, fstatSync, lstatSync, mkdirSync, openSync, writeSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

type Call = { toolName: string; input: Record<string, unknown>; parentToolCallId?: string; masked?: boolean };
type Context = {
  hasUI: boolean;
  mode: string;
  agent: { kind: string };
  cwd: string;
  ui: {
    select(title: string, options: string[], dialog: { signal: AbortSignal; timeout: number }): Promise<string | undefined>;
  };
};
type Reason = "approval_denied" | "approval_unavailable" | "approval_retry";
type Tool = "bash" | "eval" | "other";
type Audit = (reason: Reason, tool: Tool) => void;

const ALLOW = "Approve this call once";
const WAIT_MS = 25_000;
const BLOCK = "Streamline Guard blocked execution. Stop and ask the operator. Do not retry through another tool.";
const EXECUTOR = /(?:^|[._-])(?:bash|sh|zsh|shell|terminal|pty|exec|execute|command|eval|python3?|node|javascript|powershell|pwsh|ssh|scp|sftp|rsync|remote|sudo|install|restart|computer|debug)(?:[._-]|$)/i;

// Gate executable inputs without trying to interpret shell syntax. Local file
// inspection, edits and the existing web guard retain their own policies.
function executionTool(name: string, input: Call["input"]): Tool | undefined {
  if (name === "bash" || name === "eval") return name;
  const normalized = name.replace(/([a-z])([A-Z])/g, "$1_$2");
  if (EXECUTOR.test(normalized) || ["command", "commands", "cmd", "argv", "script"].some(k => Object.hasOwn(input ?? {}, k))) {
    return "other";
  }
}

export function recordBlock(reason: Reason, tool: Tool, home = homedir()) {
  const dir = join(home, ".local", "share", "streamline-guard");
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const owner = process.geteuid!();
  const root = lstatSync(dir);
  if (!root.isDirectory() || root.uid !== owner || (root.mode & 0o022)) throw Error("Unsafe audit directory");
  const flags = constants.O_WRONLY | constants.O_APPEND | constants.O_CREAT | constants.O_NOFOLLOW | constants.O_NONBLOCK;
  const fd = openSync(join(dir, "approvals.jsonl"), flags, 0o600);
  try {
    const file = fstatSync(fd);
    if (!file.isFile() || file.uid !== owner || file.nlink !== 1 || (file.mode & 0o077)) throw Error("Unsafe audit file");
    // Separate, redacted local feed. Never include tool IDs, paths, commands or UI text.
    const row = { id: randomInt(2 ** 40, 2 ** 47), timestamp_ms: Date.now(), reason, tool };
    const bytes = Buffer.from(JSON.stringify(row) + "\n");
    if (writeSync(fd, bytes) !== bytes.length) throw Error("Incomplete audit write");
  } finally {
    closeSync(fd);
  }
}

function describe(call: Call, ctx: Context) {
  if (!call.input || typeof call.input !== "object" || Array.isArray(call.input) || !ctx.cwd) return;
  if (call.toolName === "bash" && (typeof call.input.command !== "string" || !call.input.command.trim())) return;
  // Render the entire effective call as data. Escape terminal controls, bidi
  // characters and newlines. Refuse overlong requests instead of hiding a tail.
  const text = JSON.stringify({ tool: call.toolName, cwd: ctx.cwd, input: call.input, masked: call.masked })
    .replace(/[^\x20-\x7e]/g, c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  return text.length <= 3200 ? text : undefined;
}

export function register(pi: any, audit: Audit = recordBlock) {
  let stopped = false;
  let pending: AbortController | undefined;

  function stop() {
    stopped = true;
    pending?.abort();
  }

  function deny(reason: Reason, tool: Tool) {
    stop();
    try {
      audit(reason, tool);
    } catch {
      return { block: true, reason: BLOCK + " Local audit unavailable." };
    }
    return { block: true, reason: BLOCK };
  }

  // A new operator input only reopens the prompt. No message, tool output,
  // earlier approval, model decision or native "always allow" can supply a yes.
  pi.on("input", (event: { source: string }) => {
    if (event.source === "interactive" || event.source === "rpc") {
      pending?.abort();
      stopped = false;
    }
  });
  pi.on("session_shutdown", stop);
  pi.on("tool_approval_resolved", (event: { approved: boolean; toolName: string }) => {
    if (event.approved === false && executionTool(event.toolName, {})) stop();
  });
  pi.on("message_end", ({ message }: { message: { role: string; content: unknown } }) => {
    if (message.role !== "assistant") return;
    const blocks = Array.isArray(message.content) ? message.content : [message.content];
    for (const block of blocks) {
      const text = typeof block === "string" ? block : block?.type === "text" && block.text;
      if (typeof text === "string" && text.includes("[safeagents] blocked call to")) stop();
    }
  });

  // The final hook sees rewrites and runs after native approvals. Older OMP
  // releases expose only preflight. Register exactly once, with no grant cache.
  pi.on(pi.supportsFinalToolCall === true ? "tool_call_final" : "tool_call", async (call: Call, ctx: Context) => {
    const tool = executionTool(call.toolName, call.input);
    if (!tool) return;
    if (stopped || pending) return deny("approval_retry", tool);
    if (ctx.hasUI !== true || !["tui", "rpc"].includes(ctx.mode) || ctx.agent?.kind !== "main" || call.parentToolCallId) {
      return deny("approval_unavailable", tool);
    }

    const prompt = new AbortController();
    pending = prompt;
    const timer = setTimeout(() => prompt.abort(), WAIT_MS);
    try {
      const action = describe(call, ctx);
      if (!action) return deny("approval_unavailable", tool);
      const title = "Streamline Guard • Review the entire command, destination and privileges.\n"
        + "Deny if anything is hidden, dynamic or unexpected. Untrusted tool input follows.\n" + action;
      const answer = await Promise.race([
        new Promise<undefined>(resolve => prompt.signal.addEventListener("abort", () => resolve(undefined), { once: true })),
        ctx.ui.select(title, ["Deny", ALLOW], { timeout: WAIT_MS, signal: prompt.signal }),
      ]);
      if (prompt.signal.aborted || stopped || action !== describe(call, ctx)) return deny("approval_unavailable", tool);
      if (answer !== ALLOW) return deny("approval_denied", tool);
    } catch {
      return deny("approval_unavailable", tool);
    } finally {
      clearTimeout(timer);
      pending = undefined;
    }
  });
}

export default function streamlineApproval(pi: any) {
  register(pi);
}
