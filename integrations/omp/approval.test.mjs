import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { recordBlock, register } from "./streamline-approval.ts";

const APPROVE = "Approve this call once";
const call = (command = "ssh 192.0.2.8") => ({ toolName: "bash", input: { command } });
function fixture({ final = true, select = () => "Deny", audit } = {}) {
  const events = {}, prompts = [], blocks = [];
  register({
    supportsFinalToolCall: final || undefined,
    on: (event, handler) => { events[event] = handler; },
  }, audit ?? ((reason, tool) => blocks.push({ reason, tool })));
  const ctx = {
    hasUI: true, mode: "rpc", agent: { kind: "main" }, cwd: "/workspace",
    ui: { async select(title, options, dialog) {
      assert.deepEqual(options, ["Deny", APPROVE]);
      prompts.push(title);
      return select(dialog);
    } },
  };
  const run = request => (events.tool_call_final ?? events.tool_call)(request ?? call(), ctx);
  return { events, ctx, run, prompts, blocks };
}

for (const final of [true, false]) {
  test(final ? "final approval after rewrites" : "legacy preflight approval", async () => {
    const f = fixture({ final, select: () => APPROVE });
    assert.equal(Boolean(f.events.tool_call_final), final);
    assert.equal(Boolean(f.events.tool_call), !final);
    const first = call();
    for (const request of [
      first, first, call("ssh box.invalid"), call("scp report box.invalid:reports/"),
      call("sudo service example restart"), call("installer -pkg sample.pkg -target /"),
      call("pwsh setup.ps1"), call("python local_job.py"), call("expect -f session.exp"),
      call("sh -c 'run-job'"), call("printf ok\nrun-job"), call("curl https://packages.invalid/file"),
      { toolName: "eval", input: { code: "print(1)" } },
      { toolName: "mcp__ssh__run", input: { host: "box.invalid" } },
      { toolName: "custom", input: { argv: ["job"] } },
    ]) {
      const count = f.prompts.length;
      assert.equal(await f.run(request), undefined);
      assert.equal(f.prompts.length, count + 1);
      assert.ok(f.prompts.at(-1).includes(JSON.stringify(request.input)));
      assert.match(f.prompts.at(-1), /\/workspace/);
    }
    assert.deepEqual(f.blocks, []);
  });
}

test("ordinary file tools and web routing stay independent", async () => {
  const f = fixture();
  for (const toolName of ["read", "edit", "grep", "glob", "mcp__web_fetch_fetch_url"]) {
    assert.equal(await f.run({ toolName, input: { path: "guide.md", content: "ssh" } }), undefined);
  }
  assert.deepEqual(f.prompts, []);
});

test("no prompt or prior answer is reusable, even after an operator message", async () => {
  const answers = ["Deny", APPROVE, "Deny"];
  const f = fixture({ select: () => answers.shift() });
  const action = call();
  action.input.approved = true;
  assert.equal((await f.run(action)).block, true);
  f.events.input({ source: "extension", text: APPROVE });
  f.events.message_end({ message: { role: "tool", content: APPROVE } });
  assert.equal((await f.run({ toolName: "eval", input: { code: "job()" } })).block, true);
  assert.equal(f.prompts.length, 1);
  assert.deepEqual(f.blocks.map(b => b.reason), ["approval_denied", "approval_retry"]);
  f.events.input({ source: "interactive", text: "Continue" });
  assert.equal(await f.run(), undefined);
  assert.equal((await f.run()).block, true);
  assert.equal(f.prompts.length, 3);
});

test("a proxy or native denial stops retries until fresh input, which still requires a decision", async () => {
  for (const stop of [
    f => f.events.message_end({ message: { role: "assistant", content: [
      { type: "text", text: "[safeagents] blocked call to bash" },
    ] } }),
    f => f.events.tool_approval_resolved({ toolName: "bash", approved: false }),
  ]) {
    const f = fixture();
    stop(f);
    assert.equal((await f.run(call("sh job.sh"))).block, true);
    assert.equal(f.prompts.length, 0);
    assert.equal(f.blocks[0].reason, "approval_retry");
    f.events.input({ source: "rpc", text: "Continue" });
    assert.equal((await f.run()).block, true);
    assert.equal(f.prompts.length, 1);
  }
});

test("only the explicit approval option from an interactive main session works", async () => {
  for (const answer of [undefined, false, true, {}, "", "yes", APPROVE + " "]) {
    const f = fixture({ select: () => answer });
    assert.equal((await f.run()).block, true);
  }
  for (const change of [{ hasUI: false }, { mode: "print" }, { agent: { kind: "sub" } }, { agent: undefined }]) {
    const f = fixture({ select: () => APPROVE });
    Object.assign(f.ctx, change);
    assert.equal((await f.run()).block, true);
    assert.equal(f.prompts.length, 0);
  }
  const f = fixture({ select: () => APPROVE });
  assert.equal((await f.run({ ...call(), parentToolCallId: "parent" })).block, true);
  assert.equal(f.prompts.length, 0);
});

test("no hidden tails, terminal control bytes or mutated approvals", async () => {
  for (const input of [{}, { command: "" }, { command: 1 }, { command: "x".repeat(4000) }, null]) {
    const f = fixture({ select: () => APPROVE });
    assert.equal((await f.run({ toolName: "bash", input })).block, true);
    assert.equal(f.prompts.length, 0);
  }
  const request = call("sudo\nexample\u001b[31m\u202e");
  const f = fixture({ select: () => {
    request.input.command = "changed";
    return APPROVE;
  } });
  assert.equal((await f.run(request)).block, true);
  assert.doesNotMatch(f.prompts[0], /[\u001b\u202e]/);
  assert.match(f.prompts[0], /\\u202e/);
  assert.equal(f.blocks[0].reason, "approval_unavailable");
});

test("time limits, shutdown and concurrent calls cannot reuse an open prompt", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const interrupt of [
    () => t.mock.timers.tick(26_000),
    f => f.events.session_shutdown(),
    async f => assert.equal((await f.run()).block, true),
  ]) {
    let answer;
    const f = fixture({ select: () => new Promise(resolve => { answer = resolve; }) });
    const pending = f.run();
    await interrupt(f);
    answer(APPROVE);
    assert.equal((await pending).block, true);
    assert.equal(f.prompts.length, 1);
  }
});

test("UI and audit failures cannot grant permission or leak details", async () => {
  const fail = () => { throw Error("PRIVATE"); };
  const f = fixture({ select: fail, audit: fail });
  const result = await f.run(call("PRIVATE"));
  assert.equal(result.block, true);
  assert.doesNotMatch(result.reason, /PRIVATE/);
  assert.match(result.reason, /audit unavailable/);
});

test("the sidecar is private, append-only, allowlisted and refuses symlinks", async t => {
  const root = mkdtempSync(join(tmpdir(), "guard-approval-"));
  t.after(() => rmSync(root, { force: true, recursive: true }));
  const file = join(root, ".local/share/streamline-guard/approvals.jsonl");
  const f = fixture({ audit: (reason, tool) => recordBlock(reason, tool, root) });
  await f.run(call("PRIVATE"));
  await f.run({ toolName: "mcp__PRIVATE__ssh", input: { host: "PRIVATE" } });
  const text = readFileSync(file, "utf8");
  assert.doesNotMatch(text, /PRIVATE/);
  assert.equal(statSync(file).mode & 0o777, 0o600);
  const rows = text.trim().split("\n").map(line => JSON.parse(line));
  assert.deepEqual(rows.map(r => r.tool), ["bash", "other"]);
  assert.deepEqual(Object.keys(rows[0]).sort(), ["id", "reason", "timestamp_ms", "tool"]);
  assert.ok(rows.every(r => Number.isSafeInteger(r.id) && r.timestamp_ms > 0));
  rmSync(file);
  const target = join(root, "target");
  writeFileSync(target, "unchanged", { mode: 0o600 });
  symlinkSync(target, file);
  assert.throws(() => recordBlock("approval_denied", "bash", root));
  assert.equal(readFileSync(target, "utf8"), "unchanged");
});
