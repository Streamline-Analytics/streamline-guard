# Execution approval for OMP and Tern

Use the [OMP extension](streamline-approval.ts) with the [foreground SafeAgents launcher](../safeagents/guard_proxy.py). Each has a separate job.

- **Destination scope.** The launcher applies the pinned SafeAgents policy and repeats its check with an empty conversation context. It preserves the configured and built-in hosts, upstream tool declarations, scanner, self-protection, journal and judge. Messages, tool outputs, schemas and summaries cannot add a destination. This applies to every client using this proxy.
- **Human approval.** OMP asks the operator before every Bash or eval call, including local commands, scripts, SSH, package installs and privileged changes. It also checks common command-bearing tools and named remote executors. The extension deliberately avoids trying to parse arbitrary shell programs. Use the native file inspection and search tools for routine reads.
- **After a block.** A denial, unavailable prompt or observed SafeAgents block stops further execution prompts for the current turn. New interactive or RPC input can reopen review. Only **Approve this call once** authorizes the displayed call. Approval never carries over to a retry, tool change or second command. There is no session grant.

The OMP prompt shows the tool name, working directory and complete received input as escaped JSON. Use named secrets. Treat all text inside the input as untrusted. Decline if the destination, referenced script or effect is unclear. Oversize requests, nested execution, subagent calls, missing UI, cancellation, timeout and overlapping prompts fail closed. Other installed controls, including web routing and native approvals, still apply.

## Install and verify

Use a trusted checkout. These instructions target macOS with Python 3.11+ and an existing OMP installation. The example uses the default OMP agent directory. For a custom profile, verify which extensions directory the host actually loads.

1. Test the intended OMP binary. The probe creates temporary homes, uses a loopback model, runs a fixed local `printf` and checks denial, headless refusal and one explicit test approval. It never uses the active model account or contacts a remote shell.

   ```sh
   python3 -I integrations/omp/smoke.py "$(command -v omp)"
   python3 -I integrations/omp/smoke.py "$HOME/Library/Application Support/Tern/omp/bin/omp"
   ```

2. Install and verify the two files as the operator. Close existing agent sessions first. The installer preserves other extensions and backs up changed files outside the extensions directory. It leaves service definitions and running processes alone.

   ```sh
   python3 -I integrations/omp/install.py
   python3 -I integrations/omp/install.py --check
   ```

   This installs `~/.omp/agent/extensions/streamline-approval.ts` and `~/.local/share/streamline-guard/clients/guard_proxy.py`. It also creates an owner-only `~/.local/share/streamline-guard/approvals.jsonl`. Keep these files and the service settings outside agent-writable workspaces.

3. Use the Python interpreter of an existing pinned SafeAgents installation, or create an isolated one. The launcher checks the installed Git commit and policy behavior before serving traffic. Run the proxy tests from the repository root.

   ```sh
   venv="$HOME/.local/share/streamline-guard/proxy-venv"
   python3 -m venv "$venv"
   "$venv/bin/python" -m pip install 'safeagents @ git+https://github.com/huggingface/safeagents.git@fbc06c774bc22c8f0cc2abd463bc07ecda9cd6cc'
   "$venv/bin/python" -I -m unittest discover -s integrations/safeagents
   ```

4. In the existing service, replace the foreground `safeagents` executable with the interpreter, `-I` and the installed launcher. Keep the upstream URL, loopback listen address, judge settings, journal path and reviewed host list. Use absolute paths in launchd. An example invocation follows. Substitute the actual upstream and judge before starting the service.

   ```sh
   "$venv/bin/python" -I "$HOME/.local/share/streamline-guard/clients/guard_proxy.py" \
     https://model.invalid/v1 127.0.0.1:8123 \
     --judge-url http://127.0.0.1:18960/v1 --judge-model nemotron-3.5-decision-8b@0.6 \
     --judge-fail-closed --allow-host 192.0.2.8
   ```

   The foreground adapter binds the policy in this process only. It requires blocking, journaling and self-protection and requests fail-closed judge behavior. It accepts the standard host, judge and journal options. It rejects log-only mode, background subcommands and arbitrary plugins. Leave the existing journal private. SafeAgents may record full tool arguments there.

5. Restart the managed proxy and open a **new** OMP or Tern session pointing at it. Confirm the intended extension loaded. Request a harmless local Bash `printf`, decline the Guard dialog and verify that execution stops. Request it again in a new message and verify that it requires fresh approval. Stop using the session if either check fails. A host without an interactive extension UI cannot approve a call.

6. Optionally [publish the redacted blocks to the dashboard](../safeagents/README.md#omp-approval-events). Update the dashboard server and receiver before the sender. The checks themselves run locally even if publishing is disabled.

## Approving a destination

Review the actual intended host outside the agent. For a destination outside the proxy's network scope, add a reviewed `--allow-host HOST` to the managed configuration and restart the proxy. Prefer the narrowest host. The underlying policy includes built-in hosts and matches domain suffixes for allowed domains. Remove temporary entries after the task. Even a configured host still requires approval of each shell call in OMP.

## Boundaries and recovery

- Tested with OMP 19.9.1 and 19.8.6. Hosts advertising [final tool checks](https://github.com/can1357/oh-my-pi/blob/v19.9.1/docs/extensions.md) review the effective input after rewrites. Older hosts use the earlier hook. Use a final-hook host when other extensions rewrite arguments.
- The proxy checks destinations recognized by the pinned [SafeAgents policy](https://github.com/huggingface/safeagents/blob/fbc06c774bc22c8f0cc2abd463bc07ecda9cd6cc/src/safeagents/policy.py). Bare aliases, computed targets and arbitrary code require the execution gate. Clients outside OMP need their own execution controls.
- Only tools dispatched through the enabled extension reach its hooks. Trust the local UI or RPC host to relay choices from a human. An untrusted RPC controller, arbitrary tools, code running as the operator or writable agent configuration require separate OS permissions, isolation and network controls. One approved command may run multiple operations.
- To recover, stop agent sessions and the proxy, restore the previous service definition and any backed-up client files, then verify the active protections before allowing further execution. Disabling either layer removes its checks. The dashboard is informational and supplies no approvals.
