# Subscription runtimes

Three model prefixes route through an installed official subscription CLI instead of an API key (no Python or Node SDK needed; never starts interactive login during conversion):

| Prefix | Required Runtime | Auth Commands | Auto-Pool Default |
|---|---|---|---|
| `copilot/MODEL` | GitHub Copilot CLI `>= 1.0.90-2` (protocol 3, `npm install -g @github/copilot@1.0.90-2`) | `markitai auth copilot status\|login` | `copilot/auto` |
| `claude-agent/MODEL` | Claude Code CLI `>= 2.1.284` (`npm install -g @anthropic-ai/claude-code@2.1.284`) | `markitai auth claude status\|login` | `claude-agent/haiku` |
| `chatgpt/MODEL` | Codex CLI `>= 0.159.0` (`npm install -g @openai/codex@0.159.0`; [ChatGPT](subscription-chatgpt.md)) | `markitai auth chatgpt status\|login` | Lightest Codex model (e.g. `gpt-6-luna`) |

Run `markitai auth` alone to inspect all three. Newer CLI releases run with a one-time warning (all protocol messages remain validated); older releases or wrong protocols fail before sending requests. API-key settings (`api_key`, `api_base`, `max_tokens`, `reasoning_effort`) are rejected on subscription routes.

## Copilot and Claude rules

- **Auth & login:** `status --json` exits `0` even when signed out (human status exits `1`). `login` execs the official CLI on Unix (or runs as a waited child on Windows); Markitai never reads token files or implements OAuth refresh.
  - Copilot env: `COPILOT_CLI_PATH`, `COPILOT_HOME`, `COPILOT_CACHE_HOME`, token precedence `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`. Uses `--headless --stdio` Content-Length JSON-RPC (protocol 3).
  - Claude env: `CLAUDE_CLI_PATH`, `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_GIT_BASH_PATH` (Windows). Strips API-key/OAuth env overrides; requires a subscription login.
- **Isolation & tool lock-down:** Both run in fresh private workspaces (`markitai-<runtime>-<pid>-<rand>`) with tools, MCP, skills, plugins, slash commands, hooks, and persistent sessions disabled via official flags; unexpected tool/permission callbacks fail the conversion. (Not an OS sandbox against a hostile replacement binary; managed admin policies may still run.)
- **Cache & billing:** Any model pool containing a subscription runtime bypasses the persistent LLM cache and cross-call coalescing (home path ≠ account identity). Costs are always `unknown` (positive `max_cost_per_document_usd` refuses before launch). Signed-out/auth failures exclude the deployment and fall back to sibling deployments in the same group.

## Runtime processes and cleanup

- **Discovery:** `<RUNTIME>_CLI_PATH`, else first executable on absolute `PATH` entries (Windows checks `.com`/`.exe`/`.bat`/`.cmd` via `PATHEXT`).
- **Concurrency & timeouts:** Up to **8** concurrent processes per runtime; `llm.router_settings.timeout` (default `120 s`; Copilot scales up to `600 s` for long inputs/images). Stderr capped at `1 MiB`.
- **Process-tree cleanup:** Every runtime owns a Unix process group or Windows Job Object killed and reaped on timeout, error, or signal (`SIGINT`/`SIGTERM`/`SIGHUP`, Windows Ctrl-C/Ctrl-Break/console close). Stale workspaces older than 2 hours from dead PIDs are swept on next launch.

## Evidence boundaries and next provider

Fixture tests verify protocols, cleanup, and failure accounting across Unix and Windows. Offline runtime probes check version/signed-out status only—real logins, entitlements, and live inference depend on the user's account and installed CLI.
