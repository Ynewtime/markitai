# Subscription runtimes

Five model prefixes route through an installed official subscription CLI instead of an API key (no Python or Node SDK needed; never starts interactive login during conversion):

| Prefix | Required Runtime | Auth Commands | Auto-Pool Default |
|---|---|---|---|
| `copilot/MODEL` | GitHub Copilot CLI `>= 1.0.90-2` (protocol 3, `npm install -g @github/copilot@1.0.90-2`) | `markitai auth copilot status\|login` | Local CLI config, else `copilot/auto` |
| `claude-agent/MODEL` | Claude Code CLI `>= 2.1.284` (`npm install -g @anthropic-ai/claude-code@2.1.284`) | `markitai auth claude status\|login` | Local CLI config, else `claude-agent/default` |
| `chatgpt/MODEL` | Codex CLI `>= 0.159.0` (`npm install -g @openai/codex@0.159.0`; [ChatGPT](subscription-chatgpt.md)) | `markitai auth chatgpt status\|login` | Local CLI config, else flagship Codex model |
| `cursor-agent/MODEL` | Cursor CLI `>= 2026.12.04` (`agent` / `cursor-agent`, override `CURSOR_AGENT_CLI_PATH`) | `agent login` (`agent status --format json`) | Local `cli-config.json`, else first `agent models` entry |
| `agy/MODEL` | Antigravity CLI `>= 1.5.25` (`agy`, override `AGY_CLI_PATH`) | `agy` (`agy usage --json`) | Local `settings.json`, else first `agy models` entry |

Run `markitai auth` alone to inspect Copilot, Claude, and ChatGPT. Newer CLI releases run with a one-time warning (all protocol messages remain validated); older releases or wrong protocols fail before sending requests. API-key overrides (`api_key`, `api_base`, `max_tokens`) are rejected on subscription routes; `reasoning_effort` (`none|minimal|low|medium|high|xhigh|max`) is forwarded to the runtime when configured.

## Copilot and Claude rules

- **Auth & login:** `status --json` exits `0` even when signed out (human status exits `1`). `login` execs the official CLI on Unix (or runs as a waited child on Windows); Markitai never reads token files or implements OAuth refresh.
  - Copilot env: `COPILOT_CLI_PATH`, `COPILOT_HOME`, `COPILOT_CACHE_HOME`, token precedence `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`. Uses `--headless --stdio` Content-Length JSON-RPC (protocol 3).
  - Claude env: `CLAUDE_CLI_PATH`, `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_GIT_BASH_PATH` (Windows). Strips API-key/OAuth env overrides; requires a subscription login.
  - Cursor CLI (`cursor-agent/`) & Antigravity CLI (`agy/`): headless **text-only** (image attachments fail with `Unsupported`); API-key env vars (`CURSOR_API_KEY`, `CURSOR_AUTH_TOKEN`, `GROK_BUILD_API_KEY`, `CURSOR_API_ENDPOINT`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`) are stripped while proxy vars are forwarded. Both run in empty workspaces, enforce fail-closed termination on any tool or subagent event, and (`agy`) pass an ephemeral strict `--settings` deny policy plus preflight `agy usage --json`. Caveat: neither CLI currently exposes a public flag to disable user-level hooks (`~/.cursor/hooks.json`, `~/.gemini/config/hooks.json`).
- **Isolation & tool lock-down:** Both run in fresh private workspaces (`markitai-<runtime>-<pid>-<rand>`) with tools, MCP, skills, plugins, slash commands, hooks, and persistent sessions disabled via official flags; unexpected tool/permission callbacks fail the conversion. (Not an OS sandbox against a hostile replacement binary; managed admin policies may still run.)
- **Cache & billing:** Any model pool containing a subscription runtime bypasses the persistent LLM cache and cross-call coalescing (home path ≠ account identity). Costs are always `unknown` (positive `max_cost_per_document_usd` refuses before launch). Signed-out/auth failures exclude the deployment and fall back to sibling deployments in the same group.

## Runtime processes and cleanup

- **Discovery:** `<RUNTIME>_CLI_PATH`, else first executable on absolute `PATH` entries (Windows checks `.com`/`.exe`/`.bat`/`.cmd` via `PATHEXT`).
- **Concurrency & timeouts:** Up to **8** concurrent processes per runtime; `llm.router_settings.timeout` (default `120 s`; Copilot scales up to `600 s` for long inputs/images). Stderr capped at `1 MiB`.
- **Process-tree cleanup:** Every runtime owns a Unix process group or Windows Job Object killed and reaped on timeout, error, or signal (`SIGINT`/`SIGTERM`/`SIGHUP`, Windows Ctrl-C/Ctrl-Break/console close). Stale workspaces older than 2 hours from dead PIDs are swept on next launch.

## Evidence boundaries and next provider

Fixture tests verify protocols, cleanup, and failure accounting across Unix and Windows. Offline runtime probes check version/signed-out status only—real logins, entitlements, and live inference depend on the user's account and installed CLI.
