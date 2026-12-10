# Subscription runtimes

Five model prefixes route through an installed official subscription CLI instead of an API key (no Python or Node SDK needed; never starts interactive login during conversion):

| Prefix | Minimum Runtime | Auth Commands | Auto-Pool Default |
|---|---|---|---|
| `claude-agent/MODEL` | Claude Code CLI `>= 2.1.284` (`CLAUDE_CLI_PATH`) | `markitai auth claude status\|login` | Local CLI config, else `claude-agent/default` |
| `copilot/MODEL` | GitHub Copilot CLI `>= 1.0.90-2` (protocol 3, `COPILOT_CLI_PATH`) | `markitai auth copilot status\|login` | Local CLI config, else `copilot/auto` |
| `chatgpt/MODEL` | Codex CLI `>= 0.159.0` (`CODEX_CLI_PATH`) | `markitai auth chatgpt status\|login` | Local Codex config, else Codex official flagship model |
| `cursor-agent/MODEL` | Cursor CLI `>= 2026.12.04` (`agent` / `cursor-agent`, `CURSOR_AGENT_CLI_PATH`) | `agent login` (`agent status --format json`) | Local `cli-config.json`, else first `agent models` entry |
| `agy/MODEL` | Antigravity CLI `>= 1.5.25` (`agy`, `AGY_CLI_PATH`) | `agy` (`agy usage --json`) | Local `settings.json`, else first `agy models` entry |

Run `markitai auth` alone to inspect Claude, Copilot, and ChatGPT. Newer CLI releases run with a one-time warning (all protocol messages remain validated); older releases or wrong protocols fail before sending requests. API-key overrides (`api_key`, `api_base`, `max_tokens`) are rejected on subscription routes; `reasoning_effort` (`none|minimal|low|medium|high|xhigh|max|ultra`, dynamically validated against each CLI/model's supported levels) is forwarded when configured.

For each runtime, auto-pool selection and workbench **Add models** prefilling read the CLI's local config for default model and `reasoning_effort` first, else fall back to the runtime's official default model and effort. Saving a prefilled model in the workbench writes a snapshot to Markitai config; later edits to the CLI's own config file do not retroactively update saved deployments.

## Installing official CLIs

Install the latest version of each vendor CLI on the machine running Markitai:

- **Claude Code (`>= 2.1.284`):**
  - macOS / Linux: `curl -fsSL https://claude.ai/install.sh | bash`
  - Windows: `irm https://claude.ai/install.ps1 | iex`
  - npm: `npm install -g @anthropic-ai/claude-code`
- **GitHub Copilot CLI (`>= 1.0.90-2`):**
  - macOS / Linux: `curl -fsSL https://gh.io/copilot-install | bash`
  - Windows: `winget install GitHub.Copilot`
  - npm: `npm install -g @github/copilot`
- **ChatGPT / Codex CLI (`>= 0.159.0`):**
  - npm: `npm install -g @openai/codex`
  - macOS (Homebrew): `brew install --cask codex`
- **Cursor CLI (`>= 2026.12.04`):**
  - macOS / Linux: `curl -fsSL https://cursor.com/install | sh`
  - Windows: `irm https://cursor.com/install.ps1 | iex`
- **Antigravity CLI (`>= 1.5.25`):** Install the official Antigravity CLI (`agy`) distribution and place `agy` on `PATH` (or set `AGY_CLI_PATH`).

## Runtime rules

- **Auth & login:** `status --json` exits `0` even when signed out (human status exits `1`). `login` execs the official CLI on Unix (or runs as a waited child on Windows); Markitai never reads token files, silently switches to API-key billing, or implements private OAuth refresh.
  - **Claude (`claude-agent/`):** Env `CLAUDE_CLI_PATH`, `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_GIT_BASH_PATH` (Windows). Strips API-key/OAuth env overrides; requires a subscription login. Accepts `reasoning_effort` in `low|medium|high|xhigh|max`.
  - **Copilot (`copilot/`):** Env `COPILOT_CLI_PATH`, `COPILOT_HOME`, `COPILOT_CACHE_HOME`; token precedence `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`. Uses `--headless --stdio` Content-Length JSON-RPC (protocol 3). Accepts `reasoning_effort` in `low|medium|high|xhigh`.
  - **ChatGPT (`chatgpt/` via Codex CLI):** Routes text, structured JSON, and ordered images. Env `CODEX_CLI_PATH`; `HOME` and optional `CODEX_HOME` stay untouched. Requires a ChatGPT subscription login (API-key login is refused; Python 1.x LiteLLM `~/.config/litellm/chatgpt/` logins are not reused). Accepts any model listed by `codex debug models` (unknown models fail fast; if Codex cannot list models, the named model runs with a one-time warning). Reads per-model `supported_reasoning_levels` and accepts `reasoning_effort` in `none|minimal|low|medium|high|xhigh|max|ultra` as supported by the model (forwarded via `-c model_reasoning_effort=...`). Transient turn/stream failures retry with backoff (`router_settings.num_retries`) or fail over; plan usage-limit errors stop the run. Codex reports aggregate turn tokens without per-HTTP request counts (`requests: 0` with `incomplete_request_observations`; input includes cached input; reasoning tokens included in output); hidden CLI-internal retries are outside the native request cap.
  - **Cursor CLI (`cursor-agent/`) & Antigravity CLI (`agy/`):** Headless **text-only** (image attachments fail with `Unsupported` and both are excluded from vision routing/notices). API-key env vars (`CURSOR_API_KEY`, `CURSOR_AUTH_TOKEN`, `GROK_BUILD_API_KEY`, `CURSOR_API_ENDPOINT`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`) are stripped while proxy vars are forwarded. Both run in empty workspaces, enforce fail-closed termination on any tool or subagent event, and (`agy`) pass an ephemeral strict `--settings` deny policy plus preflight `agy usage --json`. Effort-suffixed catalog entries are collapsed into clean base models with per-model `reasoning_efforts` (legacy suffixed IDs remain accepted). Accepts `reasoning_effort` in `none|minimal|low|medium|high|xhigh|max` as supported by each model. Caveat: neither CLI currently exposes a public flag to disable user-level hooks (`~/.cursor/hooks.json`, `~/.gemini/config/hooks.json`).
- **Isolation & tool lock-down:** Runtimes execute in fresh private temporary workspaces (`markitai-<runtime>-<pid>-<rand>`) with tools, MCP, skills, plugins, slash commands, hooks, sub-agents, shell, search, and persistent sessions disabled via official flags or (for Codex) a single-model restricted catalog ignoring user config/rules; unexpected tool/permission events or partial/non-zero exits fail the conversion. (Not an OS sandbox against a hostile replacement binary; mandatory administrative policies may still run.)
- **Cache & billing:** Any model pool containing a subscription runtime bypasses the persistent LLM cache and cross-call coalescing (home path ≠ account identity). Costs are always `unknown` (positive `max_cost_per_document_usd` refuses before launch). Signed-out/auth failures exclude the deployment and fall back to sibling deployments in the same group.

## Runtime processes and cleanup

- **Discovery:** `<RUNTIME>_CLI_PATH`, else first executable on absolute `PATH` entries (Windows checks `.com`/`.exe`/`.bat`/`.cmd` via `PATHEXT`).
- **Concurrency & timeouts:** Up to **8** concurrent processes per runtime; `llm.router_settings.timeout` (default `120 s`; Copilot scales up to `600 s` for long inputs/images). Stderr capped at `1 MiB`.
- **Process-tree cleanup:** Every runtime owns a Unix process group or Windows Job Object killed and reaped on timeout, error, or signal (`SIGINT`/`SIGTERM`/`SIGHUP`, Windows Ctrl-C/Ctrl-Break/console close). Stale workspaces older than 2 hours from dead PIDs are swept on next launch.

## Evidence boundaries

Fixture tests verify protocols, cleanup, and failure accounting across Unix and Windows. Offline runtime probes check version/signed-out status only—real logins, entitlements, and live inference depend on the user's account and installed CLI.
