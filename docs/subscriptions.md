# Subscriptions

markitai can use a Claude Code, GitHub Copilot, ChatGPT (Codex CLI), Cursor CLI, or Antigravity CLI subscription instead of a per-token API key, through the vendor's official CLI on the machine where markitai (or `markitai serve`) runs.

```mermaid
flowchart LR
  M[markitai] --> C[Vendor CLI] --> S[Your subscription]
```

| | Claude | Copilot | ChatGPT (Codex) | Cursor CLI | Antigravity CLI |
|---|---|---|---|---|---|
| Model names | `claude-agent/<model>` | `copilot/<model>` | `chatgpt/<model>` | `cursor-agent/<model>` (text-only) | `agy/<model>` (text-only) |
| Minimum CLI | Claude Code 2.1.284+ | Copilot CLI 1.0.90-2+ | Codex CLI 0.159.0+ | Cursor CLI 2026.12.04+ (`cursor-agent` / `agent`) | Antigravity CLI 1.5.25+ (`agy`) |
| Sign in | `markitai auth claude login` | `markitai auth copilot login` | `markitai auth chatgpt login` | `agent login` | `agy` |
| Check | `markitai auth claude status` | `markitai auth copilot status` | `markitai auth chatgpt status` | `agent status --format json` | `agy usage --json` |
| Path override | `CLAUDE_CLI_PATH` | `COPILOT_CLI_PATH` | `CODEX_CLI_PATH` | `CURSOR_AGENT_CLI_PATH` | `AGY_CLI_PATH` |
| Default model | Local CLI config, else `claude-agent/default` | Local CLI config, else `copilot/auto` | Local Codex config, else Codex's flagship model | Local `cli-config.json`, else first `agent models` entry | Local `settings.json`, else first `agy models` entry |
| `reasoning_effort` | `low`, `medium`, `high`, `xhigh`, `max` | `low`, `medium`, `high`, `xhigh` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | `none`, `low`, `medium`, `high`, `xhigh`, `max` |

## Install {#install}

Install the vendor CLI on the machine where markitai (or `markitai serve`) runs. Install the latest release—markitai accepts the minimum version in the table above or any newer release (newer releases run with a one-time warning; older ones are refused). markitai looks on `PATH` unless the matching `*_CLI_PATH` variable is set.

### Claude Code

Minimum version: **2.1.284+**.

::: code-group
```bash [macOS / Linux]
curl -fsSL https://claude.ai/install.sh | bash
```

```powershell [Windows]
irm https://claude.ai/install.ps1 | iex
```

```bash [npm]
npm install -g @anthropic-ai/claude-code
```
:::

### GitHub Copilot CLI

Minimum version: **1.0.90-2+**.

::: code-group
```bash [macOS / Linux]
curl -fsSL https://gh.io/copilot-install | bash
```

```powershell [Windows]
winget install GitHub.Copilot
```

```bash [npm]
npm install -g @github/copilot
```
:::

### ChatGPT (Codex CLI)

Minimum version: **0.159.0+**.

::: code-group
```bash [npm]
npm install -g @openai/codex
```

```bash [macOS (Homebrew)]
brew install --cask codex
```
:::

### Cursor CLI

Minimum version: **2026.12.04+**.

::: code-group
```bash [macOS / Linux]
curl -fsSL https://cursor.com/install | sh
```

```powershell [Windows]
irm https://cursor.com/install.ps1 | iex
```
:::

### Antigravity CLI

Minimum version: **1.5.25+**. Install the official Antigravity CLI (`agy`) from its release distribution and make sure `agy` is on `PATH` (or set `AGY_CLI_PATH`).

## Sign in {#sign-in}

Sign in on the machine where markitai runs. `markitai auth` alone shows the status of Claude, Copilot, and ChatGPT; append `--json` (`markitai auth <provider> status --json`) for scripts (`status --json` exits `0` even when signed out, while human status exits `1`). When the workbench says a subscription "is not installed" or "is not signed in", fix it on the server's machine and reload the model list. markitai never starts a sign-in during a conversion.

- **Claude (`claude-agent/`):** run `markitai auth claude login` (check with `markitai auth claude status`). Only a subscription sign-in counts—markitai keeps `ANTHROPIC_API_KEY` and other API settings away from Claude Code, so your API key is never billed instead.
- **Copilot (`copilot/`):** run `markitai auth copilot login` (check with `markitai auth copilot status`). A `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, or `GITHUB_TOKEN` with the "Copilot Requests" permission replaces interactive sign-in.
- **ChatGPT (`chatgpt/` via Codex CLI):** run `markitai auth chatgpt login` (check with `markitai auth chatgpt status`). Codex keeps the sign-in; markitai never reads or copies it, and a Python 1.x LiteLLM ChatGPT login is not reused. An API-key login of Codex does not count. Any model listed by `codex debug models` is accepted (unknown models are refused before any request); a rate limit or server error is retried, while your plan's usage limit stops the run. Use `CODEX_CLI_PATH` if Codex is outside `PATH`.
- **Cursor CLI (`cursor-agent/`):** sign in with `agent login` (`agent status --format json` verifies login). API-key environment variables are stripped; runs headless text-only (image attachments are rejected).
- **Antigravity CLI (`agy/`):** sign in interactively via `agy` (`agy usage --json` verifies login). API-key environment variables are stripped; runs headless text-only (image attachments are rejected).

### Default model selection and rules

With no `llm.model_list` and no `MODEL`, signed-in subscriptions join the automatic model pool. For each subscription CLI, markitai checks the CLI's own local configuration first for a default model and `reasoning_effort`, and otherwise falls back to that runtime's official default model and effort (`claude-agent/default` for Claude, `copilot/auto` for Copilot, Codex's official flagship model for ChatGPT, and the first listed model for Cursor CLI and Antigravity CLI).

In the workbench's **Add models** view, prefilling a model or `reasoning_effort` from local CLI config copies that snapshot into markitai's configuration when saved—later edits to the CLI's own config file will not update saved markitai deployments automatically.

Subscription models take no `api_key`, `api_base`, or `max_tokens`. They accept `reasoning_effort` within each CLI and model's supported levels (see the table above; effort-suffixed catalog entries in Cursor CLI and Antigravity CLI are collapsed into base models with per-model effort options, while legacy suffixed IDs continue to work) and forward it when configured. Tokens are counted where reported, cost shows as unknown, and a positive `llm.max_cost_per_document_usd` refuses subscription routes ([Prices](./pricing.md)).

<details>
<summary>Runtime environment variables, isolation, concurrency and cleanup</summary>

- **Runtime environment variables:**
  - **Claude (`claude-agent/`):** `CLAUDE_CLI_PATH`, `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_GIT_BASH_PATH` (Windows). API-key/OAuth env overrides are stripped.
  - **Copilot (`copilot/`):** `COPILOT_CLI_PATH`, `COPILOT_HOME`, `COPILOT_CACHE_HOME`; token precedence `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`.
  - **ChatGPT (`chatgpt/`):** `CODEX_CLI_PATH`; `HOME` and optional `CODEX_HOME` stay untouched.
  - **Cursor CLI (`cursor-agent/`) & Antigravity CLI (`agy/`):** `CURSOR_AGENT_CLI_PATH`, `AGY_CLI_PATH`. API-key env vars (`CURSOR_API_KEY`, `CURSOR_AUTH_TOKEN`, `GROK_BUILD_API_KEY`, `CURSOR_API_ENDPOINT`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`) are stripped while proxy vars are forwarded.
- **Isolation & tool lock-down:** Runtimes run in fresh private temporary workspaces (`markitai-<runtime>-<pid>-<rand>`) with tools, MCP, skills, plugins, slash commands, hooks, sub-agents, shell, search, and persistent sessions disabled via official flags or (for Codex) a single-model restricted catalog; unexpected tool/permission events or partial/non-zero exits fail the conversion. (Not an OS sandbox against a hostile replacement binary; mandatory administrative policies may still run. Neither `cursor-agent` nor `agy` currently exposes a public flag to disable user-level hooks in `~/.cursor/hooks.json` or `~/.gemini/config/hooks.json`.)
- **Cache & failover:** Any model pool containing a subscription runtime bypasses the persistent LLM cache and cross-call coalescing (home path does not identify account). Signed-out/auth failures exclude that deployment and fall back to sibling deployments in the same group.
- **Concurrency, timeouts & cleanup:** Up to 8 concurrent processes per runtime; `llm.router_settings.timeout` (default `120 s`; Copilot scales up to `600 s` for long inputs/images); stderr capped at `1 MiB`. Each invocation owns a Unix process group or Windows Job Object killed and reaped on timeout, error, or signal (`SIGINT`/`SIGTERM`/`SIGHUP`, Windows Ctrl-C/Ctrl-Break/console close), and stale workspaces older than 2 hours from dead PIDs are swept on next launch.

</details>

## If it still fails {#troubleshooting}

On the server's machine, run `markitai auth claude status`, `markitai auth copilot status`, `markitai auth chatgpt status`, `agent status --format json`, or `agy usage --json` to verify the installed CLI release and sign-in state:

- **Signed out or expired session:** if the workbench says a provider "is not signed in" after you already signed in, the session expired—run its login command again.
- **Older CLI release:** a release older than the minimum version under [Install](#install) is refused—update the CLI to the latest version.
- **CLI outside `PATH`:** set `CLAUDE_CLI_PATH`, `COPILOT_CLI_PATH`, `CODEX_CLI_PATH`, `CURSOR_AGENT_CLI_PATH`, or `AGY_CLI_PATH` to the executable.

After fixing it, reload the model list in the workbench.
