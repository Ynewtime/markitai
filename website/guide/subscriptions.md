# Subscription CLIs

markitai can use a Claude Code, GitHub Copilot, Cursor CLI, or Antigravity CLI subscription instead of a per-token API key, through the vendor's official CLI on the machine where markitai (or `markitai serve`) runs.

```mermaid
flowchart LR
  M[markitai] --> C[Vendor CLI] --> S[Your subscription]
```

| | Claude | Copilot | Cursor CLI | Antigravity CLI |
|---|---|---|---|---|
| Model names | `claude-agent/<model>`, e.g. `claude-agent/haiku` | `copilot/<model>`, e.g. `copilot/auto` | `cursor-agent/<model>` (text-only) | `agy/<model>` (text-only) |
| CLI | Claude Code 2.1.284+ | Copilot CLI 1.0.90-2+ | Cursor CLI 2026.12.04+ (`cursor-agent` / `agent`) | Antigravity CLI 1.5.25+ (`agy`) |
| Sign in | `markitai auth claude login` | `markitai auth copilot login` | `agent login` | `agy` |
| Check | `markitai auth claude status` | `markitai auth copilot status` | `agent status --format json` | `agy usage --json` |
| `reasoning_effort` | `low`, `medium`, `high`, `xhigh`, `max` | `low`, `medium`, `high`, `xhigh` | `low`, `medium`, `high`, `xhigh`, `max` | `none`, `low`, `medium`, `high`, `xhigh`, `max` |

## Install {#install}

Install the CLI yourself; markitai finds it on `PATH` (or at `CLAUDE_CLI_PATH`, `COPILOT_CLI_PATH`, `CURSOR_AGENT_CLI_PATH`, `AGY_CLI_PATH`):

```bash
# Claude
npm install -g @anthropic-ai/claude-code@2.1.284    # or: curl -fsSL https://claude.ai/install.sh | bash
                                                    # Windows: irm https://claude.ai/install.ps1 | iex
# Copilot
npm install -g @github/copilot@1.0.90-2             # or: curl -fsSL https://gh.io/copilot-install | bash
                                                    # Windows: winget install GitHub.Copilot
# Cursor CLI
curl -fsSL https://cursor.com/install | sh          # Windows: irm https://cursor.com/install.ps1 | iex

# Antigravity CLI
# Install the official Antigravity CLI (`agy` 1.5.25+) and ensure `agy` is on PATH (or set AGY_CLI_PATH).
```

The CLIs update themselves: a newer release is used, with a one-time warning; an older one is refused.

## Sign in {#sign-in}

Sign in where markitai runs. `markitai auth` alone shows Claude, Copilot, and ChatGPT; `status --json` is for scripts. When the workbench says a subscription "is not installed" or "is not signed in", fix it on the server's machine and reload the model list. markitai never starts a sign-in during a conversion.

- **Claude:** only a subscription sign-in counts. markitai keeps `ANTHROPIC_API_KEY` and other API settings away from Claude Code, so the key is never billed instead.
- **Copilot:** a `COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN` with the "Copilot Requests" permission replaces signing in.
- **Cursor CLI (`cursor-agent/`):** sign in with `agent login` (`agent status --format json` verifies login). API-key environment variables are stripped; runs headless text-only (image attachments are rejected).
- **Antigravity CLI (`agy/`):** sign in interactively via `agy` (`agy usage --json` verifies login). API-key environment variables are stripped; runs headless text-only (image attachments are rejected).

With no `llm.model_list` and no `MODEL`, signed-in subscriptions join the automatic model pool (preferring the local CLI config default, else the runtime default). In the workbench's **Add models** view, prefilling a model or `reasoning_effort` from local CLI config copies that snapshot into Markitai's configuration when saved—later edits to the CLI's own config file will not update saved Markitai deployments automatically.

Subscription models take no `api_key`, `api_base`, or `max_tokens`. They accept `reasoning_effort` within each CLI's supported levels (see the table above) and forward it when configured. Their cost shows as unknown, and a positive `llm.max_cost_per_document_usd` refuses them ([Prices](/guide/pricing)).

## If it still fails {#troubleshooting}

On the server's machine, run `markitai auth claude status`, `markitai auth copilot status`, `agent status --format json`, or `agy usage --json` to verify the installed CLI release and sign-in state. An older release than the one under [Install](#install) is refused: update it. A CLI outside `PATH` needs `CLAUDE_CLI_PATH`, `COPILOT_CLI_PATH`, `CURSOR_AGENT_CLI_PATH`, or `AGY_CLI_PATH`. Then reload the model list.

## ChatGPT

Through the Codex CLI: see [ChatGPT subscription](/guide/subscription-chatgpt).
