# ChatGPT subscription adapter (Codex CLI)

`chatgpt/<MODEL>` routes text, structured JSON, and ordered images through the separately installed official **Codex CLI `>= 0.159.0`** ([subscriptions](subscriptions.md)). Markitai never switches silently to API-key billing or implements private OAuth.

```sh
markitai auth chatgpt status --json
markitai auth chatgpt login
```

## Model selection and auth

- **Models:** Accepts any model listed by `codex debug models` (bundled + account-refreshed catalog; unknown models fail fast; if Codex cannot list models, the named model runs with a one-time warning). Auto-selection and `markitai init` pick the lightest current model (`gpt-6-luna` or smallest `mini`/`nano`).
- **Auth & env:** `CODEX_CLI_PATH` overrides `PATH`; `HOME` and optional `CODEX_HOME` stay untouched. Requires a ChatGPT subscription login (API-key login is refused; Python 1.x LiteLLM `~/.config/litellm/chatgpt/` logins are not reused). `status --json` exits `0` when signed out; human status exits `1`.
- **Config rules:** Rejects `api_key`, `api_base`, and `max_tokens`. Accepts `reasoning_effort` (`none|minimal|low|medium|high|xhigh`, forwarded via `-c model_reasoning_effort=...`; rejects `max`). Transient turn/stream failures retry with backoff (`router_settings.num_retries`) or fail over; plan usage-limit errors stop the run. Pools containing `chatgpt/` bypass persistent LLM cache and cross-call coalescing.

## Isolation, usage and limits

- **Tool lock-down:** Runs ephemeral `exec` in a private temporary workspace ignoring user config/rules, using a single-model restricted catalog written from the installed Codex (disabling patch, code mode, experimental tools, sub-agents, shell, MCP, and search). Unexpected tool events or partial/non-zero exits fail the conversion.
- **Process limits:** Bounded concurrency (8), I/O sizes, and deadline; killed via Unix process group or Windows Job Object on failure/cancel.
- **Usage & pricing:** Codex reports aggregate turn tokens without per-HTTP request counts (`requests: 0` with `incomplete_request_observations`; input includes cached input; reasoning tokens included in output). Price is `unknown` (positive `max_cost_per_document_usd` refuses before launch). Hidden CLI-internal retries are outside the native request cap; mandatory administrative Codex policies still apply.
