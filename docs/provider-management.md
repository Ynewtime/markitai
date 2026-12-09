# Provider discovery and connection checks

Core exports `provider_management::discover(&Value)` and `provider_management::probe(&Value)`, backing `POST /api/settings/llm/model-discovery` and `POST /api/settings/llm/test` (and `/api/me/models/*`). Both resolve a private credential snapshot before releasing the settings lock, never persist drafts, and return `Cache-Control: no-store`.

## Model discovery

- **HTTP providers:** Queries `GET <base>/models` for OpenAI, Anthropic, Gemini (`x-goog-api-key` header, never `?key=`), DeepSeek, OpenRouter, Azure (partial base names), Ollama (`/api/tags`), Kimi Code, Cohere (`/v1/models?endpoint=chat`), Helicone (`/v1/models`), custom OpenAI-compatible endpoints, and all prefixes in [LLM](llm.md#openai-compatible-prefixes).
- **Manual-only providers:** Codestral, Cloudflare Workers AI, Galadriel, Bedrock, and Vertex AI answer `status: "unavailable", source: "manual"` without network calls.
- **Subscription runtimes:** `copilot`, `claude-agent`, `chatgpt` (`codex debug models`), `cursor-agent` (`agent models`), and `agy` (`agy models`) query the installed official CLI on demand only when the user selects that provider in **Add models** (never auto-probed on startup or on the Models page; never cached; reject `api_key`/`api_base`). Discovery also returns `default_model`, `default_effort`, and `default_source` (`local_config` or `runtime_default`) to prefill the picker; saving stores that snapshot in Markitai config.
- **Quick-add (`/api/settings/llm/detected`):** Lists default models for env-present keys in [model selection](llm.md#model-selection) order with zero network calls (`requires_api_key: false`).
- **Regional auto-detection:** For Moonshot, Kimi Code, MiniMax, Z.ai, and Model Studio (`dashscope`), when no `api_base` is given and the default host returns 401, discovery tries the provider's documented `regions` in order and returns the matching `api_base` (provider cards also expose `regions` and `endpoints`, including `plan: "coding"` hosts offered for selection without probing).

## Connection probe (`/test`)

Sends one single-shot request (`"Reply with exactly OK."`, 16-token budget) through native deployment/payload construction—no retries, fallbacks, cost lookup, or LLM cache (Azure uses `AZURE_API_VERSION` or `2024-10-21`). Provider failures return HTTP `200` with `{ok: false, reason, detail}` (detail `<= 300` chars, keys redacted); invalid settings requests keep `4xx`.

## Failure categories (`reason`)

Discovery failures return HTTP `200` with `status: "unavailable"` and `reason` (never `503`):

| `reason` | Meaning |
|---|---|
| `no_key` | Required key variable or `env:` ref unset/empty (`key_variable` named; nothing sent) |
| `key_rejected` | HTTP `401`/`403` (discovery also returns `endpoints` tried) |
| `model_not_found` | Model ID unavailable on provider (probe) |
| `rate_limited` | HTTP `429` |
| `network` / `timeout` | DNS, TCP, TLS, redirect (never followed), or timeout |
| `provider_error` | Other HTTP status (e.g. `404` no list) or unparseable list |
| `runtime_missing`, `runtime_unsupported`, `not_signed_in`, `runtime_failed` | Subscription CLI status; response includes `runtime: {name, required, installed?}` and `next_step: {kind, command}` |

## Caching, timeouts and security bounds

- **Process cache:** Up to 32 connection hashes (never raw keys, never persisted); fresh `300 s`, stale fallback `< 24 h` on refresh error; overlapping refreshes coalesce.
- **Limits:** Discovery `3 s` connect / `10 s` request (`20 s` service cap), max `1,000` models and `2 MiB` body. Probes `15 s` request (`30 s` service cap). Service admits max **8** concurrent provider network calls. Redirects disabled.
- **Credential boundaries:** Service rejects client `env:` references and binds server credentials strictly to their configured provider/endpoint ([service settings](service-settings.md#credentials-and-partial-updates)); `markitai-no-key` sends no key in discovery and literal placeholder in probes.
