# Token prices and dollar limits

`cost_usd` is the subtotal of LLM requests priced from the bundled public-list catalog and provider token counters—**not an invoice**. Unpriced requests remain explicitly `unknown` (never assumed `$0`). Pricing requires no network calls.

- **Local servers (`$0`, priced):** `ollama/`, `ollama_chat/`, `lm_studio/`, `hosted_vllm/`, `llamafile/`, `docker_model_runner/`, `lemonade/`, `xinference/`, and `oobabooga/` count as priced at `$0`.
- **Gateways & custom endpoints (unpriced):** `litellm_proxy/`, `openai_like/`, custom `api_base` relays, Bedrock, Vertex AI, and regional data-residency hosts (`us.`/`eu.` OpenAI, US-only Anthropic) stay unpriced.

## Reviewed catalog

Derived from reviewed provider pricing (`licenses/pricing/provenance.json`, `source-rows.json`, `LiteLLM-LICENSE`). All rates are **USD per 1M tokens** (Standard class; Batch API is **50%** for OpenAI and Anthropic):

| Model family | Input | Cached read | Output | Cache write | Notes |
|---|---:|---:|---:|---:|---|
| OpenAI `gpt-6-astra` | 10 / 20 | 1 / 2 | 50 / 75 | 12.50 / 25 | 2nd rate if prompt `> 272K` |
| OpenAI `gpt-6.1-sol` | 2 / 4 | 0.10 / 0.20 | 10 / 15 | 2.50 / 5 | `> 272K` |
| OpenAI `gpt-6-sol` | 2 / 4 | 0.20 / 0.40 | 10 / 15 | 2.50 / 5 | `> 272K` |
| OpenAI `gpt-6-luna` | 0.10 / 0.20 | 0.01 / 0.02 | 0.50 / 0.75 | 0.125 / 0.25 | `> 272K` |
| OpenAI `gpt-5.6-sol`, `gpt-5.6` | 4 / 8 | 0.40 / 0.80 | 20 / 30 | 5 / 10 | `> 272K` |
| OpenAI `gpt-5.6-terra` / `-luna` | 2/4 · 0.20/0.40 | 0.20/0.40 · 0.02/0.04 | 12/18 · 1.20/1.80 | 2.50/5 · 0.25/0.50 | `> 272K` |
| OpenAI `gpt-4.1` / `-mini` / `-nano` | 2 · 0.40 · 0.10 | 0.50 · 0.10 · 0.025 | 8 · 1.60 · 0.40 | As input | Includes `-2025-04-14` snapshots |
| Anthropic `claude-fable-5-1` / `-5` | 10 | 0.25 / 1 | 50 | 12.50 / 20 (5m/1h) | 1M context |
| Anthropic `claude-opus-5-5` | 4 | 0.20 | 20 | 5 / 8 | 1M context |
| Anthropic `claude-opus-5`, `-4-8`, `-4-7`, `-4-6`, `-4-5` | 5 | 0.50 | 25 | 6.25 / 10 | 4.5 capped at 200K |
| Anthropic `claude-sonnet-5-5`, `-5` | 2 | 0.10 / 0.20 | 10 | 2.50 / 4 | 1M context |
| Anthropic `claude-sonnet-4-6`, `-4-5` | 3 | 0.30 | 15 | 3.75 / 6 | 4.5 capped at 200K |
| Anthropic `claude-haiku-5-5` | 0.10 / 0.50 | 0.01 / 0.05 | 0.50 / 2.50 | 0.125/0.20 · 0.625/1 | 2nd rate if prompt `> 100K` |
| Anthropic `claude-haiku-4-5` | 1 | 0.10 | 5 | 1.25 / 2 | Capped at 200K |
| Gemini `3.5-flash-lite` / `3.1-flash-lite` | 0.30 / 0.25 | 0.03 / 0.025 | 2.50 / 1.50 | — | Paid tier standard |
| Gemini `3.8-flash`, `3.6-flash`, `flash-latest` | 0.75 | 0.075 | 3.75 | — | Valid through 2026-12-31 |
| DeepSeek `deepseek-flash` / `v4-pro` | 0.30/0.15 · 1.32/0.66 | 0.006/0.003 · 0.044/0.022 | 1.20/0.60 · 3.96/1.98 | — | Peak (BJ Mon–Fri 09–12, 14–18) / off-peak |
| OpenRouter (any non-BYOK model) | Reported `usage.cost` | — | — | — | BYOK (`is_byok: true`) stays unpriced |

Catalog pricing applies only to official default endpoints (`api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com`, `api.deepseek.com`, `openrouter.ai`).

## Response accounting and where costs appear

### Accounting rules

- **OpenAI:** Subtracts cached reads and cache writes (`1.25×` on GPT-5.6+) from prompt tokens once; reasoning tokens are already inside output tokens.
- **Anthropic:** Base input excludes cache reads/writes; cache creation must match 5m/1h TTL breakdown; thinking tokens are part of output; server-tool requests stay unpriced.
- **Gemini:** Thinking tokens (`total_tokens - prompt - completion`) are billed as output.
- **DeepSeek:** Splits cache-hit vs cache-miss prompt tokens; peak/off-peak requires request start and end within one period and known holiday calendar.

### Where costs appear

CLI `--json`, `-f json`, batch reports, MCP `diagnostics`/`pricing`, and `serve` job results report `cost_usd` alongside `pricing` (`priced_requests`, `unpriced_requests`, `cost_status: "complete" | "partial" | "unknown"`, `pricing_snapshots`). External Cloudflare charges are excluded from LLM subtotals.

## Dollar continuation budget

Set `llm.max_cost_per_document_usd > 0` to stop further LLM requests on a document once observed spend reaches the cap:

- Refuses unpriced models before the first request (cannot enforce a budget without prices).
- Applies before admitting each new request; already in-flight requests finish and may slightly exceed the cap.
- Rejected on Provider Batch submission (allowed on `--llm-batch-collect`).
