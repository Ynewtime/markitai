---
website: false
---

# Native LLM execution and Provider Batch

API-key LLM routes send text and vision requests directly over HTTP from Rust (no Python or LiteLLM runtime). Subscription routes (`copilot/`, `claude-agent/`, `chatgpt/`, `cursor-agent/`, `agy/`) call their official CLIs ([subscriptions](subscriptions.md)).

## Getting started

```sh
export OPENAI_API_KEY=...           # or ANTHROPIC/GEMINI/DEEPSEEK/OPENROUTER_API_KEY
markitai init --yes                 # writes detected model; LLM stays off
markitai doctor                     # verifies credentials without sending requests
markitai report.pdf --llm -o out/   # writes out/report.pdf.llm.md
```

```json
{
  "llm": {
    "enabled": true,
    "model_list": [
      {"model_name": "default",
       "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "env:ANTHROPIC_API_KEY"}}
    ]
  }
}
```

Use `--keep-base` to keep `report.pdf.md`; `--alt`/`--desc` for [image enrichment](images.md#image-enrichment).

## Model selection

- **Configured pool (`llm.model_list`):** Non-empty list owns routing. `weight: 0` disables an entry. Missing credentials (`env:NAME` unset or provider key absent) exclude that deployment with one warning (deployments with a custom `api_base` are still tried; Azure always needs its key). If zero deployments remain, conversion fails fast (`no_model_configured`, exit `1`) without falling back to ambient keys.
- **Auto pool (empty `model_list`):** Uses `MODEL` if set; otherwise signed-in subscription runtimes join first (each resolved two-tier from local CLI config, then runtime default: `claude-agent/`, `copilot/`, `chatgpt/`, `cursor-agent/`, `agy/`), then available built-in API keys (Anthropic, OpenAI, Gemini, DeepSeek `deepseek/deepseek-flash`, OpenRouter). OpenAI-compatible prefixes below do not auto-join; name them in `MODEL` or `model_list`.
- **Routing strategies:** `simple-shuffle` picks proportionally to positive integer weights, avoiding failed deployments on retry until all fail. `least-busy` picks the eligible deployment with fewest active HTTP attempts in the shared `LlmRuntime` (ties preserve candidate order; weights ignored except `0`).

## Providers and request parameters

| Prefix | Protocol / Default Auth |
|---|---|
| `openai/` (or none) | OpenAI Chat Completions (`OPENAI_API_KEY`, `OPENAI_BASE_URL` / `OPENAI_API_BASE`) |
| `anthropic/` | Anthropic Messages, `anthropic-version: 2026-10-21` (`ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN` as Bearer) |
| `gemini/`, `deepseek/`, `openrouter/` | Provider OpenAI-compatible endpoint (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` / `OR_API_KEY`) |
| `azure/` | Azure deployment Chat Completions with `api-version` (`AZURE_API_KEY`, `AZURE_API_VERSION`) |
| `ollama/`, `ollama_chat/` | Ollama `/v1` (`OLLAMA_API_BASE`, optional `OLLAMA_API_KEY`) |
| `bedrock/`, `vertex_ai/` | Cloud APIs ([Bedrock and Vertex AI](#bedrock-and-vertex-ai)) |
| `copilot/`, `claude-agent/`, `chatgpt/`, `cursor-agent/`, `agy/` | Official subscription CLIs ([subscriptions](subscriptions.md)); `cursor-agent/` (`agent >= 2026.12.04`) and `agy/` (`agy >= 1.5.25`) are headless **text-only** (image attachments are rejected explicitly) and fail-closed on tool/subagent events, though upstream user hooks (`~/.cursor/hooks.json`, `~/.gemini/config/hooks.json`) cannot be disabled via public CLI flags |

`temperature`, `top_p`, and `top_k` are never sent (`anthropic/` and Vertex Claude warn once if configured, as Anthropic `2026-10-21` rejects them).

### Reasoning effort (`litellm_params.reasoning_effort`)

| Deployment | Unset default | Configured value |
|---|---|---|
| `deepseek/` | `thinking: {"type": "disabled"}` | `none` disables; others enable & send `reasoning_effort` |
| `openai/` models supporting `none` (GPT-5.1+, `gpt-6-luna`, `gpt-6-sol`) | `reasoning_effort: "none"` | Sent verbatim |
| `anthropic/` | Claude Haiku 5.5 sends `thinking: {"type": "disabled"}` (except forced tools); others unset | Only `none` accepted (others error) |
| `azure_ai/` Claude, `bedrock/` Claude, `kimi_code/` | Unset | Only `none` accepted |
| Other OpenAI-compatible | Provider default | Sent verbatim (`none\|minimal\|low\|medium\|high\|xhigh\|max\|ultra`) |
| Subscriptions (`claude-agent/`, `copilot/`, `chatgpt/`, `cursor-agent/`, `agy/`) | CLI/model default | Validated against each runtime's supported subset ([subscriptions](subscriptions.md)) |

### OpenAI-compatible prefixes

All prefixes below append `/chat/completions` to the base URL (the part after the first `/` is sent as the model ID). Local/self-hosted servers marked *(opt)* work without a key; hosted APIs require one. None appear in the [price catalog](pricing.md) (except local servers priced at `$0`).

| Prefix | Default Base URL | Key Variable(s) | Base Variable |
|---|---|---|---|
| `groq/` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | `GROQ_API_BASE` |
| `mistral/` | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | `MISTRAL_API_BASE` |
| `codestral/` | `https://codestral.mistral.ai/v1` | `CODESTRAL_API_KEY` | `CODESTRAL_API_BASE` |
| `xai/` | `https://api.x.ai/v1` | `XAI_API_KEY` | `XAI_API_BASE` |
| `together_ai/` | `https://api.together.ai/v1` | `TOGETHER_API_KEY`, `TOGETHER_AI_API_KEY`, `TOGETHERAI_API_KEY`, `TOGETHER_AI_TOKEN` | `TOGETHER_AI_API_BASE` |
| `perplexity/` | `https://api.perplexity.ai/router/v1` | `PERPLEXITY_API_KEY`, `PERPLEXITYAI_API_KEY` | `PERPLEXITY_API_BASE` |
| `cerebras/` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | `CEREBRAS_API_BASE` |
| `fireworks_ai/` | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY`, `FIREWORKS_AI_API_KEY`, `FIREWORKSAI_API_KEY`, `FIREWORKS_AI_TOKEN` | `FIREWORKS_API_BASE` |
| `deepinfra/` | `https://api.deepinfra.com/v1/openai` | `DEEPINFRA_API_KEY` | `DEEPINFRA_API_BASE` |
| `nebius/` | `https://api.tokenfactory.nebius.com/v1` | `NEBIUS_API_KEY` | `NEBIUS_API_BASE` |
| `moonshot/` | `https://api.moonshot.ai/v1` | `MOONSHOT_API_KEY` | `MOONSHOT_API_BASE` |
| `kimi_code/` | `https://api.kimi.com/coding/v1` *(Anthropic `/messages`)* | `KIMI_API_KEY` | `KIMI_CODE_API_BASE`, `KIMI_CODE_BASE_URL` |
| `minimax/` | `https://api.minimax.io/v1` | `MINIMAX_API_KEY` | `MINIMAX_API_BASE` |
| `zai/` | `https://api.z.ai/api/paas/v4` | `ZAI_API_KEY` | `ZAI_API_BASE` |
| `dashscope/` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` | `DASHSCOPE_API_BASE` |
| `qwencloud/` | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `QWENCLOUD_API_KEY`, `DASHSCOPE_API_KEY` | `QWENCLOUD_API_BASE` |
| `qwen_ai_platform/` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `QWEN_AI_PLATFORM_API_KEY`, `DASHSCOPE_API_KEY` | `QWEN_AI_PLATFORM_API_BASE` |
| `modelscope/` | `https://api-inference.modelscope.cn/v1` | `MODELSCOPE_API_KEY` | `MODELSCOPE_API_BASE` |
| `sambanova/` | `https://api.sambanova.ai/v1` | `SAMBANOVA_API_KEY` | `SAMBANOVA_API_BASE` |
| `nvidia_nim/` | `https://integrate.api.nvidia.com/v1` | `NVIDIA_NIM_API_KEY` | `NVIDIA_NIM_API_BASE` |
| `novita/` | `https://api.novita.ai/openai` | `NOVITA_API_KEY` | `NOVITA_API_BASE` |
| `ai21_chat/`, `ai21/` | `https://api.ai21.com/studio/v1` | `AI21_API_KEY` | `AI21_API_BASE` |
| `volcengine/` | `https://ark.cn-beijing.volces.com/api/v3` | `ARK_API_KEY`, `VOLCENGINE_API_KEY` | `VOLCENGINE_API_BASE` |
| `tencent/` | `https://tokenhub-intl.tencentcloudmaas.com/v1` | `TOKENHUB_API_KEY`, `TENCENT_API_KEY` | `TENCENT_API_BASE` |
| `cohere/`, `cohere_chat/` | `https://api.cohere.ai/compatibility/v1` | `COHERE_API_KEY`, `CO_API_KEY` | `COHERE_API_BASE` |
| `huggingface/` | `https://router.huggingface.co/v1` | `HF_TOKEN`, `HUGGINGFACE_API_KEY` | `HF_API_BASE`, `HUGGINGFACE_API_BASE` |
| `bedrock_mantle/` | `https://bedrock-mantle.<region>.api.aws/v1` | `AWS_BEARER_TOKEN_BEDROCK`, `BEDROCK_MANTLE_API_KEY` | `BEDROCK_MANTLE_API_BASE` |
| `cloudflare/` | `https://api.cloudflare.com/client/v4/accounts/<id>/ai/v1` | `CLOUDFLARE_API_KEY`, `CLOUDFLARE_API_TOKEN` | `CLOUDFLARE_API_BASE` |
| `amazon_nova/` | `https://api.nova.amazon.com/v1` | `NOVA_API_KEY`, `AMAZON_NOVA_API_KEY` | `AMAZON_NOVA_API_BASE` |
| `meta/` | `https://api.meta.ai/v1` | `MODEL_API_KEY`, `META_API_KEY` | `META_API_BASE` |
| `friendliai/` | `https://api.friendli.ai/serverless/v1` | `FRIENDLIAI_API_KEY`, `FRIENDLI_TOKEN` | `FRIENDLIAI_API_BASE` |
| `baseten/` | `https://inference.baseten.co/v1` *(8-char ID → dedicated)* | `BASETEN_API_KEY` | `BASETEN_API_BASE` |
| `featherless_ai/` | `https://api.featherless.ai/v1` | `FEATHERLESS_API_KEY`, `FEATHERLESS_AI_API_KEY` | `FEATHERLESS_AI_API_BASE`, `FEATHERLESS_API_BASE` |
| `nscale/`, `galadriel/`, `morph/`, `inception/`, `aiml/`, `edenai/`, `wandb/`, `publicai/`, `veniceai/`, `xiaomi_mimo/`, `scaleway/`, `synthetic/`, `apertis/`, `nano-gpt/`, `poe/`, `chutes/`, `abliteration/`, `gmi/`, `sarvam/`, `assemblyai/`, `aihubmix/`, `crusoe/`, `darkbloom/`, `neosantara/`, `tensormesh/`, `parasail/`, `libertai/`, `empiriolabs/`, `cognition/`, `pinstripes/`, `scx-ai/`, `nadir/`, `ovhcloud/`, `compactifai/`, `gradient_ai/`, `helicone/`, `vercel_ai_gateway/`, `cometapi/`, `datarobot/` | Provider's documented OpenAI-compatible v1 endpoint (selectable in workbench **Add models**) | `<PREFIX>_API_KEY` (plus documented aliases: `SCW_SECRET_KEY`, `STIMA_API_KEY`, `MIMO_API_KEY`, `MODEL_ACCESS_KEY`/`DIGITALOCEAN_TOKEN`, `OVH_AI_ENDPOINTS_ACCESS_TOKEN`, `AI_GATEWAY_API_KEY`/`VERCEL_OIDC_TOKEN`, `DATAROBOT_API_TOKEN`) | `<PREFIX>_API_BASE` (`DATAROBOT_ENDPOINT`, `COMETAPI_BASE_URL`) |
| `databricks/`, `heroku/`, `azure_ai/` | Set `api_base` (`azure_ai/` Claude routes to `/anthropic/v1/messages` with `api-key`) | `DATABRICKS_TOKEN`, `INFERENCE_KEY`, `AZURE_INFERENCE_CREDENTIAL` | `<PREFIX>_API_BASE` |
| `hosted_vllm/`, `litellm_proxy/`, `openai_like/` | Set `api_base` *(key opt)* | `<PREFIX>_API_KEY` *(opt)* | `<PREFIX>_API_BASE` |
| `lm_studio/`, `llamafile/`, `docker_model_runner/`, `lemonade/`, `xinference/`, `oobabooga/` | Localhost defaults (`1234`, `8080`, `12434`, `13305`, `9997`, `5000`) *(key opt)* | `<PREFIX>_API_KEY` *(opt)* | `<PREFIX>_API_BASE` |

- **Special routing:** `huggingface/<provider>/<org>/<model>` sends `<org>/<model>:<provider>`. `bedrock_mantle/<region>/<model>` routes GPT-5/6, Gemma 4, Grok 4 to `/openai/v1` and others to `/v1`. `kimi_code/` uses Anthropic Messages (`x-api-key`, 32,768 max output tokens; personal interactive use only, not batch).
- **Retired/unsupported prefixes:** `github/`, `meta_llama/`, `lambda_ai/`, `hyperbolic/`, `anyscale/`, `empower/`, `clarifai/`, `v0/`, `llamagate/`, and `github_copilot/` (use `copilot/`) fail with guidance (`openai/<model>` + `api_base` works for any OpenAI-compatible gateway).

### Keys that belong to a region

Keys issued for a specific region return HTTP 401 on other hosts; set `api_base` or `<PREFIX>_API_BASE` (the workbench auto-detects the region from the key):

| Prefix | Regional Base URLs (default first) |
|---|---|
| `moonshot/` | International: `https://api.moonshot.ai/v1`; China: `https://api.moonshot.cn/v1` |
| `kimi_code/` | `https://api.kimi.com/coding/v1`; `https://api.kimi.ai/coding/v1` |
| `minimax/` | Global: `https://api.minimax.io/v1`; China: `https://api.minimax.cn/v1` |
| `zai/` | International: `https://api.z.ai/api/paas/v4`; China: `https://open.bigmodel.cn/api/paas/v4` (Coding Plan: `…/api/coding/paas/v4`) |
| `dashscope/` | Beijing `dashscope.aliyuncs.com`, Singapore `dashscope-intl`, US `dashscope-us`, HK `cn-hongkong.dashscope` (`/compatible-mode/v1`); Coding Plan `https://coding.dashscope.aliyuncs.com/v1` |

### Bedrock and Vertex AI

- **`bedrock/<model-id>`:** Calls Amazon Bedrock Converse API (`bedrock-runtime.<region>.amazonaws.com`, SigV4 or Bearer token). Credential order: `api_key` → `AWS_BEARER_TOKEN_BEDROCK` → `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` (+ `AWS_SESSION_TOKEN`) → `AWS_PROFILE` (`~/.aws/{credentials,config}`, `credential_process`, or `aws configure export-credentials`). Region: `AWS_REGION_NAME`/`AWS_REGION`/`AWS_DEFAULT_REGION`/profile/`us-east-1`. Override host via `api_base` or `AWS_BEDROCK_RUNTIME_ENDPOINT`.
- **`vertex_ai/<model>`:** Calls Vertex AI OpenAI-compatible endpoint (`google/<model>`) or Anthropic `rawPredict` (`anthropic_version: 2026-10-21`) for Claude models. Credentials: ADC (`GOOGLE_APPLICATION_CREDENTIALS` → gcloud ADC → `gcloud auth application-default print-access-token`; refused if `use_environment_credentials: false`). Project: `VERTEXAI_PROJECT`/`GOOGLE_CLOUD_PROJECT`; Location: `VERTEXAI_LOCATION`/`us-central1` (`global` uses `aiplatform.googleapis.com`).
- Neither cloud is in the bundled price catalog (costs show unknown). IMDS/workload-identity federation and Bedrock batch/SageMaker are not implemented.

## Retries, budgets, structured output and failures

### Request failures

- Retries transient HTTP errors (`429`, `5xx`, network/timeout) with exponential backoff respecting `Retry-After` and `router_settings.{num_retries, timeout}`. Timeouts retry once and mark cost incomplete.
- Permanent auth failures (`401`, Gemini `API_KEY_INVALID`) exclude that deployment for the run and name the offending env var. Region blocks (`403`) skip the deployment in auto-pools.
- **Budgets:** Enforces `llm.concurrency` (default `10`), `llm.max_requests_per_document` (default `50`), and `llm.max_cost_per_document_usd` (default `0` = unlimited; positive budgets refuse unpriced models before sending).
- **`llm.on_failure`:** `fallback` *(default)* preserves base Markdown with a warning; `fail` fails the item.

### Structured documents and complete long text

- Documents larger than one chunk window (`<= 32,000` chars, further capped to 90% of the smallest enabled deployment's `model_info.max_input_tokens` after prompt) split cleanly on structural boundaries. Protected tokens guard image paths, page/slide markers, and code blocks across LLM enhancement.
- **Structured modes:** OpenAI GPT-5+/6+ and Anthropic Opus/Sonnet/Haiku 4.5 use native JSON schema; OpenAI GPT-4.1, Anthropic Haiku 5.5, and Gemini 3.x Flash try forced named tools then JSON schema; other/custom endpoints use JSON text.
- **Visual documents & repeated tails:** Scanned/screenshot visual enhancement sends batched page images with protected text; detected repetitive hallucinated tails are stripped (and never cached).

## Privacy notices

One-time notices (tracked as empty markers in `MARKITAI_HOME/notices/`, suppressed in `--quiet`, `serve`, `mcp`, bindings):

| Marker | Shown once before |
|---|---|
| `remote-images` | First non-loopback LLM request carrying images (screenshots, `--alt`/`--desc`, OCR pages) |
| `remote-strategy-<service>` | First URL sent to an explicit `-s defuddle\|jina\|cloudflare` |
| `remote-fetch` | First `auto` remote fallback under explicit `fetch.remote_consent: always` |

## Provider Batch API

```sh
markitai ./docs --llm --llm-batch -o out/                    # submits & polls (--llm-batch-timeout, default 3600 s, min 60 s)
markitai --llm-batch-collect <batch-id> -o out/ -c cfg.json  # collect later (no input dir needed)
markitai --llm-batch --resume -o out/                        # resume/reconcile unique unfinished batch
```

- **Scope:** Supports **OpenAI Batch API** and **Anthropic Message Batches** (`POST /v1/messages/batches`, `anthropic-version: 2026-10-21`) for single-deployment structured text directory batches (no `--pure`, `--ocr`, `--screenshot`, `--alt`, `--desc`, or multi-chunk docs). One unfinished batch per output dir; priced at **50%** catalog batch rates. Positive `max_cost_per_document_usd` is refused at submit time (allowed at collection).
- **Durability & safety:** State lives in `out/.markitai/provider-batches/attempt-<UUID>`. Persists plans, upload digest, and `creating` phase before the non-idempotent create call; reconciles uncertain creates by exact nonce/custom-ID proof without double-submitting. Verifies base file digests and output ownership receipts before publishing. Exits `2` while pending, `0` on completion, `10` on item failure under `fail`, `1` on protocol/storage error (`--json` supported on submit, not collect).
- **Legacy 1.x batches:** Uncollected Python 1.2 batches in `out/.markitai/batch-<ID>/` can be collected directly via `--llm-batch-collect ID` or `--llm-batch --resume` (read-only import, preserving 1.x placeholders and image analyses).
- **Transport bounds:** `50,000` requests, `200 MB` input, `8 MiB`/line, `1 MiB` control response, `256 MiB` combined results; redirects and auto-retries disabled.
