# Configuration

> 中文用户请查阅 [markitai.dev 中文配置说明](https://markitai.dev/zh/guide/configuration)。

Markitai configuration is a UTF-8 JSON object containing only overrides over built-in defaults. CLI, `serve`, `mcp`, and language bindings share one schema, precedence order, and validator. Structural validity does not guarantee an optional backend (browser, LibreOffice, OCR models, LLM credentials) is installed or reachable.

## File selection and precedence

Exactly **one** config file is loaded per run (never merged across files), chosen in order:

1. `-c / --config PATH` (must exist; `config set`/`edit` can create it)
2. `MARKITAI_CONFIG` (missing path warns and falls back to defaults without reading lower-priority files)
3. `./markitai.json` in the current directory — **security rule:** models/connections there with a custom `api_base` never read environment keys or `env:` references (substituted with `markitai-no-key` and warned once); put credentials inline or move the config to user scope / `-c`
4. `MARKITAI_HOME/config.json` (default `~/.markitai/config.json`)
5. Built-in defaults

Files must be regular files `<= 8 MiB`; symlinks (e.g. dotfiles) are followed and preserved via atomic target replacement on save. Effective override order: **CLI flags → `MARKITAI_*` switches → `-p/--preset` → `--config-json` (deep object merge) → selected config file → defaults**.

## Commands and minimal example

```sh
markitai init --yes                    # create user config with detected models (LLM off)
markitai init --local --yes            # create ./markitai.json
markitai config path                   # show selected file
markitai config list -f table          # json (default), yaml, or table; secrets redacted
markitai config get output.on_conflict
markitai config set output.on_conflict overwrite
markitai config set 'llm.model_list[0].litellm_params.model' openai/gpt-4.1-mini
markitai config validate markitai.json
markitai config edit                   # interactive terminal editor
```

```json
{
  "llm": {
    "enabled": true,
    "model_list": [
      {
        "model_name": "default",
        "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "env:OPENAI_API_KEY"}
      }
    ]
  },
  "output": {"on_conflict": "overwrite"},
  "ocr": {"lang": "zh"},
  "log": {"dir": "~/.markitai/logs"}
}
```

`~/.markitai/...` paths automatically redirect under `MARKITAI_HOME` when set; custom paths stay literal. `init` detects subscription CLIs (`COPILOT_CLI_PATH`, `CLAUDE_CLI_PATH`, `CODEX_CLI_PATH`, `CURSOR_AGENT_CLI_PATH`, `AGY_CLI_PATH`, or `PATH`) without launching them or guessing subscription model names; use `markitai auth <provider> status` ([subscriptions](subscriptions.md)).

## Common settings

| Key | Default | Purpose |
|---|---|---|
| `output.dir` | `null` | Default batch output dir when `-o` omitted (single files stay on stdout) |
| `output.on_conflict` | `rename` | Existing target policy: `rename` (`.v2`), `overwrite`, or `skip` |
| `output.profile` / `output.format` | `null` / `markdown` | `rag\|obsidian\|okf` ([output](output.md)) / `json` ([JSON output](json-output.md)) |
| `output.page_markers` / `output.text_only` | `false` / `false` | Keep PDF/slide markers / recognized text only for images & PDFs ([images](images.md#text-only)) |
| `output.report` | `null` | Batch report toggle (`null` = on for batches, off for single inputs) |
| `llm.enabled` / `llm.keep_base` | `false` / `false` | Enable LLM enhancement / keep unenhanced `.md` alongside `.llm.md` |
| `llm.model_list` | `[]` | Deployments; empty auto-selects from `MODEL`, signed-in subscriptions, then provider API keys ([LLM](llm.md#providers-and-request-parameters)) |
| `llm.model_list[].model_info.max_input_tokens` | `null` | Caps chunking window across enabled deployments (90% after prompt, never > 32,000 chars) |
| `llm.model_list[].litellm_params.reasoning_effort` | `null` | `none\|minimal\|low\|medium\|high\|xhigh\|max\|ultra` (`anthropic/`, `kimi_code/`, `bedrock/`, and `azure_ai/` Claude accept only `none`; subscription CLIs validate dynamically against each CLI/model's supported levels and forward it when set) |
| `llm.on_failure` / `llm.concurrency` | `fallback` / `10` | Keep base `.md` with warning vs fail / max concurrent LLM requests |
| `llm.max_requests_per_document` / `max_cost_per_document_usd` | `50` / `0` | Per-document request and USD caps (`0` = unlimited; [pricing](pricing.md)) |
| `image.compress` / `format` / `quality` / `max_width` | `true` / `jpeg` / `75` / `1920` | Asset compression (JPEG/WebP quality; lossless alpha in WebP; PNG ignores quality) |
| `image.alt_enabled` / `image.desc_enabled` | `false` / `false` | LLM image alt text and `images.json` descriptions |
| `image.stdout_persist` / `stdout_persist_dir` | `true` / `~/.markitai/assets` | Persist stdout images to `blobs/` with `file://` URIs ([images](images.md#images-on-stdout)) |
| `ocr.enabled` / `ocr.lang` | `false` / `en` | Local/VLM OCR and language (`en` uses backend-specific CJK fallback; [OCR](ocr.md#the-default-language)) |
| `security.pdf_sanitize` | `warn` | Hidden PDF text policy: `off`, `warn`, or `remove` ([PDF](pdf.md#hidden-text-policy)) |
| `screenshot.enabled` | `false` | Render page/URL screenshots (`--screenshot`) |
| `batch.concurrency` / `url_concurrency` | `10` / `5` | Concurrent file / URL conversions |
| `batch.scan_max_depth` / `scan_max_files` | `5` / `10000` | Directory recursion bounds |
| `cache.enabled` / `fetch_ttl_seconds` | `true` / `86400` | LLM & web-page cache toggle / unvalidated fetch TTL ([cache](cache.md)) |
| `fetch.strategy` / `fetch.remote_consent` | `auto` / `always` | URL strategy / remote consent (`ask\|always\|never`; `auto` remote fallback requires *explicit* config `always` or `ask`, see [fetch](fetch.md#strategy-order-and-remote-fallback)) |
| `fetch.policy.strategy_priority` / `max_strategy_hops` | `null` / `5` | `auto` strategy order & hop cap; overridable per host in `fetch.domain_profiles` |
| `fetch.policy.local_only_patterns` | `[]` | Hosts never sent to remote fetchers (`NO_PROXY` syntax; inherits `NO_PROXY` by default) |
| `fetch.fallback_patterns` | 6 social domains | Browser-first host list in CLI `auto` (effective only when explicitly configured) |
| `fetch.cloudflare.api_token` / `account_id` | `null` | Cloudflare credentials (`env:NAME` or `CLOUDFLARE_API_TOKEN`/`ACCOUNT_ID`) |
| `log.dir` / `log.level` / `history.record` | `null` / `INFO` / `false` | File logging and CLI history recording |
| `update.check` | `true` | Daily background update check (`false` or `MARKITAI_NO_UPDATE_CHECK=1` disables auto-check) |

Built-in presets (`minimal`, `standard`, `rich`) can be extended or overridden in `presets` (case-insensitive). `temperature`, `top_p`, and `top_k` are never sent to providers (Anthropic `2026-10-21` rejects them; setting them on Anthropic/Vertex Claude warns once).

### Compatibility keys runtime status

`config validate` warns (stderr `!`, exit `0`) when a valid no-op compatibility key is explicitly configured:

| Key | Status | Alternative |
|---|---|---|
| `batch.heavy_task_limit` | No-op (warns if set) | Use `batch.concurrency` / `-j`, `llm.concurrency`, `batch.url_concurrency` |
| `office.macos_fallback` | No-op (warns if set) | Office text is native; screenshots use LibreOffice ([rendering](pdf-rendering.md#office-page-rendering)) |
| `image.stdout_fetch_external` | No-op (warns if set) | Use `image.stdout_persist` or `-o DIR` |
| `fetch.fallback_patterns` | Active only if explicitly set | Built-in default list is inactive; ignored by `serve`, `mcp`, bindings |
| `fetch.remote_consent` | Caller-scoped | `auto` remote fallback needs explicit `always`/`ask` in CLI (`always` only in `serve`; never in `mcp`/bindings) |

## Environment variables and `.env` security

| Variable | Effect |
|---|---|
| `MARKITAI_HOME` / `MARKITAI_CONFIG` | Isolate state root (resolved once from startup cwd if relative) / config file path |
| `MARKITAI_PURE` / `MARKITAI_RECORD_HISTORY` | Enable pure mode (`1\|true\|yes\|on`) / toggle history recording |
| `MARKITAI_NO_REMOTE_FETCH` / `MARKITAI_NO_VLM_OCR` | Block remote extraction services / force local OCR text before LLM |
| `MARKITAI_LOG_DIR` / `MARKITAI_LOG_FORMAT` | Override `log.dir` and `log.format` (`text\|json`) |
| `MARKITAI_SERVE_TOKEN` | Fixed `serve` bearer token (process env only, never `.env`) |
| `MARKITAI_LANG` | Terminal language (`zh*` = Chinese, other = English) |
| `MARKITAI_BROWSER_EXECUTABLE` / `PLAYWRIGHT_BROWSERS_PATH` | Chrome/Chromium binary / extra Playwright browser cache dir |
| `MODEL` | Fallback model when `llm.model_list` is empty |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` (`ANTHROPIC_AUTH_TOKEN`), `GEMINI_API_KEY` (`GOOGLE_API_KEY`), `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` (`OR_API_KEY`) | Built-in provider keys (join auto-detected pool) |
| `AWS_*` / `GOOGLE_APPLICATION_CREDENTIALS`, `VERTEXAI_PROJECT`, `VERTEXAI_LOCATION` | Bedrock / Vertex AI credentials ([LLM](llm.md#bedrock-and-vertex-ai)) |
| `AZURE_API_KEY`, `AZURE_API_VERSION`, `OLLAMA_API_KEY`, `<PREFIX>_API_KEY`, `<PREFIX>_API_BASE`, `OPENAI_BASE_URL` | Provider credentials and custom endpoints ([LLM](llm.md#openai-compatible-prefixes)) |
| `JINA_API_KEY`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | Optional Jina / Cloudflare credentials (used only when unset in config) |
| `COPILOT_*`, `CLAUDE_*`, `CODEX_*`, `GH_TOKEN`, `GITHUB_TOKEN` | Subscription runtime paths & tokens ([subscriptions](subscriptions.md)) |
| `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY` | Network proxies ([fetch](fetch.md#proxies)) |

**Dotenv resolution & sandboxing:** Values resolve from process env → `./.env` → `MARKITAI_HOME/.env` (first wins, host env never mutated). Because `./.env` may come from an untrusted checkout, it **cannot** set executables, paths, endpoints, proxies, home dirs, or credential files (`*_PATH`, `*_EXECUTABLE`, `LD_*`, `DYLD_*`, `NODE_OPTIONS`, `PYTHON*`, `*_API_BASE`, `*_BASE_URL`, `*_ENDPOINT`, `*PROXY*`, `HOME`, `*_HOME`, `*_CONFIG_DIR`, `XDG_*`, `TMP*`, `AWS_*_FILE`, `GOOGLE_APPLICATION_CREDENTIALS`, `CLOUDSDK_CONFIG`, `MARKITAI_CONFIG/HOME/LOG_DIR`, TLS cert bundles); ignored keys are warned once on stderr. `MARKITAI_HOME` and `MARKITAI_SERVE_TOKEN` are read from process env only. Legacy `MARKITAI_PDF_WORKERS` and `MARKITAI_STATIC_HTTP` are ignored.

## Validation, editing and `env:` references

- **Targeted edits:** `config set` uses dot/index paths (`llm.model_list[0].litellm_params.weight`), rejects unknown keys and out-of-range indices, preserves existing unknown extension keys, validates before atomic write, and rejects combining with `--config-json`. `config edit` requires a terminal.
- **Redaction:** `list`/`get`/`set` mask keys, tokens, passwords, cookies, and HTTP headers while keeping `env:VAR` names and `scheme://host:port` for API bases (`--show-secrets` reveals raw values — never paste in issues).
- **`env:VAR` resolution:** Preserved verbatim on load (browser settings API rejects client-submitted `env:` secrets; see [service settings](service-settings.md)). At runtime, strict callers (`-s/-b cloudflare`, required provider keys) fail on missing vars; optional callers return `None` without falling back to alternate env names.
- **One-time privacy notices** (`MARKITAI_HOME/notices/`): Shown once per remote fetch service on first use, once on first non-loopback image LLM request, and once on first `auto` remote fallback (suppressed in `--quiet`, `serve`, `mcp`, bindings; [LLM](llm.md#privacy-notices)).
- **Numeric bounds:** Integers must fit signed/unsigned 64-bit bounds; non-finite floats are rejected. Validation reports the first failing field.
