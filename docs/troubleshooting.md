---
website: false
---

# Troubleshooting

Start with `markitai doctor` (add `-c FILE` for a specific config; `--json` for scripts). It checks browser, LibreOffice, local OCR, readers, service, and configured models without network calls. Where `"fixable": true`, `markitai doctor --fix` installs or repairs the component.

## Exit status

| Status | Meaning |
|---|---|
| `0` | Success (including `--dry-run` and supported skips) |
| `1` | Single-item failure or runtime error (missing input, missing model, config error) |
| `2` | Usage error (stderr only, no `--json`) or pending provider Batch job |
| `10` | Directory or `.urls` batch completed with `>= 1` failed item (see `out/.markitai/reports/`) |
| `130` / `143` | Ctrl-C / Ctrl-Break (`SIGINT`) or `SIGTERM` / Windows console close |

Early-closed stdout pipes (`markitai big.txt | head -1`) exit cleanly; real write failures (full disk) print `✗ Cannot write to standard output: …` and exit `1`. Stderr prefixes: `✗` error, `!` warning, `→` action, `•` fact, `○` skip (ASCII `x ! > - o` when non-UTF-8; file logs use `Error:`/`Warning:`). See [CLI styling](cli.md#terminal-output).

## Files, formats and Office

| Symptom / Message | Cause & Fix |
|---|---|
| Image produces no output (`! Skipped ... image_only`) | Standalone images have no text; exits `0`. Add `--ocr` or `--llm`. Empty images and detected corruption produce errors. See [image checks](images.md#standalone-inputs). |
| `✗ File is empty (0 bytes)` | Non-text formats need bytes (empty `.txt`/`.md`/`.csv`/`.tsv` still convert). |
| `✗ The file appears to be damaged or truncated` | Incomplete ZIP container (`.docx`/`.xlsx`/`.pptx`/`.epub`) or broken PDF xref; re-download or re-save. |
| `✗ This is not an <FMT> ...` | File extension disagrees with magic bytes (e.g. gzip, RAR, HTML saved as `.epub`); decompress or rename. |
| `! The content is a PDF document although ...` | Extension/content mismatch between document types; converted by real type, but rename for OCR/screenshots. |
| `Expected text but found …` | Check the actual file type. Decompress an archive or export the source as text. |
| `Incomplete … character at end of input` | The readable prefix was kept. Get a complete copy to restore the end of the file. |
| `Unclosed quoted field` | Check the reported record and its closing quote. Following lines may belong to the same field. |
| `✗ Unsupported file format: '.xyz'` | Extension unrecognized; error lists all 61 supported extensions. |
| `! ... need LibreOffice (soffice on PATH)` | Office screenshots/VLM OCR require LibreOffice (`brew install --cask libreoffice` / `winget install --id TheDocumentFoundation.LibreOffice --exact`). Text still converts with warning unless `--screenshot-only` (which fails). See [Office rendering](pdf-rendering.md#office-page-rendering). |

## PDF and local OCR

| Symptom / Message | Cause & Fix |
|---|---|
| `! PDF pages ...: native text was not recovered` or `! PDF is scanned` | Scanned/image-only pages (`>=90%` triggers single scanned-PDF notice). Re-run with `--ocr`. |
| `! PDF pages ...: OCR found no text` | Blank/separator pages or text too faint/small; check page or set `ocr.lang`. |
| `! PDF pages ...: read from the invisible OCR text layer` | Searchable scan's embedded OCR layer was validated and reused (uncheckable images like JBIG2/CCITT note this). Force fresh OCR with `--ocr --config-json '{"ocr":{"per_page_routing":false}}'`. |
| `! PDF page N: invisible OCR text layer ... does not line up` | Misaligned/hidden layer rejected; treated as scan — re-run with `--ocr`. |
| `! PDF page N: N text runs could not be decoded` | Missing/unusable font CMap (or `U+FFFD` / glyph-index-only); re-run with `--ocr`. Standard CJK CMaps decode natively. |
| `✗ Native PDF conversion failed: ... encrypted` | Open-password protected PDF (no password flag); remove open password first. Owner-only restrictions convert normally. |
| First local OCR is slow / fails on Linux/Windows | Paddle downloads models on first run; pre-install via `markitai doctor --fix`. macOS Vision compiles models (~20 s first run) and fails in VMs/Rosetta (`Vision reported failure without an error`) or blocked sandbox (`missingError`) — use default `MARKITAI_OCR_BACKEND=paddle`. |
| `Vision stopped responding` | macOS Vision hung and hit timeout; retry or use `MARKITAI_OCR_BACKEND=paddle`. |
| `✗ ocr.lang is not supported by ... Vision` | Use a Vision-supported code (`en`, `zh`, `ja`, `de`; [OCR languages](ocr.md#language-selection)). |
| HEIF / AVIF unsupported error | Built-in decoders reject inter-predicted HEIF sequences, 16-bit extended HEIF, or AVIF `iovl` overlays. |

## LLM and pricing

| Symptom / Message | Cause & Fix |
|---|---|
| `✗ No model configured` / `✗ <VAR> is not set` | Set provider API key in env, `./.env`, or `MARKITAI_HOME/.env`, then run `markitai init --yes` or configure `llm.model_list`. |
| `LLM returned HTTP 401` / `403: not available in this region` | Key rejected (message names env var) or region-blocked (e.g. OpenRouter); switch model/provider or pin `MODEL`. |
| `LLM request failed: connection refused / DNS / TLS / timed out` | Check local server port (`api_base`), DNS, `HTTPS_PROXY` / `SSL_CERT_FILE`, or `router_settings.timeout`. Timeouts retry once (cost marked incomplete). |
| `LLM provider withheld the answer (RECITATION)` | Gemini copyright filter on widely copied scans; scanned pages auto-retry structured mode once, otherwise switch model or use `llm.on_failure: fallback`. |
| `LLM output was truncated: reasoning used all N tokens` | Lower/clear `litellm_params.reasoning_effort` or increase `max_tokens` ([LLM](llm.md#providers-and-request-parameters)). |
| `! Cost is incomplete: ...` | Model/custom `api_base` absent from [price catalog](pricing.md) or provider omitted usage counts; `cost_usd` is a partial subtotal, not free. |

## Web fetching, browser and Cloudflare

| Symptom / Message | Cause & Fix |
|---|---|
| `✗ HTTP 404/410/401/403/429/5xx` | `401`/`403` retry once with desktop-browser headers; transient pre-send connection/TLS drops retry twice; other HTTP statuses report immediately (`404`/`410` never trigger remote fallback). Persistent `401`/`403` means the site requires login or blocks bots. |
| `✗ ... refuses automated clients` / `served a verification/login page` | Anti-bot/login sites (Zhihu, WeChat, Douban, Bilibili, Weibo, Toutiao, Reddit, Quora, Stack Overflow, Medium, Hashnode, Cloudflare checks, and age-restricted/login-walled X posts). Save HTML from your browser (not MHTML) and convert locally, or pass `fetch.playwright.cookies` with `-s playwright` (for age-restricted/login-walled X posts, also `-s defuddle` or `fetch.remote_consent`; [Fetch Policy](fetch-policy.md#sites-that-refuse-automated-clients)). |
| `The jina/defuddle service was shown ...` / cached snapshot warning | Remote service hit anti-bot page (fails over cleanly) or served stale cache (pass `--no-cache` for Jina `X-No-Cache: true`; defuddle caches up to 5 min). |
| `✗ The page needs JavaScript` | Use `-s playwright` or default `-s auto`. |
| `Chromium is not installed` / `does not start as root` / slow start | Run `markitai doctor --fix` or set `MARKITAI_BROWSER_EXECUTABLE`. On Linux, never run as root (Chromium sandbox). On Windows, retry after AV scans new binary. |
| Garbled webpage text | Encoding mismatch; re-fetch with `-s playwright` or save as UTF-8 ([Fetch Policy](fetch-policy.md#static-fetching)). |
| `Remote fetching is disabled by policy` / `auto` stays local | `--no-remote-fetch`, `MARKITAI_NO_REMOTE_FETCH=1`, `remote_consent: never`, or `local_only_patterns` blocked remote services. To let `auto` fall back remotely, explicitly run `markitai config set fetch.remote_consent ask` (or `always`). |
| `Cloudflare needs an API token and an account ID` | Set `fetch.cloudflare.api_token` + `account_id` (or `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`) with Browser Rendering Edit + Workers AI Read permissions. |

## Output, batches and terminal

| Symptom / Message | Cause & Fix |
|---|---|
| Output named `….v2.md` | Default `output.on_conflict` is `rename`. Change to `overwrite` or `skip` via `config set` or `--config-json`. |
| Missing images on stdout | Saved to `MARKITAI_HOME/assets/blobs/` (`file://` links); check `image.stdout_persist` / symlink errors, or use `-o out/` for portable relative links. |
| Unexpected URL filename | Uses last path segment + identifying query param (`?id=`, `?v=`, `?p=`) or `<user>-status-<id>.md` for X; use `-o name.md` for single URLs ([output](output.md#names-from-urls)). |
| `.markitai/ownership/` left in output dir | Empty lock files kept intentionally to prevent concurrent lock-domain splits; harmless, delete output dir if unused ([output](output.md#atomic-publication-and-ownership)). |
| Hidden files / `node_modules` / `~$` skipped | Skipped by default in directory batches; include explicitly via `-g '.notes/**/*.md'` or pass the folder directly. |
| Batch interrupted / `--resume` mismatch | Re-run exact command with `--resume`. Changed compared flags start a new batch or fail naming differing options; use a new `-o` dir after model/prompt changes. |
| `✗ Cannot expand ~` / literal `~` dir | Leading `~` in `-o`/`output.dir` requires `HOME`; write `./~` for a literal tilde folder. |
| No progress line / `+` instead of `✓` on Windows | Progress requires interactive stderr (off under `-q`, `--json`, `TERM=dumb`). In PowerShell pipes, run `[Console]::OutputEncoding = [Text.Encoding]::UTF8` (cmd: `chcp 65001`). |
| `error: --playwright has been removed` | Use `-s playwright` (likewise `static`, `jina`, `defuddle`, `cloudflare`). `--kreuzberg` is removed (RTF is native). |
| `✗ Interactive configuration requires a terminal` | Use `config set` or `init --yes` in non-interactive scripts. |
| `✗ Configuration file does not exist` | `-c` requires an existing file (except `config set`/`edit`); check `markitai config path`. |

## Caches, logs and state

- **Caches:** `markitai cache stats` / `markitai cache clear -y` (`--no-cache` bypasses reads for one run).
- **File logs:** Enable via `MARKITAI_LOG_DIR` or `--config-json '{"log":{"dir":"./logs"}}'` + `--log-level DEBUG`.
- **State root (`MARKITAI_HOME`, default `~/.markitai`):** Holds `config.json`, `.env`, `conversion_cache.db`, `cache.db`, `fetch_cache.db`, `learned_spa_domains.db` (these four follow `cache.global_dir`), `browsers/`, and `serve/jobs/`. Batch reports and resume state live in `<output>/.markitai/`.
- **Proxies:** `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY`, else system manual proxy ([Proxies](configuration.md#proxies)).

## Reporting a problem

Include `markitai --version`, OS/arch, `markitai doctor --json`, exact command, and error text. Never include `--show-secrets` output or raw credentials.
