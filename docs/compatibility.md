# Compatibility and migration

Markitai 2.0 is the Rust rewrite of Python Markitai 1.2.0, distributed as standalone executables (with setup scripts) and six-platform PyPI wheels ([bindings](bindings.md#installation)). Output quality takes precedence over byte-for-byte parity with 1.x; release compatibility rules are in [versioning](versioning.md).

## Commands and configuration

Entry points remain `markitai`, `mkai`, and `markitai-mcp` (`markitai mcp`). Python wheel extras (`ocr`, `serve`, `mcp`, `claude-agent`, etc.) remain accepted no-op names. One config file is loaded per run; `MARKITAI_HOME` isolates Markitai state (not external subscription CLI login stores). Unsupported requests return explicit errors.

## Deliberate differences (2.0 vs 1.2)

| Area | Markitai 2.0 behavior |
|---|---|
| **Runtime** | Pure Rust core (no Python needed). Optional JS rendering needs Chrome/Chromium; Office page images need LibreOffice; local OCR uses Paddle models (or macOS Vision). |
| **Stdout images** | Persisted under `MARKITAI_HOME/assets/blobs/` with `file://` links; no source symlink index ([images](images.md#images-on-stdout)). |
| **Office & PDF** | Complete-sheet workbook screenshots include hidden/empty sheets (not print pagination); Numbers is table-only. Native PDF layout, hidden-text sanitization, and OCR routing ([PDF](pdf.md), [OCR](ocr.md)). |
| **`serve` auth** | Startup bearer token required for **all** API clients including loopback unless `--no-auth` is passed ([serve](serve.md)). |
| **Remote fetch** | Opt-in: built-in `fetch.remote_consent: always` keeps `auto` local unless explicitly written in config (`markitai config set fetch.remote_consent always`); default `fetch.fallback_patterns` is inactive. User-token jobs never use remote services ([fetch](fetch.md#strategy-order-and-remote-fallback)). |
| **Cloudflare** | `serve` requires explicit per-request consent; Cloudflare charges are excluded from LLM cost totals. |
| **Output & symlinks** | Native ownership receipts protect concurrent batches. Directory batches skip symlinks by default (`skip_reason: "symlink"`); set `output.allow_symlinks: true` to follow ([output](output.md#atomic-publication-and-ownership)). |
| **Caching** | Content/model/prompt-keyed native cache; legacy 1.x rows remain inspectable but are not reused as typed answers. |
| **ChatGPT login** | Uses official Codex CLI (`npm install -g @openai/codex` + `markitai auth chatgpt login`), not LiteLLM's `~/.config/litellm/chatgpt/` device-code login ([ChatGPT](subscription-chatgpt.md)). |
| **Bindings** | Python, Node.js, and Go share the core conversion envelope with idiomatic APIs; Windows Go/cgo packages are not delivered ([bindings](bindings.md)). |

## Coming from Python markitai 1.2

Scripts written for 1.2 should check these changes:

- **Page & slide markers:** Omitted by default (1.2 always wrote `<!-- Page number: N -->` / `<!-- Slide number: N -->`). Pass `--page-markers` or set `output.page_markers: true` (`rag` profile always keeps `<!-- page: N -->`).
- **Exit codes & streams:** Usage errors exit `2` (was `0`/`1`). Standalone images without `--ocr`/`--llm` skip with exit `0` (was `1`). `--llm` with no usable model fails fast with exit `1` before converting (`--dry-run` warns). `✓ Wrote ...` prints to **stderr** so stdout stays clean ([exit codes](troubleshooting.md#exit-status)).
- **Batch-only flags:** Fail fast on incompatible inputs instead of being ignored: `--resume` on single file/URL exits `1`; `-g`/`--max-depth` on non-directory exits `2`; `--llm-batch` on non-directory, `--llm-batch-timeout` without `--llm-batch`, or `--llm-batch-collect` with an input exits `2`.
- **Asset & screenshot names:** Extracted images are content-hashed (`.markitai/assets/<hash>.jpg`, PNG/HEIC compressed to `.jpg` when `image.compress` is on); slide screenshots use `<deck>.pptx.page0001.jpg`. Read names from Markdown, `images.json`, or `-f json`.
- **Office screenshots:** Requires LibreOffice on all platforms (`office.macos_fallback` is a warned no-op; no COM/AppleScript Office automation).
- **Removed knobs:** `doctor --timings`, `doctor --suggest-extras`, `MARKITAI_PDF_WORKERS`, `MARKITAI_STATIC_HTTP`, `image.stdout_fetch_external` (warned no-op), `batch.heavy_task_limit` (warned no-op; use `-j`).

## Limits and validation

Unsupported options fail explicitly; non-empty output does not guarantee every element was recovered (inspect warnings and screenshots for scans, formulas, and complex layouts). Fixture tests do not certify live provider credentials, entitlements, or performance on other corpora.
