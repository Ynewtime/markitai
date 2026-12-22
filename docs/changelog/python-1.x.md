# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-09-28

### Added

- **`llm.on_failure`:** Keep base `.md` with a warning on LLM failure by default, or set `"fail"` to fail the item.
- **Actionable warnings everywhere:** Surface scanned pages, hidden PDF text, OCR/screenshot/slide/LLM failures in stderr, `--json`, web UI, Python API, and MCP.
- **Batch & cache upgrades:** `--resume` for `.urls` lists, Ctrl-C state saving, `--json` `--llm-batch` handoff fields, `cache.fetch_ttl_seconds` (24 h default), `markitai.enable_worker_processes()`, and exported API error classes.

### Changed

- **Faster PDF, LLM & web batches:** Up to 4× faster PDF conversion via worker processes, overlapped LLM batch conversion with chunked long-document enhancement, and 1,000-item web jobs (up from 50).
- **OCR, permissions & naming:** Reading-order OCR (RapidOCR `>=3.9`), umask-respecting output permissions (`0644`), `-c`/`--config-json` on subcommands, collision-free image naming per resolved output, and Defuddle 0.19.4 web extraction parity.

### Fixed

- Fixed batch self-ingestion and resume overwrites, LLM placeholder loss and refusal caching, `--llm-batch` collection and Anthropic images, web charset decoding and redirect links, screenshot timeouts, multi-frame TIFFs, web Ctrl-C/retry/delete races, and MCP error reporting.

## [1.1.0] - 2026-09-14

- **~6× faster overall:** Cut startup overhead and redundant parsing across URLs (5.8×), Office/PDF (5.6×), and batches (6.6×) with unchanged output quality.
- **Proxies, X & profiles:** Fixed public URL detection behind Fake-IP proxies (Clash), faster browserless X extraction when remote fetch is allowed, partial domain-profile overrides, and once-per-user remote/VLM notices.

## [1.0.1] - 2026-09-10

### Added

- `--json` machine-readable results, `--no-remote-fetch`, `--log-level`, and MCP output profiles with bounded batch concurrency.

### Changed

- Switched `markitai serve` sign-in URLs to `#token=`, redacted secrets by default in `config` commands (`--show-secrets` to reveal), streamlined the web UI, and moved CLI progress to stderr.

### Fixed

- Fixed MCP filename collisions, stale LLM results, retry/restart state and concurrent ZIP downloads, public-destination pinning for anonymous remote jobs, batch artifact/profile retention, and exit-code consistency.

## [1.0.0] - 2026-09-09

### Added

- **Python library & MCP server:** Added `markitai.convert` / `aconvert` returning `ConversionOutput`, bundled stdio MCP server (`markitai mcp` / `markitai-mcp`), and MCP Registry support.
- **Output profiles & `--llm-batch`:** Added `--profile rag|obsidian|okf` (CLI and web UI) and half-price OpenAI/Anthropic `--llm-batch` including images and screenshots.
- **Cost & vision controls:** Added `llm.max_requests_per_document`, `llm.max_vision_pages_per_document`, `llm.max_cost_per_document_usd`, explicit VLM-OCR naming/opt-out (`MARKITAI_NO_VLM_OCR=1`), tiled long screenshots, LaTeX math prompts, and `--record-history`.
- **More native formats & tools:** Added base-wheel support for `.tsv`, `.xml`, `.rst`, `.org`, `.tex`, `.odt`, `.ods`, and native `.rtf`, plus `markitai[legacy]` for `.doc`/`.ppt`, Substack extraction, Linux desktop proxy discovery, explicit boolean flag negations, `/llms.txt`, and `NOTICE` license auditing.

### Changed

- **Slimmer install & unified internals:** Moved RapidOCR behind `markitai[ocr]` and dropped OpenCV (install shrunk 155 MB), unified LLM routing (`MarkitaiRouter`), URL pipelines, and provider tables, enabled prompt caching, lazy-loaded converters, pinned `pymupdf4llm>=1.28.2`, updated Defuddle parity to 0.19.3, and let `--no-pure` beat `MARKITAI_PURE`.

### Removed

- Removed Windows/macOS Office automation, the `kreuzberg` extra/backend, deprecated fetch flag aliases (`--playwright`, `--defuddle`, `--static`, `--jina`, `--cloudflare`, `--kreuzberg` — use `-s`/`-b`), unused page prompt keys, and FFmpeg checks.

### Fixed

- Fixed OpenAI default model freshness, Azure `api_version`, `--ocr` page markers, failure-path output profiles, `--llm` without config, `--resume` state persistence, reasoning-model batch calls, router fallbacks, Claude/truncated-response cost accounting, prompt-keyed caching, CMYK JPEGs, `screenshot.viewport_*`, `NO_PROXY` enforcement, mobile composer/options grouping, and packaged `LICENSE`/`NOTICE`.

### Security

- Required access-token authentication for `markitai serve`, blocked SSRF to private/metadata addresses on `--host 0.0.0.0` with a LAN warning, and enforced `fetch.remote_consent=ask` on X enrichment.

## [0.23.0] - 2026-07-18

### Added

- **Web preview PDF export:** Print rendered Markdown to clean A4 PDF with optional headers/footers and repeating table headers.

### Changed

- Made the web workspace responsive for phones and narrow windows (`<=780px`), and moved batch download next to conversion options.

### Fixed

- Blocked cross-origin/DNS-rebinding requests on `markitai serve` (`--allowed-host`), fixed in-place retries, OCR threshold leakage across batches, encoded image alt-text matching, X quote truncation, provider API-base edits, and history archive cleanup.

## [0.22.0] - 2026-07-14

### Added

- **`markitai serve` local web workspace:** Upload files/folders, submit URLs, configure and test LLM providers, retry/compare Base vs. LLM results, copy CLI commands, and browse 7-day history.

### Fixed

- Fixed embedded-image analysis for PDFs with spaces/parentheses in filenames and Windows URL path separators in web downloads.

## [0.21.1] - 2026-07-12

### Fixed

- Excluded Linux-only `litellm 1.92.0` so macOS and Windows installs stop attempting a Rust sdist build.

## [0.21.0] - 2026-07-12

### Changed

- Converted `.xls` in pure Python (`xlrd`, no Excel/LibreOffice required), scoped persistent LLM cache to the active model pool, added full transport retries to structured LLM calls, added vision enhancement for `.urls` batches, and modularized fetch/LLM/CLI internals.

### Removed

- Dropped Python 3.14 (`requires-python` narrowed to `>=3.11,<3.14`) and Excel COM/AppleScript automation.

### Fixed

- Fixed cross-session LLM cache key mismatch, macOS Word/PowerPoint AppleScript document binding and post-update launch recovery, truncated-response cache poisoning, `-I` config errors, `defuddle` proxy client rebuilds, `weight: 0` cache scoping, and Copilot JSONC auth parsing.

## [0.20.0] - 2026-07-10

### Added

- Optional macOS Microsoft Office fallback (`office.macos_fallback`) for legacy Office and PPTX slide rendering when LibreOffice is absent.

### Changed

- Enabled automatic remote fallbacks for public URLs (private/credentialed URLs stay local), made `doctor` test real capabilities, kept existing config by default in `markitai init`, and led onboarding with `setup.sh`/`setup.ps1`.

### Fixed

- Fixed `--quiet` consistency, standalone image exit status without OCR/LLM, installer rerun behavior, homepage dark command contrast, and platform-scoped ONNX Runtime pins.

### Security

- Redacted secrets by default in `config list`, stripped URL credentials from logs/diagnostics/output names, isolated macOS Office staging, and skipped optional installs in headless setup unless `MARKITAI_INSTALL_OPTIONAL=1`.

## [0.19.0] - 2026-07-10

### Added

- Live multi-stage progress checklist (`StageList`) for single-file, URL, and stdout conversions.

### Changed

- Switched `fetch.remote_consent` default from `ask` to `always` for public URLs (treating credentialed URLs as private) and clarified interactive consent prompts.

### Fixed

- Fixed `--resume` no-op in CLI batches, reverted output naming to append (`sample.pdf.md`), deployed `setup.ps1`, stopped prompt `REMINDER` echoes, fixed URL/batch image alt text and bare-payload JSON, preserved social-post quotes/CJK text, made ChatGPT transport errors retryable, and marked failed LLM fallbacks with `llm_enhanced: false`.

### Removed

- Retired legacy `ProgressReporter` / `OutputManager` APIs and trimmed unused transitive dependencies.

## [0.18.0] - 2026-07-09

### Changed

- Improved Defuddle web-extraction parity (benchmark mean `91.04` → `92.72`).

## [0.17.0] - 2026-07-08

### Added

- `COPILOT_GITHUB_TOKEN` auth support and elapsed-time indicators on slow stages.

### Changed

- Disabled unused extended thinking on local providers and updated default model suggestions.

### Fixed

- Switched Cloudflare fetch to `/content` so site extractors apply, and reduced retry log noise.

### Removed

- Removed `gemini-cli/` provider after Google retired its OAuth flow.

## [0.16.0] - 2026-07-07

### Added

- Bilibili opus extractor and anti-bot/CAPTCHA page detection (Cloudflare, Geetest, reCAPTCHA, hCaptcha).

### Changed

- Restored DOM-first X/Twitter extraction with FxTwitter/oEmbed fallback.

### Fixed

- Fixed X Article URL matching, fetch performance, and frontmatter word counts.

## [0.15.0] - 2026-07-04

### Added

- Python 3.14 support, grouped `--help`, PDF garbled-text detection, repeated header/footer suppression, VLM degeneration guard, Defuddle HTML/footnote parity, unified `-s/--strategy` flag, `fetch.remote_consent`, `security.pdf_sanitize`, per-page OCR routing, native `.eml`, and `markitai[heif]`.

### Changed

- Rejected mixing input paths with subcommands, wrote exact `-o out.md` paths, moved diagnostics to stderr, defaulted `image.stdout_persist` on, made reports batch-only, and switched output naming to extension replacement (reverted in 0.19.0).

### Fixed

- Rebuilt X/Twitter DOM extractor, made `markitai init` merge configs, and fixed 30+ bugs across fetch caches, Playwright leaks, LLM concurrency/retries, EXIF/transparency images, config validation, and symlink safety.

### Security

- Lifted the `litellm` supply-chain pin (`>=1.83.0`) after upstream signed releases.

## [0.14.0] - 2026-03-25

- Added: Steam News extractor; structural MathML-to-LaTeX conversion; functional LibreOffice check
- Fixed: PDF math fallback; Steam BBCode XSS prevention; flaky integration tests
- Security: Pinned `litellm<1.82.7` (supply-chain incident)

## [0.13.1] - 2026-03-23

- Added: Redesigned config editor (fuzzy search, scrollable list, live refresh) and 66 Pydantic field descriptions
- Fixed: Esc handling, boolean editor consistency, and `Literal` value preservation

## [0.12.1] - 2026-03-22

- Added: Inline terminal images (Kitty/iTerm2) for stdout mode and Chinese user-journey docs
- Fixed: Quiet/stdout LLM error visibility, Kitty image format, and duplicate `init` entries

## [0.12.0] - 2026-03-20

- Added: Native HTML extraction pipeline (`webextract`) with GitHub Discussions, X threads, and YouTube extractors; `--static` and `--kreuzberg` flags
- Changed: Routed HTML files through `webextract` by default
- Fixed: URL stdout fallback, shared cache thread safety, and atomic config writes

## [0.11.2] - 2026-03-14

- Fixed: Windows RAM detection, lazy `~/.markitai/` creation, and default `None` output/log dirs

## [0.11.1] - 2026-03-14

- Added: Pure-mode option in interactive wizard
- Fixed: `--pure` vision/screenshot trigger and overly strict short-content threshold

## [0.11.0] - 2026-03-13

- Added: `--pure` transparent LLM pass-through mode and `--keep-base` flag
- Fixed: Consistent `--pure`/`--llm`/`--keep-base` handling for URLs

## [0.10.0] - 2026-03-12

- Added: Automatic LLM provider detection from environment variables and signed-in CLIs
- Changed: `-v` is now `--verbose`, `-V` is `--version`; cut cold startup via lazy imports (~5 s → ~0.3 s)
- Fixed: Alt-text language now matches document language

## [0.9.2] - 2026-03-11

- Fixed: Inherited stdio for Copilot/Claude login and clearer error messages

## [0.9.1] - 2026-03-09

- Added: `markitai doctor --suggest-extras` for installer scripts
- Fixed: Installer login-guard/extras parsing and Rich-markup escaping

## [0.9.0] - 2026-03-09

- Added: Global/per-domain fetch strategy priority, `local_only_patterns`, and `inherit_no_proxy`
- Fixed: Stopped LLM from translating mixed-language pages into the wrong language

## [0.8.1] - 2026-03-06

- Added: Defuddle fetch strategy and `--defuddle` flag
- Changed: Prioritized Defuddle/Jina in the default fetch chain

## [0.8.0] - 2026-03-06

- Added: 20+ file formats (HTML, CSV, EPUB, MSG, IPYNB, Numbers, TSV, XML, ODS, ODT, SVG, RTF, RST, ORG, TEX, EML) and GIF/BMP/TIFF images
- Fixed: Claude Agent SDK bump, i18n test isolation, and import-time log noise

## [0.7.0] - 2026-03-05

- Added: ChatGPT (`chatgpt/`) OAuth device-code provider, Gemini CLI provider (removed in 0.17.0), and `weight: 0` model disabling
- Fixed: Router division-by-zero when all models have `weight: 0`

## [0.6.1] - 2026-03-05

- Fixed: Claude Agent SDK compatibility and environment-variable auth pre-checks

## [0.6.0] - 2026-03-04

- Added: Cloudflare Browser Rendering / Workers AI `toMarkdown`, Fetch Policy engine with domain profiles, and pluggable static HTTP backend
- Fixed: Vision router division-by-zero and dead-code cleanup

## [0.5.2] - 2026-02-07

- Fixed: SQLite connection leaks, Windows paths, OAuth expiry false positives, and Pyright warnings

## [0.5.1] - 2026-02-07

- Added: Playwright auto-scroll, DOM noise cleanup, and `python -m markitai`
- Changed: Updated default models and switched cache fingerprints to full-content hashes

## [0.5.0] - 2026-02-06

- Added: `markitai init` wizard, interactive mode (`-I`), and `doctor --fix`
- Changed: ~3× faster CLI startup via lazy imports and compact batch UI
- Fixed: Windows LibreOffice/FFmpeg detection and Playwright wait hangs

## [0.4.2] - 2026-02-03

- Changed: Tuned Playwright wait defaults for SPAs
- Fixed: X/Twitter JS render waiting and configured cache directory handling

## [0.4.1] - 2026-02-02

- Added: `markitai doctor`, adaptive local-provider timeouts, and Claude Agent prompt caching

## [0.4.0] - 2026-01-28

- Added: Claude Agent SDK and GitHub Copilot SDK providers, HTTP conditional caching (`ETag`/`Last-Modified`), and `--quiet`/`-q`
- Changed: Reorganized `cli/`, `llm/`, and `providers/` modules

## [0.3.2] - 2026-01-27

- Added: Chinese README and setup scripts

## [0.3.1] - 2026-01-27

- Added: SPA domain learning and Windows performance tuning
- Fixed: Prompt-leakage prevention and auto-proxy detection

## [0.3.0] - 2026-01-26

- Added: Direct URL and `.urls` conversion, multi-strategy fetching with SQLite cache and screenshots, `--no-cache-for`, `cache stats -v`, bilingual VitePress docs, MIT License, and CI/CD

## [0.2.4] - 2026-01-21

- Fixed: Office/PPTX compatibility, symlink hardening, LLM empty-response retries, and frontmatter ordering

## [0.2.3] - 2026-01-20

- Added: Persistent SQLite LLM cache with LRU eviction (`cache stats`/`clear`), vision-aware routing, and parallel PDF/image processing

## [0.2.2] - 2026-01-20

- Added: Centralized `constants.py` and expanded unit test coverage

## [0.2.1] - 2026-01-20

- Added: Per-file LLM usage/cost tracking, typed usage/asset models, and cross-platform Office detection
- Changed: Conflict renaming switched to `.v2.md` natural order

## [0.2.0] - 2026-01-19

- Added: Monorepo rewrite (`uv` workspace, LiteLLM routing, JSON-schema config)
- Breaking: New config format and CLI syntax; required Python 3.13+; removed legacy `src/markitai/`

## [0.1.6] - 2026-01-14

- Fixed: Model routing bugs and documentation accuracy

## [0.1.5] - 2026-01-13

- Changed: Prompt management and cleaner-module refactor

## [0.1.4] - 2026-01-13

- Fixed: LLM JSON-parsing edge cases and log formatting

## [0.1.3] - 2026-01-12

- Changed: Adopted `src` layout and added CI workflow

## [0.1.2] - 2026-01-12

- Added: Network retry/timeout resilience and AI-assistant guides (`CLAUDE.md`, `AGENTS.md`)

## [0.1.1] - 2026-01-11

- Changed: Refactored architecture to a service-layer pattern

## [0.1.0] - 2026-01-10

- Added: Capability-based model routing, lazy provider init, concurrent timeout fallback, `--fast` mode, and per-model batch stats

## [0.0.1] - 2026-01-08

- Added: Initial release with CLI (`convert`/`batch`/`config`/`provider`), Office/PDF/HTML conversion, 5 LLM providers, image processing, and resumable batches
