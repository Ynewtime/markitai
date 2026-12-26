# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
([versioning policy](https://github.com/Ynewtime/markitai/blob/main/docs/versioning.md)).
Releases 1.x were the Python implementation; see the
[1.2.0 changelog](https://github.com/Ynewtime/markitai/blob/v1.2.0/CHANGELOG.md).

## [2.13.0] - 2026-12-26

End-to-end URL fetch strategy chain and per-step attempt diagnostics, workbench IA and Settings/Config overhaul with unified failure classification and automated UI guardrails, macOS desktop built-in browser relay coordinator with native inline status/verification banner and unbounded Chrome cookie site listing, lean `markitai-vision` workspace extraction, and CI/test determinism upgrades.

### Added

- **URL fetch strategy chain, structured attempt codes & attempt reporting API:** Tracked ordered `fetch_chain` and per-step `fetch_attempts` (`{ strategy, outcome, code?, reason? }`) across all URL fetch strategies (`static`, `playwright`, `attach`, `vxtwitter`, `defuddle`, `jina`, `cloudflare`, `builtin_browser`), emitting structured codes such as `browser_unavailable` (via `attempts.browser_strategy`) and `partial_text` (on kept JS shells), recording `fetch_strategy: "attach"` on live CDP attach and `fetch_strategy: "builtin_browser"` on `captured_html` retries, and adding `POST /api/jobs/{job_id}/items/{item_id}/attempts` (`features.fetch_attempt_report`, backward-compatible `FORMAT = 2`, optional in TypeScript) to persist failed, timed-out, and cancelled built-in browser attempts.
- **Unified failure classification, relay coordinator & macOS native inline banner:** Added unified failure-cause classification (`failure-cause.ts`) with capability-aware recovery hints and cause-grouped batch failure filters; added the serial `RelayRun` capture coordinator with per-capture `AbortController` cancellation and a single neutral `tone: "progress"` slot (cancelling stops immediately without falling back to the server); added a 32pt native inline status/verification banner between the toolbar and `WKWebView` in `mw_macos_app.m` replacing silent `NSBeep()` and invalid-URL drops (`OpenRelay` optional `reason="verification_required"`), along with `capabilities.access.auth_required` to hide Access under `--no-auth`.
- **Lean `markitai-vision` crate, ZIP guard & automated workbench lint gates:** Extracted the lean `markitai-vision` workspace crate so macOS `markitai-vision-reader` wheel helper builds compile ~30 crates instead of 411; added an `O(1)` ZIP archive entry-limit pre-check in `update::install`; and added/expanded automated workbench verification gates (`check-copy.mjs`, `check-test-style.mjs`, dead-class/breakpoint/container checks in `check-css-scale.mjs`, and 145-pair `check-contrast.mjs`).

### Changed

- **Task Details, Batch triage & Options streamlining:** Streamlined Task Details with outcome-aware Fetch strategy (plain text for direct 1-step `static`, single-line non-wrapping inline fallback trail directly in the Fetch strategy row on multi-step recoveries showing prior failed step(s) and concise reason(s) `→` winning strategy, and concise failed status plus an inline attempt ledger inside diagnostics on failure, with `fetch_chain`/frontmatter fallback on older servers and histories); removed the duplicate result Excerpt from Task Details, omitted absent KPIs (such as Cost when LLM was not requested or run), omitted `.zip` downloads for single-file outputs, added compact top-aligned height for 1-tab failed items, unified Batch/Overview triage (`skipped ≠ done`, excluded from Notices, cause-grouped failure filters, URL strategy mix), renamed Options groups by task with a collapsible CLI command disclosure, and consolidated version/build/update status into one quiet sidebar footer button.
- **Purpose-grouped Settings → Config & Built-in browser preferences:** Split **Settings → Config** into purpose-grouped cards (**Web fetching**, **Built-in browser**, **Web clipper**) with `<Switch>` booleans, Off-left `<Choice>` ordering, read-only preservation of legacy CLI `ask`, a pathless `config.json` header with a compact auto-sizing editor, and safe header **Reset to defaults** (covering `macAuthAck` and desktop preferences while blocking on unsaved or invalid JSON drafts); moved **Built-in browser auto-fallback** (`relayAutoFallback`, persisted via `NSUserDefaults` `MarkitaiRelayAutoFallback` / `localStorage` `markitai.relay.auto_fallback`) into **Settings → Config → Built-in browser** with no empty-state placeholder when zero site sessions are saved; standardized on a single `760px` breakpoint (leaf-only `container-type`) and unified `LayerStack` overlay/`Escape` ownership.
- **GitHub Actions CI & benchmark refresh:** Optimized GitHub Actions workflows (`desktop-web.yml` fast non-release push builds and isolated concurrency group, `website-check.yml` narrowed paths and debug binary cache, `check.yml` Rust-only vendor cache key, automatic cache pruning, decoupled `intel-lint`, `hash:1/2` Intel sharding, and PR docs-only narrowing, Windows Defender path exclusions, fast `smoke_sdist`, `test_web_dist.py` CI fail-closed, `release.yml` dry-run `skip_tests`, and `native.yml` binding/MSRV triggers); refreshed all 10 bilingual benchmark pages and charts against `v2.13.0` (`558ca3cf`).

### Fixed

- **macOS relay lifecycle, Chrome cookie import & live-browser probing:** Propagated `navGen` with immediate close invalidation, close deduplication, `CloseRelay` `operationId` matching, manual URL retry detachment, and removal of legacy `markitai:relay-pane`; removed the 64-site list truncation in Chrome cookie import (`mw_macos_cookies.m`) and enforced an explicit `maxDomains: 64` `too_many_domains` error; updated `browser::status()` to skip live-browser probing when `fetch.playwright.attach` is `off`; and added full WebKit IME guards (`isComposing || keyCode === 229`).
- **Test determinism & leak cleanup:** Hardened remaining wall-clock and Windows-tick timing tests (including bounded Windows highlight scaling calibration and Bun test timeout in `workbench.test.ts`), and eliminated 3 macOS `ocr::reader` child-process `LEAK` warnings.

## [2.12.0] - 2026-12-25

Major cross-format extraction quality and security upgrades across HTML, PDF, Office, EPUB, Email, Apple Numbers, Notebooks, Markup, and local OCR, workbench callout/task-list/table rendering upgrades, 10 bilingual public benchmark pages with interactive charts, and workspace/web dependency updates.

### Added

- **HTML metadata, code blocks, math & callouts:** Added BCP-47 `language` and strictly separated `published`/`modified` multi-locale date extraction (with `modified` ordered after `published` in URL frontmatter), `h1 == og:title` consensus, DOM/URL date fallbacks, and expanded author extraction (including co-author pairs and organization names). Added language detection for Sphinx/Pygments, Highlight.js (including line-number tables), JetBrains Writerside, PrismJS, and GitHub compound classes; MathJax v3 CHTML (`mjx-*`) reconstruction and single-row `mlabeledtr` `\tag{...}`; and Docusaurus/VitePress/MDN `[!type]` callout mapping.
- **Office, EPUB, Email, Notebook & Markup capabilities:** Added native PPTX inline text styling (`<a:rPr>`) and Markdown escaping; bounded Title/Author metadata extraction for OOXML (`docProps/core.xml`), ODF (`meta.xml`), and RTF (`\info`); Word task-list checkboxes, DOCX `<w:sym>` Symbol/Wingdings mapping, and unquoted Unicode currency support (`¥`, `€`, `£`, `₩`, `₹`, etc.); EPUB SVG spine chapter rendering; bounded recursive embedded `.msg` extraction and `**Cc:**` headers; `.ipynb` `text/html` DataFrame table rendering; RST `list-table`/`csv-table` directives (blocking external `:file:`/`:url:` paths); and TeX `\multicolumn`/`\multirow` HTML table rendering.
- **Workbench callouts, task lists & localized diagnostics:** Added safe non-interactive GFM task-list checkbox rendering, 10-type `[!type]` callout blocks with WCAG 2.2 AA light/dark styling, `rowspan`/`colspan`-aware numeric column alignment and HTML `<table>` row counting, KaTeX-compatible math-mode `\tag{$...$}` normalization, and `en`/`zh`/`ja` localizations for `modified` frontmatter and `spreadsheet.cache_sheet`, `markup.preserved_source`, and `pdf.hidden_text` conversion notices.
- **Public cross-tool benchmark documentation:** Published 10 bilingual benchmark pages covering HTML, PDF, Office, local OCR, and Other Formats (`docs/{html,pdf,office,ocr,format}-benchmarks.md` and `docs/zh/*`) with 12 responsive bilingual SVG charts, matched-subset comparisons, provenance and caveat disclosures, dedicated Benchmarks sidebar navigation, and localized Chinese VitePress callout titles.

### Changed

- **HTML extraction heuristics & throughput:** Switched article word counting and chrome heuristics to CJK-aware counting; added relaxed JSON-LD parsing (`@graph`/`@id` resolution, control-char/CDATA/entity recovery), 3-tier CJK-aware title suffix/breadcrumb cleaning, paywall/`empty:hidden`/`with-ad`/legacy table-layout prose preservation, React Fizz snapshot recovery, and conservative comment/sidebar/footer/off-screen/CJK-related cleanup; optimized SIMD HTML prefiltering and single-pass bounded metadata extraction.
- **Images & local OCR defaults:** Raised the input image pixel cap to 64 MP with tiled proportional downscaling for 600-DPI A4 scans (preserving pre-decode 256 MiB memory and 65,535-px dimension caps); enabled auto-script `detect` policy by default on macOS Vision with alphabetic script guards; added page-orientation consensus line re-orientation in PaddleOCR; and protected horizontal-ruled and aligned tables in scanned PDFs from figure cropping.
- **Email, Excel & Org extraction priority:** Prioritized rich HTML bodies in Outlook `.msg` files, filtered content-verified `veryHidden` Excel add-in cache sheets, stripped Org `:PROPERTIES:` drawers and heading metadata, and filtered EPUB container `<rootfile>` entries by `application/oebps-package+xml`.
- **Dependency upgrades:** Upgraded Rust dependencies (`cfb` 0.17.0, `quick-xml` 0.43.0, `windows-sys` 0.101.0, `zip` 9.10.1, `thiserror` 2.0.24, `uuid` 1.30.0, `napi` 3.18.0, and 29 transitive crates while keeping MSRV `1.92`) and bundled workbench/documentation assets (`marked` 18.4.4, `dompurify` 3.5.2, `@fontsource-variable/inter` 5.3.2, `@lobehub/icons-static-svg` 1.107.0, plus VitePress/Vue/Shiki/MiniSearch updates) with synced provenance and license notices.

### Fixed

- **PDF tables, colors, headings & visibility detection:** Recovered `booktabs` horizontal-rule-only tables, blank-column fill-in tables, 1-column boxed tables, and 1-row ruled boxes while keeping table-caption anchors outside pipe-table headers; fixed contiguous and spaced `. . .` TOC dot-leader scoring, ISO 32000-1 `/Separation` and `/ICCBased` color evaluation, Type 3 font scaling, and white-on-colored-banner visibility checks (eliminating false scanned/hidden-text rejections and unnecessary `--ocr` raster fallbacks while preserving real hidden-text prompt-injection detection); blocked `Figure N.`/`Table N.` captions and long prose from heading over-promotion; added conservative single-page margin chrome filtering; and fixed bold/LaTeX word spacing, multi-column gutter tolerance, non-covering figure OCR signals, serial-key garble false positives, and `.jpg.jpg` duplicate asset extensions.
- **HTML escaping, math, callouts & metadata accuracy:** Fixed `<annotation encoding="application/x-tex">` precedence over degraded `data-latex`/`alttext`, MathJax CHTML matrix wrappers and inline sums, literal-command and `<tag`/`](` math escaping, `! ![img]` separation, and Turndown 7.2.5 image `alt` (`<` XSS), backslash-quote title, and spaced reference link `<...>` escaping; hardened callout detection against hidden nodes, `<script>` titles, nested boundaries, and generic `.notecard` false positives; fixed UTF-8-safe Writerside dedentation and outer `lang-*` exclusion; preserved template-syntax titles, `<h1>`-corroborated subtitles, pre-1970 and local calendar dates, and `<time>` link-hijack guards.
- **Office, EPUB, Apple `.numbers`, Email & OCR edge cases:** Coalesced adjacent bold+code runs, fixed symmetric table-cell backtick escaping, preserved intraword underscores in XML literals, fixed RTF `\info` DBCS trail-byte buffering, and hardened legacy `.doc` `HYPERLINK` parsing; fixed EPUB SVG `<tspan>` spacing and `<title>` vector fallback; fixed Apple `.numbers` two-corner merged cell spans and bounded nested `Index.zip` unpacking; added `.eml` empty-HTML fallback, Markdown header injection escaping, and sanitized `.msg` attachment labels; blocked OCR slash-only false italics, fixed post-column spanning footer reading order, and guarded cursive scans against sparse false tables.
- **Multi-format security, DoS hardening & UI fixes:** Eliminated exponential MathJax CHTML expansion and quadratic HTML metadata paths, sanitized JSON-LD `articleBody` fallback, broke cyclic PDF `/Separation` recursion, guarded reversed `/Range` clamps, bounded and memoized PDF Form XObject/function stream decoding, replaced non-transitive sort comparators, and upgraded segmented `booktabs` matching to `O(N log N)`; eliminated EPUB SVG `<a>` cloning amplification, shared DOCX `w:num` styles with `O(N)` memoized `numStyleLink`, bounded `.msg` embedded trees (32 MiB shared budget with plain-text fallback) and RST/Org/TeX table expansion, upgraded skewed OCR rule scanning to `O(W)`, and fixed narrow `320px` Japanese Compare toolbar layout in the workbench.

## [2.11.0] - 2026-12-24

macOS embedded right-side browser pane (`NSSplitView`) with persistent sessions and Chromium cookie import, automatic in-place `captured_html` retry fallback, task list column sorting and context menus, native macOS file/folder picker support, and workbench Config/UI polish.

### Added

- **macOS Desktop right-side embedded browser pane (`NSSplitView`):** Replaced the floating capture popup with a smoothly animated, resizable right-side split browser pane inside the main Markitai window (preserving main workbench width during open/close animations, restoring pre-split geometry, respecting Reduce Motion, auto-fitting fixed-width desktop pages via bidirectional `pageZoom` with focused-pane zoom shortcuts, and providing a compact **Extract** primary button, unfocused domain emphasis in the address bar, and a `⋯` menu for cookie import and opening in the system browser).
- **Global "Open web pages in" desktop preference:** Added a persistent macOS preference in **Settings → Config** (`NSUserDefaults`) controlling whether source links, Compare's **Open the page**, and sidebar **Docs** / **GitHub** links open in the **Built-in browser** (default, isolated browse intent) or the **System browser** (`Cmd`/`Ctrl`-click temporarily uses the system browser).
- **Persistent built-in browser session reuse, Chromium cookie import & automatic in-place fallback:** Added selective macOS Chromium-family (Chrome, Edge, Brave, Arc, Chromium) cookie import (Profile → Site → Import) using SQLite Online Backup API for atomic live WAL reads, multi-tenant public-suffix isolation, official macOS Keychain authorization (`SecItemCopyMatching`), Chromium v24+ `host_key` SHA-256 prefix verification, read-back commit checks, and full `WKWebsiteDataStore` clearing; collapsed more than 3 saved site sessions behind an expandable summary by default. Added optional `captured_html` support to `POST /api/jobs/{job_id}/items/{item_id}/retry` (`features.captured_html_retry`, with `413` size limits, global queued memory budget, sanitized Compare snapshot copies, atomic stale asset pruning, and `operationId`-bound capture routing) so macOS Desktop automatically falls back to the persistent built-in browser on site-refusal URLs and single/batch retries without losing mixed-batch inputs or overwriting sibling tasks.
- **Task list column sorting, row context menu, Config reset & macOS signing option:** Added clickable Duration and Completed Time sorting (keeping active tasks pinned at the top), right-click context menus on conversion items and batch headers (Preview, Details, Open page, Retry, Extract in built-in browser, Import cookies, Re-convert with options, Download Markdown / `.zip`, Rename batch, Delete) with `Escape` focus restoration, a **Reset to defaults** card in **Settings → Config** preserving configured models and API keys, and `--sign-identity` / `MARKITAI_MACOS_SIGN_IDENTITY` in `scripts/desktop_web_build.py` for signing macOS desktop builds with a stable local dev or Developer ID identity.

### Fixed

- **macOS Desktop file/folder picker & embedded browser Safari UA:** Implemented `WKUIDelegate` `runOpenPanelWithParameters:` on both the main workbench and embedded browser `WKWebView` controllers so **Upload** and **Folder** open native macOS file and directory panels; appended the installed system Safari version suffix via `WKWebViewConfiguration.applicationNameForUserAgent` so sites like Bilibili no longer reject the embedded browser as outdated.
- **Workbench & macOS desktop UI polish and alignment:** Centered the macOS window title (`NSWindowStyleMaskFullSizeContentView`), set batch groups to default-collapsed, aligned the batch selection toggle icon in the Task column header with stable CSS column variables, made Expand/Collapse All icon-only, kept failed-row durations neutral, removed duplicate **Copy Markdown** from Peek's `⋯` menu, replaced Compare's scroll-sync glyph with a vertical bidirectional icon, styled and auto-dismissed transient toast actions, aligned the Config **Reset to defaults** card/button and browser status callout icons, tightened Config and browser labels (`Chromium`, `Built-in browser`, `Import cookies`), restored the sidebar GitHub commit badge (`dev` fallback on commit-less or dirty builds), and unified `MM-DD HH:mm` timestamps.

## [2.10.0] - 2026-12-23

Workbench in-page document search (`Cmd+F` / `Ctrl+F`) with macOS native Edit menu support, cross-platform live-browser attach permission diagnostics, and Gemini follow-up prompt filtering.

### Added

- **Workbench in-page document search (`Cmd+F` / `Ctrl+F`):** Preview (Rendered, Source, Diff) and Compare (Rendered, Source) include a floating Find bar with live match counts, case-sensitive toggle (`Aa`), `Enter`/`⇧Enter` and `⌘G`/`Ctrl+G` cycling, cross-inline-node matching with exact Unicode case-folding offsets, CSS Custom Highlight API highlighting (declarative fallback on Preact Source/Diff, reversible marks on Rendered, excluded from PDF export), Compare HTML iframe shortcut forwarding, and macOS native `Edit → Find…` / `Find Next` / `Find Previous` menu support.
- **macOS Full Disk Access settings shortcut (`POST /api/settings/browser/open-full-disk-access`):** Loopback admin endpoint plus optional `BrowserStatus` fields (`attach_permission_blocked`, `attach_port_open`, `can_open_full_disk_access`) to diagnose blocked `DevToolsActivePort` reads.

### Fixed

- **Live browser attach & macOS App Management diagnostics:** Distinguished `PermissionDenied` from missing `DevToolsActivePort` files across `always` and `fallback` modes with platform-aware messages (macOS Full Disk Access vs Linux/Windows filesystem permissions), localized workbench error mapping (`errLiveBrowserPermission`), concurrency-safe browser status refresh, and explicit guidance to toggle macOS privacy switches off→on after ad-hoc app updates.
- **Gemini follow-up prompt filtering:** Scoped suggestion-widget detection strictly to each `model-response` turn and stripped trailing follow-up suggestion cards, colon lead-in prompts, and adjacent dividers without affecting standalone bold labels, concluding technical questions, or normal prose.
- **Settings UI polish:** Removed the redundant config-source footer from **Settings → Models** and clarified that browsers restrict bookmarklets on New Tab and `chrome://` internal pages.

## [2.9.0] - 2026-12-23

Persistent short admin access code with rate limiting, scoped Bookmarklet Clip Inbox, silent macOS App Management checks, structured AI conversation + report extraction, and full-fidelity HTML Compare & sync.

### Added

- **Persistent short admin access code & rate-limited auth:** Generated 8-character codes (`XXXX-XXXX`) persist in `~/.markitai/serve/admin-token` (`0600`) across restarts (overridable via `MARKITAI_SERVE_TOKEN`), with per-peer/aggregate throttling (`429 auth_rate_limited`), atomic disk-first rotation, confirmed browser persistence, per-tab sign-out isolation, and cross-tab rotation sync.
- **Scoped Bookmarklet Clip Inbox (`/api/clips/*`, `/clip`):** Dedicated loopback-only `X-Markitai-Clip-Key` (`~/.markitai/serve/clip-key`) stages up to 50 MiB captured HTML drafts into connected Desktop or browser workbenches via ID-only SSE and atomic single-recipient claiming without disrupting unsaved edits.
- **Silent macOS App Management status & host detection:** `GET /api/settings/browser` reports `app_management_status` (`granted`/`denied`/`unknown`/`not_applicable`) and responsible `.app` host without triggering prompts, auto-rechecking on window focus.

### Changed

- **AI conversation & research-report extraction:** ChatGPT, Claude, Gemini, and Grok readers separate fenced user prompts from main replies and side-panel Deep Research reports / Canvas / Artifacts (`report_count` frontmatter) with normalized heading hierarchy, filtered UI/workflow chrome, and preserved ZWJ/citation formatting.
- **Workbench Config & Compare UX:** Streamlined local browser path selection, kept `$1` LLM cost-cap stepping with toast feedback, added draggable Compare pane resizing, and enabled sandboxed HTML framing for uploaded pages (stripping `<meta refresh>` and scriptless `<noscript>` blockers).

### Fixed

- **Compare sync, HTML URLs & CJK emphasis:** Added cached nearest-scroller multi-pane Compare sync (no scroll resets on unmatched tabs), safe pre-wrap paragraph splitting, local HTML relative image preservation alongside saved-page URL resolution (`<base href>` / canonical / `saved from url`), status-ID matching on X timelines, and link/tag/math-safe CJK bold emphasis.
- **Auth, Clip Inbox & desktop bridge hardening:** Eliminated cross-account sign-out escalation and CLI/Desktop secret-file init races, bounded Clip Inbox memory (`128 MiB` / 8 clips) with active TTL purging, unified `window.__mwPost` desktop window-focus bridges (macOS/Linux/Windows with `FlashWindowEx`), and hardened Windows sidecar shutdown synchronization.

## [2.8.0] - 2026-12-22

Live signed-in browser attach, desktop interactive capture window & Bookmarklet, batch naming/renaming, consistent visible-text `word_count`, and major HTML/PDF/security hardening.

### Added

- **Live browser CDP attach (`--attach` / `fetch.playwright.attach`):** Attach read-only to a signed-in local Chromium browser (`off` / `fallback` / `always`, hot-reloaded in `markitai serve`) without persisting cookies or closing the browser; disabled for `serve` user tokens.
- **Browser engine configuration (`fetch.playwright.executable_path`):** Configure a custom browser path (including macOS `.app` bundles), install managed Chrome Headless Shell from **Settings → Config**, and jump to setup directly from browser-missing errors.
- **Desktop capture window & zero-install Bookmarklet:** Open login-, CAPTCHA-, or Cloudflare-blocked pages in a persistent macOS capture window, or extract any page from Safari/Firefox via the Settings Bookmarklet.
- **Batch naming & inline renaming (`PATCH /api/jobs/{job_id}`):** Name multi-file/URL batches before conversion, rename existing batches inline (`F2` or header menu), filter by batch name, and expand/collapse all batches in one click.
- **macOS CLI language fallback:** Fall back to macOS preferred system languages when `MARKITAI_LANG` and POSIX locale variables are unset or neutral.

### Changed

- **Consistent visible-text `word_count` for all documents:** Local files now include `word_count` in frontmatter alongside web pages; the count excludes URLs, HTML tags, comments, and fence labels, treats contractions/hyphenated/grouped numbers as single words, and covers CJK Extensions C–I.
- **Workbench Config layout:** Split **General** hot-reloaded controls (history retention, updates, remote fetch, LLM failure/cost cap, PDF sanitization, browser engine) from the raw `config.json` editor.
- **macOS browser discovery & manual update restart:** Auto-discovery now skips macOS `.app` bundles to avoid App Management prompts; in-app updates stage in the background and swap cleanly only when you click **Restart now**.
- **Web extraction & conversion throughput:** Added an IETF `rfcmarkup` HTML reader, lossless SIMD HTML prefiltering, fast paths for Wikimedia/GitHub/YouTube/Discourse/V2EX, zero-allocation PNG/JPEG validation, parallel PDF sanitization, and migrated the workbench build toolchain to Bun 1.5.

### Fixed

- **Workbench Compare, Peek & footnotes:** Auto-unfold `<details>` sections matching Markdown text, add bidirectional scroll-synced Compare across pages/PDFs/screenshots, preserve Safari Rendered/Source scroll position, keep on-demand Compare captures out of the `Files` list and `.zip`, support GFM footnote jump/backlinks, and localize anti-bot/CAPTCHA fetch refusal errors.
- **HTML extraction quality:** Preserved legal/spec group headings and MediaWiki nested notes; replaced site-specific footer hacks with universal trailing-chrome cleaners; improved extraction across Discourse, GitHub PRs/Issues/Releases, Mastodon, Bluesky, NYTimes, Wikipedia, Medium, Cnblogs, 36Kr, Bilibili, LWN, Dev.to, Hacker News, and BBC.
- **Full-codebase security & reliability hardening:** Hardened format/SVG/PDF parsers, project-config sealing (`prompts`, `remote_consent`, `allow_symlinks`), `Cache-Control` handling, loopback proxy-header trust, atomic job/update/SQLite sidecar operations, macOS Vision crash isolation, atomic `RENAME_SWAP` macOS updates, non-persisted desktop secret env caches, Python secret redaction, and installer rollback checks.

## [2.7.0] - 2026-12-21

Video transcripts with chapters, Defuddle-parity web extraction across 15+ site types, playable X videos, configurable history retention, and a redesigned workbench modal.

### Added

- **YouTube & Bilibili transcripts:** Fetch same-origin captions and chapters for YouTube and Bilibili videos with clickable timestamp links (`**[M:SS](…)**`).
- **Expanded site extractors & Defuddle-parity cleaning:** Added specialized readers for GitHub Releases/PRs, Reddit (with same-origin fallback), Discourse, LWN, AI share pages (ChatGPT, Claude, Gemini, Grok with numbered sources), Medium, Substack, NYTimes, Wikipedia, LeetCode, C2 Wiki, Bluesky, Mastodon, Threads, and LinkedIn, plus broad boilerplate/dialog/drop-cap/video-embed cleanup and JSON-LD recovery.
- **Playable X (Twitter) videos:** Capture direct MP4 video links via CDP GraphQL responses with optional remote-consent-gated mirror backfill.
- **Configurable history retention (`history.retention_days`):** Set `1`–`3650` days (default `7`) or `null` (forever) with hot-reload in **Settings → Config**.
- **Workbench modal navigation:** Elevated `Files` to a top-level view alongside `Preview`, `Compare`, and `Details`, and added an inline **Copy Markdown** button.

### Changed

- **Project license:** Switched from `MIT` to `MITNC-1.0` (`LicenseRef-MITNC-1.0`).

### Fixed

- Prevented KPI duration values from wrapping onto two lines on WebKit / Safari.

## [2.6.0] - 2026-12-20

Workbench UI/UX & dark-mode redesign, Apple Silicon Metal OCR, PDF subfigures and internal links, faster native extraction, and unified `docs/`.

### Changed

- **Workbench UI/UX & macOS 14.0 baseline:** Normalized light/dark elevation, focus rings, confirmation modals, batch summary sheets, mobile Settings index, responsive table-wrap toggle, and exact POSIX batch CLI snippets; raised macOS minimum to 14.0 with transparent titlebar blending and desktop HIG behavior.
- **Apple Silicon Metal OCR:** Enabled Metal acceleration for the default PaddleOCR engine on Apple silicon with automatic CPU fallback (`MARKITAI_OCR_DEVICE=cpu` to force CPU).
- **PDF subfigures & internal links:** Split caption-paired side-by-side vector charts and converted PDF `/GoTo` links into navigable `#pdf-…` anchors.
- **Extraction speed & cache stats:** Parallelized PDF text extraction, reused XML/PDF/image work across formats, shared subscription CLI adapter plumbing, and added `conversion_cache` to `cache stats --json`.
- **Unified documentation:** Consolidated guides and website docs under `docs/` (CLI archives now ship `docs/getting-started.md`).

### Fixed

- **PDF, Office, HTML & mail fidelity:** Fixed multi-column reading order, cover/section headings, CJK spacing and cross-page prose joins, ligatures, form checkboxes, RTF encodings, Numbers precision, inline-code links, hidden-text contrast checks, and EML/MSG attachment isolation.
- **Workbench & desktop:** Fixed failed batch-deletion counts/selection recovery, Linux/Windows PDF viewer zoom shortcuts, stale option-dialog state, local cache initialization/error reporting, and Windows ARM UTF-8 metadata decoding.

## [2.5.1] - 2026-12-16

Desktop sidecar handshake hardening, isolated Windows MSI install directory, and installer/release-tooling fixes.

### Fixed

- **Desktop sidecar authentication & process isolation:** Verified the supervised sidecar via an inherited readiness pipe and challenge-response proof before sending the bearer token, restricted inherited handles/descriptors, and stripped internal server tokens from helper subprocesses.
- **Windows MSI installation & legacy NSIS migration:** Installed Windows Desktop to `%LOCALAPPDATA%\Programs\Markitai Desktop` (separate from standalone CLI), preserved custom `INSTALLFOLDER` across upgrades, and replaced external NSIS uninstall calls with transactional MSI cleanup.
- **Setup scripts & PDF capture:** Hardened `setup.sh` against curl 4xx exit-0 and wget HTTP downgrade redirects, made `release_build.py prepare-version` atomic with rollback, and preserved original PDF bytes on extraction failure without cloning.

## [2.5.0] - 2026-12-11

Pure C11/Win32/WebView2 Windows desktop app with WiX v5 MSI installer, PDF URL Compare viewer, and broad PDF/Office/MSG conversion fixes.

### Changed

- **Native Windows desktop shell & MSI installer:** Replaced the Go + NSIS Windows wrapper with a native C11/Win32/WebView2 shell and multi-language (`en-US` / `zh-CN` / `ja-JP`) WiX v5 MSI installer (`markitai-<ver>-amd64.msi`).

### Fixed

- **PDF URL Compare & sync:** Displayed `application/pdf` URLs directly in the interactive Compare PDF viewer, added cell-level PDF table matching and outline-to-Markdown sync, and deduplicated on-demand snapshot captures.
- **PDF extraction:** Improved Form XObject and horizontal-ruled tables, multi-page table continuations, TeX math glyph and CFF/Type1C encoding recovery, narrow multi-column / `wrapfigure` separation, table pipe escaping, emphasis/subscript pairing, and document-wide dehyphenation.
- **Office, MSG & RTF:** Preferred SMTP addresses and CJK codepage fallbacks in `.msg`, decompressed `.msg` RTF/HTML bodies, extracted `.xlsx`/`.xlsb` textboxes, `.ppt` Symbol/Wingdings glyphs, `.ods` cell notes, `.odt`/`.doc` embedded objects, PPTX speaker-notes tables/charts, and preserved RTF mid-group `\*`; explicitly reported Word/PowerPoint 95 as unsupported.
- **Desktop & MSI hardening:** Hardened Windows single-instance named pipes, COM/shutdown cleanup, multi-language MSI upgrades without interrupting CLI `markitai.exe`, and ODF/MSG/PDF parser resource budgets.

## [2.4.1] - 2026-12-11

Official GitHub Release desktop installers with macOS in-app updates, CLI/Desktop coexistence, on-demand URL Compare, and Models batch editing.

### Added

- **Desktop installers in GitHub Releases & macOS in-app updater:** Published macOS `.dmg`, Windows installer, and Linux `.deb`/`.tar.gz` packages alongside CLI archives and `SHA256SUMS`, with verified macOS in-app self-updating.
- **On-demand URL Compare capture (`POST /api/jobs/{job_id}/items/{item_id}/original/capture`):** Capture HTML or screenshot previews on demand when opening Compare on URL items without a saved original.
- **Models batch editing & dynamic `reasoning_efforts`:** Added bulk edit/delete in **Settings → Models**, and exposed per-model supported reasoning efforts (including Codex `ultra`) across subscription providers.

### Changed

- **CLI & Desktop coexistence:** Scoped locks and upload state separately so `markitai serve` and the desktop app share `MARKITAI_HOME` without colliding.
- **Subscription effort variants & UI polish:** Collapsed `agy/` and `cursor-agent/` effort-suffixed models into base IDs with effort selectors, and switched Conversion Options to staged Cancel/Apply editing.

### Fixed

- **Academic PDFs:** Excluded rotated vertical margin stamps (e.g. arXiv IDs), resolved ICC/calibrated color spaces, and extracted Form XObject charts and masked raster figures cleanly.
- **X extraction & privacy notices:** Restored multi-photo static X extraction, stabilized Windows ARM runtime tests, and limited remote-image privacy notices to actual remote vision model calls on local documents.

## [2.4.0] - 2026-12-10

Native C11 macOS/Linux desktop shells, pure-Rust `qppocr`, local conversion cache, Cursor/Antigravity subscriptions, SOCKS5 proxies, and `Markitai` / `markitai-cli` rename.

### Added

- **Cursor CLI (`cursor-agent/`) & Antigravity CLI (`agy/`) providers:** On-demand model discovery, auth status, local default lookup, and headless streaming execution.
- **macOS menu bar update check:** Added localized **Check for Updates…** under the `Markitai` application menu.
- **Local conversion cache & SQLite batch ledger:** Added content-addressed local conversion caching (`--no-cache` respected) and a v3 SQLite WAL batch ownership ledger.
- **SOCKS5 / SOCKS5H proxy support:** Supported `socks5://` / `socks5h://` across fetches, LLM APIs, and OS proxy discovery, plus safe HTTP(S) proxy forwarding to subscription CLIs.

### Changed

- **Rename & `mkai` removal:** Renamed the desktop app to `Markitai` (`Markitai.app` / `Markitai.exe`, Linux launcher `markitai-desktop`) and CLI archives to `markitai-cli-v<ver>-<target>`, and removed the `mkai` alias (keeping cleanup of legacy aliases).
- **Dynamic subscription defaults & `reasoning_effort`:** Replaced hardcoded subscription defaults with on-demand local CLI / flagship defaults and end-to-end `reasoning_effort` support across all five subscription providers.
- **Smaller, faster CLI & Desktop:** Replaced `tract-onnx` with pure-Rust `qppocr`, replaced macOS/Linux Go desktop wrappers with native C11/ObjC/GTK shells, streamlined MCP stdio, and compressed embedded assets.
- **Workbench Details & Toasts:** Redesigned the Details KPI inspector and semantic Toast notifications; unified all five subscription CLIs into one guide.

### Fixed

- **X / Twitter extraction:** Restored late-2026 X SSR DOM and 1080p video extraction, with opt-in `api.vxtwitter.com` rescue for login/age-restricted tombstones.
- **Models UI:** Stopped auto-probing local subscription CLIs on page load and hid `reasoning_effort` for unsupported protocols.
- **Full-repo security & stability audit:** Hardened DNS-pinned `PublicOnly` fetches, process-group teardown, desktop IPC/memory safety, updater swap journals and rollbacks, bounded MCP framing, server concurrency/SSE races, and SVG sanitization.

## [2.3.2] - 2026-10-27

Fixes workbench update-check rate-limit persistence and proxy error reporting.

### Fixed

- Remembered GitHub API rate-limit reset times across restarts and after `markitai update`, and stopped treating proxy/mirror 403 responses as GitHub rate limits.
- Showed "Already on the latest version" after automatic checks too, and honored `update.check: false` so only manually discovered releases can be installed.

## [2.3.1] - 2026-10-27

Adds on-demand update checks in the workbench and fixes URL fetching behind TUN proxies.

### Added

- On-demand update check button (`↻`) in the workbench sidebar/Settings.

### Changed

- `update.check: false` and `MARKITAI_NO_UPDATE_CHECK=1` disable only automatic checks (manual checks still work); new-version notices now follow any terminal command; setup scripts re-ask about missing optional components.

### Fixed

- Preserved X comment display order (author's own reply first) and fixed URL/browser fetching behind Fake-IP TUN proxies (Clash, Surge) with clearer proxy timeout messages.

## [2.3.0] - 2026-10-26

Adds provider region/endpoint presets in the workbench, simpler document menus, and upload/updater reliability fixes.

### Added

- Built-in region/Coding Plan API address presets, automatic key-region detection for MiniMax, Alibaba Cloud Model Studio, and Z.ai, and model-list discovery for Perplexity, Z.ai, Fireworks AI, Helicone, and Cohere.

### Changed

- Unified document action menus (`Download`, `Copy Markdown`, `Re-convert…`, `Delete`), switched desktop provider filters to chips, expanded ZH/JA notices, skipped already-installed optional components on setup updates, and normalized Chinese CLI colons.

### Fixed

- Prevented accidental conversion on folder selection, surfaced real upload errors behind reverse proxies, fixed ReportLab PDF lists and X author-reply grouping, drained history cleanly on Ctrl-C, and hardened disk-full, rollback, multi-instance, `sudo`, and Windows `serve/control` ACL checks in the updater.

## [2.2.0] - 2026-10-26

Adds `markitai update`, daily release notifications, and in-workbench self-updating for local `markitai serve`.

### Added

- `markitai update` for in-place updates of setup-script installs (with `markitai serve` restart prompt), daily new-version notices (`update.check: false` / `MARKITAI_NO_UPDATE_CHECK=1` to disable), and one-click loopback updates from the workbench.

### Fixed

- Refused data written by newer Markitai versions when downgrading, and preserved users' saved models if the access-token file is unreadable.

## [2.1.0] - 2026-10-25

Adds Kimi Code provider, workbench quality-of-life improvements, and 2.0.0 bug fixes.

### Added

- **Kimi Code** provider (`kimi_code/<model>`), CLI command preview in job Details, select-all in Conversions, and `Ctrl`/`⌘`+`B` sidebar toggle.

### Changed

- Localized `markitai serve` startup output, moved conversion options into a dialog, and linked Docs to `markitai.dev`.

### Fixed

- Restored lossy WebP output, Chinese terminal language detection, China-region Kimi keys, PDF table-cell line breaks, URL secret redaction in filenames/history/errors, Windows Path registry type preservation, and LLM marker-retry billing.

## [2.0.0] - 2026-10-24

First release of the native Rust rewrite, replacing Python Markitai 1.2.0 with one standalone binary and no Python/Node/Go runtime requirement.

#### Install or upgrade

- **macOS / Linux:** `curl -fsSL https://markitai.dev/setup.sh | sh`
- **Windows (PowerShell):** `powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"`
- **Python (`3.10+`):** `uv tool upgrade markitai` or `pip install -U markitai` (ships abi3 wheels for macOS arm64/x64, Linux glibc 2.28+ x64/arm64, and Windows x64/arm64).
- Existing `~/.markitai` config, `.env`, caches, and history are kept; see [compatibility](https://github.com/Ynewtime/markitai/blob/v2.0.0/docs/compatibility.md#coming-from-python-markitai-12) for migration details.

### Added

- **Single native core everywhere:** Standalone CLI, embedded `markitai serve` web workbench (EN/ZH/JA), stdio MCP server (`markitai mcp` / `markitai-mcp`), and in-process Python, Node.js, and Go bindings.
- **Redesigned workbench:** Side-by-side **Compare** (PDF viewer with outline/zoom, HTML snapshots, and screenshot block linking), Base/LLM **Diff**, KaTeX math, Mermaid diagrams, inline SVG charts, bulk delete/re-convert, scoped user access tokens with per-user/shared models, and live config editing with secret masking.
- **Formats & media:** Native readers for RST, Org, TeX, Outlook `.msg`, and Apple Numbers; cross-platform HEIC/HEIF and AVIF decoding; in-process PDF rendering (`hayro` / CoreGraphics) and LibreOffice EMF/WMF/Office rendering.
- **PDF & local OCR:** Text-layer garble/script verification with per-page `page_sources`, hidden-text sanitization (`security.pdf_sanitize`), and portable PaddleOCR as the default local OCR engine (`markitai doctor --fix` installs models; macOS Vision is opt-in).
- **Output & LLM routing:** Versioned JSON output (`-f json`), `--text-only` mode, 95+ provider routes (including SDK-free AWS Bedrock and Vertex AI), OpenAI & Anthropic `--llm-batch` (including collecting pending 1.2 batches), persistent image-analysis caching, and verified `SHA256SUMS` + build-provenance releases.

### Changed

- **Breaking changes vs. 1.2:** Page/slide markers default to off (`--page-markers` enables); `markitai serve` requires its bearer token on localhost too; remote fetch fallbacks are opt-in (`fetch.remote_consent: always` restores 1.2 behavior); usage errors exit `2` and `✓ Wrote …` writes to stderr; batch-only flags fail on single files; extracted assets are content-hashed; folder batches skip symlinks by default (`output.allow_symlinks: true` follows); ChatGPT subscriptions use the official Codex CLI (`markitai auth chatgpt login`).

### Removed

- `markitai doctor --timings` / `--suggest-extras`, `MARKITAI_PDF_WORKERS`, `MARKITAI_STATIC_HTTP`, inline terminal images (`image.stdout_fetch_external`), Microsoft Office page rendering (`office.macos_fallback`, use LibreOffice), and LiteLLM device-code ChatGPT login. Legacy `batch.heavy_task_limit` and Python extras (`markitai[all]`, etc.) are accepted as no-ops.

### Known issues

- macOS 15 opt-in Vision OCR may misdetect Japanese as Chinese unless `ocr.lang: ja` is set; lossy WebP below quality 100 falls back to JPEG (fixed in 2.1.0); release archives are unsigned (verify with `SHA256SUMS` / `gh attestation verify`).
