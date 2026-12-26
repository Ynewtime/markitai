---
website: false
---

# Browser workbench

`markitai serve` embeds the browser workbench directly in the binary (no Node runtime, CDN, external font, or cross-origin requests). It is the **single shared frontend** for both this Rust server and Python markitai (`>= 1.3.0`), communicating strictly through the written HTTP contract ([Workspace Reference](serve-reference.md), `openapi.json`). End-user UI walkthroughs live in [Web Workspace](serve.md) and [Workspace Reference](serve-reference.md); this document covers internal frontend architecture, dual-backend contracts, desktop hooks, and contributor builds.

## Views and interaction model

| Route | Role | Key behavior |
|---|---|---|
| `/` (**Convert**) | File/folder/URL staging & submission | Stages files/folders/`.urls` until **Convert**; **Options** dialog edits presets/options with live equivalent CLI command and **Save as default** (`/api/convert-defaults`); shows latest 3 submissions |
| `/jobs` (**Conversions**) | Live & 7-day history list | Filter by name / All / Failed / Notices; multi-select batch delete (compact confirmation modal with expandable target list & per-row timestamps; partial failures retain unchecked-failed items with per-item counts); **Stop remaining**, **Retry failed**, **Download all .zip**; item dialog/fullscreen with top-level **Preview** (context bar with Rendered/Source/Diff toggle, TOC, Base/LLM switch, and **Copy Markdown**), **Compare** (side-by-side PDF/HTML/Office/web with bidirectional block, table-cell, and PDF outline sync plus **Copy**), **Files**, **Details** (streamlined metadata without redundant Output/Also saved rows, placing URL **Strategy** after **Finished** with the final strategy chip and a hover/focus/tap vertical stepped timeline showing per-step failure reasons), and notices |
| `/settings/appearance` | Language & theme | English, Chinese, Japanese; Light/Dark/System |
| `/settings/models` | LLM connections & models | Starts empty when unconfigured (no background detection/display of local `codex`/`claude`/`copilot`/`cursor-agent`/`agy` session models); per-provider detection runs on demand only after clicking **Add models** and selecting a provider. Supports **Batch edit** (select by row/provider, bulk routing group, weight, visibility, reasoning effort, or delete). Admin: saved deployments + `Shared by the admin` toggle (`share`); User token: own models + per-user weights/tests on admin-shared models |
| `/settings/access` | Admin token & user tokens | Admin only (hidden under `--supervised` or user token): regenerate admin token, create/revoke user tokens with sign-in link & QR |
| `/settings/config` | **Config** & **Edit config** | Visual settings (**Web browser**—hiding local Chromium attach diagnostics when `fetch.playwright.attach` is `off`—retention, updates, **Reset to defaults**; macOS desktop adds **Open web pages in**, **Built-in browser auto-fallback**, and persistent session/cookie controls with no empty-state placeholder when zero domains are saved) plus masked raw JSON editor with revision conflict check (`GET`/`PUT /api/settings/config` for admin; `/api/me/config` for user token) |

Unknown paths render "Page not found" with HTTP 404. Static workbench assets under `/ui/` serve embedded gzip with `ETag` revalidation (`Cache-Control: no-cache`), and every settings/token response sends `Cache-Control: no-store`. Sidebar collapses to an icon rail (`Ctrl+B` / `⌘B`, remembered per browser); mobile uses a top bar + bottom tabs. Preview strips referrers on `https://` images, plays linked video posters lazily on click, chunks tables `> 500` rows, offers an on-demand table cell-wrap toggle, and prints via **PDF…** (or **Export…** in the Markitai desktop app).

## Updating the server

When `Capabilities.update` is present (loopback admin, non-supervised), the sidebar footer shows version/commit links and the main footer shows the build timestamp and a manual check trigger (on mobile, under the Settings index) backed by `GET/POST/DELETE /api/update` and `POST /api/update/check` ([Workspace Reference](serve-reference.md#api)).

## Access token and Cloudflare processing

- **Access token:** Startup `#token=` fragment is stripped immediately on load and held per tab (`sessionStorage` + tab memory; never provider keys). Once `/api/capabilities` accepts the token in a browser session (never inside the desktop `[data-shell]` WebView), it is also persisted in `localStorage` (`markitai.service-token`) so reloads and new tabs reuse the persistent admin code. **Sign out** clears that tab and marks a per-tab signed-out sentinel in `sessionStorage` so reloading that tab stays signed out without leaking or overriding another account's tab; admin token rotation broadcasts across same-origin tabs via `BroadcastChannel("markitai.auth")` only to tabs holding the exact rotated token. Every API/SSE/image call sends `Authorization: Bearer`; downloads use single-use `?ticket=` URLs. User tokens see only Appearance, their own Models, and their own Edit config.
- **Cloudflare processing:** Offered only to admins when server reports local Cloudflare readiness (never a saved default; dimmed with reason when unconfigured; hidden from user tokens). Every create, retry, or rerun selecting Cloudflare prompts explicit per-request confirmation sending `remote_processing: "cloudflare"`; Cloudflare charges are noted as separate from LLM subtotals.

## Language, appearance and stored values

English is bundled. The classic script `/ui/boot.js` preloads the selected Chinese or Japanese language pack before first paint. Direct visits to Conversions and Settings also preload the requested view and its shared module. Convert skips those downloads.

The workbench starts API reads after capturing the launch token. Model and configuration pages wait for the service to confirm the role and available features before requesting account data. Each startup response is consumed once and discarded when the token changes. A slow route or API request can delay the shell by at most 80 ms beyond language loading.

| `localStorage` key | Purpose |
|---|---|
| `markitai.service-token` | Verified browser access token (reused across reloads/new tabs; never written in desktop `[data-shell]`, blocked per-tab after Sign out via `sessionStorage`) |
| `markitai.lang`, `markitai.theme`, `markitai.sidebar` | UI language, theme, collapsed rail |
| `markitai.peek` | Conversion dialog mode (`full` or `window`; legacy `docked` → `window`) |
| `markitai.compare.sync`, `markitai.compare.split` | Compare scroll-sync toggle and desktop pane split ratio |
| `markitai.macAppMgmtAck` | Remembers acknowledged macOS App Management permission guidance |
| `markitai.relay.auto_fallback`, `markitai.open_web_page_mode`, `markitai.relay.domains` | macOS desktop built-in browser preferences mirrored with native `NSUserDefaults` (`MarkitaiRelayAutoFallback` default `true`, `MarkitaiOpenWebPageMode` default `"in_app"`, `MarkitaiRelayDomains`) via `GetDesktopPrefs` / `SetDesktopPref`; auto-fallback and link-open mode are included in **Reset to defaults** |
| `markitai.options` | Fallback options only for backends lacking `/api/convert-defaults` (never stores strategy/backend/cache/source) |
| `markitai.pdf.custom-header-footer`, `markitai.notify-denied` | Print header/footer preference and declined notification state (asked on first submit only) |

## One frontend, two backends

The workbench depends exclusively on `openapi.json` and feature-gates optional controls via `GET /api/capabilities` (`features`):

| Capability / Field | Contract | UI Control Enabled |
|---|---|---|
| `cancel`, `download_tickets`, `url_lists`, `history_items`, `original`, `result_excerpt`, `job_labels`, `item_assets`, `item_archive`, `config_edit`, `batch_delete`, `token_regenerate`, `user_tokens`, `user_models`, `user_config`, `convert_defaults` | Base / v1.x | Corresponding job, history, Compare, settings, token, and default controls (absent flags hide controls cleanly) |
| `document_json`, `text_only` | v1.19 | Item menu **JSON** (`…/document`) and Options **Text only** (`text_only`) |
| `format`, `ocr_lang` (+ `ocr_languages`), `ocr_all_pages`, `page_markers` | v1.20 | Output JSON switch, local OCR language picker, Pages options & saved defaults |
| `settings` (on jobs/items), `markdown_lines` (on result) | v1.22 / v1.23 | Equivalent CLI command display & full line count on excerpts |
| `Capabilities.update` + `/api/update` | v1.24 / v1.28 | Update banner, `checked_at`/`retry_at`/`checking`, `POST /api/update/check` |
| Provider `regions` / `endpoints`, item `notices` | v1.25–v1.27 | Regional auto-discovery, documented endpoint picker, structured notice codes |
| `Capabilities.supervised` | v1.29 | Hides Access token & update UI; labels PDF export **Export…** |
| `reasoning_effort` (on `Deployment`, `NewDeployment`, `DeploymentPatch`, `UserDeploymentPatch`), `default_model` / `default_effort` / `default_source` (on `DiscoveryResult`) | v1.30 | Per-provider reasoning effort selector (hidden on Anthropic/Claude deployments) and local-CLI / runtime default prefill on subscription discovery |
| `reasoning_efforts` (on `ProviderCard`, `DiscoveryResult`, and `DiscoveryResult.models[]`), `"ultra"` effort level, `original_capture` | v1.31 | Dynamic per-provider and per-model reasoning effort options (empty `[]` hides the selector; collapsed effort variants for `agy` and `cursor-agent`; Codex `ultra` support); on-demand Compare URL PDF/page preview cache (`POST …/original/capture`, returning `download: null` so it never alters Files or `.zip`, and reporting `unsupported_format` for non-previewable document links) and direct PDF viewer support for PDF URLs |
| `browser_settings` (`/api/settings/browser*`) | v1.32 (plus optional attach diagnostics) | **Browser engine** card in Settings → Config (one-click Chrome Headless Shell install, explicit local browser/`.app` path selection hot-reloaded without restart, silent macOS App Management status `app_management_status`/`app_management_host` & settings shortcut; optional fields `attach_permission_blocked`/`attach_port_open`/`can_open_full_disk_access` and `POST /api/settings/browser/open-full-disk-access` when present) and **Set up browser** action on missing-browser URL failures |
| `job_rename` (`PATCH /api/jobs/{job_id}`) | v1.33 | Inline and inspector **Rename** controls for existing batch submissions (`{"label": string \| null}`); compose-time batch naming uses `job_labels` |
| `clip_inbox` (`/api/clips/*`) | v1.34 | Direct-loopback Bookmarklet Clip Inbox (`GET /api/clips/key`, `POST /api/clips`, ID-only `GET /api/clips/events` SSE, atomic `POST /api/clips/{clip_id}/claim`) |
| `fetch_strategy`, `fetch_chain`, `fetch_attempts` (optional fields on `Item`; `FetchAttempt` `{ strategy, outcome, reason? }`) | v1.35 (no new `features` flag) | URL **Details** **Strategy** row (placed after **Finished**, with redundant Output/Also saved rows removed) showing the final strategy chip (`static`, `playwright`, `attach`, `vxtwitter`, `defuddle`, `jina`, `cloudflare`, `builtin_browser`) and hover/focus/tap compact vertical stepped timeline with localized per-step failure reasons (preserving prior failed attempts and appending/replacing trailing `builtin_browser` on `captured_html` retries; omitted for local files; synthesizes steps from `fetch_chain` + item error or falls back to Markdown frontmatter `fetch_strategy` on older servers and legacy Python `markitai serve`) |

- **Docs links:** `docs_url` targets `https://markitai.dev/` (Chinese opens `/zh/`); `docsPage()` resolves `guide/<page>` (or sibling `<page>.md` for legacy `index.md` URLs). Subscription Setup guides always open `markitai.dev` in the page's language.
- **Desktop shell identity & zoom ownership (`data-shell`, `data-zoom-owner`):** Native desktop shells inject `document.documentElement.dataset.shell` (`"macos"` | `"windows"` | `"linux"`) on the workbench document so the UI can apply desktop HIG chrome behaviors (non-selectable UI chrome, locked app-frame viewport with `overscroll-behavior: none`, desktop cursor semantics, unfocused window dimming, and internal link guards). Interactive zoom containers such as the PDF viewer set `data-zoom-owner=""` so Linux/Windows preload zoom handlers (`Ctrl+wheel`, `Ctrl+=/-/0`) yield to local PDF zoom instead of double-zooming.
- **Desktop drag-and-drop hooks (WebKitGTK `>= 2.52`):** Desktop shells dispatch `markitai:drag` (`enter`/`leave`) on `window` and populate hidden `input[data-drop-input]` with dropped files/folders.
- **Desktop Find menu event (`markitai:find`):** macOS Edit menu items (**Find…** `⌘F`, **Find Next** `⌘G`, **Find Previous** `⇧⌘G`, validated against the active workbench window) dispatch a cancelable `markitai:find` event with `{action: "open" | "next" | "prev"}` on `window`. `MarkdownView` handles it across Preview (Rendered, Source, Diff) and Compare (Rendered, Source), with `Ctrl+F`/`⌘F` also bound directly in browsers and forwarded from Compare's HTML frame independently of synchronized scrolling (subject to WebKit's scriptless-iframe event limits, which macOS native Edit menu commands bypass).
- **Desktop update-check event:** Desktop shells (e.g. macOS **Check for Updates…**) dispatch cancelable `markitai:check-updates` on `window`. With no `detail`, calling `preventDefault()` claims the check via `/api/update/check`; otherwise the host runs the release check and dispatches cancelable `markitai:check-updates` updates with `{phase: "checking" | "result" | "limited" | "downloading" | "verifying" | "installing" | "downloaded" | "error" | "cancel", ...}` (calling `preventDefault()` acknowledges handling; unhandled events fall back to a native alert). When `canInstall: true`, clicking **Update now** posts `{action: "install", version}` to `window.webkit.messageHandlers.markitaiUpdate` (and dispatches `markitai:install-update`).
- **Cross-backend packaging:** `bun scripts/package.mjs OUTDIR` builds a reproducible `.tar.gz` with `index.html`, `/ui/*`, licenses, and a SHA-256 + CSP manifest (refuses dirty sources or stale `dist/`).

## Building and checking the workbench

End users do not need Bun or Node. Contributors modifying `crates/markitai-cli/src/server/web/`:

```sh
cd crates/markitai-cli/src/server/web
bun install --frozen-lockfile && bun build.mjs   # commit generated dist/ (.gz bundles + shell)
bun run test && bun run typecheck && bun run css && bun run contrast
```

Pele (`>= 1.13.0`, locked in `bun.lock`) renders Mermaid diagrams; updating Pele (`bun update pele`) requires syncing `vendor/web/pele-LICENSE`, `vendor/web/provenance.json`, and `NOTICE` (`scripts/test_web_dist.py` enforces parity). See [development](development.md).
