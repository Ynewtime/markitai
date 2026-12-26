---
website: false
---

# Browser workbench

`markitai serve` embeds the browser workbench directly in the binary (no Node runtime, CDN, external font, or cross-origin requests). It is the **single shared frontend** for both this Rust server and Python markitai (`>= 1.3.0`), communicating strictly through the written HTTP contract ([Workspace Reference](serve-reference.md), `openapi.json`). End-user UI walkthroughs live in [Web Workspace](serve.md) and [Workspace Reference](serve-reference.md); this document covers internal frontend architecture, dual-backend contracts, desktop hooks, and contributor builds.

## Views and interaction model

| Route | Role | Key behavior |
|---|---|---|
| `/` (**Convert**) | File/folder/URL staging & submission | Stages files/folders/`.urls` until **Convert**; task-grouped **Options** dialog edits presets/options with collapsible **CLI command** disclosure and **Save as default** (`/api/convert-defaults`); shows latest 3 submissions |
| `/jobs` (**Conversions**) | Live & 7-day history list | Filter by name / All / Failed / Skipped (`skipped ≠ done`, excluded from Notices) / Notices; unified `KpiStrip` (omitting absent KPIs such as Cost when unrequested) & cause-grouped failures (`failure-cause.ts`) in Batch/**All conversions**; single neutral `tone: "progress"` slot with Cancel for background built-in browser fallbacks; multi-select batch delete; **Stop remaining**, **Retry failed**, **Download all .zip**; item dialog/fullscreen (compact hug height `.peek.is-compact` for 1-tab failed items) with **Preview** (Rendered/Source/Diff, TOC, Base/LLM, **Copy Markdown**), **Compare** (side-by-side PDF/HTML/Office/web with sync + **Copy**), **Files** (`.zip` bar & header `.zip` shown only when downloadable file count `> 1`), and **Details** (duplicate Excerpt removed while retaining silent frontmatter fallback; outcome-aware URL **Fetch strategy**—plain text for direct 1-step `static`, non-occluding `bottom-start` `[data-overlay-avoid]` fallback popover on multi-step recoveries, inline failed chain inside `.insp-diag`) |
| `/settings/appearance` | Language & theme | English, Chinese, Japanese; Light/Dark/System |
| `/settings/models` | LLM connections & models | Starts empty when unconfigured (no background detection/display of local `codex`/`claude`/`copilot`/`cursor-agent`/`agy` session models); per-provider detection runs on demand only after clicking **Add models** and selecting a provider. Supports **Batch edit** (select by row/provider, bulk routing group, weight, visibility, reasoning effort, or delete). Admin: saved deployments + `Shared by the admin` toggle (`share`); User token: own models + per-user weights/tests on admin-shared models |
| `/settings/access` | Admin token & user tokens | Admin only (hidden when `capabilities.access.auth_required === false`, under `--supervised`, or for user tokens; direct visit under `--no-auth` shows a 1-line disabled notice): regenerate admin token, create/revoke user tokens with sign-in link & QR |
| `/settings/config` | **Config** & **Edit config** | Purpose-grouped visual cards using `<Switch>` for pure booleans and Off-left `<Choice>` for enums: **Web fetching** (browser engine with secondary Chrome Headless Shell install, live Chromium attach hiding diagnostics when `off`, and 3-way **Remote readers** preserving legacy CLI `ask` read-only), **Built-in browser** (macOS desktop only: **Open web pages in**, **Built-in browser auto-fallback** switch, persistent sessions & unbounded site list with explicit `maxDomains: 64` cap), and **Web clipper** (when `clip_inbox`), plus retention/updates, safe header **Reset to defaults** (covering `macAuthAck` & desktop prefs while blocking on unsaved/invalid JSON drafts), and pathless `config.json` masked editor (`GET`/`PUT /api/settings/config` for admin; `/api/me/config` for user token) |

Unknown paths render "Page not found" with HTTP 404. Static workbench assets under `/ui/` serve embedded gzip with `ETag` revalidation (`Cache-Control: no-cache`), and every settings/token response sends `Cache-Control: no-store`. Shell layout uses a single `760px` compact breakpoint (`use-media.ts`), leaf-only `container-type` (never on scrolling panes), `use-pane-width.ts` hysteresis for Peek stacking, `LayerStack` as sole overlay/Escape owner, and `isImeKey` (`isComposing || keyCode === 229`) on keydown inputs. Sidebar collapses to an icon rail (`Ctrl+B` / `⌘B`, remembered per browser); mobile uses a top bar + bottom tabs. Preview strips referrers on `https://` images, plays linked video posters lazily on click, chunks tables `> 500` rows, offers an on-demand table cell-wrap toggle, and prints via **PDF…** (or **Export…** in the Markitai desktop app).

## Updating the server

A single quiet `.sidebar-version` button (`Markitai vX.Y.Z`) in the sidebar footer (on mobile, under the Settings index) consolidates version, build date, commit link, and update status, opening either `BuildInfoPopover` or the update popover backed by `GET/POST/DELETE /api/update` and `POST /api/update/check` when `Capabilities.update` is present ([Workspace Reference](serve-reference.md#api)).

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
| `fetch_strategy`, `fetch_chain`, `fetch_attempts` (optional fields on `Item`; `FetchAttempt` `{ strategy, outcome, code?, reason? }`) | v1.35 (additive `code`) | Outcome-aware URL **Details** **Fetch strategy** (plain text for direct 1-step `static`; non-occluding fallback popover on multi-step recoveries; inline failed chain in `.insp-diag`; `code` carries structured states like `browser_unavailable` and `partial_text`; omitted for local files; synthesizes from `fetch_chain` or falls back to Markdown frontmatter `fetch_strategy` on older servers and legacy Python `markitai serve`) |
| `fetch_attempt_report` (`POST /api/jobs/{job_id}/items/{item_id}/attempts`), `Capabilities.access.auth_required` | Additive (optional in TS) | Persists failed/timed-out/cancelled `builtin_browser` attempts (`strategy: "builtin_browser"`, `outcome: "failed"`, closed `code` enum, optional `expected_finished_at`) on errored URL items in `FORMAT = 2`; `auth_required: false` hides **Settings → Access token** and sign-in form under `--no-auth` |

- **Docs links:** `docs_url` targets `https://markitai.dev/` (Chinese opens `/zh/`); `docsPage()` resolves `guide/<page>` (or sibling `<page>.md` for legacy `index.md` URLs). Subscription Setup guides always open `markitai.dev` in the page's language.
- **Desktop shell identity & zoom ownership (`data-shell`, `data-zoom-owner`):** Native desktop shells inject `document.documentElement.dataset.shell` (`"macos"` | `"windows"` | `"linux"`) on the workbench document so the UI can apply desktop HIG chrome behaviors (non-selectable UI chrome, locked app-frame viewport with `overscroll-behavior: none`, desktop cursor semantics, unfocused window dimming, and internal link guards). Interactive zoom containers such as the PDF viewer set `data-zoom-owner=""` so Linux/Windows preload zoom handlers (`Ctrl+wheel`, `Ctrl+=/-/0`) yield to local PDF zoom instead of double-zooming.
- **Desktop relay coordinator & events (`RelayRun`, `markitai:relay-state`):** `src/lib/relay-run.ts` serializes built-in browser captures (manual ahead of waiting auto) with an `AbortController` per capture and surfaces progress through one neutral `tone: "progress"` slot (`Cancel` never triggers server fallback). `OpenRelay` accepts an optional 4th argument `reason="verification_required"`; `CloseRelay` matches `operationId`; all `markitai:relay-state` and `markitai:desktop-capture` events carry `navGen` (and structured error `code` on failures; legacy `markitai:relay-pane` was removed).
- **Desktop drag-and-drop hooks (WebKitGTK `>= 2.52`):** Desktop shells dispatch `markitai:drag` (`enter`/`leave`) on `window` and populate hidden `input[data-drop-input]` with dropped files/folders.
- **Desktop Find menu event (`markitai:find`):** macOS Edit menu items (**Find…** `⌘F`, **Find Next** `⌘G`, **Find Previous** `⇧⌘G`, validated against the active workbench window) dispatch a cancelable `markitai:find` event with `{action: "open" | "next" | "prev"}` on `window`. `MarkdownView` handles it across Preview (Rendered, Source, Diff) and Compare (Rendered, Source), with `Ctrl+F`/`⌘F` also bound directly in browsers and forwarded from Compare's HTML frame independently of synchronized scrolling (subject to WebKit's scriptless-iframe event limits, which macOS native Edit menu commands bypass).
- **Desktop update-check event:** Desktop shells (e.g. macOS **Check for Updates…**) dispatch cancelable `markitai:check-updates` on `window`. With no `detail`, calling `preventDefault()` claims the check via `/api/update/check`; otherwise the host runs the release check and dispatches cancelable `markitai:check-updates` updates with `{phase: "checking" | "result" | "limited" | "downloading" | "verifying" | "installing" | "downloaded" | "error" | "cancel", ...}` (calling `preventDefault()` acknowledges handling; unhandled events fall back to a native alert). When `canInstall: true`, clicking **Update now** posts `{action: "install", version}` to `window.webkit.messageHandlers.markitaiUpdate` (and dispatches `markitai:install-update`).
- **Cross-backend packaging:** `bun scripts/package.mjs OUTDIR` builds a reproducible `.tar.gz` with `index.html`, `/ui/*`, licenses, and a SHA-256 + CSP manifest (refuses dirty sources or stale `dist/`).

## Building and checking the workbench

End users do not need Bun or Node. Contributors modifying `crates/markitai-cli/src/server/web/`:

```sh
cd crates/markitai-cli/src/server/web
bun install --frozen-lockfile && bun build.mjs   # commit generated dist/ (.gz bundles + shell)
bun run test && bun run typecheck && bun run copy && bun run css && bun run contrast && bun run test-style
```

The lint scripts (`scripts/test_web_dist.py` runs them in `scripts/check.py`) enforce: `check-copy.mjs` (3-locale parity, zero dead keys, zero `–`/`—` separators, glossary parity, vague-notice ban, length budgets), `check-css-scale.mjs` (token scales, dead CSS class detector, `760px`-only viewport breakpoints, leaf-only `container-type`), `check-contrast.mjs` (139 light/dark WCAG 2.2 AA pairs across all component families), and `check-test-style.mjs` (`readFileSync` source-assertion ratchet encouraging rendered Preact behavior tests via `tests/helpers/dom.ts`). Pele (`>= 1.13.0`, locked in `bun.lock`) renders Mermaid diagrams; updating Pele (`bun update pele`) requires syncing `vendor/web/pele-LICENSE`, `vendor/web/provenance.json`, and `NOTICE` (`scripts/test_web_dist.py` enforces parity). See [development](development.md).
