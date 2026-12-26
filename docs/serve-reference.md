# Web Workspace Reference

Details behind the [web workspace guide](./serve.md): access rules, user tokens and models, settings, and API routes.

## Access Tokens

| Caller | Converts | Sees | Settings |
|--------|----------|------|----------|
| Server (admin) token | Files & URLs | All conversions | All |
| User token | Files & public URLs (no remote services) | Own conversions | Appearance, own Models & Config |
| No token (incl. localhost) | Nothing (401) | Nothing | None |
| Localhost, `--no-auth` | Files & URLs | All conversions | All |
| Other device, `--no-auth` | Files only (no URLs) | All conversions | None |

- **Loopback needs the token too:** Direct local requests without proxy headers get full access only under `--no-auth`; other devices never reach settings/token routes. `GET /api/capabilities` reports `access.auth_required: false` under `--no-auth`, hiding **Settings → Access token** and the browser sign-in prompt.
- **Persistent admin code & browser sign-in:** The generated 8-character admin code (`XXXX-XXXX`) is saved with owner-only permissions in `~/.markitai/serve/admin-token` and reused across restarts unless overridden by `MARKITAI_SERVE_TOKEN`. When the generated short code is active, authentication applies per-peer and aggregate rate limiting against distinct wrong guesses (`429 auth_rate_limited` with `Retry-After`). The browser workbench confirms the token with `/api/capabilities` before saving it per origin for reloads and new tabs; **Sign out** clears that tab and pins it signed-out on reload without affecting another account's tab. Browser downloads use single-use 60 s `?ticket=` links so tokens never enter URLs or history.
- **Regenerate token…** durably writes `~/.markitai/serve/admin-token` before activating the new admin code (unless `MARKITAI_SERVE_TOKEN` overrides startup; disk failure keeps the previous token and returns `500 token_persistence_failed`), syncs other same-origin tabs holding the rotated token, and invalidates other devices and unused tickets immediately. Cross-origin mutations are refused.

## User Tokens

Create up to 50 named tokens (`mku_` + 64 hex chars) under **Settings → Access token → User tokens** (shown once with Copy, sign-in link, and QR; listed by last 4 chars and last-used time).

- **Scope:** Converts files and public URLs only (blocks server-network/private fetches and all remote services—defuddle, Jina, Cloudflare—regardless of `fetch.remote_consent`). Sees, downloads, stops, retries, and deletes only its own jobs.
- **Settings & revoke:** Sees Appearance, its [own models](#users-models-and-shared-models), and its Config. Revoking ends active streams/tickets and deletes its models immediately.
- **Storage:** SHA-256 digests only in `~/.markitai/serve/access.json` (owner-only, survives restarts/admin regeneration; logs record labels only).

## Workspace Details

| Area | Key Details |
|------|-------------|
| **Sidebar & build** | Toggle rail with button or `Ctrl+B`/`⌘B`. A single **Markitai v…** button in the sidebar footer opens the build/update popover (version, commit, build date, and `↻` update check; compact single line under Settings on mobile). |
| **Convert & options** | Files/folders/`.urls` stage until **Convert**. Options start from server defaults (`llm.enabled`, `ocr.enabled`, `image.alt_enabled`, `image.desc_enabled`, `screenshot.enabled`, `screenshot.screenshot_only`, `llm.pure`, `cache.no_cache`, `image.compress`, `output.profile`, `fetch.strategy`, `output.format`, `ocr.lang`, `ocr.per_page_routing`, `output.page_markers`), grouped by task (**LLM & OCR**, **Images & screenshots**, **Output format**, **Fetch strategy**, **Document engine**, **Page handling**, **Raw output & cache**) with a collapsible **CLI command** disclosure. **Options** dot marks overrides; **Save as default** stores them (admin → `config.json`; user → own file; Cloudflare never default). |
| **Conversions list** | Named by folder/`.urls`; strict 6-state progress math keeps `skipped` distinct from `done` (with its own neutral segment/filter and excluded from **Notices**); **All conversions** and batch inspectors group failures by unified cause (click-to-filter) and show URL batch strategy mix. Background built-in browser fallbacks coalesce into one neutral updating progress slot with **Cancel**. Batch-select rows (`Space` check, `Shift` extend, `Ctrl/⌘+A` all, `Esc` clear) to delete finished items; **Stop remaining** cancels queued items; notifies when background tab finishes. |
| **Conversion window** | `↑`/`↓` switch items, **F** expands. Header offers **Download** (Markdown, PDF…, [JSON](./cli.md#format), `.zip` when downloadable file count `> 1`, file list) and smart fixes (**Retry**, **Add a model**, **Enable OCR and retry**); "⋯" holds Copy, **Re-convert…**, Retry without LLM, Delete. **Details** omits the duplicate result excerpt and absent KPIs (such as Cost when LLM was not requested or run), uses compact top-aligned hug height for 1-tab failed items, and displays URL **Fetch strategy** by outcome: plain text for direct 1-step `static`, a single-line non-wrapping inline fallback trail directly in the **Fetch strategy** row on multi-step recoveries (prior failed step(s) and concise reason(s) `→` winning strategy), and a concise status in the row with the full attempted strategy chain inline inside diagnostics on failure (with `fetch_chain`/Markdown frontmatter fallback for older servers or history records; omitted for local files). **Show request options** shows equivalent CLI (`--keep-base` when LLM ran) + non-flag chips (`--config-json`). |
| **Preview & Files** | **Preview** has a dedicated document bar for **Rendered** / **Source** (/ **Diff**), table of contents, **Base** / **LLM**, and one-click **Copy Markdown**; **PDF…** prints with optional header/footer. **Files** counts the outputs and any downloadable original kept at upload or conversion time once the list is ready (on-demand **Compare** preview captures stay preview-only and do not change **Files** or `.zip`). The `.zip` archive bar appears only when downloadable files exceed one. `https://` images load referrer-free; linked video posters play lazily on click; tables `>500` rows chunk with **Show all rows**. |
| **Notices** | Grouped per item with page ranges (`pages 3–5, 9`): scanned PDFs (`>=90%` triggers single notice), hidden PDF text, empty OCR, failed slides/screenshots/image analysis/LLM fallback, or rejected model answers (retried answers that succeeded are not notices). |

**Compare** shows the original beside Markdown:

| Original | Shown as |
|----------|----------|
| PDF | Rendered pages with heading/table hover sync |
| Image, HTML, text | Document itself |
| Office file | Saved page screenshots |
| Web page | Sandboxed fetched HTML (scripts off, links new tab, hover sync) + compare-only browser screenshot (never sent to LLM; omitted for Jina/Defuddle/cache) |
| Anything else | **Download the original** |

When a web page folds content the Markdown holds in full, Compare opens those sections so both sides line up. Fold one by hand and it stays folded; **Unfold sections** in the original pane folds or opens them all. Screenshots stay as they were taken.

Use **Sync scrolling** in the original pane to link or unlink the two views. For URLs, **Open the page** remains available while the preview loads or if it fails; in macOS Desktop, source links and **Open the page** default to the right-side browser pane (configurable to the system browser in **Settings → Config**, or `Cmd`/`Ctrl`-click to open externally once). In a narrow PDF pane, select the zoom percentage to see the fit options.

## LLM Settings Rules

**Provider picker & env keys.** The Models page starts empty when unconfigured (no background probing of local `codex`/`claude`/`copilot` sessions); per-provider detection runs on demand only when you click **Add models** and pick a provider. Search by name/prefix or filter by category (Clouds, Inference, Gateways, Local, Subscriptions, Model makers). Env vars set on the server (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `MOONSHOT_API_KEY`, …) appear as ready connections ("Using `OPENAI_API_KEY`"), saving `env:<VAR>` for that provider's own endpoint only.

**Test results (`reason`):**

| `reason` | Meaning |
|----------|---------|
| `no_key` | Key variable unset on server (`key_variable` named; nothing sent) |
| `key_rejected` | HTTP 401/403 |
| `model_not_found` | Provider does not offer the model |
| `rate_limited` | Rate-limited or out of quota |
| `network` / `timeout` | Unreachable / timed out |
| `provider_error` | Other provider error |

**Keys stay bound to their address** (masked as `sk…7890`; leave blank to keep, type to replace, clear to remove):

```mermaid
flowchart TD
  S[Save a connection] --> E{Key field}
  E -->|"typed key"| OK[Saved]
  E -->|"picked Using OPENAI_API_KEY"| V["Saved as env:OPENAI_API_KEY,<br/>provider's address only"]
  E -->|"typed env:…"| X[Refused, 422]
  E -->|"kept, new address"| X
  E -->|"empty + address"| P[Saved, markitai-no-key]
```

- For refused pairings, enter the key directly with the new address or edit `config.json` ([Custom API Endpoint](./configuration.md#custom-api-endpoint)).
- **`markitai-no-key`** prevents leaking server env keys to custom/local hosts (LM Studio, vLLM, llama.cpp); a keyed connection cannot turn keyless at another host (422).
- **Cloud logins:** Vertex AI uses server Google ADC, so HTTP settings only allow Google's endpoint (422 with custom address); Bedrock accepts custom addresses using `markitai-no-key`.

## Users' Models and Shared Models

```mermaid
flowchart LR
  J[User's conversion] --> P{Pool, by weight}
  P --> M[User's own models]
  P --> S[Models the admin shares]
  M -.->|request fails| P
  S -.->|request fails| P
```

- **User's own models (`Settings → Models`):** Up to 50 models stored in `~/.markitai/serve/user-models/<token-id>.json` (owner-only, invisible to CLI/admin config; deleted on revoke). Inline weights `0–100`. Requires user's key or keyless public host; refuses server subscriptions/Vertex AI/keyless Bedrock, `env:` refs, and non-public/loopback/private/link-local hosts (no proxy/redirects).
- **Shared models:** Admin marks deployments **Shared** (`"model_info": {"share": "shared"}`). Users see model ID, provider, and weight only (keys/hosts hidden), can override per-user weight (`0` disables; **Use the admin's N** resets), and can test shared models (1 concurrent, 6/min; reports pass/fail only). Users with neither own nor shared models get `llm_unavailable`.
- **User Config:** Same masked JSON/diff/revision flow as [admin Config](#edit-config), scoped to `{models, providers, shared}` only.

## Config {#edit-config}

**Settings → Config** organizes controls into purpose-grouped cards alongside the masked `config.json` editor (header shows `config.json` with **Copy path** instead of raw OS paths, auto-sizes compactly when empty, validates JSON live, previews a line diff via **Review changes**, preserves layout/CRLF, refuses stale revisions via **Load current file**, applies model changes immediately, and flags when other settings need a restart). Pure boolean toggles use switches (`role="switch"`), while multi-state choices order options least-to-most active with **Off** on the left:

- **Web fetching:** Local browser engine (optional Chrome Headless Shell install as a secondary action), local Chromium attach (`fetch.playwright.attach`; diagnostics stay hidden and `GET /api/settings/browser` skips probing live browsers when `off`), and 3-way **Remote readers** (`Off` / `Manual` / `Automatic`; legacy CLI-only `ask` displays as a quiet read-only tag and is never overwritten on unrelated saves).
- **Built-in browser** (macOS Desktop only): **Open web pages in**, **Built-in browser auto-fallback** switch (default **On**; turning it **Off** stops automatic site-refusal fallback and normal single/batch retry routing to the built-in browser while keeping manual **Extract in browser** available), and persistent site sessions/cookie import (listing all matching sites up to the explicit `maxDomains: 64` per-import cap and hiding the domain box when zero sessions are saved).
- **Web clipper** (when `clip_inbox` is available): drag-to-bar bookmarklet, icon bookmark export, and copyable code.
- **Reset to defaults** (in the Config page header): resets Config-page settings, desktop browser preferences, and macOS App Management acknowledgement while preserving configured models, keys, and saved cookies; blocked whenever unsaved or invalid `config.json` edits are pending so drafts are never silently committed or discarded.

## API

Errors return `{"detail", "code", "reason"}`. Full schema: `GET /api/openapi.json` (authenticated). Cloudflare options (`strategy`/`backend: "cloudflare"`) require `"remote_processing": "cloudflare"` per request (admin only).

| Code | When |
|------|------|
| 400 `host_not_allowed` | Unrecognized `Host` (add `--allowed-host`) |
| 401 `token_required` / `ticket_invalid` / `clip_key_invalid` | Missing/revoked token, invalid/expired/reused download ticket, or missing/invalid `X-Markitai-Clip-Key` on `POST /api/clips` |
| 403 `remote_processing_forbidden` / `remote_url_forbidden` | User token requesting remote fetch/Cloudflare, or remote `--no-auth` URL |
| 403 `settings_forbidden` / `origin_not_allowed` / `user_token_required` | Unauthorized settings/token route, cross-origin mutation, or non-user on `/api/me/*` |
| 404 `job_not_found` | Unknown/expired job or another user's job |
| 409 `token_disabled` / `batch_pending` / `item_busy` / `stale_revision` | Token route under `--no-auth`, retrying pending `--llm-batch` item, recording an attempt on a non-errored or busy item, or optimistic revision/timestamp mismatch |
| 413 `file_too_large` | File over 100 MB (refused uploads drain up to 100 MiB / 120 s so reverse proxies forward the real error) |
| 422 `invalid_options` / `invalid_url` / `invalid_label` / `invalid_attempt_body` / `unsupported_url_scheme` / `unsupported_format` / `llm_unavailable` | Invalid options, URL, label (`> 120` chars), or fetch-attempt report body, non-previewable Compare URL capture, or LLM requested without usable model (409 on enhance) |
| 422 `server_credentials` / `server_address` / `invalid_convert_defaults` | User model requesting server/cloud credentials or non-public/private host, or saving disallowed convert default (Cloudflare; user tokens also reject `defuddle`/`jina`) |
| 429 `auth_rate_limited` / `too_many_tickets` / 500 `token_persistence_failed` / 503 `updating` | Too many distinct wrong auth guesses against the generated short code (`Retry-After`), over 64 active download tickets, failure to persist `admin-token` during regeneration (previous token stays active), or server draining for an in-place update |

| Endpoint | Description |
|----------|-------------|
| `GET /api/capabilities` | Build info, presets, features (incl. `fetch_attempt_report`), OCR languages, limits, caller `access.role` and `access.auth_required` (`false` under `--no-auth`) |
| `POST /api/jobs`, `GET/PATCH /api/jobs/{job_id}`, `/events`, `/cancel` | Submit (`files`, `urls`, `options`, `label`; `.urls` expands), poll (`warnings`, `error_code`, `page_sources`, `pricing`, optional URL `fetch_strategy` / `fetch_chain` / `fetch_attempts` with optional `code` such as `browser_unavailable` or `partial_text`), rename (`{"label": string \| null}`), SSE stream, stop queued |
| `POST …/items/{item_id}/retry`, `POST …/items/{item_id}/attempts`, `DELETE …/items/{item_id}` | Retry (or optional `captured_html` in-place URL retry, recording `fetch_strategy: "builtin_browser"` and preserving/appending to any prior failed `fetch_attempts` / `fetch_chain`), record a failed `builtin_browser` attempt (`features.fetch_attempt_report`, trusted callers only, closed `code` enum + optional `expected_finished_at`, persisted in `FORMAT = 2`), or `operation: "enhance"` / permanently delete item & files |
| `GET …/items/{item_id}/result`, `/document`, `/assets/{path}`, `/archive` | Markdown (`?max_bytes=N >= 1024`, 64 MiB cap), [document JSON](./cli.md#format), inline assets, item `.zip` |
| `GET …/items/{item_id}/original` (`/file`, `/view`, `/pages/{n}`, `/outline`, `/blocks`), `POST …/original/capture` | Compare original metadata, PDF pages/text/bookmarks, web capture & blocks; on-demand Compare preview cache (`download: null`, excluded from Files and `.zip`) for URL items without a conversion-kept original |
| `GET /api/jobs/{job_id}/archive`, `/files/{path}`, `POST /api/download-tickets` | Job `.zip`, sibling files, single-use 60 s `?ticket=` (max 64 active) |
| `GET/DELETE /api/history`, `/archive`, `POST /api/history/delete` | List (`?include=items`), download all `.zip`, single or batch delete (`<=1000`) |
| `/api/settings/llm*`, `/api/settings/browser*`, `GET/PUT /api/convert-defaults`, `GET/PUT /api/settings/config` | Admin models/providers, browser engine status (skips live Chromium probing when `fetch.playwright.attach` is `off`; incl. silent macOS `app_management_status`/`app_management_host` and live-attach TCC diagnostics `attach_permission_blocked`/`attach_port_open`)/install and macOS System Settings shortcuts (`GET /api/settings/browser`, `POST /api/settings/browser/install`, `POST /api/settings/browser/open-app-management`, `POST /api/settings/browser/open-full-disk-access`), composer defaults (`GET` returns `{server, own, defaults, scope, can_save, revision}`; `PUT` with `expected_revision`, `defaults: null` clears), masked Config |
| `GET /api/clips/key`, `POST /api/clips`, `GET /api/clips/events`, `POST /api/clips/{clip_id}/claim` | Direct-loopback Bookmarklet Clip Inbox: admin reads persistent `~/.markitai/serve/clip-key`, `/clip` stages HTML (up to 50 MiB HTML / 64 MiB body) with `X-Markitai-Clip-Key` (no admin token), SSE emits ID-only notifications, and the first workbench to call `claim` atomically takes ownership (max 8 clips / 128 MiB aggregate, 120 s TTL) |
| `GET/POST/DELETE /api/update`, `POST /api/update/check`, `POST /api/update/restart` | Direct-loopback admin self-update and manual check (disabled on exposed hosts, under `--allowed-host`, or in the desktop app's supervised server; user tokens are refused); `markitai update` restarts a running server via `/api/update/restart` using the owner-only secret in `MARKITAI_HOME/serve/control` (direct loopback only) |
| `POST /api/access-token/regenerate`, `/api/access-tokens[/{id}]` | Regenerate admin token; list/create/revoke user tokens (admin only) |
| `/api/me/models*`, `GET/PUT /api/me/config` | User token's own models, shared weights (`PATCH …/shared/{id}`), shared test (`POST …/test`), masked Config |

- **Payload & upload bounds:** `100 MiB`/file, `1,000` items, `5 GiB + 64 MiB`/request, `1 MiB` text fields, `64 MiB` JSON Markdown body (excerpts unbounded). Uploaded paths flatten to basenames (duplicates become `name (2).ext`).
- **Downloads & headers:** Path traversal and symlinks are rejected; downloads send `Content-Disposition: attachment` and `X-Content-Type-Options: nosniff`; ZIP archives build per-request in private temp files (excluding `.images.lock`). Every settings and token response sends `Cache-Control: no-store`.
- **Graceful shutdown:** `SIGINT`/`SIGTERM` drains active conversions and marks queued items cancelled (restoring prior results on queued reruns).

Internal frontend contracts, supervised desktop embedding, and server locking details live in [`docs/web-ui.md`](./web-ui.md), [`docs/desktop-web.md`](./desktop-web.md), [`docs/service-settings.md`](./service-settings.md), and [`docs/provider-management.md`](./provider-management.md).
