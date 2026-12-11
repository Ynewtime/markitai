# Native REST service

`markitai serve --host 127.0.0.1 --port 3600 --no-open` runs an HTTP API + embedded [browser workbench](web-ui.md) in the Rust binary (no Node runtime or CDN). The authoritative route, schema, and error-`reason` contract is `GET /api/openapi.json` (`crates/markitai-cli/src/server/openapi.json`, enforced by module tests). Settings and provider-probe contracts live in [service settings](service-settings.md) and [provider management](provider-management.md).

## Startup, configuration and updates

- **Config:** Fixed at startup (`--config` → `MARKITAI_CONFIG` → `./markitai.json` → `MARKITAI_HOME/config.json`; regular file `<= 8 MiB`, symlinks followed). Settings saves apply to new jobs/retries; CLI model/provider session overrides lock settings read-only. When `llm.model_list` is empty, `/api/settings/llm` starts clean with no automatic background probing of local `codex`/`claude`/`copilot` session models; per-provider detection runs on demand only when selecting a provider in **Add models**.
- **Startup stderr output:** Prints listening URL, access token (unless `--no-auth`/`--supervised`), browser URL with `#token=` fragment, LAN URL on `0.0.0.0`, history dir (`MARKITAI_HOME/serve/jobs`), and stop hint.
- **Updates (`Capabilities.update`):** Loopback admin servers expose `GET/POST/DELETE /api/update` and `POST /api/update/check` (10 s cap, also works when `update.check: false`). `POST {"version"}` downloads/verifies a setup-script install, holds new jobs (`503 updating`), drains active jobs, swaps, and restarts on the same address/token (rolls back if unready after 30 s). Disabled for network-exposed (`--allowed-host`), `--no-auth`, or `--supervised` servers. `markitai update` restarts a running server via `/api/update/restart` using the owner-only secret in `MARKITAI_HOME/serve/control` (direct loopback only).

## Running under another app

`markitai serve --supervised` runs embedded behind the desktop app ([Markitai desktop](desktop-web.md)):

- Requires `MARKITAI_SERVE_TOKEN` (incompatible with `--no-auth`), opens no browser, suppresses token/URL stdout lines, and sets `Capabilities.supervised: true`.
- Uses a separate instance lock (`.serve-desktop.lock`), upload markers, and startup recovery scope so `--supervised` desktop and standalone `markitai serve` coexist on the same `MARKITAI_HOME` without interrupting each other's running jobs or overwriting `serve/control`.
- Reads line commands on stdin: `drain` or EOF drains active jobs and saves history (like `SIGTERM`); `now` kills external subprocesses immediately and exits `129` (in-flight items mark `interrupted` on next start).
- Disables user tokens, token regeneration (`409 token_disabled`), `/api/me/*` (`403 user_token_required`), and update routes (`409 update_unavailable`).

## Machine-readable API description

`GET /api/openapi.json` serves OpenAPI 3.1 covering every `/api/` route, auth scheme (`bearerAuth`, `tokenQuery`, `ticketQuery`), payload shape, and error `{detail, code, reason}` enum (requires the same auth as `/api/`).

## Job workflow, Compare and Cloudflare

- **Capabilities & submission:** `GET /api/capabilities` reports `version`, `implementation: "rust"`, `docs_url` (`https://markitai.dev/`), `features`, `limits` (`1,000` items/job, `7`-day history retention), `ocr_languages`, `access` (`role: "admin"|"user"`). `POST /api/jobs` accepts multipart `files` + JSON `urls`, `options`, optional `label` (`<= 120` chars, else `422 invalid_label`).
- **Options:** Includes `format: "json"` (publishes `<name>.json` alongside Markdown), `ocr_lang`, `ocr_all_pages`, `page_markers`, `text_only`, plus presets/profiles. Finished items serve [document JSON](json-output.md) at `GET /api/jobs/{job_id}/items/{item_id}/document`.
- **Events, retries & deletion:** `GET /api/jobs/{job_id}/events` streams SSE updates (accepts `Authorization: Bearer`). Supports cancel remaining, per-item retry, enhance with LLM, and single/batch delete. Failed reruns preserve the prior successful result and record attempt usage/pricing accurately.
- **Originals for Compare:** Retains uploaded originals, URL-fetched PDFs (opening directly in the interactive PDF viewer), and fetched web-page snapshots (plus browser compare screenshots) for sandboxed side-by-side preview without sending compare-only screenshots to LLMs. For URL items without a kept original (such as CLI-recorded history jobs), `POST /api/jobs/{job_id}/items/{item_id}/original/capture` (`features.original_capture`) fetches and saves the PDF or sandboxed page snapshot/screenshot on demand (non-previewable document URLs such as `.docx`/`.pptx`/`.xlsx` or binary responses report `reason: "unsupported_format"` / `422 unsupported_format` instead of a page-render failure).
- **Cloudflare request authorization:** Requires server configuration **and** explicit `remote_processing: "cloudflare"` in every create, retry, or enhance request (`Item.options` and history are never consent). Refused for user tokens (`403 remote_processing_forbidden`). External charges are excluded from LLM subtotals.
- **History & shutdown:** Persists 7 days of jobs under `MARKITAI_HOME/serve/jobs/`. `SIGINT`/`SIGTERM` drains active conversions and marks queued items cancelled (restoring prior results on queued reruns).

## Network and file boundaries

### Access levels and user tokens

| Caller | Auth | Scope & Restrictions |
|---|---|---|
| **Admin** (server token / `MARKITAI_SERVE_TOKEN`) | `Authorization: Bearer` (preferred) or `?token=` | All jobs, all `/api/settings/*`, `/api/access-tokens`, `/api/access-token/regenerate` (`POST` revokes old admin token/SSE/tickets; keeps user tokens) |
| **User token** (`mku_` + 64 hex; max 50) | Same (`MARKITAI_HOME/serve/access.json`, SHA-256 only) | Own jobs only (others `404 job_not_found`); public URLs only (blocks loopback/private/link-local & proxies); **never** remote fetch/Cloudflare (`403 remote_processing_forbidden`); admin routes `403 settings_forbidden`; manages own models under `/api/me/*` |
| **Download ticket** | `POST /api/download-tickets` → `?ticket=` (64 hex) | Single-use, 60 s TTL, path-bound, max 64 active (`429 too_many_tickets`); keeps bearer token out of URLs |
| **`--no-auth`** | None | Direct loopback peer (no `Forwarded`/`X-Forwarded-For`/`X-Real-IP`) gets admin trust; non-loopback peers get files/history only (no URLs/settings) |

### Users' own models and shared models

- User tokens store up to 50 models in `MARKITAI_HOME/serve/user-models/<id>.json` via `/api/me/models` and `/api/me/config` (`features.user_config`). Models must use user keys/public hosts (blocks server/cloud credentials `422 server_credentials`, loopback/private IPs `422 server_address`, proxies, and redirects).
- Admins share models via `share: "shared"` on `PATCH /api/settings/llm/deployments/{id}`; users see `{id, model, provider, weight, default_weight}` (never keys/hosts), can set per-user weights (`PATCH /api/me/models/shared/{id}`), and can test shared models (rate-limited 1 concurrent, 6/min).

### Convert defaults

`GET /api/convert-defaults` returns `{server, own, defaults, scope, can_save, revision}`; `PUT /api/convert-defaults` persists admin defaults to `config.json` or user defaults to `serve/user-models/` (`defaults: null` clears). Rejects Cloudflare as a default (`422 invalid_convert_defaults`; user tokens also reject `defuddle`/`jina`).

### Security, upload and serving limits

- **Host & Origin:** Allows `localhost`, IP literals, and `--allowed-host`. State-changing requests validate `Origin` against `Host` + port. Every settings/token response sends `Cache-Control: no-store`.
- **Upload & payload bounds:** `100 MiB`/file, `1,000` items, `5 GiB + 64 MiB`/request, `1 MiB` text fields, `64 MiB` JSON Markdown body (excerpts unbounded). Refused uploads drain up to `100 MiB` / `120 s` so reverse proxies forward the real error instead of `502`. Uploads flatten to basenames (duplicates become `name (2).ext`).
- **Downloads & UI:** Path traversal/symlinks rejected; downloads send attachment + `nosniff`; ZIPs build per-request in private temp files (excluding `.images.lock`). Workbench assets under `/ui/` serve embedded gzip with ETag revalidation (`Cache-Control: no-cache`).
