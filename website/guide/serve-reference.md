# Web Workspace Reference

Details behind the [web workspace guide](/guide/serve): access rules, user tokens and models, settings, and API routes.

## Access Tokens

| Caller | Converts | Sees | Settings |
|--------|----------|------|----------|
| Server (admin) token | Files & URLs | All conversions | All |
| User token | Files & public URLs (no remote services) | Own conversions | Appearance, own Models & Edit config |
| No token (incl. localhost) | Nothing (401) | Nothing | None |
| Localhost, `--no-auth` | Files & URLs | All conversions | All |
| Other device, `--no-auth` | Files only (no URLs) | All conversions | None |

- **Loopback needs the token too:** Direct local requests without proxy headers get full access only under `--no-auth`; other devices never reach settings/token routes.
- **Tab sessions & downloads:** Tabs prompt when needed (**Settings → Access token** stores per tab; **Sign out** clears that tab only). Browser downloads use single-use 60 s `?ticket=` links so tokens never enter URLs or history.
- **Regenerate token…** invalidates all other tabs/devices and unused tickets immediately; use `MARKITAI_SERVE_TOKEN` to keep a token across restarts. Cross-origin mutations are refused.

## User Tokens

Create named tokens under **Settings → Access token → User tokens** (shown once with Copy, sign-in link, and QR; listed by last 4 chars and last-used time).

- **Scope:** Converts files and public URLs only (blocks server-network/private fetches and all remote services—defuddle, Jina, Cloudflare—regardless of `fetch.remote_consent`). Sees, downloads, stops, retries, and deletes only its own jobs.
- **Settings & revoke:** Sees Appearance, its [own models](#users-models-and-shared-models), and their Edit config. Revoking ends active streams/tickets and deletes its models immediately.
- **Storage:** SHA-256 digests only in `~/.markitai/serve/access.json` (owner-only, survives restarts/admin regeneration; logs record labels only).

## Workspace Details

| Area | Key Details |
|------|-------------|
| **Sidebar & build** | Toggle rail with button or `Ctrl+B`/`⌘B`. Footer shows version, commit (`-dirty`), local build time, and `↻` update check (compact single line under Settings on mobile). |
| **Convert & options** | Files/folders/`.urls` stage until **Convert**. Options start from server defaults (`llm.enabled`, `ocr.enabled`, `image.alt_enabled`, `image.desc_enabled`, `screenshot.enabled`, `screenshot.screenshot_only`, `llm.pure`, `cache.no_cache`, `image.compress`, `output.profile`, `fetch.strategy`, `output.format`, `ocr.lang`, `ocr.per_page_routing`, `output.page_markers`). **Options** dot marks overrides; footer copies CLI command or **Save as default** (admin → `config.json`; user → own file; Cloudflare never default). |
| **Conversions list** | Named by folder/`.urls`; batch-select rows (`Space` check, `Shift` extend, `Ctrl/⌘+A` all, `Esc` clear) to delete finished items; **Stop remaining** cancels queued items; notifies when background tab finishes. |
| **Conversion window** | `↑`/`↓` switch items, **F** expands. Header offers **Download** (Markdown, PDF…, [JSON](/guide/cli#format), `.zip`, file list) and smart fixes (**Retry**, **Add a model**, **Enable OCR and retry**); "⋯" holds Copy, **Re-convert…**, Retry without LLM, Delete. **Show request options** shows equivalent CLI (`--keep-base` when LLM ran) + non-flag chips (`--config-json`). |
| **Preview** | **PDF…** prints with optional header/footer; **Files** lists original + outputs + `.zip`. `https://` images load referrer-free; linked video posters play lazily on click; tables `>500` rows chunk with **Show all rows**. |
| **Notices** | Grouped per item with page ranges (`pages 3–5, 9`): scanned PDFs (`>=90%` triggers single notice), hidden PDF text, empty OCR, failed slides/screenshots/image analysis/LLM fallback, or rejected model answers (retried answers that succeeded are not notices). |

**Compare** shows the original beside Markdown:

| Original | Shown as |
|----------|----------|
| PDF | Rendered pages with heading/table hover sync |
| Image, HTML, text | Document itself |
| Office file | Saved page screenshots |
| Web page | Sandboxed fetched HTML (scripts off, links new tab, hover sync) + compare-only browser screenshot (never sent to LLM; omitted for Jina/Defuddle/cache) |
| Anything else | **Download the original** |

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

- For refused pairings, enter the key directly with the new address or edit `config.json` ([Custom API Endpoint](/guide/configuration#custom-api-endpoint)).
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
- **User Edit config:** Same masked JSON/diff/revision flow as [admin Edit config](#edit-config), scoped to `{models, providers, shared}` only.

## Edit Config

**Settings → Edit config** edits the active config file with secrets and HTTP headers masked (`sk…7890`; `env:` refs verbatim; unchanged masks keep stored values). Validates JSON live, previews a line diff (**Review changes**), preserves layout/CRLF, refuses stale revisions (**Load current file**), applies model changes immediately, and flags when other settings need a restart.

## API

Errors return `{"detail", "code", "reason"}`. Full schema: `GET /api/openapi.json` (authenticated). Cloudflare options (`strategy`/`backend: "cloudflare"`) require `"remote_processing": "cloudflare"` per request (admin only).

| Code | When |
|------|------|
| 400 `host_not_allowed` | Unrecognized `Host` (add `--allowed-host`) |
| 401 `token_required` / `ticket_invalid` | Missing/revoked token or invalid/expired/reused download ticket |
| 403 `remote_processing_forbidden` / `remote_url_forbidden` | User token requesting remote fetch/Cloudflare, or remote `--no-auth` URL |
| 403 `settings_forbidden` / `origin_not_allowed` / `user_token_required` | Unauthorized settings/token route, cross-origin mutation, or non-user on `/api/me/*` |
| 404 `job_not_found` | Unknown/expired job or another user's job |
| 409 `token_disabled` / `batch_pending` | Token route under `--no-auth`, or retrying pending `--llm-batch` item |
| 413 `file_too_large` | File over 100 MB |
| 422 `invalid_options` / `invalid_url` / `unsupported_url_scheme` / `llm_unavailable` | Invalid options/URL, or LLM requested without usable model (409 on enhance) |

| Endpoint | Description |
|----------|-------------|
| `GET /api/capabilities` | Build info, presets, features, OCR languages, limits, caller `access.role` |
| `POST /api/jobs`, `GET /api/jobs/{job_id}`, `/events`, `/cancel` | Submit (`files`, `urls`, `options`, `label`; `.urls` expands), poll (`warnings`, `error_code`, `page_sources`, `pricing`), SSE stream, stop queued |
| `POST …/items/{item_id}/retry`, `DELETE …/items/{item_id}` | Retry or `operation: "enhance"` / permanently delete item & files |
| `GET …/items/{item_id}/result`, `/document`, `/assets/{path}`, `/archive` | Markdown (`?max_bytes=N >= 1024`, 64 MiB cap), [document JSON](/guide/cli#format), inline assets, item `.zip` |
| `GET …/items/{item_id}/original` (`/file`, `/view`, `/pages/{n}`, `/outline`, `/blocks`) | Compare original metadata, PDF pages/text/bookmarks, web capture & blocks |
| `GET /api/jobs/{job_id}/archive`, `/files/{path}`, `POST /api/download-tickets` | Job `.zip`, sibling files, single-use 60 s `?ticket=` |
| `GET/DELETE /api/history`, `/archive`, `POST /api/history/delete` | List (`?include=items`), download all `.zip`, single or batch delete (`<=1000`) |
| `/api/settings/llm*`, `GET/PUT /api/convert-defaults`, `GET/PUT /api/settings/config` | Admin models/providers, composer defaults (`expected_revision`), masked Edit config |
| `POST /api/access-token/regenerate`, `/api/access-tokens[/{id}]` | Regenerate admin token; list/create/revoke user tokens (admin only) |
| `/api/me/models*`, `GET/PUT /api/me/config` | User token's own models, shared weights (`PATCH …/shared/{id}`), shared test (`POST …/test`), masked Edit config |
