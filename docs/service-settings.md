---
website: false
---

# Service settings

`markitai serve` manages saved LLM deployments, provider connections, and raw config editing under `/api/settings/*`. Changes apply to newly admitted jobs and retries (active jobs keep their startup snapshot); saving models never flips `llm.enabled`. All settings responses (success and error) carry `Cache-Control: no-store`, require the admin token (or direct non-proxied loopback under `--no-auth`), and are locked `409 settings_read_only` if CLI `--config-json` overrides models/providers.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/settings/llm` | `revision`, `config_path`, `config_origin`, and secret-free saved deployments (empty when unconfigured; no automatic background probe of local `codex`/`claude`/`copilot` session models) |
| `GET` | `/api/settings/llm/providers` | Common, environment (`env:<provider>`), and saved provider cards |
| `GET` | `/api/settings/llm/providers/{id}/credentials` | Masked key (`sk…7890` or `env:NAME`) and redacted `api_base` (never raw secrets) |
| `POST` | `/api/settings/llm/deployments/batch` | Atomically add up to 50 deployments and `remove` IDs (all-or-nothing, requires `expected_revision`) |
| `PATCH` / `DELETE` | `/api/settings/llm/deployments/{id}` | Update `weight` (`0..=100`, else `422 invalid_weight`), `share` (`private\|shared`), or remove |
| `PATCH` / `DELETE` | `/api/settings/llm/providers/{id}` | Update connection credentials/base (propagates to linked deployments) or delete provider + deployments |
| `POST` / `PUT` / `DELETE` | `/api/settings/llm/models[/{name}]` | Legacy group-name routes (`409` if ambiguous) |
| `POST` | `/api/settings/llm/config/open` | Open selected config file in host OS editor (Windows falls back to Notepad) |
| `GET` / `PUT` | `/api/settings/config` | Raw masked JSON editor (**Edit config**) |

Stale `expected_revision` returns `409` with `detail.code = "stale_revision"` and `detail.current_revision`. OpenAI-compatible custom endpoints save as `provider: "custom"` with `openai/<id>` model names and required `api_base`. User-token model/config routes live separately at `/api/me/models` and `/api/me/config` ([Workspace Reference](serve-reference.md#users-models-and-shared-models)).

## Credentials and partial updates

- **No client `env:` references:** HTTP `api_key` / `api_base` accept literal values only (`env:` rejected `422`). Reuse saved/env credentials via `credential_provider_id` (e.g. `"env:openai"`) or `credential_deployment_id`.
- **Credential-to-endpoint binding:** Changing provider or `api_base` requires an explicit key or `api_key: null` (exception: regional providers Moonshot, Kimi Code, MiniMax, Z.ai, Model Studio allow `env:<provider>` with any of their documented regional `api_base` URLs).
- **Keyless custom hosts (`markitai-no-key`):** Saving an endpoint with a custom `api_base` and no key stores `"api_key": "markitai-no-key"` and `use_environment_credentials: false` so server env keys (and AWS/Google cloud logins) never leak to caller-chosen addresses. Turning a keyed connection into a keyless one at another host in one request is rejected `422`.
- **Vertex AI & Bedrock:** `vertex_ai/` and `vertex_ai_beta/` reject custom `api_base` over HTTP (`422`) because they always sign with server Google ADC credentials (set custom hosts in `config.json` directly). Bedrock with a custom `api_base` uses `markitai-no-key` instead of AWS SigV4.
- **Partial PATCH rules:** Omitted fields keep existing values; explicit `null` clears `api_key`/`api_base` (detaching deployment from provider link if cleared on one deployment); masked values containing `…` are rejected except unchanged masked `api_base`.

## Edit config

- `GET /api/settings/config` returns `{path, origin, exists, revision ("sha256:…"|"absent"), text, masked, problem, read_only}` with original formatting/line endings preserved and all secret strings + `extra_http_headers` masked (leaving `env:` refs intact). Rejects BOMs, non-UTF-8, non-objects, and duplicate object keys.
- `PUT /api/settings/config` takes `{expected_revision, text}` (`<= 1 MiB` text / `1.5 MiB` body, else `413 config_too_large`), restores unchanged masked literals at their exact positions (masked values elsewhere fail `422 invalid_config`), validates full config schema, writes atomically (`0600`), and returns `restart_required: true` if non-LLM settings changed.

## Publication and limits

Config reads/writes cap at `8 MiB`; settings bodies at `1 MiB`. Writes validate under a mutation lock and atomically replace via owner-only temp files (preserving symlinks, rejecting FIFOs/non-regular files). If rename succeeds but parent fsync fails, runtime updates and returns HTTP `500` warning durability was unconfirmed.
