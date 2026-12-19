---
website: false
---

# Persistent LLM cache

Markitai caches successful non-pure LLM document enhancements, visual batch answers, and image analyses (`--alt`/`--desc`) in SQLite (`cache.db`) across runs. Cache hits skip HTTP calls, retries, request budgets, and token charges while still applying current metadata, profiles, and output paths. Pure mode (`--pure`) and subscription runtimes (`copilot/`, `claude-agent/`, `chatgpt/`, `cursor-agent/`, `agy/`) never read or write this cache.

## Configuration and CLI flags

| Setting / Flag | Default | Effect |
|---|---|---|
| `cache.enabled` | `true` | Toggle LLM & fetch cache reads/writes (when `false`, DB is never created on conversion) |
| `cache.no_cache` / `--no-cache` | `false` | Bypass reads for this run, but still store fresh successful answers (`--cache` clears) |
| `cache.no_cache_patterns` / `--no-cache-for` | `[]` | Comma-separated globs matching full context or basename that bypass reads and refresh |
| `cache.global_dir` | `~/.markitai` | Directory holding `cache.db`, `fetch_cache.db`, `learned_spa_domains.db` (honors `MARKITAI_HOME`) |
| `cache.max_size_bytes` | `536870912` (512 MiB) | Max total serialized cached-answer bytes (LRU eviction per write; `100 MiB` max single entry) |

LLM cache entries have **no TTL** (`cache.fetch_ttl_seconds` applies only to [fetch cache](fetch-policy.md#page-cache)).

## Cache identity and namespaces

| Namespace | Key inputs (SHA-256) | Notes |
|---|---|---|
| `native-document-v1` | Complete protected text chunk + resolved prompt templates/schema + sorted positive-weight model IDs | File renames, key rotations, or endpoint changes do **not** invalidate hits. Legacy `native-markdown-v1` rows stay inspectable without destructive migration. |
| `native-vision-v1` | Protected chunk + prompts + model pool + every ordered frame's number, MIME, and raw image bytes | Per-batch scope; pixel changes invalidate immediately; partial failures still cache succeeded batches. |
| Image enrichment (`--alt`/`--desc`) | Ordered image bytes + document context + 6 image prompts + vision model pool | Shared across files containing identical images; answers with stripped repeated tails are never cached. |

Credentials, raw endpoints, and image payloads are never stored in cache keys or metadata.

## Storage, coalescing and CLI inspection

- **SQLite WAL:** Created owner-only (`0600`/`0700`, symlinks refused) on first write, with 30 s busy timeout and 5 s transaction retry for cross-process / Windows AV contention. Invalid or corrupted values warn and fall back to a cache miss without exposing paths or SQL.
- **Active request sharing:** Identical concurrent requests inside one shared `LlmRuntime` coalesce onto a single HTTP call (waiters do not inherit the owner's paid usage). `llm_cache_hit` is `true` only when the entire item completes with zero new paid requests.
- **CLI inspection:**
  - `markitai cache stats [--json]` — entry counts and bytes for LLM and fetch caches
  - `markitai cache clear -y` — clear cached entries
  - `markitai cache spa-domains` — inspect or clear learned browser-routing domains
