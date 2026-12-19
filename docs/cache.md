---
website: false
---

# Persistent caches

## Local conversions

Markitai can reuse native extraction results for local files up to 64 MiB. Each entry in `conversion_cache.db` holds up to 32 MiB of document content, metadata, warnings and assets, including original mail attachments or PDF screenshots. Treat the database as a copy of the processed content. The reader skips OCR runs, direct image inputs and plain text or Markdown files smaller than 64 KiB.

A hit requires matching source bytes, reader version and relevant options. Later processing still applies the current output paths and profiles. A local conversion hit leaves the model and URL hit indicators independent.

## LLM answers

Markitai caches successful non-pure LLM document enhancements, visual batch answers, and image analyses (`--alt`/`--desc`) in SQLite (`cache.db`) across runs. Cache hits skip HTTP calls, retries, request budgets, and token charges while still applying current metadata, profiles, and output paths. Pure mode (`--pure`) and subscription runtimes (`copilot/`, `claude-agent/`, `chatgpt/`, `cursor-agent/`, `agy/`) never read or write this cache.

## Configuration and CLI flags

| Setting / Flag | Default | Effect |
|---|---|---|
| `cache.enabled` | `true` | Enable local conversion, LLM and fetch caches |
| `cache.no_cache` / `--no-cache` | `false` | Skip local conversion cache reads and writes. Bypass reads and refresh eligible LLM and fetch entries. |
| `cache.no_cache_patterns` / `--no-cache-for` | `[]` | Apply the same bypass to matching paths or URLs |
| `cache.global_dir` | `~/.markitai` | Directory holding `conversion_cache.db`, `cache.db`, `fetch_cache.db`, `learned_spa_domains.db` (honors `MARKITAI_HOME`) |
| `cache.max_size_bytes` | `536870912` (512 MiB) | Serialized byte limit per cache with LRU eviction. Individual LLM answers are limited to 100 MiB. |

LLM cache entries have **no TTL** (`cache.fetch_ttl_seconds` applies only to [fetch cache](fetch-policy.md#page-cache)).

## LLM cache identity and namespaces

| Namespace | Key inputs (SHA-256) | Notes |
|---|---|---|
| `native-document-v1` | Complete protected text chunk + resolved prompt templates/schema + sorted positive-weight model IDs | File renames, key rotations, or endpoint changes do **not** invalidate hits. Legacy `native-markdown-v1` rows stay inspectable without destructive migration. |
| `native-vision-v1` | Protected chunk + prompts + model pool + every ordered frame's number, MIME, and raw image bytes | Per-batch scope; pixel changes invalidate immediately; partial failures still cache succeeded batches. |
| Image enrichment (`--alt`/`--desc`) | Ordered image bytes + document context + 6 image prompts + vision model pool | Shared across files containing identical images; answers with stripped repeated tails are never cached. |

Credentials, raw endpoints, and image payloads are never stored in cache keys or metadata.

## Storage, coalescing and CLI inspection

- **LLM cache storage:** Created owner-only (`0600`/`0700`, symlinks refused) on first write, with 30 s busy timeout and 5 s transaction retry for cross-process / Windows AV contention. Invalid or corrupted values warn and fall back to a cache miss without exposing paths or SQL.
- **Active request sharing:** Identical concurrent requests inside one shared `LlmRuntime` coalesce onto a single HTTP call (waiters do not inherit the owner's paid usage). `llm_cache_hit` is `true` only when the entire item completes with zero new paid requests.
- **CLI inspection:**
  - `markitai cache stats [--json]` — entry counts and cached bytes under `conversion_cache`, `cache` (LLM) and `fetch_cache`. These totals exclude SQLite overhead and free space. An unreadable store reports an error and exit code 1. Other stores still report their statistics.
  - `markitai cache clear -y` — check each store before deleting entries and report the total removed. Each store commits separately, so a later failure can leave an earlier store cleared.
  - `markitai cache spa-domains` — inspect or clear learned browser-routing domains
