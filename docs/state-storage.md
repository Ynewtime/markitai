---
website: false
---

# Recovery state, run reports and history archives

Markitai separates three persistence layers (see [ADR 0004](decisions/0004-run-persistence.md)): batch recovery state (`<output>/.markitai/`), run reports (`<output>/.markitai/reports/`), and optional `serve` history archives (`MARKITAI_HOME/serve/jobs/`).

## Recovery state (`--resume`)

Directory and `.urls` batches persist progress under `<output>/.markitai/` so interrupted runs can resume on macOS, Linux, and Windows (`--resume` is rejected on single inputs).

- **Scope & state identity:** State filenames key on feature switches (`--llm`, `--ocr`, `--screenshot`, `--alt`, `--desc`), input/output paths, discovery filters (`-g`, `--max-depth`), and output-shaping flags (`--profile`, `--keep-base`, `--pure`, `--screenshot-only`, `-s`, `-f json`, `--text-only`, `output.page_markers`, `output.wikilinks`). Concurrency (`-j`) may change freely. Changing a compared option starts a new batch (or fails with exit `1` naming differing values if an incompatible state matches). Model or prompt changes are not keyed—use a fresh output directory without `--resume`.
- **Durability & generations:** Native state tracks monotonically increasing generations/sequences with atomic temp-file + fsync/rename fences. Legacy 1.x state pairs are preserved before native takeover. Modern `.numbers` directory packages are fingerprinted atomically as single items.
- **Per-item accounting:** Records output path, duration, warnings, observed usage, cost, and `diagnostics.last_attempt`. Retrying a failed item never double-counts prior failed usage; `totals.this_run_cost_usd` in `--json` separates current-run spend from cumulative `totals.cost_usd`.
- **Corruption & interruptions:** Corrupt state fails explicitly rather than silently discarding progress. First Unix `SIGINT`/`SIGTERM` stops new dispatch and drains in-flight work; second terminates spawned subprocess trees (exit `130`/`143`).

## Run reports

Batch runs write JSON reports to `<output>/.markitai/reports/` by default (`output.report` overrides; single inputs default off). Report write failures return non-zero without deleting completed outputs.

### Report projections and cache-hit semantics

Reports record run metadata, `log_file` (when file logging is enabled), per-item status/output/duration/warnings/errors, aggregated LLM usage/costs, and `diagnostics.last_attempt` (present only when LLM work was observed; omission never implies free):

| Location | `cache_hit` meaning |
|---|---|
| Single-URL report | Fetch **or** LLM hit (`cache_details` breaks down both) |
| Directory report entry & summary | LLM hits only |
| URL-list report entries | No cache fields |
| CLI `--json` stdout | `cache_hit` / `llm_cache_hit` = LLM hit; `fetch_cache_hit` separate |

Resumed batches merge prior completed items with current-run items in the final report.

## History archives

```sh
markitai report.docx -o out/ --record-history
markitai config set history.record true
```

`--record-history` (or `history.record: true` / `MARKITAI_RECORD_HISTORY=1`) copies completed/failed/skipped CLI run outputs, independent assets, `images.json` descriptions, and attempt diagnostics into `MARKITAI_HOME/serve/jobs/` so they appear in `markitai serve` (default 7-day retention, configurable via `history.retention_days`).

- **Isolation:** Copies files independently (respecting symlink and size limits) so modifying or deleting `out/` later does not corrupt history. `.numbers` directory packages record cleanly as single items.
- **URL strategy metadata:** `meta.json` (`FORMAT = 2`, backward-compatible with earlier records) persists optional `fetch_strategy` (for succeeded URL items), ordered `fetch_chain`, and per-step `fetch_attempts` (`{ strategy, outcome, code?, reason? }`, e.g. `browser_unavailable`, `partial_text`, or reported `builtin_browser` failure codes) for both succeeded and failed URL items while omitting all three for local files.
- **Limits:** Recording failure warns without deleting conversion outputs; older enhanced histories remain readable.
