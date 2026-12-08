# Native MCP service

`markitai mcp` (or launcher alias `markitai-mcp`) serves four conversion tools over stdio directly from Rust (no Python or HTTP MCP endpoint). Supports MCP `2025-11-25` and `2026-07-28` protocols. Protocol frames use stdout; diagnostics use stderr.

```json
{
  "mcpServers": {
    "markitai": {
      "command": "/absolute/path/to/markitai",
      "args": ["--config", "/absolute/path/config.json", "mcp"],
      "env": {"MARKITAI_HOME": "/absolute/path/markitai-home"}
    }
  }
}
```

`--config` and `MARKITAI_HOME` are optional. `markitai-mcp` accepts the same global config options.

## Tools

| Tool | Required Input | Optional Arguments | Notes |
|---|---|---|---|
| `convert_document` | `path` (absolute; `~` expanded) | `output_dir`, `llm`, `ocr`, `screenshot`, `alt`, `desc`, `profile` | Modern `.numbers` packages convert as one document; ordinary directories rejected |
| `convert_url` | `url` (`http://` or `https://`) | Same as above | Uses core fetch policy (`auto` never falls back remotely in MCP) |
| `batch_convert` | `sources` (nonempty list of abs paths / URLs) | Same + `concurrency` (default `10`, `<=0` → `1`, integral only) | Returns `{job_id, status: "running", total, output_dir}` immediately |
| `job_status` | `job_id` | — | Returns `{job_id, status, total, done, failed, finished, output_dir, results}` |

- **Flags & profiles:** Feature flags accept `true`, `false`, or `null` (omitted/`null` inherits config). Profiles: `rag`, `obsidian`, `okf`.
- **Output directory:** Explicit `output_dir` must be absolute. Omitted, `null`, or `""` creates a retained temp dir `markitai-mcp-*` that survives server shutdown; the caller must clean it up when finished.
- **Batch layout & bounds:** Writes to `output_dir/batch-<job_id>/0001/`, `0002/`, … sharing one [LLM runtime](llm.md). Limits: **100** concurrent running jobs, **10,000** sources/job; retains **100** finished jobs (FIFO eviction, output files stay) and **500** forgotten IDs for expiration diagnostics.

## Single-source result schema

Returned in both `structuredContent` and a JSON text block (with published output schemas):

| Field | Meaning |
|---|---|
| `source`, `output_dir`, `markdown_file` | Input identifier, output directory, and written `.md`/`.llm.md` path (or `null`) |
| `markdown`, `truncated` | Inline body (enhanced if available); bodies `> 40,000` Unicode chars truncate to `2,000` chars (full text stays in `markdown_file`) |
| `assets`, `screenshots` | Written asset and screenshot paths |
| `cost_usd`, `duration_s`, `skip_reason`, `warnings` | Known [priced subtotal](pricing.md), duration (2 decimals), skip reason or `null`, notices |
| `diagnostics`, `pricing` | Added when LLM work was recorded: `diagnostics.last_attempt` (`operation`, `status`, `error`, `usage`) and `pricing` (`priced_requests`, `unpriced_requests`, `cost_status`, `pricing_snapshots`) |

- **`output.on_conflict=skip`:** Reads existing Markdown (preferring `.llm.md` even if `llm=false`), strips YAML frontmatter from inline `markdown`, and enforces symlink policy and the 500 MiB read limit.
- **Batch `job_status`:** `done` counts successes, `failed` counts failures, `finished` counts both. `results` lists finished items in input order (`{source, status: "ok", markdown_file, cost_usd, warnings}` or `{source, status: "error", error}`, plus optional `diagnostics`/`pricing`; `job_status` aggregates `pricing` and `cost_usd` when present). Shared-runtime coalesced waiters do not inherit the HTTP owner's usage.
- **Errors:** Expected failures return tool results with `isError: true` and `Error executing tool <name>: ...` (not JSON-RPC errors). If LLM work ran before failing, `structuredContent` carries `{error, diagnostics}` with `status: "error"`. Standalone images without OCR/LLM return an error. Raw credentials and provider error bodies are omitted.

## Config reload and shutdown

Each call reloads configuration (retaining startup `--config` / `--config-json`), resolving `.env` as process env → cwd `.env` → `MARKITAI_HOME/.env` without mutating the host environment.

On `EOF` or `SIGINT`, the server stops admitting new work, drains in-flight blocking conversions, and marks unstarted batch items cancelled (no public cancel-job tool; hard termination cannot guarantee complete accounting or persist the in-memory job table).
