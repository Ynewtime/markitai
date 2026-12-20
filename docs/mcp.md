# MCP Server

`markitai-mcp` gives AI agents markitai's conversions over the [Model Context Protocol](https://modelcontextprotocol.io) (stdio, supporting MCP `2025-11-25` and `2026-07-28`), through the same pipeline as the CLI. Protocol frames use stdout and diagnostics use stderr (no HTTP MCP endpoint). It is part of every install; `markitai mcp` starts the same server.

```mermaid
flowchart LR
  A[AI agent] -->|MCP over stdio| S[markitai-mcp]
  S --> P[markitai pipeline]
  P --> F[Files in output_dir]
  S -->|Markdown and paths| A
```

## Setup

After the setup script, point the client at the installed command:

::: code-group
```bash [Linux/macOS]
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell [Windows]
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```
:::

```bash
# Claude Code
claude mcp add markitai -- markitai-mcp
```

```json
// Claude Desktop: claude_desktop_config.json (other clients: same command and args)
{
  "mcpServers": {
    "markitai": { "command": "/home/user/.local/bin/markitai-mcp" }
  }
}
```

Use the absolute path the setup script printed (`%LOCALAPPDATA%\Programs\markitai\markitai-mcp.exe` on Windows): a desktop client may not read your shell's `PATH`.

<details>
<summary>Without installing: uvx</summary>

`uvx` fetches the PyPI package on demand; it carries the same program (on the six platforms PyPI has wheels for; elsewhere it finds nothing to run):

```json
{ "mcpServers": { "markitai": { "command": "uvx", "args": ["--from", "markitai", "markitai-mcp"] } } }
```

The [MCP Registry](https://registry.modelcontextprotocol.io) entry (`io.github.Ynewtime/markitai`) launches the same server as `uvx --from markitai==<version> markitai mcp`.

</details>

Both commands reload configuration on each call (retaining startup `--config` / `--config-json`) and load `./.env`, then `~/.markitai/.env`, as the CLI does; variables already set (the client's `env` block) win without mutating the host environment. Add `"args": ["--config", "/abs/path/config.json"]` or `"env": {"MARKITAI_HOME": "..."}` for a separate setup.

## Tools

| Tool | Purpose |
|------|---------|
| `convert_document` | One local file (absolute path; `~` is expanded; modern `.numbers` packages convert as one document; ordinary directories are rejected) |
| `convert_url` | One web page, main content only, or a PDF a URL serves |
| `batch_convert` | Many paths or URLs in the background; returns a `job_id` |
| `job_status` | Progress and per-item results of a batch |

| Option | Note |
|--------|------|
| `llm`, `ocr`, `screenshot`, `alt`, `desc` | `true`, `false`, or `null` (omitted/`null`: the server's config decides; all off by default). `llm: true` may cost provider charges |
| `output_dir` | Absolute; omitted, `null`, or `""` creates a new `markitai-mcp-*` temporary directory that stays after shutdown for the client to read and clean up |
| `profile` | `rag`, `obsidian` or `okf` ([Output Profiles](./output-profiles.md)) |

Results carry `source`, `output_dir`, `markdown`, `truncated`, the written paths (`markdown_file`, `assets`, `screenshots`), `cost_usd`, `duration_s`, `skip_reason` and `warnings`, as `structuredContent` and as JSON text (with published output schemas). When LLM work ran, results also carry `diagnostics` (`last_attempt`: `operation`, `status`, `error`, `usage`) and `pricing` (`priced_requests`, `unpriced_requests`, `cost_status`, `pricing_snapshots`). Past 40,000 Unicode characters the inline Markdown is a 2,000-character preview (`truncated: true`) and the full text stays in `markdown_file`. With `output.on_conflict: "skip"`, existing Markdown (preferring `.llm.md` even if `llm: false`) is read back with frontmatter stripped, enforcing symlink policy and the 500 MiB read limit.

`warnings` names what did not fail the call but needs a look: scanned-looking pages (retry with `ocr: true`), hidden PDF text (possible prompt injection), OCR without text, slides not rendered without LibreOffice, a missed URL screenshot, a failed image analysis, or a failed LLM enhancement (the unenhanced result is returned; `llm.on_failure = "fail"` makes the call fail).

Expected failures return tool results with `isError: true` (not JSON-RPC errors) stating the reason: missing file, directory, relative path (the server's working directory is not the client's), unreachable URL, failed conversion, a picture with neither OCR nor LLM, or `llm: true` with no model (the error says how to configure one). Raw credentials and provider error bodies are omitted; if LLM work ran before failing, `structuredContent` carries `{error, diagnostics}` with `status: "error"`. In MCP, `auto` never falls back to general remote readers (`defuddle`, `jina`, `cloudflare`); public, non-credentialed X status login tombstones follow the same `api.vxtwitter.com` fallback and opt-out rules (`fetch.remote_consent: "never"` or `MARKITAI_NO_REMOTE_FETCH=1`) as the CLI ([Fetch Policy](./fetch-policy.md#remote-readers-and-local-only-urls)).

### Batch jobs

```mermaid
sequenceDiagram
  participant A as Agent
  participant S as markitai-mcp
  A->>S: batch_convert(sources)
  S-->>A: job_id, total, output_dir
  loop until status is "completed"
    A->>S: job_status(job_id)
    S-->>A: done, failed, finished, results
  end
  Note over A: read each markdown_file
```

- `batch_convert` returns `{job_id, status: "running", total, output_dir}` immediately; `job_status` returns `{job_id, status, total, done, failed, finished, output_dir, results}` (plus aggregated `pricing` and `cost_usd` when LLM work ran). Each finished entry in `results` (in input order) carries `{source, status: "ok", markdown_file, cost_usd, warnings}` or `{source, status: "error", error}`, plus optional `diagnostics`/`pricing`.
- `done` + `failed` = `finished`, out of `total`. One failing item does not stop the rest.
- Items go to `output_dir/batch-<job_id>/0001/`, `0002/`, ...; `concurrency` (default 10; `<= 0` clamps to `1`) bounds parallel conversions. Limits: up to 100 concurrent running jobs and 10,000 sources per job.
- Jobs live in memory: a restart forgets them (files remain), only the 100 most recent finished jobs are kept (FIFO eviction, tracking 500 forgotten IDs for expiration diagnostics), and `EOF` or `SIGINT` drains in-flight conversions while marking unstarted batch items cancelled.

## LLM Enhancement

Models resolve as in the CLI: `llm.model_list` in `~/.markitai/config.json` ([shared with the CLI](./configuration.md)), then `MODEL`, then signed-in subscriptions and detected API keys. Several detected providers share one pool; set `MODEL` to pin one. Keys can go in the server entry:

```json
{
  "mcpServers": {
    "markitai": {
      "command": "/home/user/.local/bin/markitai-mcp",
      "env": {
        "MODEL": "openai/gpt-6-luna",
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

## Optional capabilities

- **OCR** is built in; its models download on the first `ocr: true`, or ahead of time with `markitai doctor --fix`.
- **URL screenshots and JavaScript pages** need Chrome or Chromium (`doctor --fix` installs one); Office page images need LibreOffice.
