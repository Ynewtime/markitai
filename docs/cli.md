# CLI reference

> 中文用户请查阅 [markitai.dev 中文 CLI 参考](https://markitai.dev/zh/guide/cli)。

`markitai` and `markitai-mcp` share one native Rust core (`markitai --version`). Full option text is in `markitai --help` and `markitai <subcommand> --help`; 1.2 differences are in [compatibility](compatibility.md).

```sh
markitai report.docx                          # Markdown to stdout
markitai report.docx --pure                   # omit generated frontmatter
markitai report.docx -o out/                  # writes out/report.docx.md
markitai report.docx -o chosen.md --json      # write file; JSON envelope to stdout
markitai report.docx -f json                  # versioned document JSON to stdout
markitai ./documents -o out/ -j 4 -g '**/*.pdf'
markitai links.urls -o out/ --url-concurrency 3
markitai ./documents -o out/ --resume
markitai https://example.com -s static -o out/
markitai scan.png --ocr --no-llm -o out/
markitai -c isolated.json doctor --json
markitai serve --port 3600 --no-open
markitai mcp
markitai update --check                       # exits 10 when a newer release exists
```

## Distribution archives and Windows entry points

No Python, Node.js, or Go runtime is needed for the CLI. CLI release archives (`markitai-cli-v<version>-...`) contain `markitai` plus the relative symlink `markitai-mcp` on Unix (`.tar.gz`), or `markitai.exe` and `markitai-mcp.exe` on Windows (`.zip`). Keep binaries, license notices, and offline guides (`llms.txt`, `llms-full.txt`, selected `docs/`) together. OCR models are separate downloads ([local OCR](ocr.md)).

## Options and removed spellings

| Option | Behavior |
|---|---|
| `-o, --output PATH` | Output directory or exact `.md`/`.json` filename (`~` expanded) |
| `--json` | Emit v1.0 JSON result envelope on stdout; requires `-o`, incompatible with `--dry-run` |
| `-f, --format markdown\|json` | `json` outputs [document JSON](json-output.md) (`<name>.json` + `markitai.index.json` with `-o`) |
| `-c, --config PATH` / `--config-json JSON` | Select config file / deep-merge per-run JSON overrides |
| `-p, --preset minimal\|standard\|rich` | `minimal`: all off; `standard`: LLM+alt+desc; `rich`: +screenshot; none enable OCR |
| `--llm`, `--ocr`, `--screenshot` | Enable LLM enhancement, local/VLM OCR, page images (each has `--no-*` inverse) |
| `--alt`, `--desc`, `--keep-base` | Image alt text, descriptions (`images.json`), keep base `.md` (require `--llm`) |
| `--profile rag\|obsidian\|okf` | Select [output profile](output.md) |
| `--text-only` / `--no-text-only` | For [images and PDFs](images.md#text-only), omit frontmatter, generated image titles, picture links and descriptions. Keep PDF headings and tables. |
| `--page-markers` / `--no-page-markers` | Keep/omit PDF page & slide comments (default off; overrides `output.page_markers`) |
| `-s, --strategy` | URL strategy (`auto\|static\|playwright\|defuddle\|jina\|cloudflare`; [fetch](fetch.md)) |
| `-b, --backend native\|cloudflare` | File conversion backend; `cloudflare` uploads supported files to your account |
| `--no-remote-fetch` | Block third-party extraction services (does not block direct URLs, browsers, or LLMs) |
| `--screenshot-only` | Implies `--screenshot`; web pages without LLM save only images; PDFs keep Markdown; URL `--pure` wins |
| `--llm-batch`, `--llm-batch-timeout`, `--llm-batch-collect` | OpenAI/Anthropic directory Batch API ([LLM](llm.md#provider-batch-api)) |
| `-j`, `--url-concurrency`, `--llm-concurrency` | Independent limits for files, URLs, and in-flight LLM requests |
| `-g, --glob`, `--max-depth` | Directory filters (quote globs; `!` excludes; directory input only) |
| `--resume` | Resume interrupted directory or `.urls` batch (not single inputs) |
| `--dry-run` | Preview targets, conflict renames, and skips without writing; warns if `--llm` has no model |
| `--no-cache`, `--no-cache-for` | Bypass cache reads (fresh results still write) |
| `--record-history` | Save CLI run to `serve` history ([state & history](state-storage.md#history-archives)) |
| `-q, --quiet`, `-v, --verbose`, `--log-level` | Errors-only / verbose diagnostics / file log level (requires configured `log.dir`) |
| `-I, --interactive` | Interactive terminal wizard (incompatible with `--json` or subcommands) |

- **Precedence:** Repeated boolean pairs honor the last flag. Presets apply before explicit flags. Use `--` before paths starting with `-`.
- **Removed 1.x flags:** `--playwright`, `--static`, `--jina`, `--defuddle`, `--cloudflare` → `-s <strategy>`; `--kreuzberg` removed (RTF is native). Old spellings print a migration hint and exit `2`.
- **Build identity:** `--help` prints version, commit (`(local changes)` if dirty), target, build profile, and local build timestamp with UTC offset (`SOURCE_DATE_EPOCH` fixes it). `--version` remains a single line ending with the version.

## Subcommands and behavior

| Command / Feature | Behavior |
|---|---|
| `init [--yes] [--local]` | Detects signed-in subscription CLIs and provider API keys; writes config with LLM off and no raw keys |
| `config path\|list\|get\|set\|validate\|edit` | Inspect, validate, or atomically edit [configuration](configuration.md); secrets redacted by default |
| `doctor [--json] [--fix]` | Checks local components/credentials without LLM calls; `--fix` installs missing browser / Paddle models; exits `1` only if a required configured component fails |
| `auth <provider> status\|login` | Check or authenticate [subscription runtimes](subscriptions.md) |
| `cache stats\|clear\|spa-domains` | Inspect/clear LLM & fetch caches and learned SPA domains ([cache](cache.md)) |
| `serve` | Local REST API + browser workbench; API requires bearer token even on loopback unless `--no-auth` ([serve](serve.md)) |
| `mcp` | Stdio MCP server (`convert_document`, `convert_url`, `batch_convert`, `job_status`; [MCP](mcp.md)) |
| `update [--check] [--json] [--version X.Y.Z]` | Checks/updates setup-script installs in place (SHA-256 verified, self-tested, rollback on failure; refuses root when install/home is non-root). Exits `0` up-to-date/updated, `10` update available, `1` error, `130` interrupted |

- **Single inputs:** Output to stdout by default; stdout images persist to `MARKITAI_HOME/assets/blobs/` (`file://` links). Existing `-o` targets default to `rename` (`.v2.md`). Standalone images without `--ocr`/`--llm` skip cleanly (exit `0`, `skip_reason: "image_only"`).
- **Directories & `.urls`:** Directories skip dotfiles, `node_modules`, and `~$` Office locks unless matched by an explicit positive glob or passed directly. `.urls` accepts `URL [output-name]` lines (`#` comments ignored) or JSON arrays of URL strings and objects with `url` and optional `output_name`. Identical URLs with the same name run once, in first-seen order. The CLI skips malformed entries, reports up to 20 locations and counts any more. Broken JSON, a list with no usable HTTP(S) URLs, and unsafe output filenames fail. Modern `.numbers` directories convert as single documents ([Numbers](numbers.md)).
- **`--resume`:** Works on macOS, Linux, Windows. State identity keys on feature flags, paths, discovery filters, and output-shaping options (`--profile`, `--keep-base`, `--pure`, `--screenshot-only`, `-s`, `-f json`, `--text-only`, `output.page_markers`, `output.wikilinks`), not `-j` or every model/prompt key. First Unix interrupt drains in-flight work; second kills spawned subprocess groups ([state storage](state-storage.md)).
- **Update notices:** Terminal runs check for new releases at most once daily in the background (max 2 s; skipped in CI, pipes, `--json`, `-q`, `mcp`, source builds). Disable with `update.check: false` or `MARKITAI_NO_UPDATE_CHECK=1`.

## JSON output (`--json`), diagnostics and exit codes

`--json` prints `{version, ok, error, batch, items, totals}` on stdout:
- Each item carries `status` (`completed|failed|skipped|pending`), `output`, `error`, `warnings`, `skip_reason`, `duration_s`, `cost_usd`, `llm_usage`, and for PDFs `page_sources` (`text|ocr|mixed`; empty for prior `--resume` items).
- On `--resume`, previously completed items appear first (`earlier_run: true`), followed by current-run items (`earlier_run: false`); `totals.this_run_cost_usd` isolates the current run.
- When LLM work ran, items include `diagnostics.last_attempt` (terminal status, error, observed requests/tokens/cost) and `pricing` (`complete|partial|unknown`). Omitted diagnostics do not imply zero cost ([pricing](pricing.md), [reports](state-storage.md#run-reports)).

| Exit code | Meaning |
|---|---|
| `0` | Success (including dry runs and supported skips) |
| `1` | Single-item or runtime error (missing input/model, config error) |
| `2` | Usage/argument error (stderr only, no JSON) or pending provider Batch job |
| `10` | Batch completed with at least one failed item (or `update --check` found a newer release) |
| `130` / `143` | Interrupted (Ctrl-C / Ctrl-Break) / terminated (`SIGTERM` / console close) |

## Terminal language, styling and file logs

- **Language:** `MARKITAI_LANG=zh` selects Chinese; any other non-empty value selects English. Otherwise falls back to `LC_ALL` → `LC_MESSAGES` → `LANG` (skipping `C`/`POSIX`; Windows display locale on Windows). Non-UTF-8 Unix locales or non-CJK/non-UTF-8 Windows console code pages fall back from auto-Chinese to English (`MARKITAI_LANG=zh` still forces Chinese). Data on stdout, `--json` errors, technical details, and file logs remain English.
- **Styling:** Semantic marks `✓` ok, `!` warning, `✗` error, `→` progress/next, `•` fact, `○` skip, `?` prompt, `◆` heading (ASCII fallback `+ ! x > - o ? *` on `TERM=dumb`, non-UTF-8 Unix locales, or Windows pipes with code page ≠ 65001). `NO_COLOR` disables color; `FORCE_COLOR` forces color in pipes. Progress spinners appear only on interactive stderr (not `-q`, `--json`, or `TERM=dumb`).
- **File logs:** Off by default; enable via `log.dir` / `MARKITAI_LOG_DIR`. Supports `log.format` (`text|json`), `--log-level`, `log.rotation` (default `"10 MB"`, or time intervals/schedules), and `log.retention` (default `"7 days"`). Credentials/URLs are redacted; logs never write to stdout.

## Explicit limits

Recognized extensions do not guarantee full fidelity ([formats](formats.md)). Office page images require LibreOffice; Numbers supports tables only (no screenshots/OCR). Terminal inline images (`image.stdout_fetch_external`) are not implemented. See [development](development.md) for test isolation rules.
