# Quick start

Markitai 2.0 converts documents, web pages and images to Markdown using one Rust core (`markitai`, `markitai-mcp`, local REST workbench, and in-process Python/Node.js/Go bindings).

## 1. Install

### Setup scripts

```sh
# macOS and Linux
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell
# Windows (PowerShell 5.1 or 7)
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```

The script downloads the platform archive and `SHA256SUMS` from [GitHub Releases](https://github.com/Ynewtime/markitai/releases), verifies SHA-256, and installs for the current user without admin rights:

- **macOS / Linux:** `markitai` and `markitai-mcp` in `~/.local/bin`; notices and offline guides in `~/.local/share/markitai/current`.
- **Windows:** `markitai.exe` and `markitai-mcp.exe` plus notices/guides in `%LOCALAPPDATA%\Programs\markitai` (added to user `Path`; reopen your terminal).

| Variable / Command | Effect |
|---|---|
| `MARKITAI_VERSION=X.Y.Z` | Install a specific release |
| `MARKITAI_INSTALL_DIR=<dir>` | Custom folder (must be empty/dedicated on Windows; reused by updates) |
| `MARKITAI_INSTALL_OPTIONAL=1\|0` | Auto-answer the `doctor --fix` prompt for OCR models / headless browser |
| `markitai update` | Update a setup-script install in place |
| `curl -fsSL https://markitai.dev/setup.sh \| sh -s -- --uninstall` | Uninstall on macOS/Linux (keeps `~/.markitai`) |
| `& ([scriptblock]::Create((irm https://markitai.dev/setup.ps1))) -Uninstall` | Uninstall on Windows (keeps `~/.markitai`) |

Python users can instead run `pip install markitai` or `uv tool install markitai` (Python 3.10+; see [bindings](bindings.md#installation)). Any `uv tool`-installed 1.x is replaced automatically while keeping `~/.markitai`.

### Release archives

CLI release archives use the `markitai-cli-v<version>-...` prefix (installed commands remain `markitai` and `markitai-mcp`):

| Platform | Archive |
|---|---|
| macOS Apple silicon / Intel | `markitai-cli-v<version>-{aarch64,x86_64}-apple-darwin.tar.gz` |
| Linux x86-64 / ARM64 (glibc 2.28+) | `markitai-cli-v<version>-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| Windows x64 / ARM64 | `markitai-cli-v<version>-{x86_64,aarch64}-pc-windows-msvc.zip` |

Verify with `sha256sum -c SHA256SUMS --ignore-missing` (macOS: `grep <archive> SHA256SUMS | shasum -a 256 -c`) and optionally `gh attestation verify <archive> --repo Ynewtime/markitai`. Keep extracted files together so `markitai-mcp`, notices, and offline guides stay intact:

```sh
# macOS / Linux manual extract
mkdir -p "$HOME/.local/share/markitai/current"
tar -xzf markitai-cli-v<version>-aarch64-apple-darwin.tar.gz -C "$HOME/.local/share/markitai/current"
export PATH="$HOME/.local/share/markitai/current:$PATH"
```

```powershell
# Windows manual extract
$Install = Join-Path $env:LOCALAPPDATA "Programs\markitai"
Expand-Archive -LiteralPath .\markitai-cli-v<version>-x86_64-pc-windows-msvc.zip -DestinationPath $Install
$env:Path = "$Install;$env:Path"
```

### Rolling back to 1.x

Uninstall 2.x, then install Python markitai 1.2.0 from Git:

```sh
uv tool install "git+https://github.com/Ynewtime/markitai@v1.2.0#subdirectory=packages/markitai" --with "pymupdf4llm<2"
```

### Unsigned builds on macOS

Release binaries are not Developer ID signed or Apple-notarized (macOS desktop bundles carry only an ad hoc signature; see [Code signing policy](https://markitai.dev/guide/code-signing-policy) for build provenance and privacy details). Archives fetched via `curl` (including `setup.sh`) have no quarantine mark; browser-downloaded archives do. After verifying `SHA256SUMS`, clear quarantine on the archive before extracting (or on `$Install/markitai` afterwards):

```sh
xattr -d com.apple.quarantine markitai-cli-v<version>-aarch64-apple-darwin.tar.gz
```

### Build from source

Requires Rust 1.92+ and a native C/C++ toolchain (Xcode CLT on macOS, MSVC C++ Build Tools on Windows, build-essential on Linux):

```sh
cargo build --release --locked -p markitai-cli   # target/release/markitai
```

Use `markitai mcp` directly (source builds do not create the `markitai-mcp` symlink). For Intel macOS cross-builds: `rustup target add x86_64-apple-darwin` and pass `--target x86_64-apple-darwin`.

### Platform support

| Capability | macOS 11+ (arm64 / x86_64) | Linux (glibc 2.28+, x64 / arm64) | Windows (MSVC x64 / arm64) |
|---|---|---|---|
| Native readers, CLI, `serve`, MCP, `--resume` | Yes (x86_64 checked via Rosetta 2) | Yes (musl/Alpine unsupported) | Yes (static MSVC runtime) |
| Local OCR | Paddle default; Vision via `MARKITAI_OCR_BACKEND=vision` (fails under Rosetta) | Paddle (`doctor --fix` prepares models) | Paddle (`doctor --fix` prepares models) |
| PDF page rendering | CoreGraphics (optional portable hayro) | Built-in hayro | Built-in hayro |
| HEIF / HEIC / AVIF | System ImageIO | Built-in decoders | Built-in decoders |
| JS pages / web screenshots | Needs Chrome/Chromium | Needs Chrome/Chromium | Needs Chrome/Chromium |
| Office page images / vision OCR | Needs LibreOffice | Needs LibreOffice | Needs LibreOffice |

Run `markitai doctor` to inspect installed backends (never downloads models); `markitai doctor --fix` downloads missing Paddle models and Chrome's headless shell. See [local OCR](ocr.md) and [native CI](ci.md).

## 2. Isolate trial state (optional)

Set `MARKITAI_HOME` to separate config, caches, browser, and history from `~/.markitai` (current-directory `./markitai.json`, `.env`, and process env still apply):

```sh
export MARKITAI_HOME="$PWD/.local/try-home"
```

## 3. Convert your first document

```sh
markitai report.docx              # Markdown + frontmatter to stdout
markitai report.docx --pure       # body only, no generated frontmatter
markitai report.docx -o out/      # writes out/report.docx.md
markitai report.docx -o notes.md  # writes exact path notes.md
```

With `-o`, outputs keep the source extension (`report.docx.md`), assets go to `out/.markitai/assets/` (content-hashed), screenshots to `out/.markitai/screenshots/`, and writer-coordination metadata to `out/.markitai/ownership/`. On stdout, images are stored under `MARKITAI_HOME/assets/blobs/` and linked via `file://` URIs ([images](images.md#images-on-stdout)). Existing outputs default to `rename` (`.v2.md`); switch to `overwrite` or `skip` via `output.on_conflict`.

Recognized extensions (61, including document and spreadsheet templates):

```text
.avif .bmp .csv .doc .docm .docx .dot .dotm .dotx .eml .epub .gif .heic .heif
.htm .html .ipynb .jpeg .jpg .json .latex .markdown .md .msg .numbers .odp
.ods .odt .org .ots .ott .otp .pdf .png .pot .potm .potx .pps .ppsm .ppsx
.ppt .pptm .pptx .rst .rtf .svg .tex .tif .tiff .tsv .txt .webp .xhtml .xls
.xlsb .xlsm .xlsx .xlt .xltm .xltx .xml
```

Fidelity and known limits are in [formats](formats.md).

## 4. Convert a folder or URL list

```sh
markitai ./documents -o out/ --dry-run         # preview targets and skips
markitai ./documents -o out/ -g '**/*.pdf' -j 4
markitai ./documents -o out/ -g '!drafts/**'   # quote globs; "!" excludes
markitai links.urls -o out/                    # one "URL [output-name]" per line
markitai ./documents -o out/ --resume          # resume an interrupted batch
```

Batches write JSON reports to `out/.markitai/reports/` and exit `10` if any item fails ([CLI](cli.md), [state & reports](state-storage.md#run-reports)). `--resume` preserves compatible completed work; use a new output directory without `--resume` when changing models, prompts, or profiles.

## 5. Web pages

```sh
markitai https://example.com/article -o out/
markitai https://example.com/app -s playwright -o out/   # local Chrome/Chromium
markitai https://example.com/article --screenshot -o out/
```

`auto` fetches statically first and switches to local Chrome/Chromium when JavaScript is needed; downloaded PDFs go to the PDF reader. Remote strategies (`-s defuddle|jina|cloudflare`) send URLs to third-party services; `--no-remote-fetch` / `MARKITAI_NO_REMOTE_FETCH=1` blocks those services (not direct URL fetches, browsers, or LLMs). For offline use, pass local files with `-b native --no-llm` after preparing OCR models. See [URL fetching](fetch.md).

## 6. Images, scans and page images

```sh
markitai scan.png --ocr                  # local OCR (prepare Paddle models first)
markitai scanned.pdf --ocr -o out/       # OCR pages lacking usable text
markitai slides.pdf --screenshot -o out/ # render one JPEG per page
```

A standalone image without `--ocr` or `--llm` is skipped (`skip_reason: "image_only"`, exit `0`). See [local OCR](ocr.md) and [PDF](pdf.md).

## 7. Enhance with a language model

LLM enhancement is off by default:

```sh
export OPENAI_API_KEY=...          # or ANTHROPIC/GEMINI/DEEPSEEK/OPENROUTER_API_KEY
markitai init --yes                # writes detected model; LLM stays off, never saves raw keys
markitai doctor                    # verifies credentials without sending requests
markitai report.pdf --llm -o out/  # writes out/report.pdf.llm.md
```

Keys may live in process env, `./.env` (sandboxed: cannot set paths/endpoints/proxies; see [configuration](configuration.md)), or `MARKITAI_HOME/.env`. Add `--keep-base` to keep `report.pdf.md`, `--alt`/`--desc` for image captions. Costs are calculated for models in the [price catalog](pricing.md); see [LLM](llm.md) and [subscriptions](subscriptions.md).

## 8. Browser workspace and REST API

```sh
markitai serve                     # http://127.0.0.1:3600 (opens browser with #token=)
markitai serve --port 3700 --no-open
curl -H "Authorization: Bearer $MARKITAI_SERVE_TOKEN" \
  -F files=@note.txt -F 'options={}' http://127.0.0.1:3600/api/jobs
```

API calls require the startup token even on localhost unless `--no-auth` is passed. See [REST service](serve.md) and [browser workbench](web-ui.md).

## 9. Use from an AI assistant (MCP)

`markitai mcp` (or `markitai-mcp`) serves `convert_document`, `convert_url`, `batch_convert`, and `job_status` over stdio:

```json
{
  "mcpServers": {
    "markitai": {
      "command": "/absolute/path/to/markitai",
      "args": ["mcp"],
      "env": {"MARKITAI_HOME": "/absolute/path/to/separate-state"}
    }
  }
}
```

Document paths must be absolute (`~` is expanded). See [MCP](mcp.md) and the [standalone Agent guide](../llms-full.txt).

## 10. Next steps

- [CLI](cli.md) · [Configuration](configuration.md) · [Troubleshooting](troubleshooting.md) · [Documentation index](index.md)
- CLI archives bundle `README.md`, `llms.txt`, `llms-full.txt`, `docs/index.md`, `docs/quickstart.md`, `docs/cli.md`, and `docs/mcp.md` for offline reading; other topic links require the repository checkout.
