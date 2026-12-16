# Markitai

Markitai 2.0 converts documents, web pages, and images to Markdown from one native Rust core: the `markitai` CLI, a local REST/browser workbench (`markitai serve`), a stdio MCP server (`markitai mcp`), and in-process Python, Node.js, and Go bindings. The CLI needs no Python, Node.js, or Go runtime. See [CHANGELOG.md](CHANGELOG.md) and [compatibility contracts](docs/compatibility.md).

## Install

```sh
# macOS and Linux
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```

Setup scripts download and SHA-256 verify the platform CLI archive (`markitai-cli-v<version>-...`) from [GitHub Releases](https://github.com/Ynewtime/markitai/releases) for macOS 11+ (Apple silicon, Intel), Linux glibc 2.28+ (x86-64, ARM64), and Windows (x64, ARM64), installing `markitai` and `markitai-mcp` without admin rights. Python users can also install six-platform wheels via `pip install markitai` or `uv tool install markitai` (Python 3.10+).

See [installation steps](docs/quickstart.md#1-install) (manual archives, uninstall, 1.x rollback), [platform support](docs/quickstart.md#platform-support), [unsigned macOS builds](docs/quickstart.md#unsigned-builds-on-macos), and [language bindings](docs/bindings.md#installation).

## Quick start

```sh
markitai report.docx -o out/                  # writes out/report.docx.md
markitai ./documents -o out/                  # recursive folder + batch report
markitai scan.png --ocr -o out/               # local OCR (prepare Paddle models with doctor --fix)
markitai report.docx -o out/ --json           # structured JSON result envelope
markitai doctor                               # inspect optional components
markitai serve                                # browser workspace on 127.0.0.1:3600
markitai --help                               # commands, options and examples
```

Set `MARKITAI_HOME="$PWD/.local/try-home"` to isolate trial state. Local document conversion needs no model connection (use `--no-llm -b native` to bypass configured LLMs; URL inputs still access the network even with `--no-remote-fetch`). Local OCR defaults to portable Paddle (`MARKITAI_OCR_BACKEND=vision` on macOS); JavaScript pages need Chrome/Chromium; Office page images need LibreOffice; `--llm` uses configured API keys or subscription CLIs.

## Documentation

- **Website (EN & 中文):** [markitai.dev](https://markitai.dev/) · [中文文档](https://markitai.dev/zh/)
- **Offline CLI archive guides:** [Quick start](docs/quickstart.md) · [CLI](docs/cli.md) · [MCP](docs/mcp.md) · [Agent index](llms.txt) · [Standalone Agent guide](llms-full.txt)
- **Full repository reference:** [Documentation index](docs/index.md)

## Build provenance and privacy

Release binaries and desktop installers currently carry no Windows Authenticode or Apple Developer ID signature and are not Apple-notarized (macOS desktop bundles are ad hoc signed only). Every release publishes `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations) built on GitHub-hosted Actions runners from tagged commits on `main`.

- **Privacy policy:** This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it. See the [Code signing policy](https://markitai.dev/guide/code-signing-policy) ([repository copy](docs/code-signing-policy.md)) for verification, maintainer roles, and network behavior details.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
