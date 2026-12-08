# Markitai documentation

Markitai 2.0 converts documents, web pages, and images to Markdown from one native Rust core (`markitai` / `mkai`, `markitai serve`, `markitai mcp`, and Python/Node.js/Go bindings). For bilingual end-user guides see [markitai.dev](https://markitai.dev/) ([中文文档](https://markitai.dev/zh/)); for release history see [CHANGELOG.md](../CHANGELOG.md).

> **Offline CLI archives** bundle `README.md`, `llms.txt`, `llms-full.txt`, this index, `quickstart.md`, `cli.md`, and `mcp.md`. Other topic links require the repository checkout.

## Start here

- [Quick start](quickstart.md): install (setup scripts, archives, pip/uv, source), [unsigned macOS builds](quickstart.md#unsigned-builds-on-macos), [platform support](quickstart.md#platform-support), first 10 tasks.
- [CLI](cli.md) · [Configuration](configuration.md) · [Troubleshooting](troubleshooting.md) · [Compatibility (1.2 → 2.0)](compatibility.md)
- [Agent index](../llms.txt) · [Standalone Agent guide](../llms-full.txt) · [Language bindings](bindings.md)

## Common tasks

| Task | Command | Guide |
|---|---|---|
| Convert to stdout / folder | `markitai report.docx [-o out/]` | [Quick start](quickstart.md#3-convert-your-first-document), [Output](output.md) |
| Batch folder / resume | `markitai ./docs -o out/ [-g '**/*.pdf'] [--resume]` | [CLI](cli.md), [State & reports](state-storage.md) |
| Convert / render URL | `markitai https://example.com [-s playwright] -o out/` | [URL fetching](fetch.md) |
| OCR scan / page images | `markitai scan.pdf --ocr [--screenshot] -o out/` | [Local OCR](ocr.md), [PDF](pdf.md), [Rendering](pdf-rendering.md) |
| Enhance with LLM / captions | `markitai report.pdf --llm [--alt --desc] -o out/` | [LLM](llm.md), [Pricing](pricing.md), [Images](images.md) |
| RAG / Obsidian / JSON output | `markitai report.docx --profile rag` / `-f json` / `--json` | [Output](output.md), [JSON output](json-output.md) |
| Browser workspace / MCP | `markitai serve` / `markitai mcp` | [REST service](serve.md), [Workbench](web-ui.md), [MCP](mcp.md) |
| Diagnose / inspect cache | `markitai doctor` / `markitai cache stats` | [Troubleshooting](troubleshooting.md), [Cache](cache.md) |

## Formats, fetching and models

- **Formats:** [Formats & readers](formats.md) (Office, EPUB, CSV, IPYNB, EML/MSG, RST/Org/TeX) · [Numbers](numbers.md) · [HTML & CSS](html.md) · [Images & enrichment](images.md)
- **PDF & OCR:** [PDF layout & page OCR](pdf.md) · [PDF & Office page rendering](pdf-rendering.md) · [Local OCR](ocr.md)
- **Web & LLM:** [URL & browser fetching](fetch.md) · [LLM & Provider Batch](llm.md) · [Pricing](pricing.md) · [Subscriptions](subscriptions.md) · [ChatGPT (Codex)](subscription-chatgpt.md) · [Cache](cache.md)

## Output, services and bindings

- **Output & state:** [Output assembly & ownership](output.md) · [JSON output](json-output.md) · [Recovery state, reports & history](state-storage.md)
- **Services:** [REST service](serve.md) · [Browser workbench](web-ui.md) · [Service settings](service-settings.md) · [Provider management](provider-management.md) · [Markitai Web desktop](desktop-web.md)
- **Integrations:** [MCP server](mcp.md) · [Python, Node.js, Go & C ABI bindings](bindings.md)

## Maintainers and contributors

- [Architecture](architecture.md) · [Development](development.md) · [Versioning](versioning.md) · [Native CI & releases](ci.md) · [Validation](validation/README.md)
- **ADRs:** [0001 Native core](decisions/0001-native-core.md) · [0002 LLM cache](decisions/0002-persistent-llm-cache.md) · [0003 Fetch cache](decisions/0003-persistent-fetch-cache.md) · [0004 Run persistence](decisions/0004-run-persistence.md)
