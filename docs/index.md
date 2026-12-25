---
website: false
---

# Markitai documentation

Markitai 2.0 converts documents, web pages, and images to Markdown from one native Rust core (`markitai`, `markitai serve`, `markitai mcp`, and Python/Node.js/Go bindings). Every guide lives once here in `docs/`: public user guides build the bilingual site at [markitai.dev](https://markitai.dev/) ([中文文档](https://markitai.dev/zh/), sources under [`docs/zh/`](zh/)), while internal/engineering docs carry `website: false` in their frontmatter so they stay hidden from the website and visible only in the repository. For release history see [CHANGELOG.md](../CHANGELOG.md).

> **Offline CLI archives** bundle `README.md`, `llms.txt`, `llms-full.txt`, this index, `getting-started.md`, `cli.md`, and `mcp.md`. Other topic links require the repository checkout.

## Start here (published on markitai.dev)

- [Getting Started](getting-started.md): install (setup scripts, archives, pip/uv, source), [platform notes & unsigned builds](getting-started.md#platform-notes), first conversions, supported formats.
- [CLI Reference](cli.md) · [Configuration](configuration.md) · [Upgrading from 1.x](upgrading.md) · [Why Markitai](comparison.md) · [Performance](performance.md)
- **Benchmarks:** [HTML](html-benchmarks.md) · [PDF](pdf-benchmarks.md) · [Office](office-benchmarks.md) · [Images & Local OCR](ocr-benchmarks.md) · [Other Formats](format-benchmarks.md)
- [Web Workspace](serve.md) · [Workspace Reference](serve-reference.md) · [MCP Server](mcp.md) · [Output Profiles](output-profiles.md) · [Python API](python-api.md)
- [Fetch Policy](fetch-policy.md) · [Subscriptions](subscriptions.md) · [Pricing](pricing.md) · [Code signing policy](code-signing-policy.md)
- [Agent index](../llms.txt) · [Standalone Agent guide](../llms-full.txt)

## Common tasks

| Task | Command | Guide |
|---|---|---|
| Convert to stdout / folder | `markitai report.docx [-o out/]` | [Getting Started](getting-started.md#your-first-conversion), [Output internals](output.md) |
| Batch folder / resume | `markitai ./docs -o out/ [-g '**/*.pdf'] [--resume]` | [CLI](cli.md), [State & reports](state-storage.md) |
| Convert / render URL | `markitai https://example.com [-s playwright] -o out/` | [Fetch Policy](fetch-policy.md) |
| OCR scan / page images | `markitai scan.pdf --ocr [--screenshot] -o out/` | [Local OCR](ocr.md), [PDF](pdf.md), [Rendering](pdf-rendering.md) |
| Enhance with LLM / captions | `markitai report.pdf --llm [--alt --desc] -o out/` | [LLM](llm.md), [Pricing](pricing.md), [Images](images.md) |
| RAG / Obsidian / JSON output | `markitai report.docx --profile rag` / `-f json` / `--json` | [Output Profiles](output-profiles.md), [JSON output](json-output.md) |
| Browser workspace / MCP | `markitai serve` / `markitai mcp` | [Web Workspace](serve.md), [Workspace Reference](serve-reference.md), [MCP](mcp.md) |
| Diagnose / inspect cache | `markitai doctor` / `markitai cache stats` | [Troubleshooting](troubleshooting.md), [Cache](cache.md) |

## Deep technical & internal references (`website: false`)

- **Formats & readers:** [Formats & readers](formats.md) (Office, EPUB, CSV, IPYNB, EML/MSG, RST/Org/TeX) · [Numbers](numbers.md) · [HTML & CSS](html.md) · [Images & enrichment](images.md)
- **PDF & OCR:** [PDF layout & page OCR](pdf.md) · [PDF & Office page rendering](pdf-rendering.md) · [Local OCR](ocr.md)
- **LLM, cache & troubleshooting:** [LLM & Provider Batch](llm.md) · [Cache](cache.md) · [Troubleshooting](troubleshooting.md)
- **Output, state & bindings:** [Output assembly & ownership](output.md) · [JSON output](json-output.md) · [Recovery state, reports & history](state-storage.md) · [Native language bindings](bindings.md)
- **Workbench & desktop internals:** [Browser workbench internals](web-ui.md) · [Service settings internals](service-settings.md) · [Provider discovery & probes](provider-management.md) · [Markitai desktop](desktop-web.md)

## Maintainers and contributors (`website: false`)

- [Architecture](architecture.md) · [Development](development.md) · [Versioning](versioning.md) · [Native CI & releases](ci.md) · [Validation](validation/README.md)
- **ADRs:** [0001 Native core](decisions/0001-native-core.md) · [0002 LLM cache](decisions/0002-persistent-llm-cache.md) · [0003 Fetch cache](decisions/0003-persistent-fetch-cache.md) · [0004 Run persistence](decisions/0004-run-persistence.md)
