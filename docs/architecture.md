---
website: false
---

# Architecture

All interfaces call one native Rust core (`markitai-core`):

```text
markitai CLI / serve / mcp ──┐
Node N-API addon ────────────┼── markitai-core ── native parsers / HTTP / OCR / PDF raster
Python PyO3 extension ───────┤
Go cgo ── stable C ABI ──────┘
```

- **Ownership:** `markitai-core` owns config, format parsing, output shaping, fetch policy, caching, and LLM routing. Adapters translate language types/errors only; credentials never enter metadata or logs.
- **Native media:** PDF renders in process via CoreGraphics (macOS) or `hayro` (Windows/Linux; [PDF rendering](pdf-rendering.md)). Local OCR runs in-process Paddle by default, or macOS Vision via the restartable `markitai-vision-reader` helper ([local OCR](ocr.md)). Optional Chromium (CDP) and LibreOffice run as isolated external processes.
- **Build profiles:** `release` optimizes workspace + conversion hot paths for speed and remaining deps for size; `dist` optimizes all crates for size. Both enable LTO and symbol stripping.
