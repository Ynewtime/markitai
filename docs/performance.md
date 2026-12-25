# Conversion performance

## What keeps a run fast

- **One native program**: no interpreter to start and no worker processes; readers, OCR and the browser driver run inside markitai (Chrome, when a page needs it, runs beside it).
- **URLs run local-first**: most articles finish in the static strategy, without a browser; X posts read from X's static page in a second or two ([Fetch Policy](./fetch-policy.md)). For quantitative latency, throughput, cold-start, and memory benchmarks across extractors, see [HTML](./html-benchmarks.md#latency-and-memory), [PDF](./pdf-benchmarks.md#stratum-4-hero), [Office](./office-benchmarks.md#latency-and-memory), [Images & Local OCR](./ocr-benchmarks.md#hero-startup-footprint), and [Other Formats](./format-benchmarks.md#at-a-glance).
- **Three separate limits**, so slow model calls never starve file conversion:

| Limit | Default | Set with |
|-------|---------|----------|
| Files converted at once | 10 | `-j`, `batch.concurrency` |
| URLs converted at once | 5 | `--url-concurrency`, `batch.url_concurrency` |
| LLM requests in flight | 10 | `--llm-concurrency`, `llm.concurrency` |

- **Repeat conversions** can reuse local extraction results in `conversion_cache.db`, model answers and image analyses in `cache.db`, and pages in `fetch_cache.db`. [Learned browser domains](./fetch-policy.md#spa-learning) skip the static attempt.

```mermaid
flowchart LR
  P["Scanned PDF"] --> R[Render page n+1] --> O["OCR several pages at once,<br/>one thread pool"] --> M[Markdown in page order]
```

| Work | How it runs |
|------|-------------|
| PDF parsing | Files of 256 KiB or more on one thread per core; smaller ones on one thread |
| Local OCR | One thread pool the size of the usable cores (`MARKITAI_OCR_THREADS` sets it); a scan's pages are recognised two to four at a time while the next one renders |
| OCR memory | At most two pages in text detection (the memory-heavy step) at once |
| First OCR | Loads the models once; `markitai serve` loads them at start when they are installed, so its first job does not wait |
| macOS Vision | Its first use compiles the system models (about 20 s) |

The OCR engine gives the same text on one thread or many.

## Understanding a slow run

```mermaid
flowchart TD
  S[Slow run] --> V["Run it with -v or --json"]
  V --> Q{"Where does the time go?"}
  Q -->|"a URL"| F["fetch_strategy: tune with a domain profile or -s"]
  Q -->|"a document"| M["Time it alone: --preset minimal --no-remote-fetch"]
  Q -->|"OCR"| T["MARKITAI_OCR_TRACE=1: per-page timings on stderr"]
```

- `--json` reports each item's `duration_s` and the `fetch_strategy` that won; the Markdown's frontmatter names the strategy too.
- The first `--ocr` downloads its models and the first browser page starts Chrome: time the second run.
- `--no-cache` skips local conversion caching, refreshes eligible answers and pages, and asks Jina to bypass its cache. defuddle.md may still return a reading up to five minutes old.
- Judge your real workflow with your usual enhancement and OCR options on.
