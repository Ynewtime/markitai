---
pageClass: compact-tables
---

# HTML Extraction Benchmarks

Markitai converts saved HTML into Markdown natively in Rust without a browser, LLM, or Python/Node runtime. It favors retaining full articles, endings, code blocks, and math even when some surrounding navigation or related-link clutter remains.

> Warm `extract_html` library calls (`Darwin arm64`, single thread, 3 interleaved rounds) include metadata packaging and exclude network fetches, browser capture, and CLI startup.

## Key takeaways {#key-takeaways}

- **Highest content retention on WebMainBench (`n=545`):** Markitai keeps **96.3%** of reference text and `95.1%` near article endings, with only `2.4%` low-coverage pages (vs. `9.5%–13.8%` for peers).
- **Sub-millisecond to `1 ms` warm speed with top technical fidelity:** Median latency is **1.00 ms/page** (`90.2 MiB/s`, `87.2 MiB` RSS) alongside top code (`0.873`) and math (`0.820`) similarity on WebMainBench.
- **Clear clutter trade-off on news and blogs:** Markitai trails aggressive cleaners on AEB precision (**0.820** vs. `0.902–0.904` for Trafilatura, Readability, and `dom-smoothie`) and WCXB boilerplate exclusion (`0.858` vs. `0.923–0.924`).

## At a glance {#at-a-glance}

<BenchmarkChart id="html-frontier" />

<a id="technical-content"></a><a id="webmainbench-545"></a>

### Content retention {#body-coverage}

| Tool | Text kept ↑ | End kept ↑ | Precision ↑ | Code ↑ | Math ↑ |
|---|---:|---:|---:|---:|---:|
| **Markitai** | **96.3%** | **95.1%** | 79.4% | **0.873** | **0.820** |
| Defuddle | 88.5% | 87.4% | 81.1% | 0.789 | 0.758 |
| `dom-smoothie` | 88.1% | 86.9% | 86.0% | 0.317 | 0.426 |
| Readability | 87.7% | 86.7% | **86.2%** | 0.295 | 0.524 |
| `rs-trafilatura` | 89.0% | 87.7% | 79.4% | 0.688 | 0.512 |
| Trafilatura | 89.7% | 87.7% | **86.2%** | 0.355 | 0.692 |
| Webxtract | 86.8% | 84.9% | 84.9% | 0.811 | 0.719 |

Independent WebMainBench denominators: body `545`, endings `544`, code `91`, math `131` (showing default `readability-stock-linkedom` and Python `trafilatura-py`; custom Turndown rules lift `readability-tuned-linkedom` code to `0.814`). Markitai also leads WebMainBench table text/layout similarity (`0.466` / `0.402`, `n=81`), though complex HTML tables still warrant review.

<a id="all-latency-and-memory"></a>

### Speed and memory {#latency-and-memory}

| Tool | Median ms ↓ | p95 ms ↓ | MiB/s ↑ | Peak RSS MiB ↓ |
|---|---:|---:|---:|---:|
| **Markitai** | **1.00** | **4.08** | **90.2** | 87.2 |
| Defuddle | 30.48 | 132.23 | 3.0 | 830.2 |
| `dom-smoothie` | 1.16 | 5.13 | 76.1 | **74.3** |
| Readability | 6.06 | 36.89 | 10.6 | 894.5 |
| `rs-trafilatura` | 6.18 | 27.29 | 13.3 | 316.4 |
| Trafilatura | 10.45 | 48.46 | 7.7 | 295.0 |
| Webxtract | 2.22 | 8.90 | 40.9 | 376.3 |

Measured on WebMainBench (`n=545`; Defuddle timed `544/545` due to one extraction error). On WCXB (`n=511`), Markitai runs at `1.09 ms` p50 (`62.3 MiB/s`, `20.8 MiB` RSS). For CLI concurrency, caching, and browser fallback, see [Conversion performance](./performance.md).

<a id="metadata"></a>

### Changes since baseline {#before-vs-after}

<BenchmarkChart id="html-meta-delta" />

Versus in-session paired `v2.12.0` (`4e8ea104`), `v2.13.0` (`558ca3cf`) matches byte-for-byte across all `1,672` pages (`0` markdown and `0` metadata diffs) with combined 5-primary-corpus wall time `2,041.0 → 2,035.3 ms` (`0.997×`). Versus cross-session historical `v2.11.0` (`afa7a161`‡), WCXB metadata rose `+17.0` to `+27.2pp`, WebMainBench language rose `0.0% → 66.1%`, and primary-corpus errors fell `6 → 4` with zero lost headings or code/table/formula blocks; trade-offs remain `0.0% → 0.8%` strict uncredited-author emissions (`2/256` consensus-filtered; `2.1%`, `6/291` HTML-meta-only, vs. `9.0%–16.8%` / `14.1%–25.8%` for peers).

## Which tool? {#which-tool}

| If you need | Consider |
|---|---|
| Long articles, code, and math | **Markitai** |
| Cleaner news and blog text | Trafilatura or Readability |
| Lower Rust worker RSS | `dom-smoothie` |
| Higher WCXB metadata exact match | Webxtract, with more false authors |

<a id="primary-benchmarks"></a><a id="wcxb-test"></a><a id="additional-suites"></a><a id="defuddle-250"></a><a id="readability-130"></a><a id="aeb-181"></a><a id="modern-diag"></a>

## Methodology {#methodology}

<details>
<summary>Measurement protocol, fairness and dataset caveats</summary>

- **Execution.** Warm persistent library workers (`default-features=false`), single thread, 3 interleaved rounds, warmup `30`, seed `42`, `30.0 s` deadline, `TZ=UTC`, isolated `HOME`/`MARKITAI_HOME`, `Darwin arm64`, `rustc 1.100.1`, Node `v26.15.1`, Python `3.13.18`. Persistent workers omit process startup, favoring Node and Python peers over single-shot CLI runs.
- **Configurations.** Rust: `markitai` (`558ca3cf`, paired `v2.12.0` `4e8ea104`; cross-session `v2.11.0` `afa7a161`‡), `dom_smoothie 0.20.0` + `htmd 0.8.1` (`0` fallbacks), `rs-trafilatura 0.2.2` (`include_comments=false`, plain-text fallbacks `14/14/4/3/3/0` across WMB/WCXB/Defuddle/Readability/AEB/`modern_diag`). Node ESM: `webxtract 0.0.6` (`69222b91`), `defuddle 0.19.13` + `linkedom 0.18.15`, `@mozilla/readability 0.6.0` + `turndown 7.2.5` + `gfm 1.0.2` (`stock-linkedom`, `stock-jsdom 26.1.0`, `tuned-linkedom` with `keepClasses` and custom code/table rules). Python: `trafilatura 2.4.0` (`include_comments=True`).
- **Scoring.** CJK-aware NFKC 3-token multiset precision/recall/F1; ending recall covers the final 20% (`>=15` GT tokens); errors score `0.0`; failed timings are excluded from latency. Code and formula use banded Levenshtein similarity; `Tbl-Cell`/`Tbl-Struct` measure cell-token F1 and `(row, col)` layout alignment.
- **Independent reference.** WebMainBench (`545` pages, Apache-2.0 annotations) uses human/LLM-curated Markdown independent of every tested extractor.
- **WCXB exposure.** Post-`v2.11.0` Markitai development inspected `wcxb_test` failure clusters, so `558ca3cf` and `v2.12.0` results are development-exposed (the `v2.11.0` baseline predates inspection). WCXB (`CC-BY-4.0`) shares an author with `rs-trafilatura`, and `504/511` references carry `rs-trafilatura-draft` markers.
- **Empty references.** Six shell pages are excluded from the `505`-page WCXB body macro: Markitai returned `1/6` clean abstention, `3/6` errors (`0` credit), and `2/6` non-empty outputs (vs. `3/6` clean for `defuddle`, `2/6` for `trafilatura-py`/`webxtract`/`readability-*`, `0/6` for `rs-trafilatura`/`dom-smoothie`).
- **Clutter.** Markitai trails the strongest independent peers on AEB precision (`0.820` vs. `0.902–0.904`) and WCXB unwanted-snippet exclusion (`0.858` vs. `0.923–0.924`).
- **False authors.** Of `323` null-author WCXB pages, `67` have explicit HTML author metadata (`32`) or `>=3`-tool-family consensus (`66`), leaving `256` strict-uncredited pages (`0.0% → 0.8%`, `2/256` for Markitai vs. `9.0%–16.8%` peers). HTML-meta-only filtering (`n=291`) gives `2.1%` (`6/291`) vs. `14.1%–25.8%` peers.
- **Defuddle.** `defuddle_250` uses Defuddle-generated references (exclude Defuddle from independent ranking); Webxtract iterated on these fixtures during development. Markitai S3-F1 rose `0.942 → 0.948`, code `0.905 → 0.954`, formula `0.843 → 0.899`.
- **Readability.** `readability_130` uses Readability-generated references; `dom-smoothie` is a Readability port, and Webxtract v10.4 training includes `71/130` pages. Markitai S3-F1 `0.893 → 0.896`, lang `0.0% → 95.9%`.
- **AEB.** `aeb_181` has `181/181` Webxtract v10.4 training overlap; Markitai S3-F1 `0.874 → 0.887` (`S3-R 0.988`).
- **Diagnostic slice.** `modern_diag` reuses `50` primary-corpus pages plus `5` synthetic challenge pages (quality `n=50`, timing `n=55`, thin output `5/5` across all tools); never count it as an independent sixth corpus.
- **Regressions.** Versus paired `v2.12.0` (`4e8ea104`), all `1,672` pages have `0` quality/metadata diffs and `0` new errors; marginal p50 shifts on `readability_130` (`1.01 → 1.05 ms`, matched `+0.009 ms`, within `±0.06 ms` round spread) and `modern_diag` (`1.05 → 1.16 ms`, matched `+0.024 ms`, within `±0.20 ms` round spread) stay within run-to-run noise while WCXB improved `-0.031 ms` matched median. Versus cross-session `v2.11.0` (`afa7a161`‡), the prior 2 per-page recall drops `>=5pp` (`webmainbench_545` `3d05a75c` formula `-0.095` and `readability_130` `social-buttons` `-0.194`) are unchanged.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>CI gates, dataset revisions and SHA-256 provenance</summary>

Run the three in-repository CI suites (see [HTML regression gates](./html.md#html-regression-gates)):

```sh
cargo test -p markitai-core --locked html_turndown_conformance
cargo test -p markitai-core --locked html_structural_gate
cargo test -p markitai-core --release --locked html_perf_stress
```

| Corpus | Upstream source | Revision | Normalized SHA-256 prefix |
|---|---|---|---|
| `webmainbench_545` | `huggingface.co/datasets/opendatalab/WebMainBench` | `5da0972e9b58` | `e82c1a9e35a89357` |
| `wcxb_test` | `github.com/Murrough-Foley/web-content-extraction-benchmark` | `c039d5ee9f5a` | `5caa5c5cbf6f6222` |
| `defuddle_250` | `github.com/kepano/defuddle` (`tests/fixtures/`) | `aabdc3156a69` | `8f825697b7509f99` |
| `readability_130` | `github.com/mozilla/readability` (`test/test-pages/`) | `ab4027a8b376` | `c5a579c71108e85a` |
| `aeb_181` | `github.com/scrapinghub/article-extraction-benchmark` | `4a3bc979f76c` | `c70dfd16c3bd6b1f` |

```text
markitai_after_commit:  558ca3cf6934e6b080ac0034694d31bdd97cd916
markitai_before_commit: 4e8ea104f01350c7a6bb4c23b87a9f9ab6a357e5
markitai_after_driver:  883d0614724c5281515d4125f3ca11bae5163bd0c40b071b05813809275cde8f
markitai_before_driver: ada8608372732f69e6ea9c604854f058f8976969ab35d675b68bd0f4a0a9cdb8
cargo_lock_sha256:      d8c6f1c682514281aefaf9892de921af182b8c201db201cd393cec59ab1ebacb
scorer_sha256:          36b08d406cfac5bf9b1ca1d14c7df6836d4f68ff56bc3b3bc2c1eb95bff8efac
corpus_manifest_sha256: 265b9060e47a8ca0a47b1fc29039ae635020ba9fe3e420a5dacb0c2e029c661a
```

</details>
