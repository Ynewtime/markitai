---
pageClass: compact-tables
---

# PDF Extraction Benchmarks

Markitai separates fast CPU extraction for digital-native PDFs from optional local OCR (`qppocr` or macOS Vision) for scanned pages inside a single Rust binary. Pure-CPU execution delivers high throughput and strong table/heading recovery, while GPU neural layout stacks can achieve higher layout accuracy at larger disk and latency cost.

> Tier A measures CPU extraction without neural weights across `1,703` unique PDFs (`2,484` pages, `Darwin arm64`). Tier B covers neural layout and local OCR, with execution devices and matched subsets identified below.

## Key takeaways {#key-takeaways}

- **Strongest CPU accuracy across digital suites:** `markitai-native` scores **0.870** on `OpenDataLoader-200` (`0.820` TEDS, `0.874` DP Tab-F1) and **38.3%** overall (`39.4%` digital) on full `olmOCR-1403`, ahead of `pymupdf4llm` (`0.863`, `36.6%`) at `15.3×–18.5×` higher mean speed.
- **High multi-page throughput:** On `READoc-100` (`881` pages), `markitai-native` sustains **377.4 pages/s** (`1.29 ms/pg` p50), running `32.9×` faster than `pymupdf4llm` and `13.7×` faster than `docling-mps` on matched `READoc-20` (`138` pages).
- **Neural layout and scanned-math limits:** Tier B GPU `docling-mps` leads layout accuracy (`0.887` ODL-200, `59.4%` matched Digital-200, `25.5%` `old_scans`), and all plain-text OCR engines score **0/458** on `old_scans_math`.

## At a glance {#at-a-glance}

<a id="stratum-1-full"></a>

### Digital tables and headings {#stratum-1-hero}

<BenchmarkChart id="pdf-odl-frontier" />

`OpenDataLoader-200` and `Upstage DP-Bench` share `200` byte-identical PDFs with distinct reference annotations; `docling-mps` uses a `1.32 GiB` GPU neural stack with `5.92 s` cold startup.

| Tool | Tier/device | TEDS ↑ | MHS ↑ | DP Tab-F1 ↑ | Peak RSS MiB ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-native`** | Tier A · CPU NEON | 0.820 | 0.783 | 0.874 | 337 |
| `pdf-inspector-stock` | Tier A · CPU NEON | 0.800 | 0.777 | 0.864 | **174** |
| `pymupdf4llm` | Tier A · CPU | 0.773 | 0.779 | 0.857 | 796 |
| **`markitai-ocr-paddle`** | Tier B · Metal GPU | 0.840 | 0.770 | 0.864 | 956 |
| `docling-mps` | Tier B · MPS GPU | **0.884** | **0.834** | **0.897** | 1,279 |

<a id="stratum-2-full"></a>

### Multi-page throughput {#stratum-2-hero}

<BenchmarkChart id="pdf-readoc-speed" />

`READoc-100` covers `100` documents (`881` pages); only `1` ground-truth document is eligible for TEDS (`n=1`, `markitai-native` `0.227`). The `13.7×` `docling-mps` comparison uses only matched `READoc-20` (`138` pages: `0.0047` vs. `0.0642 s/pg`).

<a id="stratum-3-full"></a>

### Full and matched accuracy {#stratum-3-hero}

<BenchmarkChart id="pdf-olmocr-cpu" />

Full CPU evaluation covers `1,403` PDFs (`8,413` assertions); the `51.9×` `docling-mps` comparison uses matched `Digital-200` (`40 × 5`, `0.0066` vs. `0.3402 s/pg`). Digital `arxiv_math` is `0.0%` for every extractor except `liteparse` (`64.4%` full / `60.4%` Digital-200).

<a id="stratum-4-full"></a>

### Scans, startup and footprint {#stratum-4-hero}

| Engine | Device | Pass (526) ↑ | Cold ms ↓ | 98p s/pg ↓ | 134p s/pg ↓ | Disk MiB ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | Metal GPU | 113 (21.5%) | **329** | **0.343** | **0.275** | 42.2 + 43.1 |
| **`markitai-ocr-paddle`** | NEON CPU | 113 (21.5%) | 532 | 0.956 | 0.780 | 42.2 + 43.1 |
| **`markitai-ocr-vision`** | Vision ANE/GPU helper | 113 (21.5%) | 25,325\* | 0.724 | 0.608 | **42.2 + 0** |
| `docling-mps-ocr` | MPS + RapidOCR CPU | **134 (25.5%)** | 4,932 | 2.081 | 1.815 | 849.3 + 505.5 |

\*True fresh-CDHash Vision E5RT compile (`cached` cold `562 ms`). Full-run RSS: `3,375` (Metal), `3,244` (CPU), `2,482†` (Vision coordinator), and `7,379 MiB` (`docling-mps-ocr`). Digital cold 1st doc (`01030000000001.pdf`): `markitai-native` `19.0 ms` (`42.2 MiB`) vs. `pymupdf4llm` `477.2 ms` (`190.1 MiB`) and `docling-mps` `5,920 ms` (`1,354.7 MiB`); disk uses `MiB = 1,048,576 B` excluding base Python/Node runtimes.

On `old_scans` (`98`p) and combined scans (`134`p), Markitai OCR runs `2.2×–6.1×` and `2.3×–6.6×` faster than `docling-mps-ocr` (`2.9×–6.1×` and `3.0×–6.6×` on Vision/Metal), while standalone print OCR hits a `~12–22%` cursive ceiling and scores `0/458` on `old_scans_math`; use `--ocr --llm` for cursive manuscripts and scanned equations. See [Images & Local OCR Benchmarks](./ocr-benchmarks.md) and [Conversion performance](./performance.md).

<a id="before-vs-after"></a>

Versus baseline `84fdad67`, `markitai-native` raised ODL Overall `0.850 → 0.870`, TEDS `0.744 → 0.820`, DP Tab-F1 `0.835 → 0.874`, `olmOCR-1403` `36.2% → 38.3%` (`headers_footers` `+8.9pp`), and `READoc` BoW-F1 `0.860 → 0.906`, while reducing ODL `pdf_sanitize` warnings `37 → 3`, forced hidden-text OCR pages `15 → 0`, and `.jpg.jpg` paths `46 → 0`.

## Which tool? {#which-tool}

| If you need | Consider |
|---|---|
| High-throughput digital PDF extraction | **Markitai native** |
| Offline OCR for mixed PDFs | **Markitai Paddle or Vision** |
| Neural layout and table accuracy | `docling-mps` |
| Multi-page reading order | `kreuzberg` |

<a id="full-results"></a>

## Methodology {#methodology}

<details>
<summary>Measurement protocol, fairness and dataset caveats</summary>

- **Execution.** Single-session interleaved run on `Darwin arm64` (18 cores, `TZ=UTC`, isolated `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH`), `rustc 1.100.1`, Python `3.13`, Node.js; `cache=off`, `llm=false`; `3` rounds on ODL Tier A (`1` pass Tier B), `2` on READoc-100, `1–2` on olmOCR-1403. See [PDF architecture](./pdf.md).
- **Shared engine.** Markitai embeds patched `pdf-inspector 1.25.2` alongside 38 `formats/pdf` Rust modules; unpatched crates.io `pdf-inspector-stock 1.25.2` ran side by side (stock keeps a small edge on ODL NID `0.911` vs. `0.908`, Cell-F1 `0.805` vs. `0.786`, READoc MHS `0.526` vs. `0.485`, and `headers_footers` `62.1%` vs. `58.2%`).
- **Licensing.** `pymupdf4llm` is an isolated local `AGPL-3.0` peer; Markitai (`LicenseRef-MITNC-1.0`) ships zero AGPL/GPL dependencies.
- **Tier separation.** Tier A runs pure CPU without neural weights; Tier B covers neural layout and local OCR (including CPU `qppocr` OCR).
- **Versions.** Rust: `markitai` (`558ca3cf`, `84fdad67`), `pdf-inspector 1.25.2`. Python: `pymupdf4llm 2.3` (`PyMuPDF 2.3`), `kreuzberg 4.10.4`, `markitdown 0.1.10`, `pdfplumber 0.11.11`, `pypdf 7.4.2`, `docling 2.159.2`, `torch 2.16.0`, `rapidocr 3.10.1`. Node: `@llamaindex/liteparse 2.26.0`.
- **ODL and DP-Bench.** `200` shared PDFs (`55` DP ground-truth tables, `filter_by_gt_area=False`) scored on reading-order NID, table tree-edit TEDS, heading MHS, and DP Tab-F1.
- **READoc.** `50` GitHub (`332`p) + `50` arXiv (`549`p) = `881` pages; matched `READoc-20` covers `10 + 10` docs (`138`p); only `1` doc is TEDS-eligible (`n=1`).
- **olmOCR.** Distinguishes 8-bucket Overall, 5-split Digital macro, `1,394`-assertion `baseline` split (`96.2%`, `1,341/1,394`), `1,403` combined baseline-type assertions (`96.0%`), and matched `Digital-200` (`40 × 5`).
- **Evaluator.** LaTeX-delimiter candidates (`520` `liteparse`, `38` `markitai-native`) ran Playwright+KaTeX with `0` math or runtime exceptions in `v2.13.0` (`558ca3cf`).
- **Matched timing.** Subset means recompute strictly over matched `per_doc` entries; Tier A CPU RSS reflects full worker processes.
- **Scans.** `old_scans` (`98`p) and `old_scans_math` (`36`p) are reported separately (`98p` vs. `134p`) because faster math pages lower the combined mean.
- **Vision.** Fresh basename + ad-hoc `codesign` produce a fresh CDHash for E5RT compilation (`25,325 ms` true cold vs. `562 ms` cached); `†`Vision RSS is coordinator `RUSAGE_SELF` excluding the killable helper subprocess.
- **Baseline.** Paired in-session against `84fdad67`; cross-session (`‡`) raw output audit against `v2.12.0` (`a26c00f4`) confirms `0/1,703` native diffs, `0/334` Paddle diffs, and `1/134` Vision diff (`old_scans_math/1_pg72.pdf`, zero score impact). Historical `markitai-ocr-vision` `baseline-84fdad67` comparisons remain cross-session (`‡`).
- **Sanitization.** Ran with `security.pdf_sanitize=warn`. Ground-truth visibility is not fully annotated across PDFs; remaining ODL warnings include unresolved soft masks/blending alongside confirmed hidden spans, so count drops alone do not prove accuracy.
- **Skipped coverage.** `opendataloader-pdf` required an unavailable JVM; `OmniDocBench v1.5` distributed page PNGs without PDFs.
- **Regressions.** Versus `84fdad67`, warm p50 rose `+0.11 ms` on ODL (`2.46 → 2.57 ms/pg`) and `+0.07 ms` on READoc (`1.22 → 1.29 ms/pg`); `olmOCR multi_column` edged `-0.1pp` (`57.4% → 57.2%`) and `01030000000107.pdf` NID declined `0.438 → 0.407`.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>CI gates, dataset revisions and SHA-256 provenance</summary>

```sh
cargo test -p markitai-core --locked pdf_structural_gate
```

| Corpus | Upstream | Revision | License | PDFs/pages | Tree SHA-256 prefix |
|---|---|---|---|---:|---|
| OpenDataLoader Bench | `github.com/opendataloader-project/opendataloader-bench` | `7af1d8f4d0c0` | Apache-2.0 | 200/200 | `fdd9ca03d19b` |
| Upstage DP-Bench | `huggingface.co/datasets/upstage/dp-bench` | `24702c61a2fb` | MIT | 200/200 | `fdd9ca03d19b` |
| `olmOCR-Bench` | `huggingface.co/datasets/allenai/olmOCR-bench` (`f7cfe4c22098`) | `54a96a6fb6a2` | ODC-BY-1.0 / Apache-2.0 | 1,403/1,403 | `7881c0e3e8fe` |
| `READoc-100` | `huggingface.co/datasets/lazyc/READoc` | `782bf954e4d9` | MIT | 100/881 | `b60989704a3b` |

```text
markitai_after_commit:      558ca3cf6934e6b080ac0034694d31bdd97cd916
markitai_before_commit:     84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:      1a30b5076481ffdab511a508ee2775a59f179b90712e9a0775b78d1fcf8c8044
markitai_before_binary:     98dca96a4b347e35f487f5aab8c3b3b4f06bf4cee29cc6a41706b83672ab0635
pdf_inspector_stock_binary: 4e61cdd7ad7edf2c9f2784f56488ac3523d088dd1102c2a06917c29a423c9904
cargo_lock_sha256:          d8c6f1c682514281aefaf9892de921af182b8c201db201cd393cec59ab1ebacb
driver_main_sha256:         03ab6e29f9ecab8f9388222beb7f28dad8b1aa0bd1d67246566ae3f45b86aad1
corpus_manifest_sha256:     3755287e7504493497bbd6b6a32d9f64641bd96537c8e6e0b29d333b604554bc
stratified_subset_sha256:   cc0f9ce786780ef2ea5b696f210b5e776ddf2456e0e52e6541a2cce5e6c3b508
```

</details>
