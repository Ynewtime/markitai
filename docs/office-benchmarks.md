---
pageClass: compact-tables
---

# Office Document Benchmarks

Markitai converts 9 Office, OpenDocument, and RTF formats (`DOCX`, `PPTX`, `XLSX`, `ODT`, `ODS`, `ODP`, `RTF`, legacy `DOC`, and `XLS`) natively in Rust with zero Python, Node, or LibreOffice runtime. It prioritizes structural fidelity, display-formatted numbers, explicit hidden-content warnings, and fast single-binary startup over raw float dumps or heavyweight ML pipelines.

> [!NOTE]
> **Measurement scope:** All 8 configurations ran in one single-session interleaved warm run (`WARM_ROUNDS=3`) on `Darwin arm64`, plus a separate 5-round interleaved cold single-file benchmark-driver startup sweep (for Markitai, invoking the dedicated library-only Rust driver `markitai-office-bench` built with `default-features=false`, not the full packaged `markitai` CLI binary). Markitai uses its own native PresentationML reader (`crates/markitai-core/src/formats/office.rs`) for `PPTX` and embeds patched `anydoc 0.2.4` (`vendor/anydoc/MARKITAI-PATCH.md`) plus custom Markdown rendering, OLE2 repair, and metadata extraction for the remaining 8 formats; unpatched crates.io `anydoc-stock 0.2.4` is benchmarked side by side.

## Key Takeaways {#key-takeaways}

- **Zero errors across all `263` documents and `9` formats:** Only tool with `0` errors and `0` panics across Canonical (`76`), `SpreadsheetBench V2` (`60`), and `jgm/pandoc` Torture (`127`). Both `anydoc-stock` and `kreuzberg` failed `3/3` legacy `.doc` files, and `kreuzberg` errored on `1/82` Pandoc DOCX files.
- **#1 unbiased on Pandoc DOCX Torture (`0.912`) & top Canonical quality:** Tied or sole #1 on 7 of 9 canonical formats (`1.000` S3-F1 on `DOCX`, `ODT`, `ODP`, `RTF`, `DOC`, `XLS`; `0.892` on `ODS`), `100.0%` (`70/70`) Title/Author exact match across all 7 OOXML/ODF/RTF formats, and sole tool preserving Excel cell hyperlinks (`1.000`) and uncalculated formula text (`0.613`).
- **`7.6–10.1 ms` cold single-file benchmark-driver startup (`11–15 MiB` RSS):** Measuring the dedicated library-only Rust driver (`markitai-office-bench`, `default-features=false`; not the full packaged `markitai` CLI binary), cold single-file execution is roughly `6×–8×` faster than `kreuzberg` (`60–64 ms`), `47×–55×` faster than `markitdown` (`431–477 ms`), and **`160×–220×` faster than `docling` (`1.62–1.74 s`, `359–365 MiB`)**. Warm library median is `0.09–1.77 ms` across canonical formats and `0.74 ms` on real-world financial spreadsheets.
- **Clear trade-offs on raw floats and niche AST structures:** On `SpreadsheetBench V2`, Markitai applies Excel `number_format` (such as `$618m`, `22%`), so strict raw-float token F1 (`0.642`) trails `kreuzberg` (`0.819`, which echoes raw IEEE-754 floats); accounting for display rounding raises Markitai to `1.0000` text recall (`n=53`) and `0.9862` tolerant cached-number presence (`0.9856` consuming 1-to-1 multiset recall across `n=29` numeric workbooks; ground truth is capped at `400×40` cells/sheet). `pandoc` remains the ceiling on its own `.native` torture fixtures, and `docling` skips hidden slides/sheets by default.

## Which Tool Fits Your Workload? {#which-tool}

| If you need… | Consider |
|---|---|
| Broad 9-format Office/ODF/RTF/legacy `DOC`·`XLS` coverage, `~8–10 ms` cold native driver latency, display-formatted Excel, and `100%` Title/Author metadata | **Markitai** |
| Raw unformatted IEEE-754 floats from `XLSX` without Excel display rounding | **Kreuzberg** |
| Deepest Pandoc-style `DOCX`/`ODT` AST fidelity when `~90–190 ms` per-file Haskell CLI cost and GPL-2.0+ licensing are acceptable | **Pandoc** |
| Strict hidden-slide and hidden-sheet omission by default (at `~1.6–1.7 s` cold startup) | **Docling** |
| Minimal Python-only `DOCX` extraction with low RSS (`72.5 MiB`) | **Mammoth** |

## At a Glance {#at-a-glance}

Each table compares current clean `markitai` (`025421bf`) against peer tools measured in the same session. `↓` means lower is better; `n/a` means the tool does not support that format. Expand [Full Results](#full-results) for all 9 per-format tables, sub-splits, and `anydoc-stock` deltas.

### Canonical Round-Trip Fidelity (9 Formats, `n=76`) {#canonical-overview}

Programmatic CC0 round-trip suite (`16 DOCX`, `14 PPTX`, `14 XLSX`, `8 ODT`, `6 ODS`, `6 ODP`, `6 RTF`, `3 DOC`, `3 XLS`). Values show Shingle-3 F1 (`S3-F1`); `Meta T/A` counts exact Title/Author across the `70` OOXML/ODF/RTF documents.

| Tool | DOCX (16) | PPTX (14) | XLSX (14) | ODT (8) | ODS (6) | ODP (6) | RTF (6) | DOC (3) | XLS (3) | Meta T / A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Markitai (`025421bf`)** | **1.000** | 0.925 | 0.924 | **1.000** | **0.892** | **1.000** | **1.000** | **1.000** | **1.000** | **70/70 / 70/70** |
| `anydoc-stock 0.2.4` | 0.972 | **0.939** | **0.940** | 0.933 | 0.844 | **1.000** | 0.971 | 0.000 *(3 err)* | 0.960 | 0/70 / 0/70 |
| `kreuzberg` | 0.948 | 0.822 | 0.847 | 0.954 | 0.804 | n/a | 0.971 | 0.000 *(3 err)* | 0.857 | 58/64 / 57/64 |
| `docling` | 0.963 | 0.926 | 0.884 | n/a | n/a | n/a | n/a | n/a | n/a | 0/44 / 0/44 |
| `markitdown` | 0.973 | 0.905 | 0.574 | n/a | n/a | n/a | n/a | n/a | 0.722 | 0/44 / 0/44 |
| `mammoth` | 0.973 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0/16 / 0/16 |
| `pandoc` | 0.985 | n/a | n/a | 0.954 | n/a | n/a | 0.971 | n/a | n/a | 6/30 / 6/30 |

**Why `anydoc-stock` scores slightly higher raw `S3-F1` on Canonical `PPTX`/`XLSX`:** On `XLSX`, `anydoc-stock` omits sheet headings on single-sheet workbooks (`Sec-Comp 0.214` vs Markitai `1.000`) and drops all cell hyperlinks (`0.000` vs `1.000`), avoiding extra heading/URL tokens. On `PPTX`, Markitai emits explicit slide comments (`1/1`) and achieves higher `Tbl-Cell` (`1.000` vs `0.985`) and `Sec-Comp` (`1.000` vs `0.952`).

### Real-World Stress: Pandoc Torture (`n=127`) & `SpreadsheetBench V2` (`n=60`) {#real-world-stress}

On Pandoc Torture, reference Markdown derives from Pandoc's own golden `.native` ASTs (`pandoc*` is ceiling reference only). On `SpreadsheetBench V2`, `openpyxl(data_only=True)` ground truth emits raw IEEE-754 floats capped at `400` rows × `40` columns per sheet (`13/60` workbooks contain a sheet exceeding `400` rows, while extractors emit complete sheets); `Disp-Num` shows document-wide tolerant cached-number presence (`n=29` cached-only numeric workbooks; non-consuming matching — consuming 1-to-1 multiset recall is `0.9856` for Markitai and `anydoc-stock`, `1.0000` for `kreuzberg`, `0.9998` for `markitdown`, and `0.9962` for `docling`).

<BenchmarkChart id="office-docx-quality" />

| Tool | Pandoc DOCX S3-F1 (82) | Pandoc ODT S3-F1 (45) | SB2 S3-F1 (60) | SB2 Sheet-Comp | SB2 Disp-Num (29) | SB2 Uncalc-Formula (7) |
|---|---:|---:|---:|---:|---:|---:|
| **Markitai (`025421bf`)** | **0.912** | **0.916** | 0.642 | **1.000** | 0.9862 | **0.613** |
| `anydoc-stock 0.2.4` | 0.896 | **0.916** | 0.678 | 0.583 | 0.9858 | 0.000 |
| `kreuzberg` | 0.860 *(1 err)* | 0.872 | **0.819** | **1.000** | **1.0000** | 0.000 |
| `markitdown` | 0.909 | n/a | 0.436 | **1.000** | 0.9998 | 0.000 |
| `docling` | 0.868 | n/a | 0.649 | 0.255 | 0.9962 | 0.000 |
| `mammoth` | 0.909 | n/a | n/a | n/a | n/a | n/a |
| `pandoc*` *(GT ceiling)* | *0.981* | *0.982* | n/a | n/a | n/a | n/a |

- On `SpreadsheetBench V2` cached-only workbooks (`n=53`), Markitai achieves **`1.0000` Text-Word Recall** (tied with `kreuzberg`, ahead of `markitdown` `0.9894`, `anydoc-stock` `0.9176`, and `docling` `0.9150`).
- On the `7` workbooks containing uncalculated formulas (missing `<v>`), Markitai is the **only** tool that retains `=FORMULA` text (`0.613` vs `0.000` for all peers), which trades against strict raw-value F1 on that 7-file split (`0.443`).

### Cold Single-File Benchmark-Driver Startup and Warm Latency {#latency-and-memory}

Cold single-file startup measures full process spawn-to-exit wall time (`5` interleaved runs; `p50` ms and peak RSS). For Markitai, this invokes the dedicated library-only Rust benchmark driver (`markitai-office-bench`, `default-features=false`), not the full packaged `markitai` CLI binary. Warm library timings show `p50` ms across single-thread persistent workers (`3` interleaved rounds) and worker peak RSS across the full run.

<BenchmarkChart id="office-cold-start" />

| Tool | Cold DOCX (ms / MiB) ↓ | Cold PPTX (ms) ↓ | Cold XLSX (ms) ↓ | Warm SB2 p50 / p95 (ms) ↓ | Warm Pandoc DOCX p50 (ms) ↓ | Worker RSS (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Markitai (`025421bf`)** | **10.1** / 15 | 8.31 | 7.91 | **0.74** / 48.2 | 0.29 | 110.2 |
| `anydoc-stock 0.2.4` | 9.20 / **12** | **7.39** | **6.56** | 0.78 / 57.1 | **0.26** | 171.9 |
| `kreuzberg` | 60.4 / 45 | 62.5 | 61.3 | 1.96 / **38.2** | 1.32 | 127.1 |
| `mammoth` *(DOCX only)* | 159.2 / 50 | n/a | n/a | n/a | 2.56 | **72.5** |
| `pandoc` | 191.1 / 121 | n/a | n/a | n/a | 89.3 | 120.7 |
| `markitdown` | 476.6 / 159 | 434.2 | 431.2 | 23.5 / 1119.0 | 6.74 | 436.1 |
| `docling` | 1681.2 / 365 | 1622.6 | 1736.9 | 10.6 / 764.0 | 4.06 | 588.7 |

On `ODT` and `RTF`, Markitai's cold benchmark-driver startup is `7.57 ms` (`12 MiB`) and `7.73 ms` (`11 MiB`) vs `kreuzberg` `63.7 / 63.9 ms` and `pandoc` `172.3 / 176.2 ms`. For batch concurrency and caching behavior, see [Conversion performance](./performance.md).

## What Improved Since Baseline (`84fdad67` → `025421bf`) {#before-vs-after}

Paired interleaved comparison inside the exact same session between clean baseline `84fdad67` and `025421bf` across all `263` documents:

- **Title & Author metadata: `0/70 → 70/70` (`0.0% → 100.0%`):** Added bounded readers for OOXML `docProps/core.xml`, ODF `meta.xml`, and RTF `\info` across all 7 OOXML/ODF/RTF formats (including native PPTX extraction in `formats/office.rs`).
- **Pandoc DOCX Torture rose to #1 unbiased (`0.904 → 0.912`):** Coalescing shared outer emphasis across adjacent bold+code runs fixed `pandoc_docx_normalize` (`0.4615 → 1.0000`), and low-byte `<w:sym>` Symbol font decoding fixed `pandoc_docx_unicode` (`0.8889 → 1.0000`).
- **Native PPTX inline styles & escaping (`0.916 → 0.925` S3-F1, `0.962 → 0.986` Head-F1):** `formats/office.rs` now reads `<a:rPr>` bold/italic/strike/monospace runs and escapes literal `#` headings and `<T>` angle brackets (`canon_pptx_12_inline_styles_escapes`: `0.8718 → 1.0000`).
- **International currency & FactSet `veryHidden` cache protection:** Unquoted Unicode currency symbols (`¥#,##0`, `€`, `£`, `₩`, `₹`) now format with symbol and grouping (`canon_xlsx_09_cjk_headers_data`: `0.7500 → 1.0000`, lifting canonical XLSX `0.906 → 0.924` and `Tbl-Cell` `0.932 → 0.951`). Skipping enterprise `veryHidden` add-in cache sheets (`__FDSCACHE__`, `XLinkMeta`) with an explicit warning lifted `sb2_052_Task_126_input` from `0.0192 → 0.7210` (`SpreadsheetBench V2` overall `0.630 → 0.642`, `Head-F1` `0.962 → 0.980`).
- **Legacy `.doc` fixture provenance note:** `canon_doc_02_textedit_table_links.doc` was produced via macOS `textutil`, which strips `<a href>` URL bytes when exporting Word 97 `.doc` (emitting only blue underline `sprmCKul=1` with no `HYPERLINK` fields or `Data` stream). `Link-R = 0.000` reflects the macOS exporter; real Word 97 `HYPERLINK` fields and `Data`-stream hyperlink records are verified directly by `vendor/anydoc` unit tests.
- **Small latency cost & mixed cold deltas:** Adding metadata parsing and style coalescing added `+0.019–0.045 ms` matched warm median on canonical OOXML/ODF/RTF (`+0.009 ms` on `SpreadsheetBench V2`, `+0.013 ms` on Pandoc DOCX, `+0.006 ms` on `.xls`, `-0.016 ms` faster on `.doc`, and flat `-0.000 ms` on Pandoc ODT). On cold single-file benchmark-driver startup, `ODT` **improved** from `8.18 ms` to `7.57 ms` (`-0.61 ms`), while `DOCX`/`PPTX`/`XLSX`/`RTF` added `+0.06–1.1 ms` (`7.73–10.1 ms` vs `7.37–9.01 ms`).

<BenchmarkChart id="office-meta-delta" />

<details>
<summary>Full matched-document 84fdad67 → 025421bf audit table (all 12 slices)</summary>

| Slice | n | S3-F1 (B → A) | Δ S3-F1 | Head-F1 (B → A) | Tbl-Cell (B → A) | Meta Title (B → A) | Meta Author (B → A) | Warm p50 ms (B → A) | Matched Δ ms (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `canonical/docx` | 16 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.0% → **100.0%** | 0.0% → **100.0%** | 1.77 → 1.77 | +0.040 (+2.4%) |
| `canonical/pptx` | 14 | 0.916 → **0.925** | +0.0092 | 0.962 → **0.986** | 1.000 → 1.000 | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.35 → 0.39 | +0.045 (+10.9%) |
| `canonical/xlsx` | 14 | 0.906 → **0.924** | +0.0179 | 0.964 → 0.964 | 0.932 → **0.951** | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.24 → 0.28 | +0.028 (+13.1%) |
| `canonical/odt` | 8 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.15 → 0.17 | +0.019 (+11.5%) |
| `canonical/ods` | 6 | 0.892 → 0.892 | +0.0000 | 0.944 → 0.944 | 0.932 → 0.932 | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.14 → 0.16 | +0.026 (+18.0%) |
| `canonical/odp` | 6 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.14 → 0.17 | +0.030 (+22.1%) |
| `canonical/rtf` | 6 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.0% → **100.0%** | 0.0% → **100.0%** | 0.09 → 0.12 | +0.025 (+31.4%) |
| `canonical/doc` | 3 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.0% → 0.0% | n/a → n/a | 0.13 → **0.11** | -0.016 (-12.4%) |
| `canonical/xls` | 3 | 1.000 → 1.000 | +0.0000 | 1.000 → 1.000 | 0.980 → 0.980 | n/a → n/a | n/a → n/a | 0.10 → **0.09** | +0.006 (+5.6%) |
| `spreadsheetbench_v2/xlsx` | 60 | 0.630 → **0.642** | +0.0121 | 0.962 → **0.980** | 0.672 → 0.672 | n/a → n/a | n/a → n/a | 0.74 → 0.74 | +0.009 (+1.3%) |
| `pandoc_torture/docx` | 82 | 0.904 → **0.912** | +0.0079 | 0.885 → 0.885 | n/a → n/a | n/a → n/a | n/a → n/a | 0.29 → 0.29 | +0.013 (+5.0%) |
| `pandoc_torture/odt` | 45 | 0.916 → 0.916 | +0.0000 | 0.375 → 0.375 | n/a → n/a | n/a → n/a | n/a → n/a | 0.42 → 0.43 | -0.000 (-0.1%) |

</details>

## Full Results {#full-results}

Expand any section below for per-format breakdowns, spreadsheet sub-splits, hidden-content policies, cold startup matrices, and Markitai vs. stock `anydoc` deltas.

### Part A: Canonical Programmatic Round-Trip Suite (`n=76`) {#canonical-suite}

<details>
<summary>All 9 formats: DOCX, PPTX, XLSX, ODT, ODS, ODP, RTF, DOC, and XLS (all 8 configurations)</summary>

#### `DOCX` (`n=16`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | Head-F1 | Tbl-Cell | Tbl-Struct | Link-R | Meta-T / A | Warm p50 / p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **100.0% / 100.0%** | **1.77** / **1.88** | 110.2 |
| `markitai-baseline-84fdad67` | 0/0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% / 0.0% | 1.77 / 2.04 | 112.9 |
| `anydoc-stock` | 0/0 | 0.972 | 0.960 | 0.987 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% / 0.0% | 2.88 / 3.28 | 171.9 |
| `kreuzberg` | 0/0 | 0.948 | 0.946 | 0.958 | 1.000 | 0.964 | 0.952 | 1.000 | 100.0% / 100.0% | 2.70 / 2.89 | 127.1 |
| `markitdown` | 0/0 | 0.973 | 0.965 | 0.982 | 1.000 | 1.000 | 0.929 | 1.000 | 0.0% / 0.0% | 67.1 / 114.4 | 436.1 |
| `docling` | 0/0 | 0.963 | 0.977 | 0.960 | 1.000 | 0.964 | 0.952 | 1.000 | 0.0% / 0.0% | 6.70 / 8.95 | 588.7 |
| `mammoth` | 0/0 | 0.973 | 0.965 | 0.982 | 1.000 | 1.000 | 0.929 | 1.000 | 0.0% / 0.0% | 64.9 / 80.3 | **72.5** |
| `pandoc` | 0/0 | 0.985 | 0.978 | 0.993 | 1.000 | 1.000 | 0.952 | 1.000 | 0.0% / 0.0% | 101.8 / 106.1 | 120.7 |

#### `PPTX` (`n=14`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | Head-F1 | Tbl-Cell | Tbl-Struct | Link-R | Sec-Comp | Meta-T / A | Warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | 0.925 | 0.900 | **0.973** | **0.986** | **1.000** | **1.000** | **1.000** | **1.000** | **100.0% / 100.0%** | 0.39 / 0.47 |
| `markitai-baseline-84fdad67` | 0/0 | 0.916 | 0.892 | 0.962 | 0.962 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% / 0.0% | **0.35 / 0.42** |
| `anydoc-stock` | 0/0 | **0.939** | 0.925 | 0.962 | **0.986** | 0.985 | 0.979 | 1.000 | 0.952 | 0.0% / 0.0% | 0.41 / 0.60 |
| `kreuzberg` | 0/0 | 0.822 | 0.914 | 0.820 | 0.962 | 0.688 | 0.693 | 0.000 | 0.976 | 100.0% / 100.0% | 1.38 / 1.61 |
| `markitdown` | 0/0 | 0.905 | 0.890 | 0.927 | 0.962 | 1.000 | 1.000 | 0.000 | 1.000 | 0.0% / 0.0% | 5.76 / 7.78 |
| `docling` | 0/0 | 0.926 | **0.956** | 0.914 | 0.976 | 0.970 | 0.956 | 1.000 | 0.929 | 0.0% / 0.0% | 5.62 / 12.1 |

#### `XLSX` (`n=14`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | Head-F1 | Tbl-Cell | Tbl-Struct | Link-R | Sec-Comp | Meta-T / A | Warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | 0.924 | 0.907 | **0.971** | **0.964** | 0.951 | 0.923 | **1.000** | **1.000** | **100.0% / 100.0%** | 0.28 / 0.32 |
| `markitai-baseline-84fdad67` | 0/0 | 0.906 | 0.893 | 0.949 | 0.964 | 0.932 | 0.893 | 1.000 | 1.000 | 0.0% / 0.0% | 0.24 / **0.29** |
| `anydoc-stock` | 0/0 | **0.940** | **0.986** | 0.901 | 0.214 | **0.981** | **0.965** | 0.000 | 0.214 | 0.0% / 0.0% | **0.20** / 0.32 |
| `kreuzberg` | 0/0 | 0.847 | 0.845 | 0.872 | 0.964 | 0.879 | 0.823 | 0.000 | 1.000 | 100.0% / 100.0% | 1.33 / 1.45 |
| `markitdown` | 0/0 | 0.574 | 0.553 | 0.642 | 0.964 | 0.790 | 0.673 | 0.000 | 1.000 | 0.0% / 0.0% | 5.06 / 6.22 |
| `docling` | 0/0 | 0.884 | 0.930 | 0.850 | 0.000 | 0.978 | 0.952 | 0.000 | 0.000 | 0.0% / 0.0% | 2.75 / 3.68 |

#### `ODT` (`n=8`), `ODS` (`n=6`), `ODP` (`n=6`), and `RTF` (`n=6`)

| Format & Tool | Err/Panic | S3-F1 | S3-P / S3-R | Head-F1 | Tbl-Cell / Struct | Link-R | Sec-Comp | Meta-T / A | Warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ODT` **`markitai-025421bf`** | 0/0 | **1.000** | 1.000 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | **100.0% / 100.0%** | 0.17 / 0.20 |
| `ODT` `anydoc-stock` | 0/0 | 0.933 | 0.912 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 0.0% / 0.0% | **0.11 / 0.18** |
| `ODT` `kreuzberg` | 0/0 | 0.954 | 0.933 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 100.0% / 100.0% | 1.22 / 1.49 |
| `ODT` `pandoc` | 0/0 | 0.954 | 0.933 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 0.0% / 0.0% | 89.7 / 93.2 |
| `ODS` **`markitai-025421bf`** | 0/0 | **0.892** | 0.869 / **1.000** | **0.944** | 0.932 / 0.933 | n/a | **1.000** | **100.0% / 100.0%** | 0.16 / 0.19 |
| `ODS` `anydoc-stock` | 0/0 | 0.844 | **0.875** / 0.897 | 0.278 | **0.944 / 0.944** | n/a | 0.500 | 0.0% / 0.0% | **0.13 / 0.17** |
| `ODS` `kreuzberg` | 0/0 | 0.804 | 0.792 / 0.892 | 0.944 | 0.903 / 0.861 | n/a | 1.000 | 0.0% / 0.0% | 1.17 / 1.31 |
| `ODP` **`markitai-025421bf`** | 0/0 | **1.000** | 1.000 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **100.0% / 100.0%** | 0.17 / 0.20 |
| `ODP` `anydoc-stock` | 0/0 | **1.000** | 1.000 / 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | 0.0% / 0.0% | **0.13 / 0.18** |
| `RTF` **`markitai-025421bf`** | 0/0 | **1.000** | **1.000 / 1.000** | 1.000 | 1.000 / 1.000 | 1.000 | n/a | **100.0% / 100.0%** | 0.12 / 0.12 |
| `RTF` `anydoc-stock` | 0/0 | 0.971 | 0.980 / 0.964 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 0.0% / 0.0% | **0.10** / 0.13 |
| `RTF` `kreuzberg` | 0/0 | 0.971 | 0.980 / 0.964 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 100.0% / 83.3% | 1.21 / 1.75 |
| `RTF` `pandoc` | 0/0 | 0.971 | 0.980 / 0.964 | 1.000 | 1.000 / 1.000 | 1.000 | n/a | 100.0% / 100.0% | 88.6 / 101.1 |

#### Legacy Binary `DOC` (`n=3`) and `XLS` (`n=3`)

| Format & Tool | Err/Panic | S3-F1 | S3-P / S3-R | Head-F1 | Tbl-Cell / Struct | Link-R | Sec-Comp | Warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DOC` **`markitai-025421bf`** | **0/0** | **1.000** | **1.000 / 1.000** | **1.000** | **1.000 / 1.000** | 0.000* | n/a | **0.11 / 0.34** |
| `DOC` `anydoc-stock` | 3/0 | 0.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 | n/a | n/a |
| `DOC` `kreuzberg` | 3/0 | 0.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 | n/a | n/a |
| `XLS` **`markitai-025421bf`** | 0/0 | **1.000** | **1.000 / 1.000** | **1.000** | 0.980 / 0.984 | n/a | **1.000** | **0.09 / 0.12** |
| `XLS` `anydoc-stock` | 0/0 | 0.960 | 1.000 / 0.925 | 0.333 | **1.000 / 1.000** | n/a | 0.333 | 0.11 / 0.14 |
| `XLS` `kreuzberg` | 0/0 | 0.857 | 0.870 / 0.846 | 1.000 | 0.852 / 0.778 | n/a | 1.000 | 1.07 / 1.33 |
| `XLS` `markitdown` | 0/0 | 0.722 | 0.703 / 0.751 | 1.000 | 0.804 / 0.682 | n/a | 1.000 | 3.59 / 3.96 |

*\*`canon_doc_02_textedit_table_links.doc` was produced by macOS `textutil`, which omits `<a href>` URL bytes when exporting Word 97 `.doc` (`lcbPlcfFldMom=0`, no `Data` stream); real Word 97 `HYPERLINK` fields are verified in `vendor/anydoc` unit tests.*

</details>

### Part B: Real-World Financial Spreadsheets (`SpreadsheetBench V2`, `n=60`) {#spreadsheetbench-v2}

<details>
<summary>All 60 workbooks, cached-only (n=53) vs. uncalculated-formula (n=7) sub-splits, and display-format audit</summary>

> [!NOTE]
> **Display-format, GT cap & numeric-matching disclosures:** `openpyxl(data_only=True)` emits raw IEEE-754 floats (for example `151.05052187500002` and `0.21818181818181817`) and caps ground-truth scanning at **`400` rows × `40` columns per sheet** (`13` of `60` workbooks contain a sheet exceeding `400` rows, while extractors emit complete sheets without that cap, which can penalize precision and absolute F1). Tools that ignore Excel `number_format` (`kreuzberg`, `markitdown`) match raw floats verbatim here while scoring `0.298`/`0.390` on Canonical `canon_xlsx_05_formatted_numbers` (where Markitai scores `1.000`). Tools that apply Excel display formatting (`markitai`, `anydoc-stock`, `docling` → `151.1`, `22%`, `$618m`) diverge on strict float tokens. The `Disp-Rounding Num` column below (`n=29` cached-only numeric workbooks) measures document-wide tolerant numeric presence (non-consuming across Markdown tokens rather than cell-coordinate-bound); recomputing with consuming one-to-one multiset matching gives `0.9856` for Markitai and `anydoc-stock`, `1.0000` for `kreuzberg`, `0.9998` for `markitdown`, and `0.9962` for `docling`.

#### All `SpreadsheetBench V2` Workbooks (`n=60`; Cached-Formula-R `n=33`, Uncalc-Formula-Ret `n=7`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | Tbl-Cell | Tbl-Struct | Sheet-Comp | Cached-Formula-R | Uncalc-Formula-Ret | Warm p50 / p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | 0.642 | 0.637 | 0.665 | 0.672 | 0.604 | **1.000** | 0.612 | **0.613** | **0.74** / 48.2 | **110.2** |
| `markitai-baseline-84fdad67` | 0/0 | 0.630 | 0.625 | 0.665 | 0.672 | 0.604 | 1.000 | 0.612 | 0.613 | 0.74 / 47.4 | 112.9 |
| `anydoc-stock` | 0/0 | 0.678 | 0.688 | 0.677 | 0.707 | 0.645 | 0.583 | 0.611 | 0.000 | 0.78 / 57.1 | 171.9 |
| `kreuzberg` | 0/0 | **0.819** | **0.788** | **0.884** | **0.820** | **0.790** | **1.000** | **0.742** | 0.000 | 1.96 / **38.2** | 127.1 |
| `markitdown` | 0/0 | 0.436 | 0.358 | 0.649 | 0.480 | 0.397 | **1.000** | 0.739 | 0.000 | 23.5 / 1119.0 | 436.1 |
| `docling` | 0/0 | 0.649 | 0.633 | 0.682 | 0.741 | 0.648 | 0.255 | 0.699 | 0.000 | 10.6 / 764.0 | 588.7 |

#### Sub-Splits & Display-Rounding-Aware Audit (`n=53` Cached-Only vs. `n=7` Uncalculated Formulas)

| Tool | Cached-Only S3-F1 (53) | Cached-Only Tbl-Cell | Text-Word Recall (53) | Disp-Rounding Num Presence / 1-to-1 (29) | Uncalc-Split S3-F1 (7) | Uncalc-Formula-Ret (7) |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0.668 | 0.698 | **1.0000** | 0.9862 / 0.9856 | 0.443 | **0.613** |
| `markitai-baseline-84fdad67` | 0.655 | 0.698 | **1.0000** | 0.9862 / 0.9856 | 0.443 | **0.613** |
| `anydoc-stock` | 0.677 | 0.717 | 0.9176 | 0.9858 / 0.9856 | 0.686 | 0.000 |
| `kreuzberg` | **0.811** | **0.823** | **1.0000** | **1.0000 / 1.0000** | **0.879** | 0.000 |
| `markitdown` | 0.458 | 0.509 | 0.9894 | 0.9998 / 0.9998 | 0.276 | 0.000 |
| `docling` | 0.655 | 0.747 | 0.9150 | 0.9962 / 0.9962 | 0.599 | 0.000 |

</details>

### Part C: Real-World `DOCX` & `ODT` Torture (`jgm/pandoc`, `n=127`) {#pandoc-torture}

<details>
<summary>82 DOCX + 45 ODT golden fixtures (all 8 configurations; Pandoc shown as ceiling reference)</summary>

> [!WARNING]
> **Ground-truth bias disclosure:** Reference Markdown on Part C is rendered directly from `jgm/pandoc`'s committed golden `.native` AST fixtures (`pandoc -f native -t gfm`). `pandoc*` is therefore shown as ceiling reference only and excluded from unbiased peer ranking.

#### Pandoc `DOCX` Torture (`n=82`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | S1-F1 | Head-F1 | Link-R | Warm p50 / p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | **0.912** | **0.911** | **0.931** | 0.954 | 0.885 | 0.667 | 0.29 / 0.76 | 110.2 |
| `markitai-baseline-84fdad67` | 0/0 | 0.904 | 0.901 | 0.925 | 0.951 | 0.885 | 0.667 | 0.29 / **0.74** | 112.9 |
| `anydoc-stock` | 0/0 | 0.896 | 0.892 | 0.923 | 0.943 | 0.885 | 0.667 | **0.26** / 0.83 | 171.9 |
| `kreuzberg` | 1/0 | 0.860 | 0.889 | 0.868 | 0.906 | **0.948** | 0.417 | 1.32 / 1.75 | 127.1 |
| `markitdown` | 0/0 | 0.909 | **0.911** | 0.923 | **0.955** | 0.927 | **0.750** | 6.74 / 22.9 | 436.1 |
| `docling` | 0/0 | 0.868 | 0.888 | 0.890 | 0.926 | 0.844 | **0.750** | 4.06 / 9.63 | 588.7 |
| `mammoth` | 0/0 | 0.909 | **0.911** | 0.923 | **0.955** | 0.927 | **0.750** | 2.56 / 14.0 | **72.5** |
| `pandoc*` *(GT ceiling)* | 0/0 | *0.981* | *0.989* | *0.977* | *0.990* | *1.000* | *1.000* | *89.3 / 93.3* | *120.7* |

#### Pandoc `ODT` Torture (`n=45`)

| Tool | Err/Panic | S3-F1 | S3-P | S3-R | S1-F1 | Head-F1 | Link-R | Warm p50 / p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-025421bf`** | 0/0 | **0.916** | **0.914** | **0.949** | **0.955** | 0.375 | **1.000** | 0.43 / **0.56** | **110.2** |
| `markitai-baseline-84fdad67` | 0/0 | **0.916** | **0.914** | **0.949** | **0.955** | 0.375 | **1.000** | **0.42** / 0.62 | 112.9 |
| `anydoc-stock` | 0/0 | **0.916** | **0.914** | **0.949** | **0.955** | 0.375 | **1.000** | 0.44 / 0.58 | 171.9 |
| `kreuzberg` | 0/0 | 0.872 | 0.896 | 0.884 | 0.936 | **0.625** | **1.000** | 1.33 / 1.72 | 127.1 |
| `pandoc*` *(GT ceiling)* | 0/0 | *0.982* | *0.990* | *0.980* | *0.986* | *0.625* | *1.000* | *89.8 / 93.6* | *120.7* |

</details>

### Hidden-Content & Tracked-Changes Policy Matrix {#hidden-content-policy}

<details>
<summary>Intentional security and visibility policy comparison across all 8 configurations (Canonical suite)</summary>

Reported separately from visible-content fidelity so intentional security and design choices—such as skipping hidden Word `w:vanish` runs, ODT `text:display="none"`, and deleted revisions while retaining hidden slides, slide comments, and hidden Excel sheets with explicit warnings (and skipping known internal `veryHidden` add-in XML caches like `__FDSCACHE__` on real workbooks)—are evaluated transparently. Values show `included/total`.

| Policy Category | `markitai-025421bf` | `anydoc-stock` | `kreuzberg` | `markitdown` | `docling` | `mammoth` | `pandoc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w_vanish` | SKIP (0/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | SKIP (0/1) | INCL (1/1) | INCL (1/1) |
| `tracked_del` | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) |
| `tracked_ins` | INCL (1/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) |
| `comment` *(DOCX/ODT)* | SKIP (0/2) | PART (1/2) | SKIP (0/2) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/2) |
| `header_footer` | SKIP (0/2) | SKIP (0/2) | SKIP (0/2) | SKIP (0/2) | SKIP (0/2) | SKIP (0/2) | SKIP (0/2) |
| `odt_hidden` | SKIP (0/1) | INCL (1/1) | INCL (1/1) | n/a | n/a | n/a | INCL (1/1) |
| `hidden_slide` | INCL (1/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | SKIP (0/1) | n/a | n/a |
| `slide_comment` | INCL (1/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | SKIP (0/1) | n/a | n/a |
| `hidden_sheet` | INCL (2/2) | PART (1/2) | INCL (2/2) | INCL (1/1) | SKIP (0/1) | n/a | n/a |
| `very_hidden_sheet` *(non-cache)* | INCL (1/1) | SKIP (0/1) | INCL (1/1) | INCL (1/1) | SKIP (0/1) | n/a | n/a |
| `hidden_row` | INCL (1/1) | SKIP (0/1) | INCL (1/1) | INCL (1/1) | INCL (1/1) | n/a | n/a |

</details>

### Cold Benchmark-Driver Startup & Markitai vs. Upstream `anydoc-stock 0.2.4` {#cold-and-anydoc-delta}

<details>
<summary>Full 5-format cold benchmark-driver matrix and patched vs. unpatched anydoc 0.2.4 comparison</summary>

#### Cold Single-File Benchmark-Driver Startup Latency (`5` Interleaved Runs, Spawn → Exit: `p50 / p95 ms (RSS MiB)`)

For Markitai, cold timings measure the dedicated library-only Rust benchmark driver (`markitai-office-bench`, `default-features=false`), not the full packaged `markitai` CLI executable.

| Format | `markitai-025421bf` | `markitai-84fdad67` | `anydoc-stock` | `kreuzberg` | `markitdown` | `docling` | `mammoth` | `pandoc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DOCX` | 10.1 / 10.4 (15) | 9.01 / 10.2 (13) | 9.20 / 10.3 (12) | 60.4 / 63.5 (45) | 476.6 / 497.8 (159) | 1681.2 / 1739.4 (365) | 159.2 / 162.6 (50) | 191.1 / 200.5 (121) |
| `PPTX` | 8.31 / 9.35 (12) | 7.57 / 10.5 (11) | 7.39 / 8.06 (8) | 62.5 / 65.8 (42) | 434.2 / 441.9 (141) | 1622.6 / 1684.7 (360) | n/a | n/a |
| `XLSX` | 7.91 / 10.2 (12) | 7.85 / 8.24 (11) | 6.56 / 7.78 (7) | 61.3 / 72.8 (43) | 431.2 / 483.5 (142) | 1736.9 / 1793.4 (359) | n/a | n/a |
| `ODT` | 7.57 / 9.23 (12) | 8.18 / 8.93 (10) | 6.57 / 7.16 (7) | 63.7 / 83.1 (42) | n/a | n/a | n/a | 172.3 / 187.2 (45) |
| `RTF` | 7.73 / 8.34 (11) | 7.37 / 7.92 (9) | 6.94 / 7.52 (7) | 63.9 / 65.3 (42) | n/a | n/a | n/a | 176.2 / 188.8 (42) |

#### `markitai-025421bf` vs. Unpatched Upstream `anydoc-stock 0.2.4`

Quantifies the combined impact of Markitai's native PPTX reader (`crates/markitai-core/src/formats/office.rs`), patched `anydoc 0.2.4`, `compound.rs` OLE2 repair, `formats/office_meta.rs`, and custom `formats/native.rs` Markdown rendering:

| Slice | n | Markitai S3-F1 | Stock `anydoc` S3-F1 | Delta | Errs (M vs A) | Sec-Comp (M vs A) | Warm p50 ms (M vs A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `canonical/docx` | 16 | **1.000** | 0.972 | +0.0284 | 0 vs 0 | n/a | **1.77** vs 2.88 |
| `canonical/pptx` | 14 | 0.925 | **0.939** | -0.0138 | 0 vs 0 | **1.000** vs 0.952 | **0.39** vs 0.41 |
| `canonical/xlsx` | 14 | 0.924 | **0.940** | -0.0157 | 0 vs 0 | **1.000** vs 0.214 | 0.28 vs **0.20** |
| `canonical/odt` | 8 | **1.000** | 0.933 | +0.0673 | 0 vs 0 | n/a | 0.17 vs **0.11** |
| `canonical/ods` | 6 | **0.892** | 0.844 | +0.0487 | 0 vs 0 | **1.000** vs 0.500 | 0.16 vs **0.13** |
| `canonical/odp` | 6 | 1.000 | 1.000 | +0.0000 | 0 vs 0 | 1.000 vs 1.000 | 0.17 vs **0.13** |
| `canonical/rtf` | 6 | **1.000** | 0.971 | +0.0286 | 0 vs 0 | n/a | 0.12 vs **0.10** |
| `canonical/doc` | 3 | **1.000** | 0.000 | +1.0000 | **0 vs 3** | n/a | **0.11** vs n/a |
| `canonical/xls` | 3 | **1.000** | 0.960 | +0.0401 | 0 vs 0 | **1.000** vs 0.333 | **0.09** vs 0.11 |
| `spreadsheetbench_v2/xlsx` | 60 | 0.642 | **0.678** | -0.0365 | 0 vs 0 | **1.000** vs 0.583 | **0.74** vs 0.78 |
| `pandoc_torture/docx` | 82 | **0.912** | 0.896 | +0.0164 | 0 vs 0 | n/a | 0.29 vs **0.26** |
| `pandoc_torture/odt` | 45 | 0.916 | 0.916 | +0.0002 | 0 vs 0 | n/a | **0.43** vs 0.44 |

</details>

## Methodology and Fairness {#methodology}

<details>
<summary>Tool versions, licenses, runtimes, and execution protocol</summary>

All tools ran in one single-session interleaved run on `Darwin arm64` using `rustc 1.100.1`, Python `3.13.18`, `WARM_ROUNDS=3`, `COLD_ROUNDS=5`, isolated `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`, and `TZ=UTC`.

| Configuration | Version / Commit | Runtime & License | Formats Benchmarked |
|---|---|---|---|
| `markitai-025421bf` | `025421bfaee8` (clean, `git_dirty=false`) | Rust library-only (`markitai-core`, `default-features=false`; native PPTX `formats/office.rs` + patched `anydoc 0.2.4`), `LicenseRef-MITNC-1.0` | All 9 |
| `markitai-baseline-84fdad67` | `84fdad67aee8` (clean, `git_dirty=false`) | Rust library-only (`markitai-core`, `default-features=false`), `LicenseRef-MITNC-1.0` | All 9 |
| `anydoc-stock` | `anydoc 0.2.4` (unpatched crates.io) | Rust native binary, MIT | All 9 |
| `kreuzberg` | `4.10.4` | Python + Rust extension wheel, MIT | `doc`, `docx`, `ods`, `odt`, `pptx`, `rtf`, `xls`, `xlsx` |
| `markitdown` | `0.1.10` | Python, MIT | `docx`, `pptx`, `xls`, `xlsx` |
| `docling` | `2.159.2` (Office XML backends) | Python, MIT | `docx`, `pptx`, `xlsx` |
| `mammoth` | `1.13.1` + `markdownify 1.2.4` | Python, BSD-2-Clause | `docx` |
| `pandoc` | `pypandoc-binary 1.17` + native arm64 `pandoc 3.15` | Python wrapper invoking native Haskell CLI per call, GPL-2.0-or-later *(local peer only)* | `docx`, `odt`, `rtf` |

- **Native arm64 Pandoc note:** `pypandoc-binary 1.17` bundles an `x86_64` macOS binary incompatible with Apple silicon without Rosetta, so the worker points `PYPANDOC_PANDOC` at the official upstream arm64 `pandoc 3.15` binary installed locally inside an isolated harness directory.
- **Metrics:** `S3-F1/P/R` use CJK-aware NFKC 3-shingle multisets (with `S1-F1` unigram F1 on Pandoc Torture). `Head-F1` scores normalized Markdown heading text; `Tbl-Cell` and `Tbl-Struct` score cell-token F1 and `(row, col)` structural alignment; `Link-R` scores hyperlink URL recall; `Sec-Comp` measures slide/sheet section completeness; `Meta-T / A` require normalized exact Title/Author matches; `Cached-Formula-R` and `Uncalc-Formula-Ret` separate cached `<v>` results from formulas missing `<v>`. See [Document formats](./formats.md#implemented-readers) for Markitai's format contracts.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>Tier 1: Run the in-repository CI regression gate</summary>

Markitai ships a deterministic 7-test Office/ODF/RTF/XML regression suite in `crates/markitai-core/tests/office_structural_gate.rs` with zero third-party copyrighted files and zero network access. It verifies native PPTX `<a:rPr>` styling and escaping, OOXML/ODF/RTF Title/Author metadata extraction, DOCX bold+code coalescing, symmetric XLSX table cell backticks, ODT/DOCX path-traversal and hidden-content policy, XML underscore/XXE guards, and interleaved ABBA `N`-vs-`2N` linear scaling.

```sh
# 7-test Office / ODF / RTF / XML structural & linear-scaling gate
cargo test -p markitai-core --locked office_structural_gate
```

</details>

<details>
<summary>Tier 2: External public datasets, isolated peers, and SHA-256 provenance digests</summary>

Third-party datasets and GPL-2.0-or-later peers (such as `pandoc` and `jgm/pandoc` test inputs) are never committed to the Markitai repository. To reproduce Tier 2 locally, install optional peer tools into isolated local `.venv` environments, fetch the pinned public sources below, and run `markitai_core::formats::extract` against the same inputs:

| Corpus | Upstream Source | Pinned Revision | License | Manifest / GT SHA-256 (prefix) |
|---|---|---|---|---|
| Canonical Round-Trip (`n=76`) | Programmatic synthetic generator (9 formats) | In-harness | CC0-1.0 | `49c80cbb3bd6f17c` (GT) |
| `SpreadsheetBench V2` (`n=60`) | `github.com/KAKA22/SpreadsheetBench-v2` (`spreadsheetbench-v2.zip`, seed `20260401`) | `639f0bb8ddcc` | MIT | `17147ef9578cd57c` (archive) |
| `jgm/pandoc` Torture (`n=127`) | `github.com/jgm/pandoc` (`82` DOCX + `45` ODT + `.native` golden ASTs) | `94dc4a9f4f27` | GPL-2.0-or-later *(local only)* | `66b00bb2cb21c7c1` (GT) |

Complete run provenance digests (`2026-12-25T01:10:39Z`, `Darwin arm64`):

```text
markitai_after_commit:   025421bfaee850aa38090c1bfdcf8f80ad3b7e61
markitai_before_commit:  84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:   767ea41753c84b3442420744b99fdfb9734ada77283a0c34d5d3e4fb7d75867b
markitai_before_binary:  1d723fae540cec36a888e628342afa169329421d3e5f66b2c0af77945f13287e
anydoc_stock_binary:     07bc1a15ad30671ea3493bef9e92dac21647d6f66c8782fa07bd19b62f30235d
cargo_lock_sha256:       b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
scorer_binary_sha256:    ef028b6550d95f3956f631e30279904ebf871f57e68de649bf239e2b08bf7d65
corpus_manifest_sha256:  a6886bb1b3560a22bb6d1f1b649307aa18dc7ba817b2f7e95713ceabffc72d10
```

</details>
