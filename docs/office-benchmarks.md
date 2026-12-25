---
pageClass: compact-tables
---

# Office Document Benchmarks

Markitai converts 9 Office, OpenDocument, and RTF formats (`DOCX`, `PPTX`, `XLSX`, `ODT`, `ODS`, `ODP`, `RTF`, legacy `DOC`, and `XLS`) natively in Rust with zero Python, Node, or LibreOffice runtime. It favors Excel display-formatted values, explicit hidden-content warnings, and fast native startup over raw IEEE-754 float dumps.

> Cold timings measure the dedicated `markitai-office-bench` library driver (`default-features=false`, `Darwin arm64`); packaged CLI startup is outside this measurement.

## Key takeaways {#key-takeaways}

- **Zero errors across all `263` documents and `9` formats:** Only tool with `0` errors and `0` panics across Canonical (`76`), `SpreadsheetBench V2` (`60`), and `jgm/pandoc` Torture (`127`), whereas `anydoc-stock` and `kreuzberg` fail `3/3` legacy `.doc` files and `kreuzberg` errors on `1/82` DOCX files.
- **`6.1–9.0 ms` cold benchmark-driver startup (`11–15 MiB` RSS):** The native Rust driver runs `5.8×–8.3×` faster than `kreuzberg`, `46×` faster than `markitdown`, and `148×–183×` faster than `docling` (`1,325–1,371 ms`).
- **Display rounding trades against raw-float scoring:** Excel display formatting lowers Markitai's raw `SpreadsheetBench V2` F1 (**0.642** vs. `kreuzberg` `0.819`), while cached-workbook text recall reaches `1.0000` and consuming 1:1 numeric recall reaches `0.9856` (`n=29`).

## At a glance {#at-a-glance}

<a id="real-world-stress"></a><a id="pandoc-torture"></a>

<BenchmarkChart id="office-docx-quality" />

### Spreadsheet fidelity {#spreadsheetbench-v2}

| Tool | Raw F1 ↑ | Sheets ↑ | Text recall ↑ | Num. presence ↑ | 1:1 recall ↑ | Formula ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Markitai** | 0.642 | **1.000** | **1.0000** | 0.9862 | 0.9856 | **0.613** |
| `anydoc-stock` | 0.678 | 0.583 | 0.9176 | 0.9858 | 0.9856 | 0.000 |
| `kreuzberg` | **0.819** | **1.000** | **1.0000** | **1.0000** | **1.0000** | 0.000 |
| `markitdown` | 0.436 | **1.000** | 0.9894 | 0.9998 | 0.9998 | 0.000 |
| `docling` | 0.649 | 0.255 | 0.9150 | 0.9962 | 0.9962 | 0.000 |

`SpreadsheetBench V2` denominators: raw F1 and sheet completeness cover all `60` workbooks, text recall covers `53` cached-only workbooks, both numeric columns cover `29` cached-only numeric workbooks, and formula retention covers `7` workbooks with uncalculated formulas. Because `openpyxl(data_only=True)` emits raw IEEE-754 floats, Excel display rounding penalizes Markitai on strict raw tokens relative to `kreuzberg` (`0.819`), while Markitai is the sole tool preserving `=FORMULA` text.

<a id="cold-and-anydoc-delta"></a>

### Speed and memory {#latency-and-memory}

<BenchmarkChart id="office-cold-start" />

Warm library medians are `0.09–1.55 ms` across canonical formats and `0.65 ms` (`p95 43.3 ms`) on `SpreadsheetBench V2` at `110.9 MiB` worker RSS (vs. `kreuzberg` `1.67 ms` / `p95 33.2 ms` / `112.3 MiB` and `docling` `9.47 ms` / `p95 590.8 ms` / `586.0 MiB`); see [Conversion performance](./performance.md).

<a id="canonical-overview"></a><a id="canonical-suite"></a>

### Changes since baseline {#before-vs-after}

<BenchmarkChart id="office-meta-delta" />

Across all `9` canonical formats (`76` fixtures), Markitai reaches `1.000` S3-F1 on `DOCX`/`ODT`/`ODP`/`RTF`/`DOC`/`XLS`, `0.892` on `ODS`, `70/70` (`100.0%`) Title/Author metadata across OOXML/ODF/RTF, and `1.000` Excel hyperlink recall (peers `0.000`), while `anydoc-stock` scores slightly higher raw S3-F1 on `PPTX` (`0.939` vs. `0.925`) and `XLSX` (`0.940` vs. `0.924`) by omitting slide comments, single-sheet headings, and hyperlinks.

## Which tool? {#which-tool}

| If you need | Consider |
|---|---|
| Nine-format coverage and Excel display values | **Markitai** |
| Raw spreadsheet floats | `kreuzberg` |
| Pandoc-style publishing ASTs | Pandoc |
| Default hidden-slide/sheet omission | Docling |

<a id="full-results"></a><a id="hidden-content-policy"></a>

## Methodology {#methodology}

<details>
<summary>Measurement protocol, fairness and dataset caveats</summary>

- **Execution.** Single-session interleaved warm workers (`WARM_ROUNDS=3`, `Darwin arm64`, `TZ=UTC`, isolated `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`) plus separate 5-round cold spawn-to-exit sweeps (`COLD_ROUNDS=5`). Worker peak RSS covers the full warm run, separate from cold single-file RSS.
- **Driver scope.** Cold Markitai timings invoke `markitai-office-bench` (`default-features=false`, library-only); the full packaged `markitai` CLI was outside the cold sweep.
- **Shared engine.** Native PresentationML reader in `formats/office.rs` for PPTX; patched `anydoc 0.2.4` plus Markitai rendering (`formats/native.rs`), OLE2 repair (`compound.rs`), and metadata (`formats/office_meta.rs`) for the other 8 formats; unpatched crates.io `anydoc-stock 0.2.4` benchmarked side by side. See [Implemented readers](./formats.md#implemented-readers).
- **Canonical coverage.** `76` programmatic fixtures across `16 DOCX`, `14 PPTX`, `14 XLSX`, `8 ODT`, `6 ODS`, `6 ODP`, `6 RTF`, `3 DOC`, and `3 XLS`; Title/Author metadata covers `70` eligible OOXML/ODF/RTF documents.
- **Stock comparison.** Omitting single-sheet headings (`Sec-Comp 0.214` vs. `1.000`), hyperlinks (`0.000` vs. `1.000`), and slide comments avoids extra tokens in raw shingle scoring, accounting for `anydoc-stock`'s small raw S3-F1 edge on canonical `PPTX` (`0.939` vs. `0.925`), `XLSX` (`0.940` vs. `0.924`), and `SpreadsheetBench V2` (`0.678` vs. `0.642`).
- **Spreadsheet references.** `openpyxl(data_only=True)` emits raw IEEE-754 values capped at `400 × 40` cells per sheet; `13/60` workbooks exceed `400` rows while extractors emit complete sheets.
- **Numeric matching.** On the `n=29` cached-only numeric workbooks, tolerant numeric presence permits reuse of matching document-wide tokens, whereas consuming one-to-one multiset recall (`0.9856` for Markitai and `anydoc-stock`) prevents token reuse; neither proves exact cell-coordinate alignment.
- **Formula split.** Separates `53` cached-only workbooks (Markitai S3-F1 `0.668`) from `7` workbooks missing `<v>` (Markitai retains `=FORMULA` text at `0.613` vs. `0.000` for peers, trading against strict raw-value F1 `0.443`).
- **Pandoc reference.** Golden `.native` ASTs generate the reference Markdown for `82` DOCX and `45` ODT fixtures (Markitai ODT `0.916` vs. `kreuzberg` `0.872`); `pandoc*` (`0.981`/`0.982`) is a ceiling reference excluded from independent ranking.
- **Pandoc runtime and license.** GPL-2.0+ local peer only; worker points `PYPANDOC_PANDOC` to official arm64 `pandoc 3.15` because `pypandoc-binary 1.17` bundled an x86_64 macOS executable.
- **Legacy DOC.** macOS `textutil` stripped `<a href>` URL bytes from `canon_doc_02_textedit_table_links.doc` (`Link-R = 0.000` reflects the exporter); real Word 97 `HYPERLINK` fields and `Data`-stream records are exercised by `vendor/anydoc` unit tests.
- **Hidden content.** Markitai skips Word `w:vanish`, ODT hidden text, and `tracked_del`, retains `tracked_ins`, emits hidden slides, slide comments, and non-cache hidden sheets/rows with warnings, and skips verified `veryHidden` add-in XML caches (`__FDSCACHE__`, `XLinkMeta`) with warnings.
- **Scoring and regressions.** CJK-aware NFKC 3-shingle F1 (`S3-F1`), sheet completeness (`Sec-Comp`), text-word recall, and normalized exact metadata; versus `84fdad67`, canonical warm medians added `+0.002–0.042 ms` (Pandoc DOCX `+0.014 ms`, `.doc` `-0.021 ms`, `SpreadsheetBench V2` `-0.004 ms`) and cold driver medians added `+0.26–1.23 ms` on DOCX/PPTX/XLSX/RTF while improving `-0.31 ms` on ODT.
- **Tool versions.** Rust (`rustc 1.100.1`): `markitai` (`a26c00f4`, `84fdad67`), `anydoc-stock 0.2.4`. Python (`3.13.18`) / Haskell: `kreuzberg 4.10.4`, `markitdown 0.1.10`, `docling 2.159.2`, `mammoth 1.13.1` + `markdownify 1.2.4`, `pypandoc-binary 1.17` + `pandoc 3.15`.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>CI gates, dataset revisions and SHA-256 provenance</summary>

```sh
cargo test -p markitai-core --locked office_structural_gate
```

| Corpus | Source | Revision | License | Manifest/GT SHA-256 prefix |
|---|---|---|---|---|
| Canonical (`n=76`) | Programmatic synthetic generator (9 formats) | In-harness | CC0-1.0 | `49c80cbb3bd6f17c` (GT) |
| `SpreadsheetBench V2` (`n=60`) | `github.com/KAKA22/SpreadsheetBench-v2` (seed `20260401`) | `639f0bb8ddcc` | MIT | `17147ef9578cd57c` (zip) |
| `jgm/pandoc` Torture (`n=127`) | `github.com/jgm/pandoc` (`82` DOCX + `45` ODT) | `94dc4a9f4f27` | GPL-2.0+ (local only) | `66b00bb2cb21c7c1` (GT) |

```text
markitai_after_commit:   a26c00f4baf2acc4bc6522405bed1cdb563d7df7
markitai_before_commit:  84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:   199f9af786e50b26af7f2192e05ba4aa01883bd10f3714121c9292415221d3b7
markitai_before_binary:  1d723fae540cec36a888e628342afa169329421d3e5f66b2c0af77945f13287e
anydoc_stock_binary:     07bc1a15ad30671ea3493bef9e92dac21647d6f66c8782fa07bd19b62f30235d
cargo_lock_sha256:       7fc57a9facb8bc3ce3e5743c73bc0d9c8cf9bc9f8dd1a3beaaf1102d47196ef2
scorer_binary_sha256:    ef028b6550d95f3956f631e30279904ebf871f57e68de649bf239e2b08bf7d65
corpus_manifest_sha256:  a6886bb1b3560a22bb6d1f1b649307aa18dc7ba817b2f7e95713ceabffc72d10
```

</details>
