---
pageClass: compact-tables
---

# PDF Extraction Benchmarks

Markitai converts digital-native and scanned PDFs to clean Markdown natively in Rust (embedding patched `pdf-inspector 1.25.2`, 38 `formats/pdf` layout/sanitization modules, `lopdf`, CoreGraphics/`hayro` rendering, and local `qppocr` Metal/CPU or macOS Vision OCR) with zero Python, Node, or Java runtime. It prioritizes high CPU throughput, strong table/heading/multi-column fidelity, explicit hidden-text sanitization (`security.pdf_sanitize`), and single-binary deployment over multi-gigabyte neural stacks or VLM equation synthesis.

> [!NOTE]
> **Measurement scope:** Except where explicitly marked cross-session (historical `baseline-84fdad67` `markitai-ocr-vision` rows), all configurations ran in one single-session interleaved benchmark on `Darwin arm64` (18 cores, `TZ=UTC`, isolated `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH`) across **1,703 unique PDFs (`2,484` unique pages)** from 4 public benchmarks (`OpenDataLoader-200`, `Upstage DP-Bench`, `READoc-100`, and full `olmOCR-Bench` with `8,413` assertions and Playwright+KaTeX math verification). Clean release binary `2c318922` (`41.42 MiB`, `git_dirty=false`) is compared against clean baseline `84fdad67`, unpatched crates.io `pdf-inspector 1.25.2` (shared-engine disclosure), 7 Tier A CPU peers, and Tier B GPU/OCR configurations (`docling-mps`, `docling-mps-ocr`, `markitai-ocr-paddle`, and `markitai-ocr-vision`). Subsequent post-review security and content-preservation hardening keeps ODL-200 unchanged (`0.870`) while tightening single-page margin filtering to preserve numbered footnotes, invoice totals, dates, and `doi:` lines (`olmOCR headers_footers` `57.9%` vs `49.2%` baseline).

## Key Takeaways {#key-takeaways}

- **#1 non-Docling on `OpenDataLoader-200` (`0.874` / `0.870`) & `DP-Bench` (`0.874` Tab-F1):** `markitai-ocr-paddle` (`Metal GPU`) leads all non-Docling configurations at **`0.874`** overall (`0.915` NID, `0.840` TEDS), while pure-CPU `markitai-native` scores **`0.870`** (`0.820` TEDS, `0.784` MHS, **`0.874`** DP-Bench Tab-F1) — beating `pymupdf4llm` (`0.863`, `0.773` TEDS) at **`15.3×` higher mean speed** (`0.0042` vs `0.0644 s/pg`; `21.5×` lower warm p50) and `2.4×` lower RSS (`337` vs `797 MiB`).
- **#1 among all 9 CPU tools on full `olmOCR-Bench` (`1,403` PDFs / `8,413` assertions):** `markitai-native` leads every CPU peer at **`38.6%`** overall (8-bucket), **`39.8%`** digital macro (5-split), **`96.2%`** `baseline` split (`1,341/1,394`; `96.0%` across all `1,403` `baseline`-type assertions), and **`41.9%`** on matched Digital-200 — ahead of `pymupdf4llm` (`36.6%` / `38.5%` / `37.3%`) at **`17.8×` higher mean speed** (`0.0068` vs `0.1202 s/pg`) and ahead of unpatched `pdf-inspector-stock` by **`+6.2pp`** overall (`+24.9pp` on `long_tiny_text`, `+15.8pp` on `baseline`, `+7.9pp` on `multi_column`).
- **#1 multi-page throughput on `READoc-100` (`881` pages):** `markitai-native` sustains **`376.3 p/s`** (`1.28 ms/pg` p50, `0.0027 s/pg`, `0` errors) with **`0.906` BoW-F1** (`+0.046` vs baseline) — **`32.7×` faster than `pymupdf4llm`** (`11.5 p/s`) and **`13.9×` faster than `docling-mps`** on matched `READoc-20` (`0.0046` vs `0.0644 s/pg` across the exact same `138` pages), while `kreuzberg` (`0.910` NID) and `docling-mps` (`0.903` NID) lead raw reading-order NID on multi-page academic layouts.
- **Honest Tier B GPU/neural & scanned-math boundaries:** `docling-mps` (Tier B Apple Silicon MPS GPU, `1,354.7 MiB` / `1.32 GiB` on-disk stack, `5.11 s` cold start) leads neural layout quality (`0.887` ODL-200, `59.4%` Digital-200, `25.5%` `old_scans` with `rapidocr`). On `old_scans` alone (`98`p), `markitai-ocr-paddle` (`Metal GPU`, `21.5%`, `0.348 s/pg`, `318 ms` cold) and `markitai-ocr-vision` (`21.5%`, `0.732 s/pg`, `0 MiB` models) run **`2.8×–5.9×` faster** than `docling-mps-ocr` (`2.045 s/pg`, `7,408 MiB` RSS); across all `134` scanned PDFs (`98`p `old_scans` + `36`p `old_scans_math`), the averages are `0.280` and `0.616` vs `1.782 s/pg` (`2.9×–6.4×`). Every plain-text local OCR engine scores **`0.0%`** on `old_scans_math` (`0/458`, requires LaTeX `$...$`/`$$...$$`) and digital `arxiv_math` (except `liteparse` at `64.4%`); use `--ocr --llm` for scanned math and cursive historical manuscripts.

## Which Tool Fits Your Workload? {#which-tool}

| If you need… | Consider |
|---|---|
| Fast CPU digital PDF conversion (`237–376 p/s`, `17.2 ms` cold start, `41.4 MiB` single binary, zero Python/AGPL), #1 CPU `olmOCR-1403`, strong tables/headings, and hidden-text sanitization | **Markitai (`native`)** |
| Mixed digital + scanned PDFs with fast local offline OCR (`0.874` ODL-200, `318 ms` cold, `84.6 MiB` total footprint on Metal/CPU) | **Markitai (`--ocr`, Paddle)** or **macOS Vision** (`0 MiB` bundled models) |
| Highest GPU neural layout/table accuracy (`0.887` ODL-200, `59.4%` Digital-200, `25.5%` `old_scans`) when `1.32 GiB` disk footprint, `~5 s` cold start, and `5.9×–52×` slower speed are acceptable | **`docling-mps`** *(Tier B GPU)* |
| Highest raw multi-page NID on `READoc-100` (`0.910`) at low RSS (`188 MiB`) when Markdown table extraction is not needed (`0.018` ODL TEDS) | **`kreuzberg`** |
| Born-digital arXiv LaTeX equation recovery (`64.4%` `arxiv_math`) when Markdown tables and headings are not needed (`0.000` TEDS/MHS) | **`liteparse`** |
| Cursive historical manuscripts or scanned LaTeX equations (`old_scans_math`) | **Markitai with VLM (`--ocr --llm`)** |

**Shared-engine & license disclosures:** Markitai embeds vendored, patched `pdf-inspector 1.25.2` alongside 38 `formats/pdf` modules; unpatched crates.io `pdf-inspector-stock 1.25.2` is benchmarked on every digital stratum below to isolate Markitai's net uplift. `pymupdf4llm` is `AGPL-3.0` and ran strictly inside an isolated local `.venv`; Markitai (`LicenseRef-MITNC-1.0`) ships zero AGPL or GPL dependencies.

## At a Glance {#at-a-glance}

Each table below shows current clean `markitai` (`2c318922`) alongside peers measured in the same session (`↓` means lower is better). Tier A runs strictly on CPU with zero neural weights; Tier B uses GPU neural layout models or local OCR. Expand [Full Results](#full-results) for all configurations, baseline `84fdad67` rows, and full quantiles.

### Stratum 1: Digital-Native Tables & Headings (`OpenDataLoader-200` & `DP-Bench`) {#stratum-1-hero}

`OpenDataLoader-200` (`Apache-2.0`) and `Upstage DP-Bench` (`MIT`) share the exact same `200` byte-identical single-page PDFs with distinct ground truths and scorers (`DP-Bench` scored with `filter_by_gt_area=False` for Markdown-only extractors).

<BenchmarkChart id="pdf-odl-frontier" />

| Tool | Tier / Device | ODL Overall | ODL NID | ODL TEDS | ODL MHS | DP Tab-F1 | Mean s/pg ↓ | RSS (MiB) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | B (Metal GPU) | **0.874** | **0.915** | **0.840** | 0.771 | 0.864 | 0.0276 | 956 |
| **`markitai-native`** | A (CPU NEON) | **0.870** | 0.907 | **0.820** | **0.784** | **0.874** | 0.0042 | 337 |
| `pdf-inspector-stock` | A (CPU NEON) | 0.870 | 0.911 | 0.800 | 0.777 | 0.864 | **0.0033** | 175 |
| `pymupdf4llm` | A (CPU) | 0.863 | 0.902 | 0.773 | 0.779 | 0.857 | 0.0644 | 797 |
| `kreuzberg` | A (CPU) | 0.691 | 0.852 | 0.018 | 0.485 | 0.033 | 0.0086 | 94 |
| `markitdown` | A (CPU) | 0.589 | 0.844 | 0.273 | 0.000 | 0.169 | 0.0565 | 304 |
| `pypdf` | A (CPU) | 0.578 | 0.872 | 0.000 | 0.000 | 0.000 | 0.0077 | 129 |
| `liteparse` | A (CPU) | 0.572 | 0.861 | 0.000 | 0.000 | 0.000 | 0.0036 | **91** |
| `pdfplumber` | A (CPU) | 0.562 | 0.846 | 0.000 | 0.000 | 0.000 | 0.0336 | 226 |
| `docling-mps` *(GPU neural)* | B (MPS GPU) | *0.887* | *0.903* | *0.884* | *0.834* | *0.897* | *0.1702* | *1,277* |

`markitai-native` runs **`40.4×` faster** than `docling-mps` (`0.0042` vs `0.1702 s/pg`) and **`15.3×` faster** than `pymupdf4llm` (`0.0042` vs `0.0644 s/pg`) while outscoring `pymupdf4llm` across ODL Overall, NID, TEDS (`+0.047`), Cell-F1 (`0.786` vs `0.628`), MHS, and DP-Bench Tab-F1.

### Stratum 2: Multi-Page Digital PDFs (`READoc-100`, `881` Pages) {#stratum-2-hero}

`100` multi-page MIT PDFs (`50` GitHub docs, `332`p + `50` arXiv papers, `549`p; `2` interleaved rounds). Only `1` of the `100` ground-truth documents contains an HTML/Markdown table eligible for TEDS (`n=1`).

<BenchmarkChart id="pdf-readoc-speed" />

| Tool | All NID | BoW-F1 | All MHS | TEDS (`n=1`) | Throughput (p/s) ↑ | Warm p50 (ms/pg) ↓ | RSS (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native`** | 0.834 | 0.906 | 0.485 | 0.227 | **376.3** | **1.28** | 1,850 |
| `pdf-inspector-stock` | 0.830 | 0.888 | 0.526 | 0.000 | 370.2 | 1.45 | 547 |
| `pymupdf4llm` | 0.846 | 0.885 | **0.618** | **0.601** | 11.5 | 59.46 | 1,337 |
| `kreuzberg` | **0.910** | 0.943 | 0.467 | 0.000 | 104.8 | 5.92 | 188 |
| `liteparse` | 0.871 | **0.960** | 0.001 | 0.000 | 254.7 | 2.17 | **187** |
| `pypdf` *(1 err)* | 0.884 | 0.707 | 0.002 | 0.000 | 112.6 | 5.76 | 248 |

- **Matched `READoc-20` vs. `docling-mps` (`10` GitHub + `10` arXiv, `138`p):** `docling-mps` scores `0.903` NID / `0.923` BoW-F1 / `0.676` MHS (`0.0644 s/pg`, `1,906 MiB` subset RSS) vs. `markitai-native` `0.805` / `0.884` / `0.497` (`0.0046 s/pg` recomputed strictly on the matched `138` pages — **`13.9×` faster**).

### Stratum 3: Full `olmOCR-Bench` (`1,403` PDFs) & Stratified `Digital-200` {#stratum-3-hero}

All `1,403` official PDFs (`8,413` unit assertions across 7 splits + `1,394`-assertion `baseline` split, with Playwright+KaTeX math rendering on LaTeX-delimiter candidates) plus SHA-256-pinned `Digital-200` (`40 × 5` digital splits) matched against Tier B `docling-mps`.

<BenchmarkChart id="pdf-olmocr-cpu" />

| Tool | Overall (8) | Digital (5) | `multi_column` | `headers_footers` | `table_tests` | `long_tiny_text` | `arxiv_math` | `baseline` (1,394) | Digital-200 | Mean s/pg ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native`** | **38.6%** | **39.8%** | 57.1% | 60.4% | 46.1% | 35.5% | 0.0% | **96.2%** | **41.9%** | 0.0068 |
| `pymupdf4llm` | 36.6% | 38.5% | **65.6%** | 38.7% | **60.5%** | 27.8% | 0.0% | 87.2% | 37.3% | 0.1202 |
| `pdf-inspector-stock` | 32.4% | 33.1% | 49.2% | **62.1%** | 43.4% | 10.6% | 0.0% | 80.4% | 35.6% | **0.0043** |
| `kreuzberg` | 32.3% | 31.6% | 58.0% | 60.3% | 0.3% | 39.4% | 0.0% | 87.3% | 30.8% | 0.0169 |
| `pypdf` | 30.3% | 28.4% | 54.6% | 39.9% | 0.1% | **47.3%** | 0.0% | 87.3% | 28.3% | 0.0139 |
| `markitdown` | 28.7% | 25.8% | 39.3% | 38.8% | 19.9% | 31.2% | 0.0% | 86.8% | 26.5% | 0.0770 |
| `liteparse` | 28.2% | 25.1% | 10.9% | 32.9% | 0.1% | 17.0% | **64.4%** | 87.3% | 22.0% | 0.0062 |
| `pdfplumber` | 20.0% | 12.0% | 10.0% | 42.2% | 0.1% | 7.7% | 0.0% | 86.8% | 10.2% | 0.0507 |
| `docling-mps` *(Tier B, Digital-200)* | — | — | *75.7%\** | *92.2%\** | *68.9%\** | *60.1%\** | *0.0%\** | *93.5%\** | *59.4%* | *0.3443* |

*\*`docling-mps` split rates and `0.3443 s/pg` come from the matched `Digital-200` subset (`baseline` `199` assertions, `2,785 MiB` subset RSS; `52×` slower than `markitai-native`'s matched `0.0066 s/pg` on Digital-200).*

### Stratum 4: Scanned PDFs (`old_scans` & `old_scans_math`), Cold Startup & Footprint {#stratum-4-hero}

`old_scans` (`98` historical PDFs, `526` assertions) and `old_scans_math` (`36` PDFs, `458` math assertions; `134` scanned PDFs combined). Because `old_scans_math` pages run faster than `old_scans`, both `old_scans` (`98`p) and combined `134`p mean speeds are reported separately. On-disk footprints show `binary/pkg + models` in `MiB` (`1,048,576` B; excluding Python/Node runtimes for peer packages).

| Tool | Device (Verified) | `old_scans` (526) | `old_scans_math` | `baseline` (134) | Cold 1st / Warm 2nd (ms) ↓ | `old_scans` 98p / All 134p (s/pg) ↓ | RSS (MiB) ↓ | Disk (MiB) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-ocr-paddle`** | Metal GPU *(4 models)* | **21.5%** | 0.0% | 89.6% | **318 / 230** | **0.348 / 0.280** | 3,388 | 41.4 + 43.1 |
| **`markitai-ocr-paddle` (CPU)** | NEON CPU | **21.5%** | 0.0% | 89.6% | 495 / 446 | 0.938 / 0.764 | 3,238 | 41.4 + 43.1 |
| **`markitai-ocr-vision`** | Vision ANE/GPU *(helper)* | **21.5%** | 0.0% | 85.8% | 24,867\* / 534 | 0.732 / 0.616 | 2,629† | **41.4 + 0** |
| `docling-mps-ocr` | MPS + RapidOCR CPU | **25.5%** | 0.0% | **97.8%** | 4,801 / 969 | 2.045 / 1.782 | 7,408 | 849.3 + 505.5 |

*\*Vision true cold E5RT compile via fresh basename + fresh ad-hoc `codesign`; cached-binary cold = `571.4 ms`. †Coordinator `RUSAGE_SELF` (Vision executes in its killable helper subprocess). Digital probe (`01030000000001.pdf`) cold 1st / warm 2nd: `markitai-native` `17.2 / 2.1 ms` (`41.4 MiB`) vs. `pymupdf4llm` `420.8 / 63.4 ms` (`190.1 MiB`) and `docling-mps` `5,106.5 / 63.4 ms` (`1,354.7 MiB`).*

All local plain-text OCR engines score `0.0%` on `old_scans_math` because `olmOCR-Bench`'s `MathTest` requires LaTeX delimiters (`$...$`/`$$...$$`), and many `old_scans` pages are 18th/19th-century cursive manuscripts. Use `--ocr --llm` for scanned math and cursive handwriting. For standalone image OCR, CJK zero-config accuracy, and SROIE receipts, see [Images & Local OCR Benchmarks](./ocr-benchmarks.md); for CLI concurrency and caching, see [Conversion performance](./performance.md).

## What Improved Since Baseline (`84fdad67` → `2c318922`) {#before-vs-after}

Paired single-session comparison between clean baseline `84fdad67` and upgraded `2c318922` across all `1,703` unique PDFs (`markitai-ocr-vision` `84fdad67` is a cross-session historical reference from the prior `baseline-84fdad67` run, marked `‡` below):

- **Major table & heading gains on `ODL-200` and `DP-Bench`:** `markitai-native` ODL Overall rose **`+0.020`** (`0.850 → 0.870`), ODL TEDS **`+0.076`** (`0.744 → 0.820`, overtaking unpatched `pdf-inspector-stock` `0.800`), ODL MHS **`+0.045`** (`0.739 → 0.784`), DP-Bench Tab-F1 **`+0.039`** (`0.835 → 0.874`), and DP-Bench TEDS(all) **`+0.063`** (`0.748 → 0.811`). `markitai-ocr-paddle` jumped **`+0.040`** ODL Overall (`0.834 → 0.874`), **`+0.158`** TEDS (`0.682 → 0.840`), and **`+0.140`** DP Tab-F1 (`0.724 → 0.864`).
- **Full `olmOCR-1403` rose to #1 CPU (`+2.3pp` overall / `+3.7pp` digital / `+5.5pp` Digital-200):** Overall `36.2% → 38.6%`, Digital `36.1% → 39.8%`, `headers_footers` **`+11.2pp`** (`49.2% → 60.4%`), `long_tiny_text` **`+4.5pp`** (`31.0% → 35.5%`), `table_tests` **`+2.9pp`** (`43.2% → 46.1%`), and Digital-200 `36.4% → 41.9%` (`multi_column` stayed essentially flat at `57.4% → 57.1%`, `-0.2pp`).
- **`READoc-100` BoW-F1 `+0.046` & TEDS (`n=1`) `0.000 → 0.227`:** BoW-F1 climbed `0.860 → 0.906`, MHS `0.474 → 0.485`, and NID `0.832 → 0.834` while sustaining `376.3 p/s` throughput (`-1.0%` vs `379.9 p/s`); note that only `1` of `100` READoc ground-truth docs is table-eligible for TEDS (`n=1`).
- **Sanitizer warning count reductions, scanned-PDF & asset fixes:** Total `pdf_sanitize` warnings dropped `37 → 3` on ODL-200 (`18 → 3` docs; ground-truth visibility is not annotated across all 200 PDFs — of the 3 remaining ODL warnings, 2 report unresolved soft-mask/blending visibility and 1 omits 2 hidden spans, while verified false positives such as ACL `09f90a8f…` and white-on-banner pages were eliminated), `195 → 68` on `olmOCR-1403`, and `2 → 0` on `READoc-100`. Forced OCR on digital pages with white-on-banner text dropped `15 → 0` on ODL `ocr-paddle`; double `.jpg.jpg` asset paths dropped `46 → 0`. Against the separate historical `baseline-84fdad67` run (`‡` cross-session, not paired in the final run), `markitai-ocr-vision` recorded `1.606 → 0.732 s/pg` on `old_scans` 98p (`1.243 → 0.616 s/pg` on combined 134p; pass rate `20.7% → 21.5%`).
- **Small warm-latency cost & faster cold start:** Warm per-page median added `+0.10 ms` on ODL-200 (`2.48 → 2.58 ms/pg`), `+0.04 ms` on READoc-100 (`1.24 → 1.28 ms/pg`), and `+0.01 ms` on `olmOCR-1403` (`3.72 → 3.73 ms/pg`), while digital cold startup improved from `46.0 ms` to **`17.2 ms`**.

<details>
<summary>Full 84fdad67 → 2c318922 and vs. stock pdf-inspector 1.25.2 audit table + targeted spot checks</summary>

| Stratum & Metric | Stock `1.25.2` | `84fdad67` | `2c318922` | `84fdad67 → 2c318922` | vs. Stock |
|---|---:|---:|---:|---:|---:|
| ODL-200 Overall (`markitai-native`) | 0.870 | 0.850 | **0.870** | **+0.020** | +0.000 |
| ODL-200 NID / Reading Order | 0.911 | 0.901 | **0.907** | **+0.006** | -0.004 |
| ODL-200 TEDS (Tables) | 0.800 | 0.744 | **0.820** | **+0.076** | **+0.020** |
| ODL-200 Table Cell-F1 | 0.805 | 0.759 | **0.786** | **+0.027** | -0.019 |
| ODL-200 MHS (Headings) | 0.777 | 0.739 | **0.784** | **+0.045** | **+0.007** |
| DP-Bench NID (`markitai-native`) | 0.909 | 0.895 | **0.901** | **+0.005** | -0.009 |
| DP-Bench Tab-F1 (`markitai-native`) | 0.864 | 0.835 | **0.874** | **+0.039** | **+0.010** |
| DP-Bench TEDS(all) (`markitai-native`) | 0.805 | 0.748 | **0.811** | **+0.063** | **+0.006** |
| ODL-200 Overall (`markitai-ocr-paddle`) | — | 0.834 | **0.874** | **+0.040** | **+0.004** |
| ODL-200 NID / TEDS (`markitai-ocr-paddle`) | — | 0.896 / 0.682 | **0.915 / 0.840** | **+0.019 / +0.158** | **+0.004 / +0.040** |
| DP-Bench Tab-F1 / TEDS(all) (`ocr-paddle`) | — | 0.724 / 0.704 | **0.864 / 0.833** | **+0.140 / +0.129** | +0.000 / **+0.028** |
| READoc-100 All NID / BoW-F1 | 0.830 / 0.888 | 0.832 / 0.860 | **0.834 / 0.906** | **+0.002 / +0.046** | **+0.004 / +0.018** |
| READoc-100 All MHS / TEDS (`n=1`) | 0.526 / 0.000 | 0.474 / 0.000 | **0.485 / 0.227** | **+0.011 / +0.227** | -0.041 / **+0.227** |
| `olmOCR-1403` Overall (8) / Digital (5) | 32.4% / 33.1% | 36.2% / 36.1% | **38.6% / 39.8%** | **+2.3pp / +3.7pp** | **+6.2pp / +6.8pp** |
| `olmOCR-1403` `multi_column` (884) | 49.2% | 57.4% | **57.1%** | -0.2pp | **+7.9pp** |
| `olmOCR-1403` `headers_footers` (760) | 62.1% | 49.2% | **60.4%** | **+11.2pp** | -1.7pp |
| `olmOCR-1403` `table_tests` (1,022) | 43.4% | 43.2% | **46.1%** | **+2.9pp** | **+2.6pp** |
| `olmOCR-1403` `long_tiny_text` (442) | 10.6% | 31.0% | **35.5%** | **+4.5pp** | **+24.9pp** |
| `olmOCR-1403` `baseline` split (1,394) | 80.4% | 96.0% | **96.2%** | **+0.2pp** | **+15.8pp** |
| `olmOCR` Digital-200 (`40×5` matched) | 35.6% | 36.4% | **41.9%** | **+5.5pp** | **+6.3pp** |
| `olmOCR` `old_scans` (`ocr-paddle` Metal) | — | 20.9% (`ord 13.0%`) | **21.5%** (`ord 13.6%`) | **+0.6pp** (`+0.6pp`) | — |
| `olmOCR` `old_scans` (`ocr-vision` ANE)‡ | — | 20.7% (`1.606` / `1.243 s/pg`)‡ | **21.5%** (`0.732` / `0.616 s/pg`) | **+0.8pp** *(cross-session)*‡ | — |

*‡Cross-session historical baseline from the earlier `baseline-84fdad67` run (not re-executed in the `2c318922` scanned session); speeds show `old_scans` 98p / combined 134p.*

**Targeted document spot checks (`84fdad67` → `2c318922`, including tracked regressions):**
- `01030000000018.pdf` (dot-leader TOC): NID `0.000 → 0.777`, MHS `0.000 → 0.769` (eliminated false scanned-PDF failure).
- `01030000000165.pdf` (fill-in ruled table): TEDS `0.000 → 0.952`, MHS `0.481 → 0.872`; `01030000000149.pdf`: TEDS `0.000 → 0.953`, NID `0.800 → 0.892`; `01030000000197.pdf`: TEDS `0.741 → 0.850`, MHS `0.448 → 0.954`, while NID declined `0.933 → 0.924` (stock `0.971`); `01030000000058.pdf`: MHS `0.448 → 0.945`; `01030000000147.pdf`: MHS `0.392 → 0.730`.
- Known tracked regression — `01030000000107.pdf`: NID fell `0.438 → 0.407` (stock `0.441`), with MHS `0.000` vs. stock `0.755`.
- ACL paper `multi_column/09f90a8f…` (verified sanitizer false positive): `0 chars` (false hidden-text error) → `432 chars` (`ok`); ODL double `.jpg.jpg` docs: `46 → 0`; ODL `ocr-paddle` forced-OCR hidden-text pages: `15 → 0`; `READoc` `github_200317419.pdf`: `3,510 → 6,616 chars`; `github_161104156.pdf` H1 spacing restored (`ReproducibleDeepCompressiveSensing` → `Reproducible Deep Compressive Sensing`).

</details>

## Full Results {#full-results}

Expand any stratum below for all configurations (including baseline `84fdad67`), secondary metrics, timing quantiles, and footprint tables.

### Stratum 1: OpenDataLoader-200 & Upstage DP-Bench (`200` Shared PDFs) {#stratum-1-full}

<details>
<summary>All 12 configurations: ODL-200 (Overall, NID, NID-S, TEDS, TEDS-S, Cell-F1, MHS) & DP-Bench (NID, Tab-F1, TEDS)</summary>

Tier A configurations ran `3` interleaved warm rounds; Tier B (`markitai-ocr-paddle-*`, `docling-mps`) ran `1` warm pass. `DP-Bench` uses `filter_by_gt_area=False` (`55` ground-truth tables across `200` shared PDFs).

| Tool | Tier | ODL Overall | NID / NID-S | TEDS / TEDS-S | Cell-F1 | MHS | DP NID / Tab-F1 / TEDS(all) | Warm p50/p95 ms/pg | Mean s/pg | RSS (MiB) | Err/Emp | `pdf_sanitize` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `docling-mps` | B | **0.887** | 0.903 / 0.858 | **0.884 / 0.896** | **0.890** | **0.834** | 0.878 / **0.897 / 0.882** | 67.71 / 723.98 | 0.1702 | 1,277.4 | 0/0 | 0 |
| **`markitai-ocr-paddle-2c318922`** | B | 0.874 | **0.915** / 0.899 | 0.840 / 0.892 | 0.809 | 0.771 | 0.896 / 0.864 / 0.833 | 16.62 / 79.76 | 0.0276 | 956.2 | 0/0 | 3 |
| **`markitai-native-2c318922`** | A | 0.870 | 0.907 / 0.896 | 0.820 / 0.867 | 0.786 | 0.784 | 0.901 / 0.874 / 0.811 | 2.58 / 11.24 | 0.0042 | 337.2 | 1/1 | 3 |
| `pdf-inspector-stock` | A | 0.870 | 0.911 / **0.901** | 0.800 / 0.842 | 0.805 | 0.777 | **0.909** / 0.864 / 0.805 | **1.99 / 7.32** | **0.0033** | 174.7 | 0/2 | 0 |
| `pymupdf4llm` | A | 0.863 | 0.902 / 0.884 | 0.773 / 0.811 | 0.628 | 0.779 | 0.892 / 0.857 / 0.780 | 55.50 / 125.73 | 0.0644 | 796.6 | 0/0 | 0 |
| `markitai-native-84fdad67` | A | 0.850 | 0.901 / 0.889 | 0.744 / 0.793 | 0.759 | 0.739 | 0.895 / 0.835 / 0.748 | 2.48 / 10.83 | 0.0040 | 332.7 | 2/2 | 37 |
| `markitai-ocr-paddle-84fdad67` | B | 0.834 | 0.896 / 0.881 | 0.682 / 0.747 | 0.692 | 0.707 | 0.882 / 0.724 / 0.704 | 16.34 / 114.88 | 0.0320 | 1,011.0 | 0/0 | 39 |
| `kreuzberg` | A | 0.691 | 0.852 / 0.816 | 0.018 / 0.020 | 0.017 | 0.485 | 0.828 / 0.033 / 0.012 | 6.45 / 17.99 | 0.0086 | 94.0 | 0/0 | 0 |
| `markitdown` | A | 0.589 | 0.844 / 0.838 | 0.273 / 0.328 | 0.363 | 0.000 | 0.849 / 0.169 / 0.343 | 36.74 / 102.81 | 0.0565 | 304.4 | 0/0 | 0 |
| `pypdf` | A | 0.578 | 0.872 / 0.848 | 0.000 / 0.000 | 0.000 | 0.000 | 0.859 / 0.000 / 0.000 | 5.10 / 12.34 | 0.0077 | 128.8 | 0/0 | 0 |
| `liteparse` | A | 0.572 | 0.861 / 0.840 | 0.000 / 0.000 | 0.000 | 0.000 | 0.849 / 0.000 / 0.000 | 2.75 / 8.21 | 0.0036 | **90.5** | 0/0 | 0 |
| `pdfplumber` | A | 0.562 | 0.846 / 0.825 | 0.000 / 0.000 | 0.000 | 0.000 | 0.832 / 0.000 / 0.000 | 22.20 / 54.88 | 0.0336 | 226.2 | 0/0 | 0 |

</details>

### Stratum 2: Multi-Page `READoc-100` (`881` Pages) & Matched `READoc-20` {#stratum-2-full}

<details>
<summary>READoc-100 (7 configurations, GitHub & arXiv splits) and READoc-20 matched vs. docling-mps (8 configurations)</summary>

#### `READoc-100` (`50` GitHub `332`p + `50` arXiv `549`p = `881` Pages, `2` Interleaved Rounds)

| Tool | All NID | All NID-S | All BoW-F1 | All MHS | TEDS (`n=1`) | GitHub NID | arXiv NID | Warm p50/p95 ms/pg | Mean s/pg | Pages/s | RSS (MiB) | Err/Emp | `pdf_sanitize` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | 0.834 | 0.846 | 0.906 | 0.485 | 0.227 | 0.861 | 0.807 | 1.28 / 12.97 | 0.0027 | **376.3** | 1,849.7 | 0/0 | 0 |
| `markitai-native-84fdad67` | 0.832 | 0.844 | 0.860 | 0.474 | 0.000 | 0.856 | 0.808 | **1.24** / 12.99 | **0.0026** | 379.9 | 1,849.7 | 0/0 | 2 |
| `pdf-inspector-stock` | 0.830 | 0.854 | 0.888 | 0.526 | 0.000 | 0.848 | 0.812 | 1.45 / **4.58** | 0.0027 | 370.2 | 547.4 | 0/0 | 0 |
| `pymupdf4llm` | 0.846 | 0.848 | 0.885 | **0.618** | **0.601** | 0.865 | 0.826 | 59.46 / 236.47 | 0.0870 | 11.5 | 1,336.9 | 0/0 | 0 |
| `kreuzberg` | **0.910** | **0.911** | 0.943 | 0.467 | 0.000 | **0.970** | **0.851** | 5.92 / 16.13 | 0.0095 | 104.8 | 187.9 | 0/0 | 0 |
| `liteparse` | 0.871 | 0.870 | **0.960** | 0.001 | 0.000 | **0.970** | 0.772 | 2.17 / 10.21 | 0.0039 | 254.7 | **186.6** | 0/0 | 0 |
| `pypdf` | 0.884 | 0.884 | 0.707 | 0.002 | 0.000 | 0.920 | 0.849 | 5.76 / 18.70 | 0.0089 | 112.6 | 247.9 | 1/1 | 0 |

#### `READoc-20` Matched Subset (`10` GitHub + `10` arXiv, `138` Pages vs. `docling-mps`)

Timings below are recomputed strictly on the matched `138` pages (`READoc-20`). Peak RSS for Tier A tools reflects the full `READoc-100` worker process (`docling-mps` ran only on `READoc-20`).

| Tool | Tier | All NID | All BoW-F1 | All MHS | GitHub NID | arXiv NID | Matched Mean s/pg | Full-Run RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | A | 0.805 | 0.884 | 0.497 | 0.800 | 0.809 | 0.0046 | 1,849.7 |
| `markitai-native-84fdad67` | A | 0.807 | 0.845 | 0.492 | 0.805 | 0.809 | **0.0045** | 1,849.7 |
| `pdf-inspector-stock` | A | 0.810 | 0.887 | 0.533 | 0.810 | 0.810 | 0.0071 | 547.4 |
| `pymupdf4llm` | A | 0.825 | 0.860 | 0.610 | 0.832 | 0.819 | 0.1228 | 1,336.9 |
| `kreuzberg` | A | **0.907** | 0.937 | 0.489 | **0.970** | 0.845 | 0.0160 | 187.9 |
| `liteparse` | A | 0.859 | **0.958** | 0.006 | 0.968 | 0.751 | 0.0054 | **186.6** |
| `pypdf` | A | 0.853 | 0.680 | 0.006 | 0.920 | 0.786 | 0.0144 | 247.9 |
| `docling-mps` | B | 0.903 | 0.923 | **0.676** | 0.944 | **0.863** | 0.0644 | 1,906.3 *(20p)* |

</details>

### Stratum 3: Full `olmOCR-Bench` (`1,403` PDFs) & `Digital-200` {#stratum-3-full}

<details>
<summary>All 9 Tier A configurations on full 1,403 PDFs (8,413 assertions) and all 10 configurations on Digital-200</summary>

Official `olmOCR-Bench` evaluator routed every output containing LaTeX math delimiters to Playwright+KaTeX (`520` `liteparse` and `38` `markitai-native` delimiter-candidate documents; in this archived run, any evaluator runtime exception was recorded as a failed assertion). All Tier A configurations score `0.0%` on `old_scans_math` (`458` assertions). The `baseline` split contains `1,394` assertions (`1,341/1,394 = 96.2%` for `markitai-native-2c318922`); `9` additional `baseline`-type assertions reside in `headers_footers` (`5/7`) and `table_tests` (`1/2`), giving `1,347/1,403 = 96.0%` across all `baseline`-type assertions combined.

#### Full `olmOCR-Bench` (`1,403` PDFs, `8,413` Assertions)

| Tool | Rounds | Overall (8) | Digital (5) | `multi_column` (884) | `headers_footers` (760) | `table_tests` (1,022) | `long_tiny_text` (442) | `arxiv_math` (2,927) | `old_scans` (526) | `baseline` (1,394) | Warm p50 ms/pg | Mean s/pg | RSS (MiB) | Err/Emp | `pdf_sanitize` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | 2 | **38.6%** | **39.8%** | 57.1% | 60.4% | 46.1% | 35.5% | 0.0% | 13.1% | **96.2%** | 3.73 | 0.0068 | 1,348.3 | 56/56 | 68 |
| `pymupdf4llm` | 1 | 36.6% | 38.5% | **65.6%** | 38.7% | **60.5%** | 27.8% | 0.0% | 13.3% | 87.2% | 72.94 | 0.1202 | 1,316.2 | 0/180 | 0 |
| `markitai-native-84fdad67` | 2 | 36.2% | 36.1% | 57.4% | 49.2% | 43.2% | 31.0% | 0.0% | 13.1% | 96.0% | 3.72 | 0.0066 | 1,254.2 | 59/59 | 195 |
| `pdf-inspector-stock` | 2 | 32.4% | 33.1% | 49.2% | **62.1%** | 43.4% | 10.6% | 0.0% | 13.3% | 80.4% | **2.82** | **0.0043** | 360.6 | 0/277 | 0 |
| `kreuzberg` | 2 | 32.3% | 31.6% | 58.0% | 60.3% | 0.3% | 39.4% | 0.0% | 13.3% | 87.3% | 12.72 | 0.0169 | 263.8 | 0/178 | 0 |
| `pypdf` | 2 | 30.3% | 28.4% | 54.6% | 39.9% | 0.1% | **47.3%** | 0.0% | 13.3% | 87.3% | 10.88 | 0.0139 | **185.7** | 0/178 | 0 |
| `markitdown` | 1 | 28.7% | 25.8% | 39.3% | 38.8% | 19.9% | 31.2% | 0.0% | 13.3% | 86.8% | 46.64 | 0.0770 | 1,242.3 | 7/185 | 0 |
| `liteparse` | 2 | 28.2% | 25.1% | 10.9% | 32.9% | 0.1% | 17.0% | **64.4%** | 13.3% | 87.3% | 5.61 | 0.0062 | 270.7 | 0/178 | 0 |
| `pdfplumber` | 1 | 20.0% | 12.0% | 10.0% | 42.2% | 0.1% | 7.7% | 0.0% | 13.3% | 86.8% | 35.26 | 0.0507 | 1,124.6 | 7/185 | 0 |

#### Stratified `Digital-200` Subset (`40 × 5` SHA-256-Pinned PDFs — Tier A vs. `docling-mps`)

Timings below are recomputed strictly on the matched `200` PDFs (`baseline` split contains `199` assertions). Peak RSS for Tier A tools reflects their full `1,403`-PDF worker process (`docling-mps` ran only on `Digital-200`).

| Tool | Tier | Digital Macro (5) | `multi_column` | `headers_footers` | `table_tests` | `long_tiny_text` | `arxiv_math` | `baseline` (199) | Matched Mean s/pg | Full-Run RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-native-2c318922`** | A | **41.9%** | 58.8% | 56.2% | 55.3% | 39.2% | 0.0% | **96.0%** | 0.0066 | 1,348.3 |
| `pymupdf4llm` | A | 37.3% | 70.3% | 22.7% | 64.4% | 29.3% | 0.0% | 90.5% | 0.1579 | 1,316.2 |
| `markitai-native-84fdad67` | A | 36.4% | 58.8% | 37.5% | 50.2% | 35.5% | 0.0% | **96.0%** | 0.0059 | 1,254.2 |
| `pdf-inspector-stock` | A | 35.6% | 58.1% | 50.8% | 54.3% | 14.7% | 0.0% | 78.9% | **0.0038** | 360.6 |
| `kreuzberg` | A | 30.8% | 56.1% | 53.1% | 1.4% | 43.2% | 0.0% | 90.5% | 0.0231 | 263.8 |
| `pypdf` | A | 28.3% | 58.1% | 25.8% | 0.5% | 57.1% | 0.0% | 90.5% | 0.0149 | **185.7** |
| `markitdown` | A | 26.5% | 46.6% | 32.0% | 15.5% | 38.1% | 0.0% | 89.9% | 0.0776 | 1,242.3 |
| `liteparse` | A | 22.0% | 10.1% | 19.5% | 0.5% | 19.4% | **60.4%** | 90.5% | 0.0070 | 270.7 |
| `pdfplumber` | A | 10.2% | 9.5% | 32.8% | 0.5% | 8.4% | 0.0% | 89.9% | 0.0524 | 1,124.6 |
| `docling-mps` | B | **59.4%** | **75.7%** | **92.2%** | **68.9%** | **60.1%** | 0.0% | 93.5% | 0.3443 | 2,784.6 *(200p)* |

</details>

### Stratum 4: Scanned Splits (`134` PDFs), Cold Startup & On-Disk Footprint {#stratum-4-full}

<details>
<summary>old_scans (98p) + old_scans_math (36p) breakdown and complete 15-configuration cold-start / footprint matrix</summary>

#### Scanned / Degraded Splits: `old_scans` (`98` PDFs, `526` Assertions) + `old_scans_math` (`36` PDFs, `458` Assertions)

Timings and error/empty counts below are recomputed strictly on the `134` scanned PDFs (with `old_scans` `98`p mean speed listed separately). For Tier A *(no OCR)* reference rows, RSS reflects their full `1,403`-PDF worker process.

| Tool | Tier | Device (Verified) | `old_scans` (526) | `present` (279) | `absent` (70) | `order` (177) | `old_scans_math` (458) | `baseline` (134) | `old_scans` 98p s/pg | 134p p50/p95 ms/pg | 134p Mean s/pg | Full-Run RSS (MiB) | 134p Err/Emp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `docling-mps-ocr` | B | MPS (Layout) + RapidOCR CPU | **25.5%** | **15.1%** | 92.9% | **15.3%** | 0.0% | **97.8%** | 2.0448 | 1,244.7 / 5,440.4 | 1.7822 | 7,407.7 | 0/0 |
| **`markitai-ocr-paddle-2c318922`** | B | Metal GPU (`4` models verified) | 21.5% | 14.7% | 68.6% | 13.6% | 0.0% | 89.6% | **0.3479** | **241.2 / 606.4** | **0.2797** | 3,387.5 | 0/0 |
| **`markitai-ocr-paddle-cpu-2c318922`** | B | NEON CPU (`MARKITAI_OCR_DEVICE=cpu`) | 21.5% | 14.7% | 68.6% | 13.6% | 0.0% | 89.6% | 0.9375 | 556.4 / 2,331.0 | 0.7641 | 3,238.1 | 0/0 |
| **`markitai-ocr-vision-2c318922`** | B | macOS Vision ANE/GPU (helper) | 21.5% | 14.7% | 77.1% | 10.2% | 0.0% | 85.8% | 0.7321 | 495.4 / 1,660.7 | 0.6158 | 2,629.2† | 0/0 |
| `markitai-ocr-paddle-84fdad67` | B | Metal GPU (`4` models verified) | 20.9% | 14.0% | 68.6% | 13.0% | 0.0% | 90.3% | 0.3321 | 224.7 / 627.3 | 0.2678 | 3,441.3 | 0/0 |
| `markitai-native-2c318922` *(no OCR)* | A | CPU NEON | 13.1% | 0.0% | 98.6% | 0.0% | 0.0% | 84.3% | 0.0057 | 3.38 / 10.94 | 0.0043 | 1,348.3 *(1,403p)* | 21/21 |
| `pdf-inspector-stock` *(no OCR)* | A | CPU NEON | 13.3% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0004 | 0.35 / 0.61 | 0.0004 | 360.6 *(1,403p)* | 0/134 |
| `pymupdf4llm` *(no OCR)* | A | CPU | 13.3% | 0.0% | 100.0% | 0.0% | 0.0% | 11.2% | 0.0607 | 57.75 / 247.58 | 0.0851 | 1,316.2 *(1,403p)* | 0/119 |

#### Cold-Start vs. Warm Latency & On-Disk Footprint (`15` Configurations)

Footprints are reported in `MiB` (`bytes / 1,048,576`, matching the raw `footprints_mb` field in `summary.json`). Peer package sizes exclude the Python/Node base runtimes.

| Tool | Tier | Probe PDF | Cold 1st Doc (ms) | Warm 2nd Doc (ms) | Binary / Pkg (MiB) | Models (MiB) | Notes |
|---|---|---|---:|---:|---:|---:|---|
| **`markitai-native-2c318922`** | A | `01030000000001.pdf` | **17.2** | **2.1** | 41.42 | 0.00 | Single static Rust binary (`0 MiB` models for digital PDFs) |
| `markitai-native-84fdad67` | A | `01030000000001.pdf` | 46.0 | 2.1 | 41.08 | 0.00 | Baseline single static Rust binary |
| `pdf-inspector-stock` | A | `01030000000001.pdf` | 29.9 | 2.2 | 9.30 | 0.00 | Unpatched `pdf-inspector 1.25.2` Rust binary |
| `pypdf` | A | `01030000000001.pdf` | 74.3 | 5.4 | **3.85** | 0.00 | Pure Python wheel |
| `pdfplumber` | A | `01030000000001.pdf` | 88.3 | 28.2 | 17.92 | 0.00 | `pdfplumber` + `pdfminer.six` + `pypdfium2` wheels |
| `liteparse` | A | `01030000000001.pdf` | 90.7 | 7.6 | 61.72 | 0.00 | `@llamaindex/liteparse` darwin-arm64 `node_modules` |
| `kreuzberg` | A | `01030000000001.pdf` | 176.0 | 8.9 | 76.70 | 0.00 | `kreuzberg` wheel |
| `pymupdf4llm` | A | `01030000000001.pdf` | 420.8 | 63.4 | 190.14 | 0.00 | `PyMuPDF` + `pymupdf-layout` wheels (`AGPL-3.0`) |
| `markitdown` | A | `01030000000001.pdf` | 797.1 | 47.4 | 92.34 | 0.00 | `markitdown` + `pdfminer.six` + `magika` wheels |
| `docling-mps` | B | `01030000000001.pdf` | 5,106.5 | 63.4 | 849.26 | 505.45 | `docling` + PyTorch/Transformers/RapidOCR + HF layout/TableFormer weights |
| **`markitai-ocr-paddle-2c318922`** | B | `1.pdf` | **318.2** | **230.4** | 41.42 | 43.14 | 4 PP-OCRv6/v5 ONNX models in isolated `MARKITAI_HOME` (Metal GPU) |
| `markitai-ocr-paddle-84fdad67` | B | `1.pdf` | 308.6 | 216.2 | 41.08 | 43.14 | Baseline binary + same 4 ONNX models |
| **`markitai-ocr-paddle-cpu-2c318922`** | B | `1.pdf` | 494.9 | 445.6 | 41.42 | 43.14 | Same 4 ONNX models, Apple Silicon NEON CPU |
| **`markitai-ocr-vision-2c318922`** | B | `1.pdf` | 24,867.3\* / 571.4 *(cached)* | 534.3 | 41.42 | **0.00** | macOS Vision framework (`0 MiB` bundled models; OS E5RT compile cache) |
| `docling-mps-ocr` | B | `1.pdf` | 4,800.6 | 969.4 | 849.26 | 505.45 | Same `docling` stack with RapidOCR enabled |

*\*True cold Vision E5RT compile measured by copying the binary to a fresh basename with fresh ad-hoc `codesign` (bypassing macOS's basename + CDHash E5RT compile cache); cached-binary cold start = `571.4 ms`.*

</details>

## Methodology and Fairness {#methodology}

<details>
<summary>Tool versions, licenses, execution devices, and exact library API options</summary>

All tools ran in one single-session interleaved run on `Darwin arm64` (18 cores) using `rustc 1.100.1 (20ddd0171 2026-11-25)`, Python `3.13`, and Node.js inside isolated `HOME`/`MARKITAI_HOME`/`HF_HOME`/`PLAYWRIGHT_BROWSERS_PATH` with `TZ=UTC`.

| Configuration | Version / Commit | License | Device & Library API Options |
|---|---|---|---|
| `markitai-native-2c318922` | `2c3189225ef6` (`git_dirty=false`) | `LicenseRef-MITNC-1.0` | CPU NEON; `markitai-core` release (`ocr=false`, `llm=false`, `cache=off`, `security.pdf_sanitize=warn`) |
| `markitai-native-84fdad67` | `84fdad67aee8` (`git_dirty=false`) | `LicenseRef-MITNC-1.0` | CPU NEON; baseline `markitai-core` release (`ocr=false`, `llm=false`, `cache=off`, `security.pdf_sanitize=warn`) |
| `markitai-ocr-paddle-2c318922` | `2c3189225ef6` (`qppocr` PP-OCRv6) | `LicenseRef-MITNC-1.0` | Metal GPU (`4` models verified); `ocr=true`, `llm=false`, `MARKITAI_OCR_BACKEND=paddle` |
| `markitai-ocr-paddle-cpu-2c318922` | `2c3189225ef6` (`qppocr` PP-OCRv6) | `LicenseRef-MITNC-1.0` | NEON CPU; `ocr=true`, `llm=false`, `MARKITAI_OCR_BACKEND=paddle`, `MARKITAI_OCR_DEVICE=cpu` |
| `markitai-ocr-vision-2c318922` | `2c3189225ef6` (macOS Vision) | `LicenseRef-MITNC-1.0` + macOS | Vision ANE/GPU helper subprocess; `ocr=true`, `llm=false`, `MARKITAI_OCR_BACKEND=vision` |
| `pdf-inspector-stock` | `pdf-inspector 1.25.2` (unpatched crates.io) | MIT | CPU NEON; `pdf_inspector::process_pdf(path)` (`default-features=false`) |
| `pymupdf4llm` | `2.3` (`PyMuPDF 2.3` + `pymupdf-layout 2.3`) | `AGPL-3.0` *(local peer only)* | CPU; `to_markdown(path, use_ocr=False)` |
| `kreuzberg` | `4.10.4` | MIT | CPU; `extract_file_sync(path, ExtractionConfig(output_format="markdown"))` |
| `liteparse` | `@llamaindex/liteparse 2.26.0` | Apache-2.0 | CPU; `new LiteParse({ ocrEnabled: false }).parse(path).text` |
| `markitdown` | `0.1.10` (`pdfminer.six 20260107`) | MIT | CPU; `MarkItDown().convert(path).text_content` |
| `pdfplumber` | `0.11.11` (`pdfminer.six 20260107`) | MIT | CPU; `page.extract_text()` per page |
| `pypdf` | `7.4.2` | BSD-3-Clause | CPU; `PdfReader(path)` → `page.extract_text()` |
| `docling-mps` | `docling 2.159.2` (`torch 2.16.0`) | MIT | Apple Silicon MPS GPU; `DocumentConverter(do_ocr=False, do_table_structure=True, device=MPS)` |
| `docling-mps-ocr` | `docling 2.159.2` + `rapidocr 3.10.1` | MIT | Apple Silicon MPS Layout + RapidOCR CPU; `DocumentConverter(do_ocr=True, do_table_structure=True, device=MPS)` |

</details>

<details>
<summary>Execution protocol, skipped peers, and metric definitions</summary>

- **Tier separation & fair disclosures:** Tier A tools run pure CPU extraction with zero neural weights; Tier B tools (`docling-mps`, `docling-mps-ocr`, `markitai-ocr-paddle`, `markitai-ocr-vision`) use GPU/ANE neural layout or OCR engines. Because Markitai embeds a vendored, patched fork of `pdf-inspector 1.25.2` alongside 38 `formats/pdf` modules, unpatched crates.io `pdf-inspector-stock 1.25.2` is benchmarked side by side on every digital stratum. See [Native PDF text, layout and page OCR](./pdf.md) and [Local image OCR](./ocr.md) for Markitai's architecture and known limits.
- **Skipped peers & datasets:** `opendataloader-pdf` was skipped because no JVM is installed on the host; `OmniDocBench v1.5` (`aa1ee96d106d`) was excluded because its HuggingFace repository distributes `1.1 GB` of page PNGs with `0` PDF files (`READoc-100` multi-page MIT PDFs are used instead).
- **Official evaluators & metrics:**
  - `OpenDataLoader-200` (`200`p): Official evaluator scoring `NID` / `NID-S` (reading-order normalized indel distance), `TEDS` / `TEDS-S` (tree-edit-distance table similarity), `Cell-F1`, `MHS` (Markdown heading structure), and `ODL Overall`.
  - `Upstage DP-Bench` (`200` shared PDFs, `55` GT tables): Official evaluator with `filter_by_gt_area=False` reporting `DP NID`, `DP Tab-F1`, and `DP TEDS(all)`.
  - `READoc-100` (`100` multi-page PDFs, `881`p): Official multi-page GitHub + arXiv ground truth scored on `NID`, `NID-S`, `BoW-F1`, `MHS`, and `TEDS` (`n=1` table-eligible doc), plus matched `READoc-20` (`138`p) against `docling-mps`.
  - `olmOCR-Bench` (`1,403` PDFs, `8,413` unit assertions): Official evaluator across 7 splits (`multi_column`, `headers_footers`, `table_tests`, `long_tiny_text`, `arxiv_math`, `old_scans`, `old_scans_math`) plus the `1,394`-assertion `baseline` split (`1,403` `baseline`-type assertions combined across splits), routing LaTeX-delimiter candidates to Playwright+KaTeX (with evaluator runtime exceptions counted as failed assertions in this run).

</details>

## Reproducibility {#reproducibility}

<details>
<summary>Tier 1: Run the in-repository CI regression gate</summary>

Markitai ships an 8-test deterministic synthetic PDF regression suite in `crates/markitai-core/tests/pdf_structural_gate.rs` built programmatically via `lopdf` with zero third-party copyrighted PDFs and zero network access. It verifies ruled/fill-in/1-column/1-row/booktabs tables, caption anchor isolation outside Markdown table headers, dot-leader TOC trust without false scanned-PDF rejection, white-on-banner / `/Separation` / Type 3 preservation alongside real white-on-white / microscopic / transparent prompt-injection stripping, non-heading guards on captions and 25-word prose, conservative single-page margin folio/stamp stripping, single `.jpg` embedded asset naming, and interleaved ABBA `N`-vs-`2N` thread-CPU-time linear scaling.

```sh
# 8-test synthetic PDF structural, security, and linear-scaling CI gate
cargo test -p markitai-core --locked pdf_structural_gate
```

</details>

<details>
<summary>Tier 2: External public datasets, pinned revisions, and SHA-256 provenance digests</summary>

Third-party PDFs and AGPL-3.0 benchmark peers (`pymupdf4llm`) are never committed to the repository. Reproduce Tier 2 locally by installing optional peers into isolated local `.venv` environments, fetching the pinned public corpora below, and running Markitai's native PDF extractor alongside the official evaluators:

| Corpus | Upstream Source | Pinned Revision | License | PDFs / Pages | Tree SHA-256 (prefix) |
|---|---|---|---|---:|---|
| OpenDataLoader Bench | `github.com/opendataloader-project/opendataloader-bench` | `7af1d8f4d0c0` | Apache-2.0 | 200 / 200 | `fdd9ca03d19b` |
| Upstage DP-Bench *(shared PDFs)* | `huggingface.co/datasets/upstage/dp-bench` | `24702c61a2fb` | MIT | 200 / 200 | `fdd9ca03d19b` |
| `olmOCR-Bench` (`7` splits) | `huggingface.co/datasets/allenai/olmOCR-bench` (`evaluator f7cfe4c22098`) | `54a96a6fb6a2` | ODC-BY-1.0 / Apache-2.0 | 1,403 / 1,403 | `7881c0e3e8fe` |
| `READoc-100` (`50` GH + `50` arXiv) | `huggingface.co/datasets/lazyc/READoc` (`youdotcom/readoc-*-pdfs`) | `782bf954e4d9` | MIT | 100 / 881 | `b60989704a3b` |

Complete run provenance digests (`Darwin arm64`, `git_dirty=false`):

```text
markitai_after_commit:      2c3189225ef63174afb982f6ef3cd84083f931f7
markitai_before_commit:     84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:      f4cd40f802eb21d63d598072807e3de8f7738203c0337f49d3d72cd1d761903d
markitai_before_binary:     98dca96a4b347e35f487f5aab8c3b3b4f06bf4cee29cc6a41706b83672ab0635
pdf_inspector_stock_binary: 4e61cdd7ad7edf2c9f2784f56488ac3523d088dd1102c2a06917c29a423c9904
cargo_lock_sha256:          b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
driver_main_sha256:         03ab6e29f9ecab8f9388222beb7f28dad8b1aa0bd1d67246566ae3f45b86aad1
corpus_manifest_sha256:     3755287e7504493497bbd6b6a32d9f64641bd96537c8e6e0b29d333b604554bc
stratified_subset_sha256:   cc0f9ce786780ef2ea5b696f210b5e776ddf2456e0e52e6541a2cce5e6c3b508
```

</details>
