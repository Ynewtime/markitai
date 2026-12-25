---
pageClass: compact-tables
---

# HTML Extraction Benchmarks

Markitai extracts clean Markdown from HTML natively in Rust with no browser, LLM, or Python/Node runtime. It prioritizes keeping the whole article (including long endings, code blocks, tables, and math), even if a bit of navigation or related-link clutter occasionally stays behind.

> [!NOTE]
> **Measurement scope:** All 10 configurations ran in one single-thread warm session on `Darwin arm64`, rotating in turn after warmup. Markitai numbers measure its Rust library (`extract_html` plus metadata packaging) on saved HTML, excluding network downloads, browser capture, and CLI startup.

## Key Takeaways {#key-takeaways}

- **Keeps more of the page:** On WebMainBench (`545` pages), Markitai kept **96.3%** of reference text sequences and **95.1%** near article endings, with only **2.4%** of pages missing substantial text (compared to `9.5%–13.8%` for peer extractors).
- **Leads on code and math:** Highest code (`0.873`) and math (`0.820`) fidelity on WebMainBench, plus top table scores (`0.466` text / `0.402` layout, though complex HTML table layouts still merit review).
- **About `1 ms` per page:** Median `1.01 ms` on WebMainBench (`90.6 MiB/s`, `86.8 MiB` peak RSS) and `1.14 ms` on WCXB (`60.2 MiB/s`, `21.2 MiB` peak RSS), roughly `2×–40×` faster than JavaScript and Python tools in warm mode (`dom-smoothie` uses slightly less memory).
- **Clear precision trade-off:** Markitai leaves more surrounding clutter than Trafilatura or Readability on pure news and blog feeds (AEB precision `0.820` vs. `0.902–0.904`; WCXB clutter exclusion `0.858` vs. `0.923–0.924`).

## Which Tool Fits Your Workload? {#which-tool}

| If you need… | Consider |
|---|---|
| Full long articles, technical docs, code blocks, or math at ~1 ms/page | **Markitai** |
| News or blog articles with minimal surrounding clutter | **Trafilatura** or **Readability** |
| The lowest peak memory in Rust | **dom-smoothie** |
| Higher exact matches on WCXB titles, authors, and dates (with more false authors) | **Webxtract** |

Note: WCXB failure clusters were inspected while improving Markitai, and WCXB shares an author with `rs-trafilatura` ([disclosures below](#wcxb-test)).

## At a Glance {#at-a-glance}

Each table below shows one representative configuration per tool (current Markitai, Python `trafilatura-py`, and default `readability-stock-linkedom`). `↓` means lower is better. Expand [Full Results](#primary-benchmarks) for all 10 configurations.

<BenchmarkChart id="html-frontier" />

### Keeping Content vs. Clutter {#body-coverage}

Measured on independent multi-genre WebMainBench (`545` pages; end coverage uses `544` eligible pages).

| Tool | Text kept | End kept | Low coverage ↓ | Precision | Close matches |
|---|---:|---:|---:|---:|---:|
| **Markitai** | **96.3%** | **95.1%** | **2.4%** | 79.4% | 65.5% |
| Defuddle | 88.5% | 87.4% | 10.8% | 81.1% | 65.7% |
| `dom-smoothie` | 88.1% | 86.9% | 11.9% | 86.0% | **72.5%** |
| Readability | 87.7% | 86.7% | 12.3% | **86.2%** | 72.1% |
| `rs-trafilatura` | 89.0% | 87.7% | 9.7% | 79.4% | 62.6% |
| Trafilatura | 89.7% | 87.7% | 9.5% | **86.2%** | 70.1% |
| Webxtract | 86.8% | 84.9% | 13.8% | 84.9% | 68.6% |

**How to read this:** Text kept and End kept measure 3-token sequence recall across the full page and the final 20%. Low coverage counts pages keeping under 70% of reference text, while Close matches counts pages reaching `>= 90%` token F1 (penalizing both missing text and extra clutter).

- **Unwanted boilerplate (WCXB, `n=505`):** Markitai scored `0.858` on excluding unwanted snippets, behind Trafilatura (`0.924`) and Webxtract (`0.923`).
- **News and blogs (AEB, `n=181`):** Precision was `0.820` for Markitai vs. `0.902` for Trafilatura, `0.903` for Readability, and `0.904` for `dom-smoothie`.

### Code, Tables, and Math {#technical-content}

Measured on WebMainBench (`0` to `1` similarity; code `n=91`, tables `n=81`, math `n=131`).

| Tool | Code | Table text | Table layout | Math |
|---|---:|---:|---:|---:|
| **Markitai** | **0.873** | **0.466** | **0.402** | **0.820** |
| Defuddle | 0.789 | 0.430 | 0.400 | 0.758 |
| `dom-smoothie` | 0.317 | 0.205 | 0.167 | 0.426 |
| Readability | 0.295 | 0.358 | 0.318 | 0.524 |
| `rs-trafilatura` | 0.688 | 0.370 | 0.314 | 0.512 |
| Trafilatura | 0.355 | 0.231 | 0.178 | 0.692 |
| Webxtract | 0.811 | 0.403 | 0.376 | 0.719 |

Markitai leads all four metrics on WebMainBench, though table layout scores show complex HTML tables still warrant review. With custom Markdown rules (`readability-tuned-linkedom`), Readability's code score rises from `0.295` to `0.814` ([all 10 configurations below](#webmainbench-545)).

### Speed and Memory {#latency-and-memory}

Measured on WebMainBench warm single-thread library calls (`n=545`; Defuddle timed `544/545` due to one extraction error).

| Tool | Median (ms) | p95 (ms) | Throughput (MiB/s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| **Markitai** | **1.01** | **4.07** | **90.6** | 86.8 |
| Defuddle | 29.65 | 130.61 | 3.0 | 825.6 |
| `dom-smoothie` | 1.16 | 5.08 | 76.3 | **78.3** |
| Readability | 6.24 | 38.46 | 10.1 | 740.4 |
| `rs-trafilatura` | 6.23 | 27.60 | 13.3 | 315.6 |
| Trafilatura | 10.37 | 49.43 | 7.6 | 300.8 |
| Webxtract | 2.24 | 9.77 | 40.0 | 377.7 |

On WCXB (`n=511`), Markitai ran at `1.14 ms` median (`60.2 MiB/s`, `21.2 MiB` peak RSS) vs. `dom-smoothie` at `1.30 ms` (`55.5 MiB/s`, `14.5 MiB` peak RSS). On small Defuddle fixtures (`n=250`), `dom-smoothie` edged ahead at `0.08 ms` vs. Markitai's `0.09 ms`.

All timings come from one `Darwin arm64` host and vary by CPU and OS allocator. For full CLI conversion behavior (concurrency limits, caching, OCR threads, and browser fallback), see [Conversion performance](./performance.md).

### Titles, Authors, and Dates {#metadata}

Measured on WCXB (`509` titles, `188` credited authors, `264` publication dates, and `256` consensus-filtered uncredited pages; see [WCXB disclosures](#wcxb-test)).

| Tool | Title | Author | Published | False author ↓ |
|---|---:|---:|---:|---:|
| **Markitai** | 74.3% | 66.0% | 85.6% | **0.8%** |
| Defuddle | 68.6% | 60.6% | 70.8% | 9.8% |
| `dom-smoothie` | 51.5% | 58.0% | 43.6% | 12.9% |
| Readability | 49.9% | 55.9% | 43.6% | 10.5% |
| `rs-trafilatura` | 77.4% | 65.4% | 55.7% | 9.0% |
| Trafilatura | 73.9% | 66.0% | 85.2% | 16.8% |
| Webxtract | **77.6%** | **73.9%** | **89.8%** | 15.2% |

False author counts pages with no author in WCXB ground truth after excluding `67` pages that carry explicit HTML author metadata or `>=3`-tool-family agreement: Markitai emitted an author on `2/256` pages (`0.8%`), lowest among peer extractors (up from `0.0%` in `v2.11.0`). Filtering by HTML metadata alone gives `6/291` (`2.1%`) vs. `14.1%–25.8%` for peers. Webxtract leads on positive title, author, and date exact matches.

## What Improved Since v2.11.0 {#before-vs-after}

Paired interleaved comparison between baseline `v2.11.0` (`afa7a161`) and the upgraded HTML pipeline (`38e539e8`) across all **5 primary corpora (`1,617` pages)** plus the `55`-page diagnostic slice:

- **Titles, authors, and dates jumped 15–32 percentage points** on WCXB and Readability fixtures (for example, WCXB author exact match rose from `38.8%` to `66.0%`, title from `56.4%` to `74.3%`, and published date from `68.6%` to `85.6%`).
- **Page language and modified dates:** Language exact match jumped from `0.0%` to `66.1%` on WebMainBench (`n=451`) and `95.9%` on Readability (`n=73`); modified-date extraction was added across all corpora.
- **Stronger code and math on modern fixtures:** On Defuddle's suite, code similarity rose from `0.905` to `0.954` (`n=41`) and math from `0.843` to `0.900` (`n=20`), while overall body F1 improved on all 5 primary corpora.
- **Fewer errors and preserved structure:** Extraction errors across the 5 primary corpora fell from `6` to `4`, with zero new errors, zero newly lost ground-truth headings, and zero lost or degraded code, table, or formula blocks.
- **Small trade-offs vs. `v2.11.0`:** Uncredited-author emissions rose slightly from `0.0%` to `0.8%` (`2/256` consensus-filtered; `0.0%` to `2.1%` on the `291`-page HTML-meta-only check), two individual pages lost `>= 5pp` of recall, and matched-page median latency added `+0.004–0.045 ms` (`+4.0%` marginal on AEB and `+10.0%`, or `+7 µs`, on small Defuddle fixtures).

<BenchmarkChart id="html-meta-delta" />

<details>
<summary>Full v2.11.0 vs. 38e539e8 audit tables (body, latency, metadata, and regression flags)</summary>

Clean baseline `v2.11.0` (`afa7a161`, driver SHA-256 `c64cb177703c9ec7`) vs. upgraded `38e539e8` (driver SHA-256 `af97bc48163bb058`).

| Corpus (`nonempty` / `emptyGT`) | S3-F1 (B→A) | Pass@90 | Tail20-R | Marg. p50 ms (Δ%) | Matched Δ ms [95% CI] | Slower/Faster | Errs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` (545/0) | 0.833 → **0.837** | 64.4% → 65.5% | 0.951 → 0.951 | 1.01 → **1.01** (-0.2%) | +0.007 [+0.004, +0.009] | 312/230 | 0 → 0 |
| `wcxb_test` (505/6) | 0.823 → **0.839** | 59.6% → 62.2% | 0.946 → 0.952 | 1.12 → 1.14 (+2.2%) | +0.023 [+0.015, +0.027] | 340/167 | 5 → 4 |
| `defuddle_250` (250/0) | 0.942 → **0.948** | 92.4% → 94.0% | 0.970 → 0.976 | 0.08 → 0.09 (+10.0%) | +0.007 [+0.006, +0.009] | 217/28 | 1 → 0 |
| `readability_130` (130/0) | 0.893 → **0.896** | 75.4% → 76.1% | 0.978 → 0.978 | 1.06 → **0.99** (-6.8%) | +0.004 [+0.002, +0.009] | 79/47 | 0 → 0 |
| `aeb_181` (181/0) | 0.874 → **0.887** | 59.1% → 63.5% | 0.983 → 0.983 | 0.93 → 0.96 (+4.0%) | +0.045 [+0.036, +0.051] | 128/50 | 0 → 0 |
| `modern_diag` *(slice, 50+5)* | 0.825 → **0.825** | 62.0% → 62.0% | 0.938 → 0.938 | 1.12 → **1.07** (-4.9%) | +0.007 [-0.010, +0.022] | 32/23 | 1 → 1 |

Marginal p50 latency is flat-to-faster on `webmainbench_545` (`-0.2%`), `readability_130` (`-6.8%`), and `modern_diag` (`-4.9%`). On `wcxb_test` (`+2.2%`, round spread `±0.08 ms`) and `aeb_181` (`+4.0%`, round spread `±0.08 ms`), the marginal delta sits within round-to-round spread; the regression audit flagged `aeb_181` (`+4.0%` marginal, `+0.045 ms` matched) and `defuddle_250` (`+10.0%` marginal, `+0.007 ms` matched) for exceeding the 3% relative latency threshold.

Metadata exact-match gains (`afa7a161` → `38e539e8`; `Modified Found` counts detected modified dates rather than ground-truth accuracy):

| Corpus | Title Exact | Author Exact | Published | Site Exact | Language | Modified Found |
|---|---:|---:|---:|---:|---:|---:|
| `webmainbench_545` | n/a | n/a | n/a | n/a | 0.0% → **66.1%** (n=451) | 0 → 130 |
| `wcxb_test` | 56.4% → **74.3%** (n=509) | 38.8% → **66.0%** (n=188) | 68.6% → **85.6%** (n=264) | n/a | n/a | 0 → 202 |
| `defuddle_250` | 89.2% → **94.8%** (n=250) | 80.3% → **88.5%** (n=61) | 68.0% → **90.0%** (n=50) | 19.2% → **25.6%** (n=250) | n/a | 0 → 3 |
| `readability_130` | 65.3% → **80.3%** (n=127) | 36.8% → **68.4%** (n=76) | 75.8% → **93.9%** (n=33) | 87.1% → **93.5%** (n=62) | 0.0% → **95.9%** (n=73) | 0 → 32 |
| `aeb_181` | n/a | n/a | n/a | n/a | n/a | 0 → 141 |
| `modern_diag` *(slice)* | 52.4% → **78.6%** (n=42) | 50.0% → **71.4%** (n=14) | 63.2% → **73.7%** (n=19) | 45.5% → **81.8%** (n=11) | 0.0% → **45.5%** (n=11) | 0 → 12 |

**Scorer-driven regression audit flags:**
- **Aggregate quality flag (`wcxb_test`):** HTML-meta-only uncredited-author rate rose `0.0%` → `2.1%` (`6/291`; consensus-filtered `0.0%` → `0.8%`, `2/256`).
- **Per-page recall drops `>= 5pp` (2 pages total across all primary corpora):** one formula page in `webmainbench_545` (`S3-R` `0.851` → `0.757`) and `social-buttons` in `readability_130` (`S3-R` `0.396` → `0.202`).
- **Metadata flips:** Across the primary corpora, gains far outnumbered losses (e.g., `wcxb_test` titles `+93/-2`, authors `+51/-0`, published `+48/-3`; `defuddle_250` titles `+19/-5` from suffix stripping; `readability_130` titles `+26/-7`, authors `+25/-1`).

</details>

## Full Results {#primary-benchmarks}

Expand any section below for all 10 configurations, full denominators, and dataset-specific disclosures.

### WebMainBench-545 (arXiv:2511.23119) {#webmainbench-545}

<details>
<summary>All 10 configurations: body extraction, code/tables/math, and language breakdown (n=545)</summary>

**Provenance:** OpenDataLab WebMainBench (`Apache-2.0` annotations, `545` pages: `416 en`, `94 unk`, `27 zh`, `8 other`). Human/LLM-curated Markdown ground truth, independent of every tested extractor.

#### Body Extraction Quality (`n=545`, `Tail20-R n=544`)

| Tool | S3-F1 | S3-P | S3-R | Pass@90 | Tail20-R | LowRec <70% | Errs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** | 0.837 | 0.794 | **0.963** | 65.5% | **0.951** | **2.4%** | 0 |
| `markitai` (`v2.11.0`) | 0.833 | 0.789 | 0.963 | 64.4% | 0.951 | 2.4% | 0 |
| `trafilatura-py` | **0.858** | **0.862** | 0.897 | 70.1% | 0.877 | 9.5% | 0 |
| `dom-smoothie` | 0.851 | 0.860 | 0.881 | **72.5%** | 0.869 | 11.9% | 0 |
| `readability-stock-linkedom` | 0.849 | 0.862 | 0.877 | 72.1% | 0.867 | 12.3% | 1 |
| `readability-stock-jsdom` | 0.849 | 0.862 | 0.877 | 72.1% | 0.867 | 12.3% | 1 |
| `readability-tuned-linkedom` | 0.845 | 0.859 | 0.874 | 71.6% | 0.864 | 12.5% | 0 |
| `webxtract` | 0.831 | 0.849 | 0.868 | 68.6% | 0.849 | 13.8% | 0 |
| `defuddle` | 0.818 | 0.811 | 0.885 | 65.7% | 0.874 | 10.8% | 1 |
| `rs-trafilatura` | 0.802 | 0.794 | 0.890 | 62.6% | 0.877 | 9.7% | 0 |

#### Structural Fidelity & Language-Stratified S3-F1

Sample sizes depend on feature presence (`Code-Edit n=91`, `Tbl n=81`, `Formula n=131`). `LangF1` has a small denominator (`n=9` pages with tagged GT code fences), so interpret small percentage gaps cautiously. `FB` counts plain-text fallbacks when Markdown serialization fell back to unformatted text.

| Tool | Code-Edit (n=91) | LangF1 (n=9) | Tbl-Cell / Struct (n=81) | Formula (n=131) | SVG Leaks | en (n=416) / zh (n=27) / unk (n=94) |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** | **0.873** | **100.0%** | **0.466 / 0.402** | **0.820** | 0(0) | 0.855 / 0.860 / 0.743 |
| `markitai` (`v2.11.0`) | 0.873 | 100.0% | 0.466 / 0.402 | 0.819 | 0(0) | 0.850 / 0.860 / 0.741 |
| `readability-tuned-linkedom` | 0.814 | 99.7% | 0.402 / 0.359 | 0.532 | 0(0) | 0.851 / 0.867 / 0.804 |
| `webxtract` | 0.811 | 88.9% | 0.403 / 0.376 | 0.719 | 1(1) | 0.858 / 0.860 / 0.693 |
| `defuddle` | 0.789 | 88.9% | 0.430 / 0.400 | 0.758 | 0(0) | 0.828 / 0.742 / 0.788 |
| `rs-trafilatura` *(14 FB)* | 0.688 | 66.1% | 0.370 / 0.314 | 0.512 | 0(0) | 0.810 / 0.860 / 0.747 |
| `trafilatura-py` | 0.355 | 17.5% | 0.231 / 0.178 | 0.692 | 0(0) | **0.861 / 0.901 / 0.824** |
| `dom-smoothie` | 0.317 | 0.0% | 0.205 / 0.167 | 0.426 | 0(0) | 0.857 / 0.883 / 0.806 |
| `readability-stock-linkedom` | 0.295 | 0.0% | 0.358 / 0.318 | 0.524 | 0(0) | 0.858 / 0.867 / 0.796 |
| `readability-stock-jsdom` | 0.295 | 0.0% | 0.358 / 0.318 | 0.524 | 0(0) | 0.858 / 0.867 / 0.796 |

Language metadata exact match on `webmainbench_545` (`n=451`): `rs-trafilatura` `68.3%`, `markitai 38e539e8` `66.1%` (up from `0.0%` in `v2.11.0`), `trafilatura-py` / `webxtract` / `defuddle` `65.4%`, `readability-*` / `dom-smoothie` `63.2%`. Modified dates detected (`Modified Found`, no GT accuracy field): `markitai 38e539e8` `130`, `dom-smoothie` `49`, `markitai v2.11.0` `0`, other peers `n/a`.

</details>

### WCXB Held-Out Test Split (511 Pages, 7 Page Types) {#wcxb-test}

<details>
<summary>All 10 configurations: development exposure, content/boilerplate, 7 page types, and author checks (n=511)</summary>

> [!WARNING]
> **Three provenance & exposure disclosures on `wcxb_test`:**
> 1. **Shared author & draft provenance:** WCXB (`CC-BY-4.0`) was created by Murrough Foley (the author of `rs-trafilatura`); `504/511` ground-truth files carry `rs-trafilatura-draft` markers (followed by Claude-assisted drafting and 4-pass human review).
> 2. **Development exposure for Markitai `38e539e8`:** Round 1 and Round 2 engineering inspected failure clusters on `wcxb_test`. Treat `markitai` `38e539e8` results on `wcxb_test` as **development-exposed**, not an untouched blind holdout (contrast with `markitai` `v2.11.0`, which predates inspection).
> 3. **Empty-GT shell pages (`n=6`):** Six pages have empty ground truth and are excluded from macro S3-F1 (`n=505` non-empty) and reported separately below. Extraction errors always receive `0.0` credit.

#### Body Extraction & Boilerplate Exclusion (`n=505` non-empty, `Tail20-R n=503`)

| Tool | S3-F1 | S3-P | S3-R | Pass@90 | With-R | Without-Excl | LowRec <70% | Errs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** *(dev-exposed)* | **0.839** | 0.784 | **0.952** | 62.2% | **0.919** | 0.858 | **2.8%** | 4 |
| `markitai` (`v2.11.0`) | 0.823 | 0.766 | 0.946 | 59.6% | 0.914 | 0.850 | 3.4% | 5 |
| `rs-trafilatura` *(draft/author, 14 FB)* | 0.838 | 0.821 | 0.905 | **68.5%** | 0.870 | 0.875 | 9.3% | 0 |
| `trafilatura-py` | 0.835 | 0.836 | 0.875 | 63.6% | 0.829 | **0.924** | 14.8% | 0 |
| `defuddle` | 0.832 | 0.823 | 0.886 | 66.5% | 0.855 | 0.911 | 11.9% | 0 |
| `dom-smoothie` | 0.818 | **0.846** | 0.842 | 64.4% | 0.788 | 0.912 | 17.0% | 3 |
| `webxtract` | 0.812 | 0.833 | 0.853 | 60.8% | 0.808 | 0.923 | 16.2% | 0 |
| `readability-stock-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.782 | 0.909 | 18.2% | 0 |
| `readability-stock-jsdom` | 0.810 | 0.838 | 0.838 | 62.8% | 0.782 | 0.910 | 18.0% | 0 |
| `readability-tuned-linkedom` | 0.810 | 0.839 | 0.837 | 62.8% | 0.784 | 0.909 | 18.2% | 0 |

On the `n=6` empty-GT shell pages, `markitai` `38e539e8` (and `v2.11.0`) returned a clean empty abstention on `1/6`, an extraction error (`0` credit) on `3/6` (accounting for 3 of `38e539e8`'s 4 total WCXB errors), and non-empty output on `2/6`. By comparison, `defuddle` cleanly abstained on `3/6`, `trafilatura-py`/`webxtract`/`readability-*` on `2/6`, and `rs-trafilatura`/`dom-smoothie` on `0/6` (`dom-smoothie` errored on `2/6`).

#### Per-Page-Type Shingle-3 F1 (`wcxb_test`, `n=505`)

| Tool | article (n=256) | docs (n=42) | forum (n=51) | listing (n=39) | product (n=27) | service (n=57) | collection (n=33) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** *(dev-exposed)* | 0.928 | **0.924** | 0.737 | 0.697 | **0.718** | 0.769 | 0.578 |
| `markitai` (`v2.11.0`) | 0.903 | 0.925 | 0.733 | 0.696 | 0.689 | 0.766 | 0.572 |
| `rs-trafilatura` *(draft/author)* | **0.938** | 0.917 | **0.788** | 0.585 | 0.693 | 0.773 | 0.557 |
| `trafilatura-py` | 0.927 | 0.920 | 0.760 | **0.700** | 0.694 | **0.777** | 0.494 |
| `defuddle` | 0.932 | 0.916 | 0.775 | 0.604 | 0.702 | 0.743 | 0.560 |
| `webxtract` | 0.931 | 0.917 | 0.611 | 0.592 | 0.698 | 0.716 | **0.590** |
| `dom-smoothie` | 0.932 | 0.871 | 0.687 | 0.618 | 0.643 | 0.774 | 0.518 |
| `readability-stock-linkedom` | 0.927 | 0.857 | 0.685 | 0.616 | 0.620 | 0.767 | 0.488 |
| `readability-stock-jsdom` | 0.927 | 0.857 | 0.685 | 0.616 | 0.620 | 0.767 | 0.492 |
| `readability-tuned-linkedom` | 0.927 | 0.856 | 0.685 | 0.616 | 0.620 | 0.767 | 0.488 |

#### Metadata Fidelity (`wcxb_test`)

**Null-author adjudication split (`n=323`):** Of `323` pages whose WCXB ground truth leaves `author` null, `67` pages carry either explicit HTML author metadata (`32`) or `>=3`-tool-family agreement (`66`; `31` overlap). Removing those `67` leaves **`256` consensus-filtered strict-uncredited** pages (`markitai 38e539e8`: `2/256` = `0.8%`, up from `0/256` = `0.0%` in `v2.11.0`; unfiltered: `37/323` = `11.5%`). Filtering by HTML metadata alone (`n=291`) gives `6/291` = `2.1%` for `markitai 38e539e8` vs. `14.1%–25.8%` for peers. `n/a` under Modified Found marks extractors whose API does not expose a separate modified-date field (distinct from `0` detections).

| Tool | Title Exact (n=509) | Author Exact (n=188) | Null-GT All (n=323) | Strict Uncred (n=256) | Published (n=264) | Modified Found |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** | 74.3% | 66.0% | 11.5% | 0.8% | 85.6% | 202 |
| `markitai` (`v2.11.0`) | 56.4% | 38.8% | 9.3% | **0.0%** | 68.6% | 0 |
| `webxtract` | **77.6%** | **73.9%** | 28.2% | 15.2% | **89.8%** | n/a |
| `rs-trafilatura` | 77.4% | 65.4% | 26.3% | 9.0% | 55.7% | n/a |
| `trafilatura-py` | 73.9% | 66.0% | 30.0% | 16.8% | 85.2% | n/a |
| `defuddle` | 68.6% | 60.6% | 22.0% | 9.8% | 70.8% | n/a |
| `dom-smoothie` | 51.5% | 58.0% | 30.6% | 12.9% | 43.6% | 0 |
| `readability-stock-jsdom` | 50.1% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-stock-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |
| `readability-tuned-linkedom` | 49.9% | 55.9% | 25.7% | 10.5% | 43.6% | n/a |

</details>

### All-Configuration Speed and Memory {#all-latency-and-memory}

<details>
<summary>All 10 configurations: latency, round spread, throughput, and peak RSS (WebMainBench & WCXB)</summary>

Single-thread warm persistent worker timings on `Darwin arm64` (`WARMUP = 30`, `ROUNDS = 3`, interleaved across all 10 tools). Values show marginal `p50 (±round spread)`, `p95`, input HTML throughput (`MiB/s`, computed as `bytes / 1,048,576 / s`; raw runner JSON calls this field `throughput_mb_s`), and process peak RSS (`MiB`). All tools timed `545/545` WMB pages except `defuddle` (`544/545`, 1 error) and `511/511` WCXB pages.

| Tool | Runtime / DOM | WMB p50 / p95 ms | WMB MiB/s / RSS | WCXB p50 / p95 ms | WCXB MiB/s / RSS |
|---|---|---:|---:|---:|---:|
| **`markitai` (`38e539e8`)** | Rust (`scraper` + `htmd`) | **1.01** (±0.02) / 4.07 | **90.6** / 86.8 MiB | **1.14** (±0.08) / 3.59 | **60.2** / 21.2 MiB |
| `markitai` (`v2.11.0`) | Rust (`scraper` + `htmd`) | 1.01 (±0.02) / 3.98 | 90.2 / 86.7 MiB | 1.12 (±0.07) / 3.62 | 60.6 / 20.1 MiB |
| `dom-smoothie` | Rust (`dom_smoothie` + `htmd`) | 1.16 (±0.02) / 5.08 | 76.3 / **78.3 MiB** | 1.30 (±0.02) / 3.74 | 55.5 / **14.5 MiB** |
| `webxtract` | Node ESM (zero-dep GBDT) | 2.24 (±0.18) / 9.77 | 40.0 / 377.7 MiB | 2.88 (±0.15) / 7.11 | 26.0 / 221.4 MiB |
| `rs-trafilatura` | Rust (`rs-trafilatura`) | 6.23 (±0.17) / 27.60 | 13.3 / 315.6 MiB | 7.81 (±0.10) / 24.70 | 9.1 / 32.2 MiB |
| `readability-stock-linkedom` | Node ESM + `linkedom` | 6.24 (±0.14) / 38.46 | 10.1 / 740.4 MiB | 8.49 (±0.15) / 35.38 | 7.0 / 976.1 MiB |
| `readability-tuned-linkedom` | Node ESM + `linkedom` | 6.38 (±0.03) / 42.48 | 9.4 / 881.0 MiB | 8.60 (±0.35) / 35.80 | 6.9 / 728.9 MiB |
| `trafilatura-py` | Python 3.13 (`lxml`) | 10.37 (±0.16) / 49.43 | 7.6 / 300.8 MiB | 14.86 (±0.53) / 47.21 | 4.4 / 119.7 MiB |
| `readability-stock-jsdom` | Node ESM + `jsdom` | 23.97 (±0.33) / 119.65 | 3.0 / 1352.8 MiB | 28.36 (±0.33) / 122.24 | 2.1 / 695.0 MiB |
| `defuddle` | Node ESM + `linkedom` | 29.65 (±0.92) / 130.61 | 3.0 / 825.6 MiB | 41.04 (±0.67) / 137.36 | 1.6 / 577.2 MiB |

</details>

## Other Datasets and Overlap {#additional-suites}

The remaining three primary corpora and one cross-corpus diagnostic slice use extractor-generated ground truth, overlap with upstream training splits, or reuse pages from the corpora above. Always read them alongside their warnings rather than averaging them into one headline score.

### Defuddle Fixture Suite (`defuddle_250`, `n=250`) {#defuddle-250}

<details>
<summary>250 fixtures with Defuddle-generated ground truth (all 10 configurations)</summary>

> [!WARNING]
> **Self-generated ground truth:** `defuddle_250` expected `.md` outputs are generated and maintained by Defuddle itself (`defuddle` scores `1.000` by construction and is excluded from independent ranking). Webxtract also reports using these 250 fixtures for development compatibility iteration (excluded from training). URLs follow upstream `tests/fixtures.test.ts:93-105` (`121` explicit frontmatter URLs + `129` synthetic filename-derived URLs).

| Tool | S3-F1 | Pass@90 | Code-Edit (n=41) | LangF1 (n=28) | Formula (n=20) | Title / Author / Pub | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` *(GT gen — excluded)* | 1.000 | 100.0% | 1.000 | 100.0% | 1.000 | 100.0% / 100.0% / 100.0% | 3.19 |
| `webxtract` *(dev-iterated)* | 0.980 | 97.2% | 0.965 | 91.3% | 0.998 | 76.0% / 70.5% / 92.0% | 0.28 |
| **`markitai` (`38e539e8`)** | **0.948** | **94.0%** | **0.954** | **81.5%** | **0.900** | **94.8% / 88.5%** / 90.0% | 0.09 |
| `markitai` (`v2.11.0`) | 0.942 | 92.4% | 0.905 | 78.0% | 0.843 | 89.2% / 80.3% / 68.0% | 0.08 |
| `trafilatura-py` | 0.867 | 74.8% | 0.400 | 30.1% | 0.299 | 74.0% / 63.9% / **96.0%** | 1.09 |
| `dom-smoothie` | 0.852 | 76.0% | 0.420 | 0.0% | 0.001 | 83.2% / 63.9% / 42.0% | **0.08** |
| `readability-tuned-linkedom` | 0.848 | 74.4% | 0.657 | 49.1% | 0.042 | 83.2% / 63.9% / 42.0% | 0.69 |
| `readability-stock-linkedom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 0.72 |
| `readability-stock-jsdom` | 0.845 | 74.8% | 0.443 | 2.4% | 0.043 | 83.2% / 63.9% / 42.0% | 3.43 |
| `rs-trafilatura` *(4 FB)* | 0.842 | 71.2% | 0.449 | 21.4% | 0.042 | 82.8% / 65.6% / 68.0% | 0.44 |

Metadata denominators on `defuddle_250` (`Tail20-R n=247`): Title `n=250`, Author `n=61`, Null-GT Author `n=189` (`markitai` `38e539e8`: `0.0%` false-positive returns), Published `n=50`, Site Exact `n=250` (`markitai` `38e539e8`: `25.6%` overall: `27.3%` on `121` real URLs, `24.0%` on `129` synthetic URLs; `defuddle` `100.0%`; `webxtract` `83.6%`; `trafilatura-py` `77.6%`), `Tbl-Cell / Struct` (`n=15`): `markitai` `0.911 / 0.862`, `readability-tuned` `0.849 / 0.844`.

</details>

### Mozilla Readability Suite (`readability_130`, `n=130`) {#readability-130}

<details>
<summary>130 pages with Readability-generated ground truth and 71/130 Webxtract train leak</summary>

> [!WARNING]
> **Two disclosures:** (1) `expected.html` and sparse `expected-metadata.json` are generated by Mozilla Readability itself; exclude `readability-*` (and note `dom-smoothie` is a Rust port of Readability) from independent rankings. (2) **Webxtract train-set leakage:** Webxtract v10.4's training split includes **71 of 130** Mozilla Readability test pages (disclosed in Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md`, "Data and limitations"); do not treat Webxtract scores here as unseen.

| Tool | S3-F1 | S3-P / S3-R | Pass@90 | Code-Edit (n=9) | Tbl-Cell / Struct (n=12) | Title / Author / Pub | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dom-smoothie` *(Readability port)* | 0.982 | 0.974 / 0.992 | 96.9% | 0.511 | 0.340 / 0.121 | 100.0% / 97.4% / 100.0% | 1.16 |
| `readability-tuned-linkedom` *(GT gen)* | 0.977 | 0.972 / 0.986 | 96.2% | 0.997 | 0.790 / 0.736 | 98.4% / 100.0% / 100.0% | 5.29 |
| `readability-stock-linkedom` *(GT gen)* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 5.36 |
| `readability-stock-jsdom` *(GT gen)* | 0.976 | 0.972 / 0.985 | 96.2% | 0.520 | 0.791 / 0.771 | 98.4% / 100.0% / 100.0% | 25.46 |
| `webxtract` *(71/130 train leak)* | 0.927 | 0.929 / 0.945 | 85.4% | 0.971 | 0.716 / 0.681 | 66.9% / 56.6% / 100.0% | 2.71 |
| `defuddle` | 0.921 | 0.912 / 0.949 | 85.4% | 0.989 | 0.631 / 0.678 | 81.9% / 61.8% / 97.0% | 28.65 |
| `trafilatura-py` | 0.907 | 0.916 / 0.928 | 80.8% | 0.561 | 0.302 / 0.034 | 58.3% / 57.9% / 93.9% | 8.27 |
| **`markitai` (`38e539e8`)** | 0.896 | 0.891 / 0.943 | 76.1% | 0.883 | 0.505 / 0.398 | 80.3% / 68.4% / 93.9% | **0.99** |
| `markitai` (`v2.11.0`) | 0.893 | 0.884 / 0.944 | 75.4% | 0.883 | 0.505 / 0.398 | 65.3% / 36.8% / 75.8% | 1.06 |
| `rs-trafilatura` *(3 FB)* | 0.895 | 0.885 / 0.944 | 81.5% | 0.445 | 0.407 / 0.299 | 71.7% / 53.9% / 60.6% | 6.41 |

Metadata denominators on `readability_130` (`Tail20-R n=126`): Title `n=127`, Author `n=76`, Published `n=33`, Site Exact `n=62` (`markitai` `38e539e8`: `93.5%`), Language `n=73` (`markitai` `38e539e8`: `95.9%`). `LangF1` has `n=1` page (`100.0%` for `markitai`, `webxtract`, `defuddle`, `readability-tuned`, `rs-trafilatura`). Link recall parity between `readability-stock-linkedom` and `readability-stock-jsdom` was verified identical (`0.9870` vs. `0.9870`, `n=85`).

</details>

### ScrapingHub AEB (`aeb_181`, `n=181`) {#aeb-181}

<details>
<summary>181 news and blog articles (181/181 Webxtract train leak)</summary>

> [!WARNING]
> **Webxtract train-set leakage:** Webxtract v10.4's training split includes **all 181 of 181** ScrapingHub AEB pages (disclosed in Webxtract `packages/dom-extractor/research/v10/BENCHMARK.md`, "Data and limitations"). Do not treat Webxtract scores on `aeb_181` as unseen.

`aeb_181` contains 181 human-annotated 2019 news and blog articles, scored here with fixed CJK-aware 3-shingle F1 (`empty = 0`) rather than AEB's legacy precision filter. News and blog extraction is where Markitai's conservative preservation trade-off is clearest: `S3-R` (`0.988`) and `Tail20-R` (`0.983`) match top extractors, while `S3-P` (`0.820`) trails `dom-smoothie` (`0.904`), Readability (`0.903`), and `trafilatura-py` (`0.902`).

| Tool | S3-F1 | S3-P | S3-R | Pass@90 | Tail20-R | LowRec <70% | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dom-smoothie` | **0.941** | **0.904** | **0.990** | 80.1% | **0.991** | **0.0%** | 0.99 |
| `readability-stock-linkedom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 4.52 |
| `readability-stock-jsdom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 20.50 |
| `readability-tuned-linkedom` | 0.940 | 0.903 | 0.989 | 80.7% | 0.990 | 0.0% | 4.73 |
| `webxtract` *(181/181 train leak)* | 0.939 | 0.909 | 0.981 | 83.4% | 0.979 | 0.5% | 2.14 |
| `trafilatura-py` | 0.930 | 0.902 | 0.981 | 79.0% | 0.973 | 1.7% | 7.72 |
| `rs-trafilatura` *(3 FB)* | 0.925 | 0.889 | 0.986 | **82.9%** | 0.985 | 0.5% | 5.25 |
| `defuddle` | 0.910 | 0.875 | 0.969 | 79.0% | 0.961 | 2.2% | 31.49 |
| **`markitai` (`38e539e8`)** | 0.887 | 0.820 | 0.988 | 63.5% | 0.983 | 0.5% | **0.96** |
| `markitai` (`v2.11.0`) | 0.874 | 0.804 | 0.988 | 59.1% | 0.983 | 0.5% | 0.93 |

</details>

### Cross-Corpus Diagnostic Slice (`modern_diag`, `50` Reused + `5` Challenge Pages) {#modern-diag}

<details>
<summary>50 reused pages and 5 synthetic challenge pages (counted separately)</summary>

> [!NOTE]
> **Not an independent 6th corpus.** `modern_diag` is an overlapping diagnostic slice constructed from 50 pages already in the primary corpora (`wcxb_test=27`, `webmainbench_545=8`, `readability_130=8`, `defuddle_250=7`) plus 5 synthetic challenge/refusal pages. Quality scores 50 pages; timing includes all 55. Never double-count `modern_diag` in cross-corpus averages.

| Tool | Overall S3-F1 (n=50) | blog_cjk (n=10) | blog_en (n=8) | tech_docs (n=12) | forum_issue (n=7) | archive_list (n=8) | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `defuddle` | **0.827** | 0.887 | 0.940 | 0.951 | **0.730** | 0.493 | 41.20 |
| **`markitai` (`38e539e8`)** | 0.825 | **0.956** | 0.940 | 0.896 | 0.618 | 0.577 | **1.07** |
| `markitai` (`v2.11.0`) | 0.825 | **0.956** | 0.937 | 0.896 | 0.618 | 0.577 | 1.12 |
| `webxtract` | 0.817 | 0.866 | 0.897 | **0.967** | 0.652 | 0.564 | 2.92 |
| `rs-trafilatura` | 0.811 | 0.941 | 0.938 | 0.790 | 0.696 | **0.666** | 9.41 |
| `trafilatura-py` | 0.807 | 0.939 | **0.950** | 0.831 | 0.580 | 0.583 | 16.44 |
| `dom-smoothie` | 0.776 | 0.895 | 0.846 | 0.846 | 0.565 | 0.552 | 1.67 |
| `readability-stock-linkedom` | 0.766 | 0.895 | 0.789 | 0.852 | 0.556 | 0.538 | 8.19 |
| `readability-stock-jsdom` | 0.765 | 0.895 | 0.789 | 0.852 | 0.555 | 0.538 | 38.28 |
| `readability-tuned-linkedom` | 0.764 | 0.895 | 0.789 | 0.847 | 0.554 | 0.538 | 8.62 |

On the `encyclopedia` (`n=5`) subset: `trafilatura-py` `0.931`, `readability-*` `0.921`, `dom-smoothie` `0.912`, `markitai` `0.899`, `defuddle` `0.898`, `webxtract` `0.866`, `rs-trafilatura` `0.792`. On the 5 synthetic challenge/refusal pages (strict `<=40` tokens without error credit), all 10 configurations returned thin output on `5/5` pages (`0` errors, `0` leaks `>40` tokens; `markitai` mean `23.0` tokens).

</details>

## Methodology and Fairness {#methodology}

<details>
<summary>Tool versions, runtime options, and plain-text fallbacks</summary>

All tools ran in one single-session interleaved run on `Darwin arm64` using `rustc 1.100.1`, Node `v26.15.1`, and Python `3.13.18`.

| Configuration | Version / Commit | Runtime & Options | Modified Field |
|---|---|---|---|
| `markitai` (`38e539e8`) | `v2.11.0` + HTML upgrades (`38e539e895c1`, clean) | Rust library-only `extract_html(html, url)` (`default-features = false`; metadata inside timer) | Yes |
| `markitai` (`v2.11.0`) | Baseline `v2.11.0` (`afa7a161ca52`, clean) | Rust library-only `extract_html(html, url)` (`default-features = false`; metadata inside timer) | Yes |
| `webxtract` | `0.0.6` (`69222b91`) | Node ESM; `{ formats: ["markdown"] }` | `n/a` |
| `defuddle` | `0.19.13` + `linkedom 0.18.15` | Node ESM; `{ markdown: true, useAsync: false }` with offline fetch stub | `n/a` |
| `readability-stock-linkedom` | `@mozilla/readability 0.6.0` + `turndown 7.2.5` + `turndown-plugin-gfm 1.0.2` | Node ESM + `linkedom 0.18.15` (`documentURI`/`URL`/`baseURI` synced, respecting `<base href>`) | `n/a` |
| `readability-stock-jsdom` | `@mozilla/readability 0.6.0` + `turndown 7.2.5` + `turndown-plugin-gfm 1.0.2` | Node ESM + `jsdom 26.1.0` (`dom.window.close()` in `finally`) | `n/a` |
| `readability-tuned-linkedom` | `@mozilla/readability 0.6.0` + steelman `turndown 7.2.5` | Node ESM + `linkedom 0.18.15`; `keepClasses: true`, synced URLs, custom fenced-code/lang/table rules | `n/a` |
| `rs-trafilatura` | `0.2.2` | Rust library; `output_markdown = true`, tables/links/images/formatting on, `include_comments = false` (default); plain-text fallbacks flagged (`FB`: `14 / 14 / 4 / 3 / 3 / 0` across WMB / WCXB / Defuddle / Readability / AEB / `modern_diag`) | `n/a` |
| `dom-smoothie` | `dom_smoothie 0.20.0` + `htmd 0.8.1` | Rust library; Readability defaults (`keep_classes = false`), plain-text fallback flagged (`0` triggered) | Yes |
| `trafilatura-py` | `trafilatura 2.4.0` | Python 3.13; `output_format="markdown"`, formatting/tables/links/images on, `include_comments=True` (library default) | `n/a` |

</details>

<details>
<summary>Execution protocol and metric definitions</summary>

- **Library scope & warm workers:** Markitai calls `markitai_core::formats::extract_html` directly (`default-features = false`, metadata struct packaging inside the timer) inside a warm persistent JSONL worker, excluding CLI startup, TUI, OCR, PDF, and browser capture. Warm persistent workers omit per-invocation process startup, which favors Node.js and Python extractors compared with single-shot CLI runs.
- **Interleaved execution & timing:** Each corpus ran 3 interleaved rounds on `Darwin arm64` with fresh worker processes per round and counterbalanced ABBA/seeded tool ordering (`seed = 42`, `WARMUP = 30`, `ROUNDS = 3`, `git_dirty = false`), isolated `HOME`/`MARKITAI_HOME`, `TZ=UTC`, and a `30.0 s` monotonic end-to-end deadline covering both stdin write and stdout readline. Timed-out or crashed rounds are excluded from latency (never logged as `0.0 ms`), and per-page errors always score `0.0`. Peak RSS comes from `getrusage(RUSAGE_SELF).ru_maxrss` (Rust/Python) or `process.resourceUsage().maxRSS` (Node.js). Throughput divides timed input bytes by `1,048,576` (`MiB/s`, labeled `throughput_mb_s` in the raw runner JSON).
- **S3-F1 / S3-P / S3-R & Pass@90:** CJK-aware NFKC tokenization (each CJK ideograph/kana/hangul character is one token; Latin alphanumeric runs are one token; punctuation stripped). 3-shingle multiset precision, recall, and F1 shrink the n-gram window only on texts shorter than 3 tokens; empty predictions score `0.0`. `Pass@90` is the share of non-empty pages with token multiset F1 `>= 0.90`.
- **Tail20-R & LowRec <70%:** `Tail20-R` measures 3-shingle recall on the final 20% of ground-truth tokens (`gt_tokens >= 15`). `LowRec <70%` is the share of non-empty pages with `S3-R < 0.70` (missing content anywhere on the page).
- **With-R & Without-Excl:** On `wcxb_test` (`n=505`), `With-R` measures recall of required ground-truth `with` snippets and `Without-Excl` measures exclusion of unwanted `without` boilerplate snippets.
- **Code-Edit, LangF1, Tbl-Cell / Tbl-Struct, Formula, ROUGE-L:** `ROUGE-L` uses exact bit-parallel LCS. `Code-Edit` and `Formula` use exact prefix/suffix-trimmed Ukkonen banded Levenshtein edit similarity (zero misaligned index subsampling). `LangF1` pairs each ground-truth fenced block with its content-matched predicted block (penalizing swapped or extra wrong language tags). `Tbl-Cell` scores cell-token F1, and `Tbl-Struct` aligns `(row, col)` cell positions so permuted columns are penalized.
- **Metadata & Site Exact:** `Site Exact` requires strict normalized equality (casefolded, whitespace-collapsed, leading `www.` stripped); author matching normalizes `Last, First` inversions and leading `By ` prefixes; dates normalize to `YYYY-MM-DD`.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>Tier 1: Run the in-repository CI regression tests</summary>

Markitai ships three deterministic HTML test suites directly in `crates/markitai-core/tests/` (see [HTML regression gates](./html.md#html-regression-gates)):

- **CommonMark / GFM conformance (`html_turndown_conformance.rs`):** All 147 Turndown 7.2.5 cases and 18 `turndown-plugin-gfm` 1.0.2 cases verified by `pulldown-cmark` semantic AST equivalence plus targeted exact-syntax invariants.
- **SHA-256-locked structural & metadata gate (`html_structural_gate.rs`):** 82 synthetic cases locked by `gate_lock.json` (`4965d89093c69063`), including `<512 B` vs. `>=512 B` prefilter parity checks.
- **Linear-time & ReDoS stress suite (`html_perf_stress.rs`):** 19 Turndown benchmark shapes plus 7 adversarial `N`-vs-`2N` linear-scaling gates.

Run them from a clean checkout:

```sh
# Turndown 7.2.5 (147 cases) + turndown-plugin-gfm 1.0.2 (18 cases) + exact syntax invariants
cargo test -p markitai-core --locked html_turndown_conformance

# 82-case SHA-256-locked structural & metadata gate + prefilter parity
cargo test -p markitai-core --locked html_structural_gate

# 19 Turndown bench shapes + 7 adversarial linear-time scaling gates (release)
cargo test -p markitai-core --release --locked html_perf_stress
```

</details>

<details>
<summary>Tier 2: External public datasets, pinned revisions, and SHA-256 digests</summary>

Third-party crawled web snapshots are never committed to the Markitai repository for copyright and privacy reasons. Anyone can reproduce the Tier 2 numbers locally by fetching the pinned public datasets below and feeding normalized `(url, html)` pairs into `markitai_core::formats::extract_html` and the pinned peer library versions listed in [Methodology](#methodology) (exact replay also requires matching dataset normalization, worker harness, and scorer behavior):

| Corpus | Upstream Source | Pinned Revision | Normalized SHA-256 (prefix) |
|---|---|---|---|
| `webmainbench_545` | `huggingface.co/datasets/opendatalab/WebMainBench` (`WebMainBench_545.jsonl`) | `5da0972e9b58` | `e82c1a9e35a89357` |
| `wcxb_test` | `github.com/Murrough-Foley/web-content-extraction-benchmark` (`test/`) | `c039d5ee9f5a` | `5caa5c5cbf6f6222` |
| `defuddle_250` | `github.com/kepano/defuddle` (`tests/fixtures/`) | `aabdc3156a69` | `8f825697b7509f99` |
| `readability_130` | `github.com/mozilla/readability` (`test/test-pages/`) | `ab4027a8b376` | `c5a579c71108e85a` |
| `aeb_181` | `github.com/scrapinghub/article-extraction-benchmark` | `4a3bc979f76c` | `c70dfd16c3bd6b1f` |

Complete run provenance digests:

```text
markitai_after_commit:  38e539e895c11ace4e17da90c9d91f91fce893be
markitai_before_commit: afa7a161ca529f9bde99a14324fe4654051bbe7d
markitai_after_driver:  af97bc48163bb0582030b93442b723548d9304e3138d75a5507674de15a534c0
markitai_before_driver: c64cb177703c9ec75322854f6982f4398573cf3cdc6272cddd3b84df238de392
scorer_sha256:          36b08d406cfac5bf9b1ca1d14c7df6836d4f68ff56bc3b3bc2c1eb95bff8efac
corpus_manifest_sha256: 265b9060e47a8ca0a47b1fc29039ae635020ba9fe3e420a5dacb0c2e029c661a
```

</details>
