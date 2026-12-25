---
pageClass: compact-tables
---

# Images & Local OCR Benchmarks

Markitai runs local offline OCR natively in Rust with zero Python or PyTorch runtime, supporting both a cross-platform portable engine (`qppocr`, running official PP-OCRv6 small ONNX weights on Apple Silicon Metal GPU or CPU) and an isolated macOS Vision helper (`markitai-vision-reader`). It prioritizes zero-config multilingual accuracy, multi-column reading order, full native image decoding, and tiny single-binary footprint, while leaving handwritten cursive manuscripts and LaTeX equation synthesis to vision LLMs (`--ocr --llm`).

> [!NOTE]
> **Measurement scope & protocol:** Clean release CLI binary `7841d948` (`31.13 MB`, `git_dirty=false`) ran on `Darwin arm64` (18 cores, 128 GB RAM) with isolated `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` and `TZ=UTC` alongside isolated Python peers (`rapidocr 3.10.1` on identical PP-OCRv6 ONNX weights, `ocrmac 1.0.1`, and `easyocr 1.7.2`), with execution device tags stated on every row. **Execution & baseline disclosures:** Suite 1 per-PDF timings reversed engine order across 2 interleaved rounds (its Markitai batch run was timed separately), whereas Suites 2–5 ran fixed-order engine blocks (and Suites 4–5 timed a fresh Markitai batch process against persistent Python peer workers whose `ru_maxrss` carried over across suites). Only `markitai-qppocr-metal` in Suites 0, 1, and 5 was paired against `baseline-84fdad67` in the same session; all other `84fdad67` comparisons (including all `markitai-vision` baseline rows) are cross-session historical comparisons marked `‡`.

## Key Takeaways {#key-takeaways}

- **#1 across every accuracy metric on `SROIE` (150 real receipts) & Synthetic 48p PDFs:** `markitai-qppocr-metal` (`Apple Silicon Metal GPU`) achieves **`0.0022` CER / `0.9984` NID** on Synthetic 48p PDFs (`1.0000` on 2-column reading order) and sweeps `SROIE` with **`0` errors, `0.1092` CER (CI), `0.1628` WER, `0.9039` BoW F1, `0.7324` NID, and `98.8%` 4-field entity recall** (`99.3%` on `total`; see [Methodology](#methodology) for matcher rules). On identical PP-OCRv6 weights against `rapidocr-ppocrv6` (**CPU**, `0.709 s/img`), `markitai-qppocr` runs **`7.3×` faster on Metal GPU** (`0.097 s/img`) and **`2.4×` faster on matched NEON CPU** (`0.293 s/img`). *(Peer RSS on SROIE is not directly comparable because Python peer workers were reused across Suites 1–5 and carried over lifetime `ru_maxrss` peaks.)*
- **Only zero-config 4-script CJK engine & `20/20` native image decoding:** Default `ocr.lang: "en"` achieves **`0.0107` CER** across 12 CJK/mixed images (**`0.0034` on 4-script EN+ZH+JA+KO**), identical to explicit language mode. Both Markitai backends decode **`20/20`** formats natively (including HEIC, AVIF, 2-page TIFF, and SVG) and fix `90°`/`180°`/`270°` pixel rotations (`0.0000–0.0035` CER vs `0.55–0.87` for peers).
- **`0.148 s` true cold start & `31–76 MB` on-disk footprint:** `markitai-qppocr-metal` cold-starts in **`0.148 s`** (`12 ms` load + Metal) vs **`25.0 s`** for fresh-CDHash Apple Vision E5RT compilation, `1.305 s` for `rapidocr-ppocrv6`, and `3.930 s` for `easyocr-mps`. Total install footprint is **`31.13 MB`** (`vision`) or **`62.88–76.37 MB`** (`qppocr`) vs **`340.15 MB`** (`rapidocr`, `4.5×`) and **`1,321.27 MB`** (`easyocr`, `17.3×`).
- **Honest plain-text OCR vs. VLM boundary:** On `olmOCR-Bench old_scans` (98 historical PDFs, many 18th/19th-century cursive manuscripts), all local print-OCR engines hit a `12–22%` ceiling (`markitai-qppocr-metal` ranks #1 at `115/526 = 21.9%`, `0.397 s/p`). On `old_scans_math` (`36` PDFs / `458` assertions), every local plain-text engine scores **`0/458 (0.0%)`** because `MathTest` requires LaTeX delimiters (`$...$`/`$$...$$`, checked via exact delimited extraction here rather than Playwright+KaTeX); on secondary formula-token recall, `rapidocr-ppocrv6` (`0.929`) leads `markitai-qppocr` (`0.870`). Use `--ocr --llm` for LaTeX math and cursive manuscripts.

## Which Engine Fits Your Workload? {#which-tool}

| If you need… | Consider |
|---|---|
| Fast offline print OCR (`0.05–0.10 s/img`), zero-config EN+ZH+JA+KO, 2-column reading order, `20/20` formats incl. SVG/HEIC/AVIF, and `63–76 MB` footprint | **`markitai-qppocr`** *(default; Metal GPU or CPU)* |
| Zero model download (`31.13 MB` binary only), lowest CPU RSS (`37–353 MiB`), or highest English prose / Korean accuracy on macOS (after one-time `~25 s` E5RT compile) | **`markitai-vision`** *(macOS only)* |
| Highest raw alphanumeric token recall on legacy math scans (`0.929` diag) inside a Python pipeline | **`rapidocr-ppocrv6`** |
| Cursive historical manuscripts or LaTeX-delimited equations (`$...$` / `$$...$$`) | **Markitai with VLM (`--ocr --llm`)** |

## At a Glance {#at-a-glance}

Every table states the exact execution device tag. `↓` means lower is better; `↑` means higher is better. Expand [Full Results](#full-results) for all 7 suites, stratified tables, and exact byte counts.

### Synthetic 48-Page PDFs & Real `SROIE` Receipts (`n=150`) {#hero-accuracy}

Suite 1 (`8` scanned PDFs, `48` pages across `prose`, `numbers`, `cjk`, `columns` × `300-DPI PNG` & `150-DPI scan`, 2 interleaved rounds) and Suite 5 (`150` ICDAR 2019 receipts including 24 `600-DPI` A4 scans at `34.8 MP`).

<BenchmarkChart id="ocr-cer-comparison" />

| Engine | Execution Device Tag | Synth CER ↓ | Synth NID ↑ | Synth Batch s/p ↓ | SROIE Errs ↓ | SROIE CER_ci ↓ | SROIE 4-Field ↑ | SROIE s/img ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.0022** | **0.9984** | **0.050** | **0** | **0.1092** | **98.8%** | **0.097** |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0.0022** | **0.9984** | 0.190 | **0** | **0.1092** | **98.8%** | 0.293 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0.0041 | 0.9972 | 0.127 | **0** | 0.1213 | 96.2% | 0.344 |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 0.2896 | 0.8280 | 0.364* | **0** | 0.1125 | 98.2% | 0.709 |
| `ocrmac-vision` | macOS **Vision ANE/GPU** (raw) | 0.3739 | 0.7737 | 0.127* | **0** | 0.1867 | 96.8% | 0.610 |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0.3914 | 0.7412 | 0.346* | **0** | 0.2065 | 84.5% | 0.510 |

*\*Python peer speeds measure persistent worker per-PDF `p50 s/p`; Markitai's per-PDF CLI `p50 s/p` is `0.069` (Metal), `0.232` (CPU), and `0.156` (Vision).*

### Zero-Config Multilingual (`n=12`), Formats (`n=20`), & Historical Scans (`olmOCR`) {#hero-multilang-olmocr}

| Engine | Zero-Config CJK CER ↓ | Explicit CJK CER ↓ | Formats Decoded | ROT180 / 270 CER ↓ | `old_scans` Pass (526) ↑ | `old_scans` s/p ↓ | `old_scans_math` Pass / Diag ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | **0.0107** | **0.0107** | **20/20** | **0.0035 / 0.0035** | **115 (21.9%)** | **0.397** | 0.0% / 0.870 |
| **`markitai-qppocr-cpu`** | **0.0107** | **0.0107** | **20/20** | **0.0035 / 0.0035** | **115 (21.9%)** | 0.919 | 0.0% / 0.870 |
| **`markitai-vision`** | 0.0289 | 0.0282 | **20/20** | **0.0000 / 0.0000** | 114 (21.7%) | 0.906 | 0.0% / 0.694 |
| `rapidocr-ppocrv6` | 0.1642 | 0.0539 | 19/20 *(no SVG)* | 0.7228 / 0.5579 | 97 (18.4%) | 0.803 | 0.0% / **0.929** |
| `ocrmac-vision` | 0.8053 | 0.1217 | 19/20 *(no SVG)* | 0.7193 / 0.5544 | 102 (19.4%) | 1.228 | 0.0% / 0.837 |
| `easyocr-mps` | 0.9294 | 0.0948 | 19/20 *(no SVG)* | 0.8596 / 0.8702 | 62 (11.8%) | 1.818 | 0.0% / 0.768 |

### Cold Startup / E5RT Compile vs. On-Disk Footprint {#hero-startup-footprint}

Probe inputs: 1-page degraded scan (`prose-01-scan.jpg`) and 1-page historical PDF (`old_scans/1.pdf`). Footprints are exact decimal MB (`10^6` bytes) without symlink double-counting.

<BenchmarkChart id="ocr-sroie-footprint" />

| Stack | Device Tag | True Cold (Fresh Compile) ↓ | Cached Cold ↓ | Warm 1p ↓ | Disk Footprint (Incl. Python) ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.148 s** | **0.148 s** | **0.134 s** *(0.050 batch)* | 62.88 MB *(core)* / 76.37 MB *(+KO)* |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0.253 s | 0.253 s | 0.259 s *(0.190 batch)* | 62.88 MB *(core)* / 76.37 MB *(+KO)* |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 25.012 s *(E5RT compile)* | 0.479 s‡ | 0.230 s *(0.127 batch)* | **31.13 MB** *(OS-bundled models)* |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | 24.186 s§ *(fresh Py bin)* | 0.775 s | 0.133 s *(worker)* | 112.63 MB *(44.07 excl. Py)* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 1.305 s | 1.305 s | 0.363 s *(worker)* | 340.15 MB *(271.59 excl. Py)* |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 3.930 s | 3.930 s | 0.357 s *(worker)* | 1,321.27 MB *(1,252.72 excl. Py)* |

*‡Historical `baseline-84fdad67` measurement (cached-binary Vision cold start was not re-measured separately in the `7841d948` session). §Prior fresh-Python-binary E5RT observation recorded as a constant in the `7841d948` runner rather than re-measured in the same session.*

## What Improved Since Baseline (`84fdad67` → `7841d948`) {#before-vs-after}

All 7 diagnosed OCR and image-pipeline fixes showed **zero regressions**; `markitai-qppocr-metal` Suite 1 and Suite 5 deltas were paired inside the exact same session (batch steady-state moved from `0.0499` to `0.0500 s/p`, equivalent at three-decimal display precision `0.050 s/p`), while Suites 2–4 and all `markitai-vision` baseline rows come from the prior `baseline-84fdad67` session (cross-session historical comparisons marked `‡`):

- **11.3× lower `qppocr` CER (`0.0245 → 0.0022`, `-91.2%`) & 16.3× lower `vision` CER‡ (`0.0675 → 0.0041`, `-93.9%`):** Protecting horizontal-ruled tables from figure cutout eliminated silent column deletion on scanned PDFs (`numbers` CER fell **20.9×** on `qppocr` and **40.9×** on `vision`‡; `cjk` fell **3.8×** and **7.4×**‡), while fixing spanning footers below two-column prose raised `qppocr` `columns` reading-order NID from `0.9895` to **`1.0000`**.
- **24 → 0 `SROIE` 600-DPI scan errors (`16.0% → 0.0%`) & #1 across every accuracy metric:** Raising the standalone image pixel cap above `34.81 MP` (while preserving pre-allocation decompression-bomb guards at `>64 MP`) eliminated all 24 `600-DPI` A4 failures, cutting `qppocr-metal` CER_ci from `0.2392` to **`0.1092`** and lifting 4-field entity recall from `82.2%` to **`98.8%`** (`vision`‡: `81.0% → 96.2%`).
- **`ROT180` / `ROT270` fixed on `qppocr`‡:** Re-recognizing lines that disagree with page-level orientation consensus dropped `ROT180` CER from `0.3263` to **`0.0035`** (`-98.9%`) and `ROT270` from `0.1509` to **`0.0035`** (`-97.7%`).
- **Vision zero-config CJK `4.9×` lower error & `28.9%–34.7%` faster‡:** Excluding numeric lines from `en-US` soundness gating cut `markitai-vision` zero-config CJK CER from `0.1420` to **`0.0289`** (`zh_table`: `0.318 → 0.013`, `24.5×`; 4-script `mixed`: `0.419 → 0.099`, `4.2×`), sped up Suite 1 batch by `28.9%` (`0.1783 → 0.1267 s/p`), and sped up `old_scans` by `34.7%` (`1.386 → 0.906 s/p`, pass rate `20.9% → 21.7%`).
- **Zero bogus `***` slash italics on Markitai outputs (`7/20 → 0/20`)‡:** The pixel slant detector now skips non-alphabetic punctuation tokens so `/` separators never emit `*** / ZH / JA / ***` (checked on Markitai outputs only; Suite 3 baseline is cross-session).

<details>
<summary>Full 84fdad67 → 7841d948 improvement audit table (all 17 tracked metrics)</summary>

All ratios and percentage reductions below are computed from full-precision raw JSON values. Rows marked `‡` compare against the earlier `baseline-84fdad67` session rather than a same-session baseline binary.

| Suite / Metric | Backend | Baseline (`84fdad67`) | Final (`7841d948`) | Delta |
|---|---|---:|---:|---|
| Suite 1: Synthetic PDFs (48p) Overall CER ↓ | `qppocr-metal` | 0.0245 | **0.0022** | -91.2% error (11.3× lower) |
| Suite 1: Synthetic PDFs (48p) WER / NID | `qppocr-metal` | 0.0300 / 0.9872 | **0.0078 / 0.9984** | -73.9% WER / +1.12 pp NID |
| Suite 1: `numbers` Tables CER ↓ | `qppocr-metal` | 0.0645 | **0.0031** | -95.2% error (20.9× lower) |
| Suite 1: `cjk` Scanned PDF CER ↓ | `qppocr-metal` | 0.0377 | **0.0099** | -73.7% error (3.8× lower) |
| Suite 1: `columns` Reading-Order NID ↑ | `qppocr-metal` | 0.9895 | **1.0000** | +1.05 pp (100% perfect) |
| Suite 1: Synthetic PDFs (48p) Overall CER ↓‡ | `vision` (default) | 0.0675‡ | **0.0041** | -93.9% error (16.3× lower)‡ |
| Suite 1: `numbers` / `cjk` CER ↓‡ | `vision` (default) | 0.217 / 0.217‡ | **0.0053 / 0.0293** | 40.9× / 7.4× lower error‡ |
| Suite 1: Batch 48p Warm Speed ↓‡ | `vision` (default) | 0.1783 s/p‡ | **0.1267 s/p** | -28.9% faster‡ |
| Suite 2: Zero-Config CJK (12 imgs) CER ↓‡ | `vision` (default) | 0.1420‡ | **0.0289** | -79.6% error (4.9× lower)‡ |
| Suite 2: `zh_table` / `mixed` (4-script) CER ↓‡ | `vision` (default) | 0.318 / 0.419‡ | **0.013 / 0.099** | 24.5× / 4.2× lower error‡ |
| Suite 3: `ROT180` / `ROT270` CER ↓‡ | `qppocr-metal` | 0.3263 / 0.1509‡ | **0.0035 / 0.0035** | -98.9% / -97.7% error‡ |
| Suite 3: Bogus `***` Slash Italics Count ↓‡ | `qppocr` & `vision` | 7 / 20 images‡ | **0 / 20 images** | 100% eliminated (Markitai-only check)‡ |
| Suite 4: `olmOCR old_scans` (526 tests) ↑‡ | `qppocr-metal` | 112/526 (21.3%)‡ | **115/526 (21.9%)** | +0.6 pp (#1 overall)‡ |
| Suite 4: `olmOCR old_scans` Pass / Speed‡ | `vision` (default) | 110 (20.9%), 1.386 s/p‡ | **114 (21.7%), 0.906 s/p** | +0.8 pp & -34.7% faster‡ |
| Suite 5: `SROIE` (150 Receipts) Errors ↓ | `qppocr` & `vision`‡ | 24 / 150 (16.0%) | **0 / 150 (0.0%)** | 100% 600-DPI A4 scans fixed |
| Suite 5: `SROIE` CER_ci / WER / BoW / Ent4 | `qppocr-metal` | 0.2392 / 0.2832 / 0.8403 / 82.2% | **0.1092 / 0.1628 / 0.9039 / 98.8%** | #1 across all tools |
| Suite 5: `SROIE` CER_ci / WER / BoW / Ent4‡ | `vision` (default) | 0.2467 / 0.2926 / 0.8353 / 81.0%‡ | **0.1213 / 0.1831 / 0.8910 / 96.2%** | -50.8% CER / +15.2 pp Ent4‡ |

</details>

## Full Results {#full-results}

Expand any suite below for full device-tagged tables, category breakdowns, and memory/footprint measurements.

### Suite 0: Cold Startup / E5RT Compile vs. Warm Latency {#suite-0-cold-warm}

<details>
<summary>Fresh compile vs. cached cold vs. warm single-page image and PDF latency (all 6 engines)</summary>

Probe inputs: 1-page degraded scan (`synthetic/images/prose-01-scan.jpg`) and 1-page historical PDF (`olmocr/pdfs/old_scans/1.pdf`). On macOS, `ru_maxrss` reports CPU process resident memory (Metal, MPS, and ANE buffers live outside CPU RSS). For honest Vision E5RT compile timing, the binary was copied to a fresh basename and ad-hoc re-signed (fresh CDHash) with an empty isolated `HOME`.

| Engine | Execution Device Tag | True Cold (Fresh Compile / Proc) | Cached-Bin Cold | Warm 1p (`prose-01`) | Warm 1p PDF | Peak CPU RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.148 s** *(12 ms load + Metal)* | **0.148 s** | **0.134 s** CLI / **0.050 s/p** batch | **0.409 s** CLI | 277 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0.253 s | 0.253 s | 0.259 s CLI / 0.190 s/p batch | 0.547 s CLI | 531 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 25.012 s *(fresh CDHash E5RT: 24,469 ms)* | 0.479 s‡ | 0.230 s CLI / 0.127 s/p batch | 0.722 s CLI | **37*** |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 1.305 s *(0.716 init + 0.588 1st)* | 1.305 s | 0.363 s *(worker)* | 0.553 s *(worker)* | 1,659 |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | 24.186 s§ *(1st run fresh Python bin)* | 0.775 s *(0.541 + 0.234)* | 0.133 s *(worker)* | 0.829 s *(worker)* | 466 |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 3.930 s *(3.342 init + 0.587 1st)* | 3.930 s | 0.357 s *(worker)* | 1.001 s *(worker)* | 1,575 |

*\*Parent CLI RSS; `markitai-vision` isolates Apple Vision inside its killable `markitai-vision-reader` helper subprocess (see [Local OCR](./ocr.md#backends)). ‡From historical `baseline-84fdad67` run (not re-measured in `7841d948`). §Prior fresh-Python-binary E5RT observation recorded as a constant in the `7841d948` runner rather than re-measured in the same session.*

</details>

### Suite 1: Synthetic Scanned PDFs (`8` PDFs, `48` Pages) {#suite-1-synthetic}

<details>
<summary>Overall accuracy, throughput, and stratified category / degradation tables (2 interleaved rounds)</summary>

#### Overall & Throughput (`48` Pages)

| Engine | Device Tag | Pooled CER ↓ | Pooled WER ↓ | Pooled BoW F1 ↑ | Reading-Order NID ↑ | Per-PDF p50 s/p ↓ | Batch Warm s/p ↓ | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.0022** | **0.0078** | **0.9930** | **0.9984** | **0.069** | **0.050** | 1,223 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0.0022** | **0.0078** | **0.9930** | **0.9984** | 0.232 | 0.190 | 1,984 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0.0041 | 0.0168 | 0.9881 | 0.9972 | 0.156 | 0.127 | 873 |
| `markitai-baseline-84fdad67` *(ref)* | Apple Silicon **Metal GPU** | *0.0245* | *0.0300* | *0.9870* | *0.9872* | *0.069* | *0.050* | *1,224* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 0.2896 | 0.3132 | 0.9530 | 0.8280 | 0.364 | *(worker)* | 1,679 |
| `ocrmac-vision` | macOS **Vision ANE/GPU** (raw) | 0.3739 | 0.6000 | 0.7892 | 0.7737 | 0.127 | *(worker)* | **346** |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0.3914 | 0.6132 | 0.7178 | 0.7412 | 0.346 | *(worker)* | 1,459 |

#### Stratified by Category & Degradation (`300-DPI PNG` vs. `150-DPI JPEG q55`)

| Engine | `prose` CER / NID | `numbers` CER / NID | `cjk` CER / NID | `columns` BoW F1 / **NID** | `300-DPI PNG` CER | `150-DPI scan` CER |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | 0.0023 / 0.9977 | **0.0031 / 0.9979** | **0.0099 / 0.9942** | **1.0000 / 1.0000** | **0.0020** | **0.0024** |
| **`markitai-qppocr-cpu`** | 0.0023 / 0.9977 | **0.0031 / 0.9979** | **0.0099 / 0.9942** | **1.0000 / 1.0000** | **0.0020** | **0.0024** |
| **`markitai-vision`** | **0.0009 / 0.9994** | 0.0053 / 0.9956 | 0.0293 / 0.9816 | 0.9978 / 0.9997 | 0.0045 | 0.0038 |
| `rapidocr-ppocrv6` | 0.0024 / 0.9977 | 0.0130 / 0.9923 | 0.1661 / 0.9076 | 0.9994 / 0.6313 | 0.2806 | 0.2986 |
| `ocrmac-vision` | **0.0009** / 0.9993 | 0.1422 / 0.9103 | 0.8196 / 0.3011 | 0.9994 / 0.6308 | 0.3662 | 0.3817 |
| `easyocr-mps` | 0.0575 / 0.9651 | 0.0640 / 0.9571 | 0.9009 / 0.2731 | 0.9408 / 0.6161 | 0.3813 | 0.4015 |

</details>

### Suite 2 & Suite 3: Zero-Config CJK (`n=12`) & Image Format / Orientation Matrix (`n=20`) {#suite-2-3-cjk-formats}

<details>
<summary>Zero-config vs. explicit CJK accuracy (12 images) and 10-format / rotation matrix (20 images)</summary>

#### Suite 2: Zero-Config Multilingual vs. Explicit Language (`12` CJK / Mixed Images)

| Engine | Mode | Overall CER ↓ | Overall BoW F1 ↑ | `zh` CER | `zh_table` CER | `zhtw` CER | `ja` CER | `ko` CER | `mixed` (4-script) CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Zero-Config (`en`) | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-qppocr-metal`** | Explicit (`ocr.lang`) | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-qppocr-cpu`** | Zero-Config (`en`) | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-vision`** | Zero-Config (default) | 0.0289 | 0.9776 | **0.0000** | **0.0130** | 0.0098 | 0.0143 | **0.0000** | 0.0990 |
| **`markitai-vision`** | Explicit (`ocr.lang`) | 0.0282 | 0.9776 | **0.0000** | **0.0130** | 0.0098 | **0.0095** | **0.0000** | 0.0990 |
| `rapidocr-ppocrv6` | Zero-Config (default) | 0.1642 | 0.8756 | **0.0000** | **0.0130** | **0.0000** | 0.0143 | 0.8675 | 0.0956 |
| `rapidocr-ppocrv6` | Explicit (`LangRec`) | 0.0539 | 0.9612 | **0.0000** | **0.0130** | **0.0000** | 0.0143 | 0.1725 | 0.0956 |
| `ocrmac-vision` | Zero-Config (`None`) | 0.8053 | 0.0950 | 0.9974 | 0.5877 | 1.0000 | 0.9452 | 0.9275 | 0.4782 |
| `ocrmac-vision` | Explicit (`lang_pref`) | 0.1217 | 0.9400 | **0.0000** | 0.0455 | 0.0098 | **0.0095** | **0.0000** | 0.4782 |
| `easyocr-mps` | Zero-Config (`['en']`) | 0.9294 | 0.1009 | 1.1572 | 0.6331 | 1.2000 | 0.9881 | 1.2875 | 0.4664 |
| `easyocr-mps` | Explicit (`[lang,'en']`) | 0.0948 | 0.9422 | 0.0464 | 0.0844 | 0.0683 | 0.0595 | 0.0700 | 0.1913 |

#### Suite 3: Standalone Image Format Decoding & Orientation Matrix (`20` Images)

Formats tested: `PNG`, `JPEG`, `WebP`, `HEIC`, `TIFF` (1-page & 2-page), `AVIF`, `GIF`, `BMP`, `SVG`, plus `90°`/`180°`/`270°` pixel rotations and `JPEG EXIF-6`. See [Images and shared assets](./images.md#format-specifics) for format bounds. The `***` check in the archived `7841d948` runner only scanned Markitai outputs (any literal `***` occurrence), so peer rows are marked `n/m` (not measured).

| Engine | Decoded | Native Formats | EN CER ↓ | Multilang Card CER ↓ | 2p-TIFF BoW F1 ↑ | `ROT90` CER ↓ | `ROT180` CER ↓ | `ROT270` CER ↓ | `EXIF-6` CER ↓ | Markitai `***` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | **20/20** | All 10 incl. HEIC/AVIF/2p-TIFF/**SVG** | 0.0058 | **0.0057** | **0.9707** | **0.0000** | **0.0035** | **0.0035** | 0.0070 | **0** |
| **`markitai-qppocr-cpu`** | **20/20** | All 10 incl. HEIC/AVIF/2p-TIFF/**SVG** | 0.0058 | **0.0057** | **0.9707** | **0.0000** | **0.0035** | **0.0035** | 0.0070 | **0** |
| **`markitai-vision`** | **20/20** | All 10 incl. HEIC/AVIF/2p-TIFF/**SVG** | **0.0000** | 0.1477 | 0.8858 | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0** |
| `rapidocr-ppocrv6` | 19/20 | 9/10 *(fails SVG; needs `pillow-heif`)* | 0.0039 | 0.1307 | 0.9032 | 0.7228 | 0.7228 | 0.5579 | 0.0070 | n/m |
| `ocrmac-vision` | 19/20 | 9/10 *(fails SVG; needs `pillow-heif`)* | **0.0000** | 0.3684 | 0.6519 | 0.7228 | 0.7193 | 0.5544 | **0.0000** | n/m |
| `easyocr-mps` | 19/20 | 9/10 *(fails SVG; needs `pillow-heif`)* | 0.0596 | 0.5010 | 0.5949 | 0.8596 | 0.8596 | 0.8702 | 0.0912 | n/m |

</details>

### Suite 4: `olmOCR-Bench` Historical Scans (`old_scans` + `old_scans_math`) {#suite-4-olmocr}

<details>
<summary>98 historical PDFs (526 assertions) and 36 math PDFs (458 assertions; pure local OCR parity)</summary>

> [!NOTE]
> **Plain-text OCR vs. VLM boundary & evaluator scope:** Many `old_scans` pages are 18th/19th-century cursive handwritten manuscripts where every local print-OCR engine hits a `~12–22%` ceiling. On `old_scans_math`, `olmOCR-Bench` `MathTest` requires LaTeX math delimiters (`$...$` / `$$...$$`); the OCR harness checks exact delimited LaTeX string extraction rather than launching Playwright+KaTeX (unlike the full [PDF Benchmarks](./pdf-benchmarks.md) evaluator), and every plain-text local OCR engine emits zero LaTeX math blocks (`0/458` under either check). `ocr.per_page_routing` was disabled (`false`) on `old_scans_math` so 15 hybrid PDFs with hidden text layers were evaluated purely by OCR. Suites 4 and 5 ran fixed-order engine blocks comparing a fresh Markitai batch invocation against persistent Python peer workers (whose `ru_maxrss` carried over from earlier suites; marked `†` below). Use `--ocr --llm` for cursive manuscripts and LaTeX math.

#### Part B1: `old_scans` (`98` Historical PDFs, `526` Official Unit Assertions)

| Engine | Device Tag | Official Pass Rate ↑ | `present` (279) | `absent` (70) | `order` (177) | Mean s/p ↓ | Total (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **115/526 (21.9%)** | **44 (15.8%)** | 47 (67.1%) | **24 (13.6%)** | **0.397** | **38.9** | 3,601 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **115/526 (21.9%)** | **44 (15.8%)** | 47 (67.1%) | **24 (13.6%)** | 0.919 | 90.1 | 3,405 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 114/526 (21.7%) | 42 (15.1%) | 54 (77.1%) | 18 (10.2%) | 0.906 | 88.7 | 2,737 |
| `ocrmac-vision` | macOS **Vision ANE/GPU** (raw) | 102/526 (19.4%) | 40 (14.3%) | 47 (67.1%) | 15 (8.5%) | 1.228 | 120.3 | 2,486† |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 97/526 (18.4%) | 40 (14.3%) | 37 (52.9%) | 20 (11.3%) | 0.803 | 78.7 | 4,513† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 62/526 (11.8%) | 4 (1.4%) | **55 (78.6%)** | 3 (1.7%) | 1.818 | 178.2 | 4,595† |

#### Part B2: `old_scans_math` (`36` Historical Math Scans, `458` `math` Assertions)

| Engine | Device Tag | Exact-Delimiter Math Pass ↑ | Secondary Diag: Formula Alnum Token Recall | Mean s/p ↓ | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | 0/458 (0.0%) | 0.870 | 0.192 | 1,042 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0/458 (0.0%) | 0.870 | 0.549 | 1,272 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0/458 (0.0%) | 0.694 | 0.443 | **648** |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | 0/458 (0.0%) | **0.929** | 0.595 | 4,513† |
| `ocrmac-vision` | macOS **Vision ANE/GPU** (raw) | 0/458 (0.0%) | 0.837 | **0.124** | 2,486† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0/458 (0.0%) | 0.768 | 0.460 | 4,616† |

</details>

### Suite 5 & Suite 6: `SROIE` Receipts (`n=150`) & On-Disk Footprint {#suite-5-6-sroie-footprint}

<details>
<summary>All 150 ICDAR 2019 receipts (incl. 600-DPI A4 scans) and exact on-disk runtime + model byte footprints</summary>

#### Suite 5: `SROIE` (ICDAR 2019, `150` Scanned Receipts, CC-BY-4.0)

| Engine | Device Tag | Errors | Pooled CER (CI) ↓ | Pooled WER ↓ | Pooled BoW F1 ↑ | Reading-Order NID ↑ | 4-Field Entity Recall ↑ | `total` Recall ↑ | Mean s/img ↓ | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0** | **0.1092** | **0.1628** | **0.9039** | **0.7324** | **98.8%** | **99.3%** | **0.097** | 787 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0** | **0.1092** | **0.1628** | **0.9039** | **0.7324** | **98.8%** | **99.3%** | 0.293 | 910 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | **0** | 0.1213 | 0.1831 | 0.8910 | 0.7259 | 96.2% | 98.0% | 0.344 | **353** |
| `markitai-baseline-84fdad67` *(ref)* | Apple Silicon **Metal GPU** | *24* | *0.2392* | *0.2832* | *0.8403* | *0.6850* | *82.2%* | *83.3%* | *0.056* | *533* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU** (ONNX) | **0** | 0.1125 | 0.1754 | 0.8900 | 0.7312 | 98.2% | **99.3%** | 0.709 | 4,513† |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | **0** | 0.1867 | 0.2562 | 0.8934 | 0.6999 | 96.8% | 97.3% | 0.610 | 3,186† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | **0** | 0.2065 | 0.4653 | 0.6631 | 0.6602 | 84.5% | 74.7% | 0.510 | 5,518† |

*†Python peer workers were kept alive across Suites 1–5, so `ru_maxrss` carries over prior-suite memory peaks (e.g., `rapidocr-ppocrv6` stays at `4,513 MiB` from Suite 4 into Suite 5), whereas Markitai spawned a fresh batch process per suite. Speed comparison on `SROIE`: `markitai-qppocr-metal` (Metal GPU, `0.097 s/img`) is `7.3×` faster than `rapidocr-ppocrv6` (CPU, `0.709 s/img`), and `markitai-qppocr-cpu` (NEON CPU, `0.293 s/img`) is `2.4×` faster on matched CPU hardware.*

Per-field entity recall for `markitai-qppocr` (`7841d948`): company `98.7%`, date `98.7%`, address `98.7%`, total `99.3%` (`98.8%` mean across all 4 fields).

#### Suite 6: On-Disk Runtime & Model Footprint (Exact Bytes, Decimal MB)

| Stack | Binary / Venv (MB) | Models (MB) | Total Excl. Python (MB) | Total Incl. Python 3.12 (MB) |
|---|---:|---:|---:|---:|
| **`markitai-vision`** *(macOS only)* | **31.13** | **0.00** *(OS-bundled)* | **31.13** | **31.13** |
| **`markitai-qppocr` (EN/ZH/JA core)** | **31.13** | **31.75** | **62.88** | **62.88** |
| **`markitai-qppocr` (default w/ Korean)** | **31.13** | **45.24** | **76.37** | **76.37** |
| `ocrmac-vision` | 44.07 | 0.00 *(OS-bundled)* | 44.07 | 112.63 |
| `rapidocr-ppocrv6` | 226.35 | 45.24 | 271.59 | 340.15 *(4.5× Markitai)* |
| `easyocr-mps` | 873.00 | 379.71 | 1,252.72 | 1,321.27 *(17.3× Markitai)* |

</details>

## Methodology and Fairness {#methodology}

<details>
<summary>Tool versions, device isolation, PDF rasterization parity, and metric definitions</summary>

- **Environment, execution order & worker lifetimes:** Run on `Darwin arm64` (18 cores, 128 GB RAM) with `rustc 1.100.1`, Python `3.12.16` in isolated per-tool `.venv`s, isolated `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`, and `TZ=UTC`. Suite 1 per-PDF measurements reversed engine order across 2 interleaved rounds (while its Markitai batch run was separate), whereas Suites 2–5 ran fixed-order engine blocks; in Suites 4–5 Markitai ran as a fresh single batch process while Python peers ran inside persistent workers reused across Suites 1–5 (causing peer `ru_maxrss` peaks to carry over into later suites). Only `markitai-qppocr-metal` in Suites 0, 1, and 5 was paired against `baseline-84fdad67` in the same session; other `84fdad67` rows are cross-session historical comparisons.
- **PDF rasterization parity:** All Python peer runners rasterized PDFs at `150 DPI` via `pypdfium2 5.16.0`, matching Markitai's `pdf_media.rs` `DPI = 150.0`.
- **Engine configurations:**
  - `markitai-qppocr-metal` / `markitai-qppocr-cpu` (`7841d948`, `31.13 MB`, default macOS release features): Pure Rust `qppocr` using 4 verified Apache-2.0 ONNX models (`45.24 MB` total: `31.75 MB` core PP-OCRv6 EN/ZH/JA + `13.49 MB` Korean fallback).
  - `markitai-vision` (`7841d948`): Apple Vision inside the killable `markitai-vision-reader` helper subprocess plus Markitai's layout/CJK assembly.
  - `rapidocr-ppocrv6`: `rapidocr 3.10.1` + `onnxruntime 1.32.0` (`CPUExecutionProvider`) running the exact same PP-OCRv6 small ONNX weights as `markitai-qppocr`.
  - `ocrmac-vision`: `ocrmac 1.0.1` + `pyobjc-framework-vision 13.1` (standalone raw Apple Vision box ordering).
  - `easyocr-mps`: `easyocr 1.7.2` + `torch 2.16.0` (`gpu=True`, Apple Silicon MPS GPU).
- **Metrics & scorer caveats:** `CER` / `CER (CI)` (case-insensitive on SROIE), `WER`, and `BoW F1` are CJK-aware after stripping Markdown formatting chrome. `Reading-Order NID` measures normalized indel distance to penalize cross-column interleaving even when bag-of-words recall is `1.000`. On `olmOCR-Bench`, `present`/`absent`/`order` run upstream unit assertions, while `old_scans_math` checks exact delimited LaTeX string matches (rather than launching Playwright+KaTeX as in [PDF Benchmarks](./pdf-benchmarks.md); all plain-text engines emit zero LaTeX blocks). On `SROIE`, the archived `7841d948` scorer (`scorer_sha256` `d896fd06…`) checked `total` via substring containment on stripped digits (which can credit a shorter amount inside a larger number), counted missing ground-truth fields as matches, and scored `company`/`address` with `partial_ratio >= 85` and `date` with exact or `partial_ratio >= 90`. See [Local image OCR](./ocr.md) and [Conversion performance](./performance.md) for runtime tuning.

</details>

## Reproducibility {#reproducibility}

<details>
<summary>Tier 1: Run the in-repository CI regression gate</summary>

Markitai ships a 5-test synthetic, platform-neutral CI gate in `crates/markitai-core/tests/ocr_image_gate.rs` that runs sub-second with zero model downloads and zero external files. It verifies `600-DPI` A4 scan decoding (`4961×7016 = 34.81 MP`), pre-allocation decompression-bomb and `>64 MP` rejection across PNG/BMP/JPEG/16-bit RGBA, 10-format raster/vector decoding (including alpha compositing and 2-page TIFF), EXIF orientations (`1`, `3`, `6`, `8`), and OCR language/model-inventory contracts.

```sh
# 5-test synthetic Images & Local OCR CI gate (zero model downloads)
cargo test -p markitai-core --locked ocr_image_gate
```

</details>

<details>
<summary>Tier 2: External public datasets, isolated peers, and SHA-256 provenance digests</summary>

Third-party scanned datasets are never committed to the repository. To reproduce Tier 2 locally, install optional peer OCR runners (`rapidocr`, `ocrmac`, `easyocr`, `pypdfium2`) into isolated local `.venv`s, pre-download Markitai's Apache-2.0 ONNX models via `markitai doctor --fix`, and fetch the pinned datasets below:

| Corpus | Upstream Source | Pinned Revision | License | Scale / SHA-256 (prefix) |
|---|---|---|---|---|
| Part A1: Synthetic Scans | Harness generator + `docs/validation/drivers/portable-raster-r1/make-scanned.py` | In-repo | CC0-1.0 | 48 imgs / 8 PDFs (`c20e80acec604a34`) |
| Part A2: Format & Orientation Matrix | Harness generator (10 formats + rotations) | In-harness | CC0-1.0 | 20 imgs (`6224f84f5fb5e718`) |
| Part B: `olmOCR-Bench` (`old_scans` + `old_scans_math`) | `huggingface.co/datasets/allenai/olmOCR-bench` | `54a96a6fb6a2` | ODC-BY-1.0 | 98 + 36 PDFs (`09dd60ed43f8a81d`) |
| Part C: `SROIE` (ICDAR 2019) | `huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE` (strided 150) | `bffe40c26759` | CC-BY-4.0 | 150 receipts (`72529d756f994a78`) |

Complete run provenance digests (`2026-12-25T02:05:56Z`, `Darwin arm64`):

```text
markitai_after_commit:    7841d9480e84052a4a744f052e3d624f6dfe00e9
markitai_before_commit:   84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:    0b090d5248cd9b0889233a3edfefe90356630042d40045e7d8050620bc6e6e52
markitai_before_binary:   4793e3373f27af7f37746e18de21f9a587b8666df899f55f37e2dd54ac51a52b
cargo_lock_sha256:        b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
scorer_sha256:            d896fd06582e35343b37b810101e5ed95413c934de352e27b07863d921926870
corpus_aggregate_sha256:  54f7f76b761d16c972c05d742e31967f3b71f256c7ac66d0e7a1e0e6a8bbcb66
```

</details>
