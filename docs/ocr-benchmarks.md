---
pageClass: compact-tables
---

# Images & Local OCR Benchmarks

Markitai runs local offline OCR natively in Rust via portable PP-OCRv6 (`qppocr`, Metal GPU or NEON CPU) or its isolated macOS Vision helper (`markitai-vision-reader`). It targets zero-config multilingual print accuracy, native image decoding, and compact installs without Python or PyTorch.

> Local OCR was measured on Apple Silicon (`Darwin arm64`) with verified execution devices (`v2.12.0`, `a26c00f4`); suite-specific timing, worker, and baseline differences are documented below.

## Key takeaways {#key-takeaways}

- **Lowest error on synthetic scans and receipts:** `markitai-qppocr-metal` reaches **0.0022** pooled CER (`0.9984` NID, `1.0000` 2-column NID) on 48-page synthetic PDFs and `98.7%` 4-field recall (`0` errors, `0.1092` CER_ci) on `SROIE` (`150` receipts).
- **Faster than identical-weight RapidOCR in a smaller bundle:** On `SROIE` with fresh per-suite Python workers, `markitai-qppocr` runs **5.0× faster** on Metal GPU (`0.093` vs. `0.469 s/img`) and `1.6×` faster on matched NEON CPU (`0.291 s/img`), at `31.4–76.7 MB` on disk vs. `340.2–1,321.3 MB` for peers.
- **Plain-text OCR boundary on cursive and math:** Local print OCR peaks around `22%` on historical `old_scans` and scores **0/458** on `old_scans_math`; use `--ocr --llm` for cursive manuscripts and LaTeX equations.

## At a glance {#at-a-glance}

<a id="hero-multilang-olmocr"></a><a id="suite-1-synthetic"></a><a id="suite-2-3-cjk-formats"></a><a id="suite-4-olmocr"></a>

### Accuracy by workload {#hero-accuracy}

<BenchmarkChart id="ocr-cer-comparison" />

On the standalone image matrix (`20` images covering `10` format/variant cases and rotations), both Markitai backends decode `20/20` natively (including HEIC, AVIF, 2-page TIFF, and SVG; Python peers decode `19/20`, failing SVG) and correct `90°`/`180°`/`270°` pixel rotations (`0.0000–0.0035` CER vs. `0.55–0.87` for peers), with `0/20` slash-italic artifacts across all six engines.

On historical scans (`old_scans`: `98` PDFs, `526` assertions), local print OCR hits a `~12–22%` cursive ceiling; on `old_scans_math` (`36` PDFs, `458` assertions), every plain-text engine scores `0/458` (secondary formula-token recall is led by `rapidocr-ppocrv6` at `0.929` vs. `markitai-qppocr` `0.870`). Use `--ocr --llm` for cursive manuscripts and equation synthesis.

<a id="suite-0-cold-warm"></a><a id="suite-5-6-sroie-footprint"></a>

### Startup and footprint {#hero-startup-footprint}

<BenchmarkChart id="ocr-sroie-footprint" />

| Engine | Device | True cold s ↓ | Cached cold s ↓ | Warm 1p s ↓ | CPU RSS MiB ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon Metal GPU | **0.150** | **0.150** | **0.130** | 277.5 |
| **`markitai-qppocr-cpu`** | Apple Silicon NEON CPU | 0.252 | 0.252 | 0.258 | 526.3 |
| **`markitai-vision`** | macOS Vision ANE/GPU, helper | 24.415 | 0.479‡ | 0.215 | **36.9\*** |
| `rapidocr-ppocrv6` | Apple Silicon CPU, ONNX | 1.107 | 1.107 | 0.327 | 1,646.6 |
| `ocrmac-vision` | macOS Vision ANE/GPU, raw | n/m | 0.808 | 0.136 | 465.5 |
| `easyocr-mps` | Apple Silicon MPS GPU | 3.897 | 3.897 | 0.357 | 1,573.4 |

Single-image probe `prose-01-scan.jpg`; Markitai warm values are CLI invocations (`0.050`/`0.188`/`0.131 s/p` in 48p batch), while Python peers report persistent-worker inferences. `markitai-vision` true cold forces fresh-CDHash E5RT compilation (`23,798 ms` inside Vision); `\*`parent CLI `RUSAGE_SELF` excluding helper subprocess; `‡`cached Vision cold borrowed from `baseline-84fdad67`; `ocrmac-vision` true cold was `n/m` in `a26c00f4` (archived `24.186 s§` fresh-Python observation in [Methodology](#methodology)). On `SROIE`, `markitai-qppocr` runs `5.0×` faster on Metal GPU and `1.6×` faster on matched NEON CPU than `rapidocr-ppocrv6` CPU using identical PP-OCRv6 weights.

<a id="before-vs-after"></a>

Versus paired `84fdad67` (`markitai-qppocr-metal` Suites 0, 1, 5), synthetic CER fell `11.3×` (`0.0245 → 0.0022`) and `SROIE` dropped `24 → 0` errors (`CER_ci 0.2392 → 0.1092`, 4-field `82.0% → 98.7%`); cross-session `‡` `markitai-vision` gains (`0.0675 → 0.0041` synthetic CER, `0.1420 → 0.0289` zero-config CJK CER, `20.9% → 21.7%` `old_scans`) compare against historical `baseline-84fdad67`.

## Which tool? {#which-tool}

| If you need | Consider |
|---|---|
| Fast multilingual print OCR | **Markitai qppocr** |
| No model download on macOS | **Markitai Vision** |
| Historical formula-token recall | `rapidocr-ppocrv6` |
| Cursive writing or LaTeX equations | Markitai with `--ocr --llm` |

<a id="full-results"></a>

## Methodology {#methodology}

<details>
<summary>Measurement protocol, fairness and dataset caveats</summary>

- **Execution and weights.** `Darwin arm64` (18 cores, `TZ=UTC`, isolated `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`), `rustc 1.100.1`, release CLI `markitai` (`31.43 MB`, default macOS features: portable-ocr + CoreGraphics + Vision), Python `3.12` per-tool `.venv`s (`rapidocr 3.10.1` + `onnxruntime 1.32.0` CPU, `ocrmac 1.0.1` + `pyobjc-framework-vision 13.1`, `easyocr 1.7.2` + `torch 2.16.0` MPS). `qppocr` and `rapidocr-ppocrv6` share identical Apache-2.0 PP-OCRv6 small ONNX weights (`31.75 MB` EN/ZH/JA core + `13.49 MB` Korean fallback = `45.24 MB`).
- **Suite order.** Suite 1 per-PDF measurements reversed engine order across `2` interleaved rounds (Markitai batch timing ran separately); Suites 2–5 ran fixed-order engine blocks.
- **Worker lifetimes.** In `v2.12.0` (`run_final_bench.py` `21ff7d01…`), each of Suites 1–5 spawns fresh Python peer workers (eliminating cross-suite `ru_maxrss` carryover; e.g., `rapidocr-ppocrv6` SROIE RSS is `2,649.5 MiB` vs. `783.5 MiB` for fresh Markitai batch). In the archived `7841d948` run, Python workers persisted across Suites 1–5 with lifetime RSS carryover (historically marked `†`).
- **RSS interpretation.** CPU resident memory excludes Metal, MPS, and ANE buffers; `markitai-vision` runs inside its killable `markitai-vision-reader` subprocess, so `\*`parent `RUSAGE_SELF` excludes helper residency (see [Local OCR backends](./ocr.md#backends)).
- **Baseline pairing.** Only `markitai-qppocr-metal` Suites 0, 1, and 5 were paired in-session with `84fdad67`; all other `84fdad67` rows (including all `markitai-vision` baselines) are cross-session historical comparisons marked `‡`.
- **Cold probes.** Fresh basename + ad-hoc `codesign` create a fresh CDHash for Vision E5RT compilation (`24.415 s` true cold vs. `0.479 s‡` cached cold and `0.215 s` warm CLI). `ocrmac-vision` true cold was left null (`n/m`) in `a26c00f4`; the archived `7841d948` runner recorded a prior `24.186 s§` fresh-Python observation as a constant.
- **PDF rasterization.** Python peers rasterize PDFs at `150 DPI` via `pypdfium2`, matching Markitai's `150 DPI` renderer.
- **Synthetic and CJK scoring.** CJK-aware pooled CER, case-insensitive receipt `CER_ci`, and reading-order NID across `48` synthetic PDF pages and `12` CJK/mixed images comparing default zero-config (`ocr.lang: "en"`) against explicit `ocr.lang`.
- **Image checks.** The `v2.12.0` runner applies a symmetric slash-specific italic detector (`0/20` on all 6 engines); the archived `7841d948` runner checked literal `***` on Markitai outputs only (peers `n/m`).
- **Historical scans.** `old_scans_math` checks exact delimited LaTeX extraction (`0/458`) rather than launching Playwright+KaTeX as in [PDF Benchmarks](./pdf-benchmarks.md), with `ocr.per_page_routing=false` to force OCR on `15` hybrid PDFs.
- **SROIE.** `150` ICDAR 2019 receipts (incl. `24` `600-DPI` A4 scans) scored on 4-field mean recall: `company`/`address` `partial_ratio >= 85`, `date` exact/compact containment or `partial_ratio >= 90`, and in `v2.12.0` (`scorer.py` `4593bb07…`) complete numeric-token matching for `total` with missing GT fields excluded from denominators.
- **Historical scorer caveat.** The archived `7841d948` scorer (`d896fd06…`) matched `total` by digit substring and counted missing GT fields as matches; compare runs only under a common scorer.
- **Footprint.** Exact decimal `MB = 10^6 B`, symlinks counted once: `markitai-vision` `31.43 MB` (`0 MB` OS models), `markitai-qppocr` `63.18 MB` core / `76.67 MB` default (+KO), `ocrmac-vision` `112.63` (`44.07` excl. Python), `rapidocr-ppocrv6` `340.15` (`271.59`), `easyocr-mps` `1,321.27` (`1,252.72`). See [Conversion performance](./performance.md).

</details>

## Reproducibility {#reproducibility}

<details>
<summary>CI gates, dataset revisions and SHA-256 provenance</summary>

Tier 1 runs with zero model downloads (Tier 2 downloads ONNX models via `markitai doctor --fix`):

```sh
cargo test -p markitai-core --locked ocr_image_gate
```

| Corpus | Source | Revision | License | Scale/SHA-256 prefix |
|---|---|---|---|---|
| Synthetic Scans | Harness + `portable-raster-r1/make-scanned.py` | In-repo | CC0-1.0 | 48p / 8 PDFs (`c20e80acec604a34`) |
| Format/Rotation Matrix | Harness generator (10 formats + rotations) | In-harness | CC0-1.0 | 20 imgs (`6224f84f5fb5e718`) |
| `olmOCR-Bench` (`old_scans*`) | `huggingface.co/datasets/allenai/olmOCR-bench` | `54a96a6fb6a2` | ODC-BY-1.0 | 98 + 36 PDFs (`09dd60ed43f8a81d`) |
| `SROIE` (ICDAR 2019) | `huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE` (strided 150) | `bffe40c26759` | CC-BY-4.0 | 150 receipts (`72529d756f994a78`) |

```text
markitai_after_commit:    a26c00f4baf2acc4bc6522405bed1cdb563d7df7
markitai_before_commit:   84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:    e51e9f2f55ffbd89e89cb5484753cfb2c1caebfc3d93f86a392b3b0136cbc246
markitai_before_binary:   4793e3373f27af7f37746e18de21f9a587b8666df899f55f37e2dd54ac51a52b
cargo_lock_sha256:        7fc57a9facb8bc3ce3e5743c73bc0d9c8cf9bc9f8dd1a3beaaf1102d47196ef2
scorer_sha256:            4593bb07917b9d3909902f5ff61a0b08c98a48d80bb8c413156ba36ed09aab94
run_final_bench_sha256:   21ff7d0138e7d0dc2d0ee4562d8f1abfc2a0444602b4bf2548b91968757f4c99
run_bench_sha256:         8865ab73645bc2252033419f115328ac2940c4e7b8f40f51451c75349c7f57db
corpus_aggregate_sha256:  54f7f76b761d16c972c05d742e31967f3b71f256c7ac66d0e7a1e0e6a8bbcb66
```

</details>
