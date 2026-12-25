---
website: false
---

# Validation tools

Run source gates per [development](../development.md), binding tests per [bindings](../bindings.md), and package checks per [CI](../ci.md).

| Driver | Purpose |
|---|---|
| `drivers/windows-check-round38/check-windows.sh` | Cross-target Windows `clippy`/type check on macOS (stub headers; does not link/run Windows binaries) |
| `drivers/portable-raster-r1/` | PDF renderer comparison (`compare.py`), scanned-PDF generation (`make-scanned.py`), and OCR probes (`ocr-e2e.py`) |
| `drivers/vision-hang/run.py` | macOS Vision helper hang/restart verification |

## Differential checks

```sh
python3 scripts/audit_formats.py --reference /path/to/ref --library target/release/libmarkitai_ffi.dylib --output .local/audits/formats
python3 scripts/benchmark_cli.py --reference /path/to/ref --binary target/release/markitai --output .local/benchmarks/cli.json
cargo test -p markitai-core --locked --test integration html_
```

Use `.so` on Linux and `.dll` on Windows; isolate `HOME`/`MARKITAI_HOME`, use repo fixtures/loopback mocks, and store raw evidence (including external HTML extraction corpora such as WebMainBench, WCXB, Defuddle, Readability, and AEB) under ignored `.local/`.

## Release benchmark refresh

Before tagging or publishing any authorized release (`vX.Y.Z`), run all Tier 1 in-repo regression gates and refresh all five Tier 2 single-session cross-tool benchmark suites from the clean release commit under `.local/benchmarks/{html,pdf,office,ocr,other}-bench/`:

```sh
# Tier 1 in-repo CI regression gates (zero external corpora, zero network)
cargo test -p markitai-core --locked html_turndown_conformance
cargo test -p markitai-core --locked html_structural_gate
cargo test -p markitai-core --release --locked html_perf_stress
cargo test -p markitai-core --locked pdf_structural_gate
cargo test -p markitai-core --locked office_structural_gate
cargo test -p markitai-core --locked ocr_image_gate
cargo test -p markitai-core --locked mail_numbers_gate
cargo test -p markitai-core --locked markup_structured_gate
```

### Tier 2 single-session cross-tool suites

Build clean detached-worktree binaries (`git_dirty = false`, never pass `--allow-dirty`), pass explicit fresh `--out-dir` / `--results-dir` paths for every suite (all runners refuse to overwrite existing `results/baseline-*` directories), run each single-session suite with isolated `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` and `TZ=UTC`, and keep all raw corpora, predictions, scored JSON, logs, and provenance sidecars under ignored `.local/`:

1. **HTML (`.local/benchmarks/html-bench/`)** → [html-benchmarks.md](../html-benchmarks.md) & [zh/html-benchmarks.md](../zh/html-benchmarks.md):
   ```sh
   python3.13 .local/benchmarks/html-bench/build_markitai.py --rev <prev-tag> --out .local/benchmarks/html-bench/bin/markitai-bench-before
   python3.13 .local/benchmarks/html-bench/build_markitai.py --rev <release-commit> --out .local/benchmarks/html-bench/bin/markitai-bench-after
   python3.13 .local/benchmarks/html-bench/run_bench.py --out-dir .local/benchmarks/html-bench/results/<release-id> --expected-after-rev <release-commit>
   python3.13 .local/benchmarks/html-bench/compare_before_after.py --summary .local/benchmarks/html-bench/results/<release-id>/summary.json
   ```
2. **PDF (`.local/benchmarks/pdf-bench/`)** → [pdf-benchmarks.md](../pdf-benchmarks.md) & [zh/pdf-benchmarks.md](../zh/pdf-benchmarks.md):
   ```sh
   python3.13 .local/benchmarks/pdf-bench/build_drivers.py --rev <release-commit> --out .local/benchmarks/pdf-bench/bin/markitai-pdf-bench-<release-id>
   .local/benchmarks/pdf-bench/.venv/bin/python .local/benchmarks/pdf-bench/run_bench.py --stage all \
     --markitai-bin .local/benchmarks/pdf-bench/bin/markitai-pdf-bench-<release-id> \
     --rev-label <release-id> \
     --out-dir .local/benchmarks/pdf-bench/results/<release-id>
   .local/benchmarks/pdf-bench/.venv/bin/python .local/benchmarks/pdf-bench/score_and_diagnose.py \
     --results-dir .local/benchmarks/pdf-bench/results/<release-id>
   # For paired before/after release runs, use run_final_2c318922.py / score_final_2c318922.py with --out-dir / --results-dir.
   ```
3. **Office / ODF / RTF (`.local/benchmarks/office-bench/`)** → [office-benchmarks.md](../office-benchmarks.md) & [zh/office-benchmarks.md](../zh/office-benchmarks.md):
   ```sh
   python3.13 .local/benchmarks/office-bench/scripts/build_drivers.py --rev <prev-tag> --out-name markitai-office-bench-before --only markitai
   python3.13 .local/benchmarks/office-bench/scripts/build_drivers.py --rev <release-commit> --out-name markitai-office-bench-<release-id>
   .local/benchmarks/office-bench/.venv/bin/python .local/benchmarks/office-bench/scripts/run_bench.py \
     --markitai-bin markitai-office-bench-<release-id> --markitai-label markitai-<release-id> \
     --baseline-bin markitai-office-bench-before --baseline-label markitai-baseline-<prev-tag> \
     --out-dir .local/benchmarks/office-bench/results/<release-id>
   .local/benchmarks/office-bench/.venv/bin/python .local/benchmarks/office-bench/scripts/analyze_results.py \
     --results-dir .local/benchmarks/office-bench/results/<release-id>
   ```
4. **Images & Local OCR (`.local/benchmarks/ocr-bench/`)** → [ocr-benchmarks.md](../ocr-benchmarks.md) & [zh/ocr-benchmarks.md](../zh/ocr-benchmarks.md):
   ```sh
   python3.13 .local/benchmarks/ocr-bench/build_markitai.py --rev <prev-tag> --out .local/benchmarks/ocr-bench/bin/markitai-before
   python3.13 .local/benchmarks/ocr-bench/build_markitai.py --rev <release-commit> --out .local/benchmarks/ocr-bench/bin/markitai-<release-id>
   .local/benchmarks/ocr-bench/.venv/bin/python .local/benchmarks/ocr-bench/run_final_bench.py \
     --before-bin .local/benchmarks/ocr-bench/bin/markitai-before \
     --after-bin .local/benchmarks/ocr-bench/bin/markitai-<release-id> \
     --out-dir .local/benchmarks/ocr-bench/results/<release-id>
   ```
5. **Other Formats (`.local/benchmarks/other-bench/`)** → [format-benchmarks.md](../format-benchmarks.md) & [zh/format-benchmarks.md](../zh/format-benchmarks.md):
   ```sh
   python3.13 .local/benchmarks/other-bench/scripts/build_drivers.py --rev <release-commit> --out-name markitai-other-bench-<release-id>
   .local/benchmarks/other-bench/.venv/bin/python .local/benchmarks/other-bench/scripts/run_bench.py \
     --markitai-bin .local/benchmarks/other-bench/bin/markitai-other-bench-<release-id> \
     --out-dir .local/benchmarks/other-bench/results/<release-id>
   # For paired before/after release runs, pass --out-dir to scripts/run_final_025421bf.py.
   ```

- **Refresh all 10 bilingual docs & audit regressions:** Inspect each suite's summary/comparison output for zero unexplained quality, structural, security, or latency regressions, then update all 10 EN/ZH benchmark pages in lockstep (headline metrics, suite tables, latency/memory/footprint, tool/toolchain versions, and provenance SHA-256 digests). Keep zero personal paths and zero foreign `--flags` in published `docs/` pages (`docs/tests/test_contracts.py` enforces CLI option parity on every published page, while `website: false` maintainer docs are excluded from the published flag scan).
- **Verify before commit/tag:**

```sh
(cd docs && bun scripts/changelog.mjs --check && bun run docs:build)
cargo build --locked -p markitai-cli
MARKITAI_BIN=target/debug/markitai uv run --no-project --with 'pytest==9.1.1' pytest docs/tests
python3.13 scripts/test_cli_documentation.py
python3.13 scripts/privacy_check.py
```
