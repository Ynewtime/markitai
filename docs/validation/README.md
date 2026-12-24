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

## Release HTML benchmark refresh

Before tagging or publishing any authorized release (`vX.Y.Z`), run the Tier 1 in-repo HTML gates ([html-benchmarks.md](../html-benchmarks.md#reproducibility)) and refresh the Tier 2 single-session cross-tool benchmark from the clean release commit under `.local/benchmarks/html-bench/`:

```sh
# 1. Build clean detached-worktree binaries (stamps embedded --provenance and .provenance.json; never pass --allow-dirty)
python3.13 .local/benchmarks/html-bench/build_markitai.py \
  --rev <prev-tag> \
  --out .local/benchmarks/html-bench/bin/markitai-bench-before
python3.13 .local/benchmarks/html-bench/build_markitai.py \
  --rev <release-commit> \
  --out .local/benchmarks/html-bench/bin/markitai-bench-after

# 2. Run the single-session interleaved benchmark (defaults: 10 tools, 5 primary corpora + modern_diag, warmup=30, rounds=3, seed=42)
python3.13 .local/benchmarks/html-bench/run_bench.py \
  --out-dir .local/benchmarks/html-bench/results/<release-id> \
  --expected-after-rev <release-commit>

# 3. Produce paired before/after deltas, bootstrap CIs, cross-tool rankings, and per-page regression audit
python3.13 .local/benchmarks/html-bench/compare_before_after.py \
  --summary .local/benchmarks/html-bench/results/<release-id>/summary.json
```

- **Clean provenance & isolation:** `build_markitai.py` compiles `markitai-core` (`default-features = false`) from an immutable detached git worktree with `git_dirty = false`. `run_bench.py` enforces a clean repository and matching embedded `git_head` (omit `--expected-after-rev` when `HEAD` is `<release-commit>`), isolates `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` under `.local/benchmarks/html-bench/isolated-home`, and sets `TZ=UTC`. Keep all raw corpora, predictions, scored JSON, logs, and provenance sidecars in `.local/`.
- **Refresh bilingual docs & audit regressions:** Inspect `comparison.md` / `comparison.json` for zero unexplained quality, structural, or latency regressions, then update [docs/html-benchmarks.md](../html-benchmarks.md) and [docs/zh/html-benchmarks.md](../zh/html-benchmarks.md) in lockstep (headline metrics, suite tables, latency/memory, tool/toolchain versions, and provenance SHA-256 digests). Keep zero personal paths and zero foreign `--flags` in published `docs/` pages (`docs/tests/test_contracts.py` enforces CLI option parity on every published page, while `website: false` maintainer docs are excluded from the published flag scan).
- **Verify before commit/tag:**

```sh
(cd docs && bun run docs:build)
cargo build --locked -p markitai-cli
MARKITAI_BIN=target/debug/markitai uv run --no-project --with 'pytest==9.1.1' pytest docs/tests
python3.13 scripts/privacy_check.py
```
