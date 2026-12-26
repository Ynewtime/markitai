---
website: false
---

# Development

Read [AGENTS.md](../AGENTS.md) and check `git status --short --branch` before working. Between releases `Cargo.toml` keeps the last released version; releases are [one commit and a tag](ci.md#the-release-commit).

## Toolchain floors

| Component | Minimum | Source |
|---|---|---|
| Rust | `1.92` (`hayro` floor) | Workspace `Cargo.toml` |
| Python | `3.10` (`3.13` recommended for scripts) | `bindings/python/pyproject.toml` |
| Bun / Node.js | Bun `1.4` / Node `18` | `crates/markitai-cli/src/server/web/`, `docs/` / `bindings/node/package.json` |
| Go | `1.23` (bindings) | `bindings/go/go.mod` |

## Source gate (`scripts/check.py`)

```sh
python3.13 scripts/check.py            # full gate (fmt, Rust tests, clippy -D warnings, helper tests)
python3.13 scripts/check.py --quick    # only crates affected since merge-base with origin/main (+ all helper tests)
```

- **Isolation:** Sets `HOME`/`USERPROFILE` → `.local/test-user-home` and `MARKITAI_HOME` → `.local/test-home`, unshims `mise`/`asdf` interpreters on `PATH`, hides local `copilot`/`claude`/`codex` binaries from Rust tests, and bounds helper-test subprocesses via `scripts/bounded_run.py`.
- **Runners & skips:** Uses `cargo nextest` if installed (`MARKITAI_CHECK_RUNNER=cargo|nextest` overrides). `MARKITAI_CHECK_SKIP="name1 name2"` skips named Rust tests (e.g. Vision in macOS VMs). Auto-runs `bun install --frozen-lockfile` in `crates/markitai-cli/src/server/web/` if `node_modules` is stale; `scripts/test_web_dist.py` runs workbench unit tests, `typecheck`, `check-css-scale.mjs` (scales, dead CSS classes, `760px`-only breakpoints, leaf-only `container-type`), `check-contrast.mjs` (139 light/dark WCAG 2.2 AA pairs), `check-copy.mjs` (en/zh/ja parity, dead keys, zero dashes, glossary, budgets), and `check-test-style.mjs` (`readFileSync` ratchet).
- **Integration tests:** `crates/markitai-cli/tests/` compiles as two binaries (`integration` and `update`), including `tests/workflows.rs` validating `.github/workflows/*.yml`.
- **Manual Rust commands:**

```sh
cargo fmt --all --check
cargo test --workspace --locked --no-fail-fast
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --release --locked -p markitai-cli
```

## Fast local builds (opt-in)

| Speedup | Setup / Usage |
|---|---|
| Affected-only gate | `python3.13 scripts/check.py --quick` (changed crates + helper tests) |
| Parallel test runner | `cargo install cargo-nextest --locked` (auto-detected by `scripts/check.py`) |
| Workbench UI hot reload (debug builds) | `bun --cwd crates/markitai-cli/src/server/web run watch` + `MARKITAI_DEV_WEB_DIR=crates/markitai-cli/src/server/web/dist target/debug/markitai serve` |
| Compiler cache | `RUSTC_WRAPPER=sccache` (install `sccache` to share crates across worktrees) |
| Faster linker | Linux: `RUSTFLAGS="-C link-arg=-fuse-ld=mold"` (or `lld`); Windows: `RUSTFLAGS="-C linker=lld-link"` |

## Intel macOS from Apple silicon

With `rustup target add x86_64-apple-darwin`, pass `--target x86_64-apple-darwin` to `clippy`, `test`, and `build --release`. Under Rosetta 2, Vision OCR fails without an error, CoreGraphics may crash on malformed PDFs (affected tests handle/skip with stderr notes), and AVX/AVX2 paths are absent.

## Markitai desktop app

`desktop/native/` is the native C11/ObjC desktop app ([Markitai desktop](desktop-web.md)):

```sh
python3.13 scripts/desktop_web_build.py vet
python3.13 scripts/desktop_web_build.py stage --archive markitai-cli-v<ver>-<target>.tar.gz|.zip [--sums SHA256SUMS]
python3.13 scripts/desktop_web_build.py build --platform darwin/arm64|linux/amd64|windows/amd64 [--e2e]
python3.13 scripts/desktop_web_e2e.py ROUND [--only NAME,...]
python3.13 scripts/desktop_web_install.py run --package PACKAGE [--evidence DIR]
python3.13 scripts/desktop_web_install.py convert --pid PID --origin http://127.0.0.1:PORT
```

- `vet` validates `desktop/native/app.json` and WiX XML, compiles and runs `desktop/native/core/mw_test.c` (plus `desktop/native/macos/mw_macos_cookies_test.m` on macOS), and compile-checks release and `--e2e` native shells on the current host (macOS `clang`, Linux `cc`, or Windows MSVC `cl`).
- On macOS, pass `--sign-identity "<NAME>"` or set `MARKITAI_MACOS_SIGN_IDENTITY="<NAME>"` (e.g. a local self-signed Code Signing certificate in Keychain Access or a `Developer ID Application:` certificate) to sign local or release `.app` bundles with a stable identity so macOS TCC permissions survive rebuilds; `Developer ID Application:` identities automatically add `--options runtime --timestamp` and sign the `.dmg` for notarization (`--e2e` always stays ad-hoc `-`).
- `--e2e` builds an isolated `dev.markitai.app.e2e` automation binary driven by `desktop_web_e2e.py` (evidence in `.local/desktop-web-e2e/ROUND/`). `desktop_web_install.py run` installs, launches, converts via the bundled server, quits, and uninstalls on macOS/Linux.
- `.github/workflows/desktop-web.yml` runs builds, install checks, and E2E on `macos-15`, `ubuntu-24.04` (Xvfb), and `windows-2025` (caching CLI archives by `desktop_web_build.py archive-key`).

## Documentation & Website

`docs/` is the single documentation source and VitePress site (`markitai.dev`, EN at `docs/*.md`, ZH under `docs/zh/*.md`). Public guides map to `/guide/<slug>` and `/zh/guide/<slug>` via VitePress `rewrites`; source-only engineering/maintainer docs set `website: false` in their frontmatter and are automatically excluded from the site build, search index, and sitemap.

```sh
cd docs && bun install --frozen-lockfile && bun run docs:build
# Contract tests against built CLI:
cargo build --locked -p markitai-cli
MARKITAI_BIN=target/debug/markitai uv run --no-project --with 'pytest==9.1.1' pytest docs/tests
```

- `docs/scripts/changelog.mjs` merges released `CHANGELOG*.md` + `docs/changelog/python-1.x*.md` gated by `vX.Y.Z` tags (`--check` fails on untagged/one-language sections). `docs/scripts/setup-scripts.mjs` copies `scripts/install/setup.{sh,ps1}` into `docs/public/`.
- Mermaid blocks render to SVG at build time via `pele`; `docs/NOTICE` must name every `docs/package.json` dependency.
- Workbench E2E helpers: `uv run scripts/website_shots.py`, `scripts/workbench_upload_e2e.py` (`--nginx`, `--ui DIR`), `scripts/workbench_address_e2e.py`. After building `markitai-cli`, run `uv run scripts/workbench_compare_e2e.py` to check toolbar positions and the Files count as the result, original and PDF styles load.

## Release validation & benchmark refresh

Every authorized release (`vX.Y.Z`, per [the release commit](ci.md#the-release-commit)) must run all Tier 1 in-repo regression gates and refresh all five published cross-tool benchmark suites from the clean release commit before tagging or publishing (never use `--allow-dirty` or uncommitted trees):

| Suite | `.local/benchmarks/` harness (always pass a fresh `--out-dir` / `--results-dir`) | Bilingual docs pages (refresh in lockstep) |
|---|---|---|
| HTML | `.local/benchmarks/html-bench/` (`build_markitai.py`, `run_bench.py --out-dir`, `compare_before_after.py`) | [html-benchmarks.md](html-benchmarks.md), [zh/html-benchmarks.md](zh/html-benchmarks.md) |
| PDF | `.local/benchmarks/pdf-bench/` (`build_drivers.py`, `run_bench.py --out-dir` / `run_final_*.py`, `score_and_diagnose.py --results-dir` / `score_final_*.py`) | [pdf-benchmarks.md](pdf-benchmarks.md), [zh/pdf-benchmarks.md](zh/pdf-benchmarks.md) |
| Office / ODF / RTF | `.local/benchmarks/office-bench/` (`scripts/build_drivers.py`, `scripts/run_bench.py --out-dir --baseline-bin`, `scripts/analyze_results.py --results-dir`) | [office-benchmarks.md](office-benchmarks.md), [zh/office-benchmarks.md](zh/office-benchmarks.md) |
| Images & Local OCR | `.local/benchmarks/ocr-bench/` (`build_markitai.py`, `run_final_bench.py --before-bin --after-bin --out-dir`, `scorer.py`) | [ocr-benchmarks.md](ocr-benchmarks.md), [zh/ocr-benchmarks.md](zh/ocr-benchmarks.md) |
| Other Formats | `.local/benchmarks/other-bench/` (`scripts/build_drivers.py`, `scripts/run_bench.py --out-dir` / `scripts/run_final_*.py`) | [format-benchmarks.md](format-benchmarks.md), [zh/format-benchmarks.md](zh/format-benchmarks.md) |

- Every runner requires an explicit fresh `--out-dir` under `results/` and refuses to overwrite archived `results/baseline-*` evidence. Refresh all 10 EN/ZH benchmark pages in lockstep with verified tables, tool/toolchain versions, matched-subset timings, and provenance SHA-256 digests, keeping all raw corpora, predictions, logs, and provenance sidecars under ignored `.local/`.
- Keep published `docs/` pages free of personal paths and foreign `--flags` (any flag unknown to `markitai` outside `docs/tests/test_contracts.py`'s `_FOREIGN_FLAGS` fails contract tests).
- Before committing and tagging, verify the rebuilt site, contract tests, and privacy scan (see [Validation tools](validation/README.md#release-benchmark-refresh) for exact suite commands and provenance checks):

```sh
(cd docs && bun scripts/changelog.mjs --check && bun run docs:build)
cargo build --locked -p markitai-cli
MARKITAI_BIN=target/debug/markitai uv run --no-project --with 'pytest==9.1.1' pytest docs/tests
python3.13 scripts/privacy_check.py
```
