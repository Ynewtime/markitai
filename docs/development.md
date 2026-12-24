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
- **Runners & skips:** Uses `cargo nextest` if installed (`MARKITAI_CHECK_RUNNER=cargo|nextest` overrides). `MARKITAI_CHECK_SKIP="name1 name2"` skips named Rust tests (e.g. Vision in macOS VMs). Auto-runs `bun install --frozen-lockfile` in `crates/markitai-cli/src/server/web/` if `node_modules` is stale.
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

- `vet` validates `desktop/native/app.json` and WiX XML, compiles and runs `desktop/native/core/mw_test.c`, and compile-checks release and `--e2e` native shells on the current host (macOS `clang`, Linux `cc`, or Windows MSVC `cl`).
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
