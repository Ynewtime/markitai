---
website: false
---

# Native CI and releases

Workflows under `.github/workflows/` validate source builds, cross-platform CLI archives (`markitai-cli-v<ver>-...`), wheels, the Markitai desktop app, and `markitai.dev`.

## Checks

- `check.yml` runs `scripts/check.py` across the six release platforms (`aarch64`/`x86_64` macOS, `x86_64`/`aarch64` Linux, `x64`/`arm64` Windows). Slow targets split build and execution via `--target T --build-tests FILE` / `--lint` / `--run-tests FILE [--partition]`.
- `native.yml` runs clean-checkout package acceptance (`scripts/ci_packages.py`), verifying archive/wheel inventory, PE32+ COFF machine headers (`0x8664`/`0xaa64`), installed entry points, Markdown round-trips, MCP tools, and license attribution (`licenses/{hayro,paddleocr,libwebp,rav1d,pricing,tailwind}`, `vendor/web/`, and the 7-file doc whitelist in `scripts/cli_documentation.py`).
- Static Go packages (`darwin_arm64`, `linux_amd64` glibc) use `scripts/package_go_static.py` separately ([bindings](bindings.md#static-go-package)).

## Website

- `website-check.yml`: Validates changelog tag gating (`bun scripts/changelog.mjs --check`), builds VitePress from `docs/`, builds debug `markitai`, and runs the full `pytest docs/tests` suite (including built-site hidden-doc exclusion and link-rewriting checks).
- `deploy-website.yml`: Validates changelogs, builds `docs/` (excluding `website: false` source-only files), runs site-only `pytest -m "not needs_cli" docs/tests` against the built output, and deploys to GitHub Pages on `main` pushes touching `docs/**`, `scripts/install/**`, or `CHANGELOG*.md` (also triggered by `release.yml` after tag publication).

## Releases

`.github/workflows/release.yml` runs `scripts/release_build.py` subcommands. Pushing a `v2.*` tag publishes; manual dispatch is a dry run (`-f dry_run=false` publishes only on a tag).

| Job | Action |
|---|---|
| `prepare` | Verifies tag == Cargo/`pyproject.toml`/`server.json` version, tag on `main`, and extracts EN/ZH release notes (uses summary lead if section `> 100,000` chars) |
| `test` | Runs `check.yml` across all 6 targets (dry runs skip Intel Mac unless `-f intel_mac_tests=true`) |
| `cli` | Builds & smoke-tests 6 platform archives (`aarch64-apple-darwin` disables LLVM machine outliner for Xcode 16.4; Linux builds in `manylinux_2_28` glibc 2.28; Windows links static CRT; `x86_64-apple-darwin` cross-builds on arm64) |
| `wheel` | Builds & smoke-tests 6 `cp310-abi3` wheels with full license set |
| `smoke-intel` | Runs cross-compiled `x86_64-apple-darwin` archive + wheel checks on Intel Mac |
| `sdist` | Builds sdist (including vendored `[patch.crates-io]` crates & notices) and verifies pip build from it |
| `desktop` | Builds and install-checks Markitai Desktop packages (`darwin-arm64` `.dmg`, `linux-amd64` `.deb`/`.tar.gz`, `windows-amd64` `.msi`) around this run's `cli` archives via `desktop-web.yml` (`archive: artifact`, 14-day artifacts) on both dry runs and publish runs |
| `github-release` | Compares archive/wheel licenses, stages CLI/wheel/sdist/desktop packages + `RELEASE-NOTES[.zh].md`, generates `SHA256SUMS` and attestations, and publishes Release |
| `pypi` / `mcp-registry` / `website` | Publishes 6 wheels (no sdist) via PyPI OIDC + PEP 740, publishes `server.json` to MCP Registry, and triggers `deploy-website.yml` |

On failed tag runs, use **Re-run failed jobs** within 14 days (never start a fresh workflow run after `github-release` publishes, as rebuilt archives differ from published `SHA256SUMS`).

### The release commit

1. Run `python3 scripts/release_build.py prepare-version X.Y.Z` (preflights tracked files for stale references to the previous version before mutating manifests, then updates `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `bindings/node/package.json`, `server.json`, `desktop/native/app.json`, and `help_en.txt`).
2. If preflight flags stale guide lines, update them and re-run `prepare-version` until it finishes clean.
3. Move `.local/changelog-unreleased[.zh].md` into `CHANGELOG[.zh].md` under `## [X.Y.Z] - YYYY-MM-DD` and verify with `release_build.py notes --version X.Y.Z --output notes.md`.
4. Run `release_build.py version --tag vX.Y.Z` and `python3 scripts/check.py`, commit & push `main`, run a dry run (`gh workflow run release.yml --ref main`), then push annotated tag `vX.Y.Z`.

### Setup scripts

`scripts/install/setup.sh` and `setup.ps1` verify `SHA256SUMS`, stage new files before swapping, record an install receipt (safe updates/uninstalls without deleting unrelated files), remove `uv tool` 1.x automatically, offer `doctor --fix` interactively (`MARKITAI_INSTALL_OPTIONAL=1|0`), and support `MARKITAI_VERSION`, `MARKITAI_INSTALL_DIR`, `--uninstall`/`-Uninstall`, and `MARKITAI_DOWNLOAD_URL` (tested by `scripts/test_setup_scripts.py`).
