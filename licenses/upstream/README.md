# Exact-version upstream license attribution

This directory supplies complete license texts and required weak-copyleft source
for the 18 crates in `Cargo.lock` that publish no license file in their crates.io
package. Every file is verified offline against `inventory.json` and
`manifest.json` by `scripts/license_overlay.py` before packaging. This is
mechanical provenance verification, not legal review (`legal_review: not_performed`).

## Covered packages (18)

- **Same-commit upstream license files (9):** `alloc-stdlib` 0.2.4 and 0.3.0
  (`BSD-3-Clause`), `atomig-macro` 0.4.0 (`MIT/Apache-2.0`), `heifer` 0.2.0
  (`MIT OR Apache-2.0`), `jni` 0.22.5, `jni-macros` 0.22.5, `jni-sys-macros`
  0.4.1, `rustls-platform-verifier-android` 0.2.0 (`MIT OR Apache-2.0`), and
  `napi-sys` 3.4.1 (`MIT`, preserving both original MIT copyright notices).
- **Exact-version notice + linked official terms (6):** `dispatch2` 0.3.1,
  `objc2-core-foundation` 0.3.2, `objc2-core-graphics` 0.3.2, `objc2-image-io`
  0.3.2, and `objc2-vision` 0.3.2 (`Zlib OR Apache-2.0 OR MIT`; exact-commit
  `LICENSE.md` plus the linked Apache-2.0 text); `selectors` 0.41.0 (`MPL-2.0`;
  exact-commit `lib.rs` notice plus the linked MPL-2.0 text).
- **Historical MIT originals (3):** `objc2` 0.6.5, `objc2-encode` 4.1.0, and
  `objc2-foundation` 0.3.2 (`MIT`). Each keeps its exact-commit `LICENSE.md`
  (including the upstream Apple SDK discussion) alongside the reviewed original
  upstream MIT text (`LICENSE-MIT-HISTORICAL.txt`, Steven Sheldon's notice) and
  target-anchored provenance URLs and SHA-256 digests in `manifest.json`.

## Weak-copyleft covered source

The unmodified crates.io archive for `selectors` 0.41.0 (`MPL-2.0`) is kept
offline at `source-archives/selectors-0.41.0.crate` (SHA-256
`8322aebea94a6cc288ff884e8a49bdbceef60206c400c6c46d22e62fc4fd91a6`, 21 members).
Its internal `.cargo_vcs_info.json`, `Cargo.toml.orig` and `lib.rs` MPL-2.0
notice bytes are checked against `manifest.json` on every packaging run.

## Verification and packaging

Each package entry in `manifest.json` pins the exact upstream Git commit,
source URLs, SHA-256 digests of its published `.cargo_vcs_info.json` and
`Cargo.toml.orig`, and SHA-256 digests of every overlay file. `inventory.json`
seals every file in this directory so unreviewed edits or extra files fail
closed. CLI archives, Python wheels (`.dist-info/licenses/`), npm packages,
desktop bundles and static-Go bundles distribute the verified `overlay/` files,
`source-archives/selectors-0.41.0.crate`, `README.md` and `manifest.json`.
