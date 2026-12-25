# Markitai's pinned iWork reader

This directory contains the published `iwork` 0.2.1 package's library source
(`src`, without the standalone CLI `src/bin`), `LICENSE` (MIT, unchanged) and
its package manifest (upstream integration tests, examples, CLI binary and
`README.md` omitted). `UPSTREAM.json` records the original archive checksum,
upstream commit and every copied file's original checksum. No Cargo registry
source was modified. The workspace coordinator owns the path patch and lockfile.

## Why

The Numbers reader uses iwork 0.2.1. Every published iwork release (0.2.1 to
0.4.0) requires zip 2, whose `extract()` carries RUSTSEC-2026-0367, 0368 and
0369, fixed only in zip 9. Markitai never extracts with iwork, but the
advisories stay in the lockfile while any zip 2 is resolved. iwork 0.2.1
reads and writes its packages through APIs zip 9 keeps, so this copy depends
on zip 9 and the workspace resolves a single zip.

## Changes

Each change is marked `markitai` in a comment.

- `Cargo.toml`: zip 9.0.5 with the `deflate-flate2-zlib-rs` backend the
  workspace already uses, instead of zip 2 with `deflate` (which also built
  zopfli and miniz_oxide); omitted `[[bin]]`, `[[example]]` and `[[test]]`
  targets for the removed non-library files.

- `src/iwa.rs`, `src/pb.rs`, and `src/document.rs` expose the existing object
  reader and a package loader with a stream callback. Markitai validates and
  retains each object once. The default loader still decompresses each stream,
  and both loaders check encryption and detect document kind. Message, object
  header, and protobuf field lengths that cannot fit a platform index are
  rejected before allocation.

- `src/table.rs` decodes two-corner `CELL_REFERENCE_NODE` (36) merge ASTs in
  `merges_from_owner` into their full `rows`/`columns` span instead of stopping
  after the first corner, and refuses negative zigzag coordinates or malformed
  multi-corner merge formulas.

## Its own workspace

`Cargo.toml` ends with an empty `[workspace]` table, marked `markitai`, so this
crate is a workspace of its own wherever the checkout sits. Without it Cargo
looks past the root that excludes this crate, and a checkout inside another
Cargo workspace (a worktree under `.claude/worktrees`) fails.
