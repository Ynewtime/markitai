# Markitai's pinned PDF object library

This directory contains the published `lopdf` 0.46.0 package's library source
(`src`), `LICENSE` and its package manifest (examples, upstream tests,
`README.md`, `CHANGELOG.md` and `rustfmt.toml` omitted; `src/lib.rs` drops the
`#![doc = include_str!("../README.md")]` crate doc attribute and `Cargo.toml`
omits the removed example/test targets). `UPSTREAM.json` records the original
archive checksum, the upstream commit the package names and every copied file's
original checksum. The original MIT license remains in place. No Cargo registry
source was modified. The workspace coordinator owns the path patch and lockfile.

The first local change, marked `markitai` in its comments, touches one upstream
file and adds three (later changes are described at the end):

- `src/encodings/glyphnames.rs`: `Glyph::from_name` finds a name by binary
  search instead of one `match` arm per glyph name. The `match` had 4,495 arms
  compared in turn and was the largest function in markitai's CLI: 531,880
  bytes of code (symbol-address difference in an unstripped release-profile
  build). The `glyphs!` list, the associated constants, `Debug` and the
  duplicate-code check are unchanged; in test builds the macro also lists
  every name with its code in listing order.
- `src/encodings/glyphnames/lookup.rs` (new): the search. At compile time it
  checks that the sorted names are strictly ascending (so no name appears
  twice) and that their bytes fit 16-bit offsets, and packs them into one byte
  string with a bounds array and a code array, which hold no pointers for a
  position-independent executable to relocate at load.
- `src/encodings/glyphnames/sorted_names.rs` (new, generated): the 4,495 names
  with their codes in ascending byte order.
- `scripts/sorted_glyph_names.py` (new): writes `sorted_names.rs` from the
  `glyphs!` list. After changing the list, run
  `python3 vendor/lopdf/scripts/sorted_glyph_names.py`; `--check` exits 1 when
  the table is stale. A stale or hand-edited table out of order fails to
  compile, and one with a name missing, added or recoded fails the tests.

`from_name` returns what the `match` returned for every input. Tests beside
the change (three, in `lookup.rs`): each of the 4,495 listed names gives its
code and the table holds exactly those names; 251,701 changed names (every
prefix, a byte before or after, one byte changed by one, letters' case
flipped; 8,207 of them are other names) agree with the listing; a few named
cases. Seventeen mutants of the search, packing, order check, `from_name`,
the test listing and the table data are all caught (three at compile time).

`rustfmt.toml` is upstream's. Stable rustfmt warns that three of its options
(`wrap_comments`, `comment_width`, `format_strings`) need nightly and ignores
them; with the rest, `cargo fmt` in this directory changes no file upstream
wrote, and the added Rust files follow it. The workspace's `cargo fmt --all`
does not reach this directory.

The upstream suite was run in isolated copies of the unmodified and the
patched package, prepared the same way for an offline run: the workspace's
`Cargo.lock`; without the dev-dependencies `shellexpand` (used only by two
examples that need the `serde` feature), `criterion` and `wasm-bindgen-test`
(used by nothing packaged), and without the optional dependencies `image`,
`tokio`, `skrifa`, `jiff` and `time` and their features, whose sources are
not in the local registry; with an empty placeholder `assets/example.pdf` so
the unit-test target, which embeds that file, compiles. Unmodified: 304
passed, 33 failed, 3 ignored; patched: 307 passed (the three new tests), the
same 33 failed, 3 ignored. Every failure reads the `assets` directory, which
the published package leaves out.

Measured at `0c75bc0` with `cargo build --release -p markitai-cli` (rustc
1.98.1, macOS 27.0.1 on an 18-core Apple M5 Max with other builds running):
the CLI is 23,103,712 bytes with the registry package and with this copy
unchanged, and 22,641,360 bytes with the change (−462,352, −2.00%; code
−532,036, read-only data +61,440). The output of the 216 Chrome- and
Quartz-printed PDFs of the R41 PDF quality corpus is byte-identical. Two
paired, alternating timings of those files changed the total by −0.17% and
+0.03%, while the unchanged copy against the registry build (identical code)
moved −0.17% and −0.86%: no measurable difference. The corpus's
`/Differences` arrays name only glyphs outside the table (Chrome's `g0`,
`g3`, …), as do those of every other local test PDF; a lopdf built with and
without the change gives identical `extract_text` and per-code
`decode_text` results on those 250 distinct files and on a generated PDF
that names all 4,495 glyphs through `/Differences`.

## Later changes

Also marked `markitai`, these touch three more upstream files and add one
test:

- `src/document.rs` (`get_pages`), `src/parser_aux.rs` (the font encodings of
  `extract_text_chunks_from_page`) and `src/reader.rs` (`load_objects_raw`):
  maps that were collected from iterators are built by inserting their
  entries in turn, and the map from compressed objects to their containers
  becomes a list searched by halves. Collecting a `BTreeMap` first sorts the
  entries with the standard library's stable sort, compiled again for every
  source iterator type: 21,276 bytes of sort code for these four in an
  unstripped release build of markitai's CLI. Their keys arrive ascending and
  distinct (page numbers, another map's font names, the cross-reference
  table's object numbers), so inserting builds the same maps; the filtered
  object-stream map still keeps a repeated id's last object, as collecting
  did. The container list is collected in the table's order, so
  `binary_search_by_key` finds exactly the entries `BTreeMap::get` found.
- `tests/linearized_objstm_test.rs`: one test, with its own small builder,
  loads a file whose two object streams each hold an object no other stream
  holds, one where the cross-reference stream puts it and one where it does
  not, with and without a filter function (the two branches of
  `load_objects_raw`). It passes on this copy before and after the change,
  and catches each of four mutants of the new code (the container rule
  ignored, a neighbouring entry's container, the rule dropped from the filter
  branch, pages numbered from 0).

Measured at `452bf47` with `cargo build --release --locked -p markitai-cli
--bin markitai` (rustc 1.98.1, macOS 27 on an Apple M5 Max): the sort code
for these maps falls to none, and the stripped CLI loses 28,440 bytes of
`__TEXT` sections (33,088 bytes of file, which grows in 16 KiB pages). The
upstream suite, prepared as above: 308 passed (the added test), the same 33
failed, 3 ignored; `cargo clippy --all-targets` reports the same findings as
before (none in the changed code). The CLI's output for 219 PDFs (the 216
Chrome- and Quartz-printed PDFs of the R41 corpus, two trial prints and the
reference's `sample.pdf`) is byte-identical apart from each run's
`markitai_processed` time. Timing the CLI with these and the same round's other size changes on
50 of those PDFs (the largest and a sample; five alternating rounds after a
warm-up) moved the total by −0.22%, against −0.47% for an identical copy of
the old build: no measurable difference.

A further change, also marked `markitai`, touches `src/document.rs` and adds
one test to `tests/decryption.rs`:

- `get_encrypted` (and so `is_encrypted`, authentication and
  `EncryptionState::decode`) reads a trailer `/Encrypt` that holds the
  dictionary itself, as MuPDF and PyMuPDF write it, as well as a reference to
  one. Only a reference was read, so such a file looked unencrypted, was never
  authenticated, and loaded with every string and stream still encrypted;
  markitai then reported an owner-password-only PDF (RC4 40/128, AES-128,
  AES-256) as needing a password. `decrypt_raw` skips and removes the
  dictionary's object only when there is one; a document so decrypted records
  no `/Encrypt` object id, so its incremental save is refused as before.
- `an_encryption_dictionary_in_the_trailer_is_authenticated_and_decrypted`
  moves the dictionary lopdf writes into the trailer: with the empty user
  password the file opens on load; with a user password it stays encrypted
  without one and opens with it; `decrypt` reads the trailer's dictionary.

The upstream suite, prepared as above: 309 passed (the added test), the same
33 failed, 3 ignored.

An earlier change to `src/parser/mod.rs` let NUL and form feed separate
content-stream operators (an iText-modified page separates them with NUL).
lopdf 0.46.0 does the same (`content_treats_nul_and_form_feed_as_white_space`),
and also reads exactly one white-space character after an inline image's `ID`,
so that file is upstream's again and the local test is gone.

A further change, also marked `markitai`, adds `src/budget.rs` and touches
`src/lib.rs`, `src/object.rs` (`decode_filters`) and `src/reader.rs`
(`load_objects_raw`):

- `with_decompress_budget(limit, work)` runs `work` with every stream decoded
  on this thread drawing from one budget of `limit` bytes (a call inside a
  budget in force keeps that one). `decode_filters`, which every decoding
  method uses, caps each filter at what remains (with the caller's own limit
  when lower), takes the output from the budget, and fails a stream that would
  pass it with `MemoryLimitExceeded` naming the budget. Without a budget
  nothing changes. `current_decompress_budget` and
  `with_current_decompress_budget` hand a budget to work moved to another
  thread; the loader's rayon workers receive the calling thread's this way.
  `DecompressBudget` (`limit`, `remaining`) is public; nothing else is.
- A limit per stream (`LoadOptions::max_decompressed_size`) does not bound a
  document: a file of a few kilobytes can hold many streams each inflating to
  it, or nested filters that multiply. Markitai runs each PDF under a budget
  of 64 times the file and at least 1 GiB (`crates/markitai-core/src/pdf_budget.rs`).
- `budget::tests::a_budget_is_shared_nested_and_restored` covers sharing,
  nesting, another thread and restoring; markitai's tests check that a 5 MiB
  budget decodes two of eight 2 MiB content streams and that the loader's
  workers draw from it (an object stream of about 9 MiB loses its object under
  4 MiB, keeps it by default, and keeps it under 4 MiB when the workers are not
  handed the budget).

The library and integration tests (`--lib --tests`), prepared as above in
copies of the unmodified and the patched files: 302 and 303 passed (the added
test), the same 31 failed by name, 3 ignored.

Local example paths are replaced with `input.pdf` and `output.pdf` placeholders
to avoid distributing developer home paths. `UPSTREAM.json` retains the original
archive and upstream-file checksums; they describe the unmodified source, not
these privacy edits.

## 0.46.0

The copy moved from 0.45.0 to 0.46.0 (2026-10-22) by a three-way merge of
these changes onto the new package: files upstream changed and Markitai did
not are upstream's; `src/encodings/glyphnames.rs` (upstream changed a
comment the binary search replaces), `src/document.rs`, `src/parser_aux.rs`
and `src/object.rs` keep the changes above unchanged. In `src/reader.rs`
upstream now parses below `MIN_PARALLEL_ENTRIES` objects on the calling
thread and on rayon above it; the container list and the inserted maps are
as above, and only the parallel branch hands the workers the calling
thread's decompression budget (the sequential branch already draws from it).
`decode_filters_bounded` reads `DecodeParms` per filter, as upstream's
`decode_filters` now does. The sorted glyph-name table is still current
(`scripts/sorted_glyph_names.py --check`). The new upstream tests are copied;
the two performance tests upstream removed are gone. Fourteen examples and
tests the 0.46.0 archive ships with CRLF line ends are stored with LF, as
`.gitattributes` stores every text file; `UPSTREAM.json` keeps the archive's
checksums.

The library and integration tests (`--lib --tests`) were run in copies of the
unmodified 0.46.0 package and of this one, with registry dependencies and an
empty `assets/example.pdf`: 333 and 339 passed (the six added tests), the same
29 failed by name (all read the `assets` directory), none ignored.


## Its own workspace

`Cargo.toml` ends with an empty `[workspace]` table, marked `markitai`, so this
crate is a workspace of its own wherever the checkout sits. Without it Cargo
looks past the root that excludes this crate, and a checkout inside another
Cargo workspace (a worktree under `.claude/worktrees`) fails.

## Binary size & dependency deduplication (Wave 3A)

- `Cargo.toml`: aligned `brotli-decompressor` to `"6"` (unifying with `reqwest`),
  `flate2` to `default-features = false, features = ["zlib-rs"]` (unifying with
  `markitai-core`/`markitai-cli` and dropping `miniz_oxide` fallback), and
  `weezl` to `"0.1"` (unifying with `gif`/`tiff`).
- `src/encodings/glyphnames/lookup.rs`: replaced flat `NAME_BYTES` +
  `NAME_BOUNDS` with compile-time 16-entry block front-coding (`~47 KiB` vs
  `~70 KiB`, zero relocations, zero heap); all 251,701 probes in `lookup::tests`
  pass.
- `src/lib.rs`: exposed `pub fn glyph_code_from_name(name: &[u8]) -> Option<u16>`
  so `pdf-inspector` reuses lopdf's packed Adobe Glyph List without duplicating
  the ~70 KiB table.

### Ordered reference traversal

`src/document.rs` uses the existing `indexmap` dependency to track referenced
object IDs in discovery order. `src/processor.rs` reuses that index when
pruning unused objects from a PDF. This avoids two quadratic scans on large
page trees during Markitai's hidden-text inspection. The traversal still
visits every reference occurrence, expands each target once, and reports
unreachable objects in object-ID order. A test covers cycles, shared targets,
missing objects and generations.

### Content parsing

`src/parser/mod.rs` selects the grammar from the leading byte of each operand
and direct object. Only a direct object or a nested member can be a reference.
Flat, unescaped literals copy a slice. Nested and escaped strings still use
the bounded recursive reader. Hex strings consume whitespace between nibbles
and pad an odd trailing digit. Comments need no intermediate list. The strict
reader, the streaming reader and the tolerant reader share the same grammar.

Stream operations avoid allocating a vector for operators without operands.
Short integers and conventional decimal operands use a single numeric
prefix scan. Ambiguous signed fractions, oversized integers and non-numeric
operands still go through the common object grammar. The direct object and
indirect reference readers are unchanged.
