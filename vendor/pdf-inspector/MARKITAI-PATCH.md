# Markitai's pinned PDF reader policy

This directory contains the published `pdf-inspector` 1.25.2 package's required
source and BCMap data (the upstream Python stub `pdf_inspector.pyi` and API doc
`docs/rust-api.md` are omitted, along with their `Cargo.toml` entries).
`UPSTREAM.json` records the original archive checksum, upstream commit and every
copied file's original checksum. The original MIT license and
`external/bcmaps/LICENSE` remain in place. No Cargo registry source was modified.
The workspace coordinator owns the path patch and lockfile.

The local changes, each marked `markitai` (or, for sorts, made through
`crate::sort`), are limited to the files listed here:

- `src/extractor/{mod,word_gaps,content_stream,xobjects}.rs` distinguish
  modest CJK justification offsets from printed spaces in page and form
  text. Page and Form text operators use the actual leading, including
  zero, and nested Forms inherit it from the caller (ISO 32000-1,
  tables 105 and 108). `src/extractor/layout.rs` keeps numeric values in adjacent,
  aligned label and value rows near a page edge.
- `src/markdown/mod.rs` and `src/tables/{detect_rects,detect_heuristic}.rs`
  reuse unfiltered runs when possible, skip grids without enough rectangles,
  exclude dominant page backgrounds from cell sizing, and assign metadata
  rows once. `src/tables/{detect_heuristic,format}.rs` retain a name above
  a blank affiliation and keep a wrapped name with its institution in
  labeled bylines. `src/text_quality.rs` excludes long encoded tokens from the
  word case histogram while checking their original text for decoding errors.
- `src/glyph_fallback.rs`, `src/glyph_fallback/{shape.rs,index.dat}`,
  `src/{detector,tounicode,lib}.rs` and `tools/glyph_index.rs` add
  [outline verification](#outline-index) for missing glyph maps.
- `src/glyph_fallback/legacy_pl.rs` checks single-byte Polish Type 1
  subsets separately. Only replace stale names and Unicode entries when
  the embedded outlines share the expected letter shapes in the same
  font, covering at least four variants including an ogonek.
- `src/lib.rs`, `src/extractor/mod.rs` let the caller's bounded page
  workers prepare text runs with a worker-local font cache. Results go
  back to the originating document in order under the existing run budget.
  Partition text, lines and rectangles once, keeping masks and repeated
  or out-of-order page selections intact. A complete cache of visible
  text can also finish positioning runs on these workers. Restore the
  previous table-cell boundaries after every job. Inferred spaces allow
  bounded rounding error when subtracting page coordinates.
- `src/text_quality.rs` short-circuits Unicode-only tests for ASCII,
  counts decorative leaders in one pass and filters runs in place.
- `src/transcript_columns.rs` (added), `src/lib.rs` read parallel columns
  of dense prose on accepted OCR layers. Check the character inventory,
  allowing line-end hyphenation and regularly spaced gutter line numbers.
  Keep the verified labels and their PDF y coordinates in a source
  comment. In `src/extractor/mod.rs` keep adjacent baselines of
  hidden word boxes separate when the other column is slightly skewed.
  For individually placed words require a continuous body gap and
  reconstruct baselines inside each column, preserving removal masks.
  In `src/markdown/mod.rs` skip repeated table detection on those
  columns only when the original page had no Markdown table.
- `src/extractor/content_stream.rs`, `src/extractor/word_gaps.rs` use
  mapped space widths when an ordinary letter occupies the guessed CID
  space slot. Actual glyph advances stay unchanged.
- `src/tounicode.rs`, `src/tounicode_mac_order_tests.rs` index custom
  TrueType post names once per glyph-map build and test equality with
  direct glyph lookups.

- `src/text_utils.rs`: page-number recognition requires a complete folio
  expression, preserving paragraphs such as `Page 42 explains the result` and
  `Page 3 of 10 contains the method`. A shared text-mode predicate distinguishes
  explicitly requested mode-3 OCR layers from mode-7 clipping-only glyphs.
- `src/markdown/postprocess.rs`: require complete folios after reader-generated
  heading/emphasis wrappers, while preserving code and HTML literal blocks.
  Update the old tests that intentionally deleted substantive `Page N` prose.
  URL linking and space/punctuation tidying skip fenced code, which is kept
  verbatim (a URL in a string literal, alignment spaces).
- `src/extractor/content_stream.rs`: keep the graphics-state rendering mode
  across text objects; reject invalid `Tr` values; suppress nonpainting runs
  without changing their cursor advances. All-nonpainting `ActualText` glyphs
  cannot reintroduce their replacement text.
- `src/extractor/xobjects.rs`: apply the same mode and cursor rules inside Form
  XObjects, preserving inherited state and nested graphics-state restoration.
- `src/extractor/layout.rs`: an isolated edge number that shares its baseline
  with other text is kept as content (a printed table's last row) unless a
  folio-like edge number in the same band corroborates it: another page with the
  same value or value per page step of one or two, or a same-page neighbour one
  apart on its baseline (spreads). Explicit folios and isolated numbers are the
  only evidence; baseline lookups use a per-page index. Page-selected extraction
  fetches document context for such numbers. The added unit test fails on the
  unmodified file and on a variant without the spread rules. Run in an isolated copy with
  optional and dev dependencies removed, the crate's unit tests gave 1,596
  passed and 21 failed; the same 21 fail without this change (17 need fixture
  files outside the copied scope, 4 assert upstream behavior).
- `src/lib.rs`: per-page Markdown receives a tagged PDF's structure-tree tables,
  as the whole-document conversion does. Without them a table drawn without
  rules is found only from the alignment of its text, which splits wrapped,
  vertically centred cells into broken rows. Structure roles are not passed;
  on the Chrome-printed corpus they changed nothing further. The tables' cell
  MCIDs are known to text extraction while it runs (`with_table_cells`).
- `src/extractor/mod.rs` (also listed below): the runs of two different
  structure-tree table cells are not merged into one item, which would keep
  only the first cell's MCID and leave the next cell empty (a table in the
  browser's default style, cells a few pixels apart). Other runs merge as
  before; refusing every MCID boundary turned a sidenoted essay into a false
  table.
- `src/markdown/mod.rs` (also listed below): a structure-tree table is used
  when it holds at least 80% of the text items inside its own bounds, besides
  the upstream rule of half its band, so a fully tagged table among long
  paragraphs is kept; partial tagging still falls through to geometry.
- `src/extractor/fonts.rs`: a Type3 font's mirrored `FontMatrix` flips its
  runs' glyph side only when its glyphs are drawn above the glyph-space origin
  (`FontBBox`). Chrome/Skia mirrors the matrix over glyphs drawn y-down, so its
  runs stood one font size below their baseline and interleaved with the
  embedded fonts of the same line; dvips/PK fonts keep the old handling.
- `src/sort.rs` (new, `mod sort` in `src/lib.rs`) and 132 sort calls in
  `src/bidi.rs`, `src/text_utils.rs`,
  `src/extractor/{layout,mod,reading_order,scripts,underline,word_gaps}.rs`,
  `src/markdown/{analysis,furniture,heading,mod}.rs` and
  `src/tables/{detect_heuristic,detect_lines,detect_rects,detect_struct,grid,mod}.rs`
  (twelve of these files were otherwise unmodified): one compiled sort per
  element type. A closure is a type of its own, so every `sort_by` with a
  closure compiled the standard library's stable sort again, about 4 KB for a
  list of floats and up to 25 KB for a list of items, and once more for each
  caller of a generic function such as `sort_rtl_cell_items`.
  `crate::sort::stable(v, &mut compare)` takes the comparator as a trait
  object. A call keeps its element type and its comparator, and the stable
  sort's steps depend only on those and on the comparisons' results, so the
  order is the same, also where a comparator is not a total order
  (`partial_cmp` read as `Equal`). `f32_ascending` and `f32_descending`
  replace `sort_by(|a, b| a.total_cmp(b))` and its reverse: two floats
  `total_cmp` finds equal have the same bits, so the descending order is the
  ascending one reversed. Calls are changed only where their element type had
  more than one sorting closure in markitai's CLI (two `sort_by_key` calls
  become `stable` with their key's `cmp`); every call of `crate::sort` is a
  markitai change. The float sorts of `src/lib.rs` (vector grids, TSR) are
  left as they were, since the CLI does not compile them. No sort became
  unstable and no unstable sort changed.

  Measured on `3129ec2` with `cargo build --release -p markitai-cli` (rustc
  1.98.1, macOS 27.0.1 on an 18-core Apple M5 Max): the CLI is 22,773,504
  bytes before and 21,947,328 after (−826,176, −3.6%, including four
  markitai-core sorts changed alongside). In an unstripped build of the same
  profile with v0 symbol names, the code of `core::slice::sort`
  instantiations naming `pdf_inspector` (symbol-address differences) fell
  from 849,180 to 155,728 bytes. The 216 Chrome- and Quartz-printed PDFs of
  the R41 quality corpus give byte-identical output apart from the
  `markitai_processed` line, and paired, alternating runs over them show no
  slowdown (sums −0.4% and −0.2%, within the noise of a loaded machine). Two
  added tests compare the float orders bit for bit (signed zeros, NaNs) with
  the closures they replace and check the stable order of 64 tied pairs. The
  isolated copy's unit tests give 1,619 passed and the same 21 failed with
  every change listed here (1,617 before this item). Reversing `stable`'s comparator fails 183 more tests, reversing
  `f32_ascending` 64, dropping `f32_descending`'s reversal 49, and an
  unstable sort inside `stable` fails the added stability test.

  A second step shares the sorts of element types that had a compiled sort
  for a single comparator. `crate::sort::total(v, compare)` is for a
  comparator that is a total order (integers, `total_cmp`, `Ord` keys, or the
  column-valley scores of `validate_and_build_columns`, products of two
  counts that cannot be NaN): it sorts the positions `0..len` through the
  `usize` instance of `stable` and then moves the elements into that order.
  A total order has exactly one stable order, so the result is the one
  `sort_by` gives whichever compiled sort finds it; comparators that are not
  shown to be total (`partial_cmp(..).unwrap_or(Equal)` on coordinates,
  `compare_positioned_blocks`) keep `stable` or their own sort.
  `integers(v)` replaces `v.sort()` on `u16`, `u32` and `usize` by
  `sort_unstable`, the same order because equal integers are identical, and
  shares the unstable instance the table detectors compile anyway;
  `ToUnicodeCMap::mapped_runs` packs its `(u16, u16)` pairs as
  `start << 16 | end`, whose integer order is the pairs' order. `map` and
  `set` build a `BTreeMap`/`BTreeSet` entry by entry where `collect` sorted
  the collected entries with a sort compiled for each iterator type (a
  repeated key keeps its last value, as there). Calls changed in
  `src/detector.rs`, `src/lib.rs`, `src/overlong_numerals.rs`,
  `src/tounicode.rs`, `src/extractor/{content_stream,layout,mod,scripts,underline}.rs`
  and `src/markdown/{convert,furniture,mod}.rs`; `src/tables/` was left as
  it was, so element types the table detectors also sort keep their
  instance.

  Measured on `7fcdd34` with the same build: in the unstripped v0 build, the
  sort instantiations whose v0 symbol names `pdf_inspector` as the
  instantiating crate fell from 192,776 to 122,712 bytes (the remainder:
  sorts of `src/tables/`, `compare_positioned_blocks`, unstable sorts with
  ties, the shared `usize`, `u16`, `u32` and `f32` instances, and generic
  sorts of `unicode-bidi` and `unicode-normalization` compiled here). With
  the CLI's own sorts shared alongside, the macOS CLI is 21,731,920 bytes
  before and 21,500,560 after, of which this step is −82,592. The 216
  Chrome- and Quartz-printed PDFs of the R41 quality corpus give
  byte-identical output apart from the `markitai_processed` line, and
  paired, alternating runs over them show no slowdown (sums +0.37% and
  +0.17%, against +0.58% and +0.32% for a byte copy of the base binary). The
  isolated copy's unit tests give 1,621 passed and the same 21 failed (two
  tests added). Reversing `total`'s comparator fails 16 more tests, an
  unstable sort inside `total` 1, a permutation that stops after one swap
  per cycle 7, a descending `integers` 17, a `map` that keeps the first
  value 1 and a `set` that drops an element 16.
- `src/extractor/mod.rs`, `src/extractor/scripts.rs`: a run 5% or more smaller
  or larger and at least 0.2 em off the baseline is not merged into its
  neighbour, and a run clearly off the baseline (0.2 em) is a script up to 0.86
  of the anchor size: browsers print `<sup>`/`<sub>` at 0.83 em.
- `src/markdown/convert.rs`, `src/markdown/classify.rs`,
  `src/markdown/analysis.rs`: a fixed-pitch line set off from the text above
  by more than 1.7 em opens a code block even when the page's median-based
  paragraph threshold kept the paragraph open; inside a block a URL line is
  code, blank lines are restored from the block's line pitch, the first run's
  leading spaces are kept and fixed-pitch runs are indented by their offset in
  glyph advances; two or more consecutive fixed-pitch lines form a block even
  at ordinary leading (AppKit prints `<pre>` without margins). A run is a
  mono-set link only when it is a bare URL, one word starting with a scheme or
  `www.`. Text after a list is separated by a blank line so it cannot read as
  the last item's lazy continuation.
  Fixed-pitch lines do not set the body size unless nothing else does.
- `src/types.rs`, `src/markdown/mod.rs` (the `classify` module is visible to
  the crate), with `src/extractor/mod.rs` and `src/markdown/postprocess.rs`:
  runs known to be fixed-pitch are not merged with proportional ones, and
  `TextLine::text_with_markup` renders them in prose as inline code spans
  (exclusive like a decoration; mono links, bare URLs and runs holding a
  backtick stay text). `text_with_formatting` is unchanged. A URL inside an
  inline code span is not turned into a link.
- `src/markdown/convert.rs` (again): a line set off only by the paragraph
  spacing around it (`find_isolated_lines`), at body size and not bold, is no
  heading candidate when it reads as running text: it ends a sentence (`.`,
  `!`, `:` and the full-width forms, after any footnote marker or closing
  quote) or starts in lowercase. Upstream scored such a line at least 0.5
  (standalone 0.2 plus isolated 0.3, plus a share for its size's rarity), so
  any one-line body paragraph of two to six words became a heading one level
  below the page's last size tier ("Memory use varies widely between
  services." under a table became `###`). A larger or bold line keeps its
  isolation, and a question mark does not count since a question is a common
  title. On the 215 Chrome- and Quartz-printed corpus PDFs this removes 35
  page-reader headings, none of which the reference or the defuddle
  expectation has.
- `src/lib.rs`, `src/extractor/mod.rs`, `src/extractor/content_stream.rs`
  (again): one load for several readings. `LoadedPdf::load_mem` loads a file
  as the one-shot readings do; its `pages_markdown` returns what
  `extract_pages_markdown_mem` returns and its
  `text_with_positions_and_rotations` what
  `extract_text_with_positions_and_rotations_mem_with_options` returns, for
  the same bytes, without loading them again. A page's text extraction is
  split into the walk of its content stream (`read_page_runs`) and the
  switches that only shape the result (`PageRuns::finish`: bold from the
  weight class, CMap coverage, and the merge of runs into items, which reads
  the table cells of `with_table_cells`). The walk depends on nothing else
  the readings vary, so a `LoadedPdf` keeps each page's runs
  (`PageRunCache`, at most 500,000 runs, only for readings that skip
  invisible text and report no coverage) and the position reading after the
  per-page Markdown finishes the kept runs under its own switches instead of
  walking the pages again; `forget_page_runs` frees them. The font CMaps are
  read once per load, with the first reading of the text. `extract_pages_markdown_mem_impl` keeps its load and
  render repairs and reads through the shared
  `extract_pages_markdown_from_doc`. `as_loaded_by_lopdf` gives the
  document to a caller that would otherwise load the same bytes with
  `lopdf::Document::load_mem`, only when the two are the same document: the
  loader read the caller's bytes unchanged (`LoadRepairs::rewrote_bytes`:
  leading bytes dropped, bare structure names fixed, container repaired),
  repaired no object after the load, and every object the cross-reference
  table lists as in use was loaded. The last test is how an object stream
  left out past the loader's 8 MB decompression bound shows, which lopdf
  alone keeps; an entry whose offset leads to no object header, or to the
  header of another loaded object, holds nothing either load could add
  (Quartz lists freed objects as in use at offset 0). Decryption is the same
  in both loads (the empty password, without a password); lopdf drops a
  decrypted file's `/Encrypt` object, so such a file is not shared either.
  Two added tests compare every reading with its one-shot function, check
  that the position reading takes kept runs and finishes them under its own
  bold-from-weight switch, and check the sharing test on a plain file, a
  Quartz-style offset-0 entry, leading bytes, an encrypted file and an
  unused 9 MB object stream; each fails on a mutation of the code it covers.

  With these changes, the isolated copy's unit tests give 1,613 passed and the
  same 21 failed (1,611 before the two tests of the last item, 1,609 before
  the two of the item before it). Each added test fails on the unmodified
  code it covers.
- `src/glyph_names.rs`, with three added files, `src/glyph_names/lookup.rs`,
  `src/glyph_names/sorted_names.rs` (generated) and
  `scripts/sorted_glyph_names.py`: a glyph name's character is found by
  binary search in a table packed at compile time instead of in a `HashMap`
  built at first use, which `build_glyph_to_unicode_map` filled with 4,528
  inserts and `GLYPH_TO_UNICODE` with four overrides. That function was the
  second largest in markitai's CLI: 108,960 bytes of code (symbol-address
  difference in an unstripped release-profile build). The list and the
  overrides are unchanged and compiled only for tests, as the table's source
  and the tests' reference. `lookup.rs` checks at compile time that the names
  are non-empty and strictly ascending (so none appears twice), that their
  bytes fit 16-bit offsets and that every character is in the Basic
  Multilingual Plane, and packs one byte string with 16-bit bounds, 16-bit
  code points and the range of names each first byte starts (69,831 bytes,
  no pointers for a position-independent executable to relocate). A search
  covers one first byte's names, about 7 steps on average instead of 12.
  The new public `glyph_to_unicode(name) -> Option<char>` is the exact
  lookup the map gave; `glyph_to_char` and `glyph_name_to_string` use it and
  keep their signatures and results. `build_glyph_to_unicode_map` is no
  longer public outside tests; nothing in the workspace called it.

  After changing the list, run
  `python3 vendor/pdf-inspector/scripts/sorted_glyph_names.py`; `--check`
  exits 1 when the table is stale. It reads every `m.insert` line of
  `glyph_names.rs`, a later insert of a name replacing an earlier one as in
  the map, and stops at an insert in another form or an unknown escape. A
  table out of order, with a name twice or with a character outside the
  plane fails to compile; one with a name missing, added or recoded fails
  the tests.

  lopdf's glyph list (`Glyph::from_name`) cannot replace the table: lopdf
  does not export it, and the lists differ. Of the 4,532 names here, 230
  are not among lopdf's 4,495 (the four overrides, 201 ZapfDingbats names
  `a1`… and 25 others such as `angbracketleftBig` and `controlNULL`) and 28
  have another code there (`angbracketleft` is U+3008 here, U+27E8 in
  lopdf); 193 of lopdf's names are not here.

  Tests (four, in `lookup.rs`): every listed name gives its character and
  the table holds exactly those names; 248,737 changed names (every prefix,
  a byte before or after, one byte changed by one, letters' case flipped;
  9,055 of them are listed names, a count also computed independently from
  the list) agree with the map; `glyph_to_char` reads every listed name, also
  with a suffix, and `glyph_name_to_string` every one but the five joined by
  underscores; a few named cases. A separate harness compiling the old and
  new modules side by side agreed on the same names and on 360,575 inputs to
  `glyph_to_char` and `glyph_name_to_string` (suffixes, names joined by
  underscores, `uni` and `u` forms). Of 22 mutants of the search, packing,
  first-byte ranges, compile-time checks, table data and the two readers, 21
  fail these tests (three at compile time); the other starts the search
  earlier, which is still correct. With the other
  changes, the isolated copy's unit tests give 1,617 passed and the same 21
  failed.

  Measured at `cb8b881` with `cargo build --release -p markitai-cli` (rustc
  1.98.1, macOS 27.0.1 on an 18-core Apple M5 Max): the CLI is 23,087,024
  bytes before and 23,004,448 after (−82,576, −0.36%; code −111,464,
  read-only data +20,480). The 216 Chrome- and Quartz-printed PDFs of the R41
  PDF quality corpus give byte-identical output, as does a generated PDF that
  names all 4,532 glyphs through `/Differences` (the characters of 3,921 of
  them appear in its Markdown). In a release-mode harness an exact lookup
  takes about 29 ns instead of about 10 ns, but nothing is built: the map
  took about 100–200 µs and 200 KB of heap at first use. Page-Markdown
  extraction of the 216 files looks names up 31,829 times (16 found), at most
  2,874 times in one file, well below the roughly 5,000 lookups per process
  at which the search would cost more than building the map.

- `src/painted_bullets.rs` (new, `pub mod painted_bullets` in `src/lib.rs`)
  and `src/lib.rs` (`LoadedPdf::pages_markdown_with_marks`, one parameter of
  `extract_pages_markdown_from_doc`): list bullets painted as shapes. A
  browser paints a list item's marker as a small filled disc or square or a
  stroked ring, so the text layer holds no marker and the page reader ran the
  items into one paragraph (a bulleted sidebar became one line of words). A
  caller that reads the page's vector graphics passes a function giving each
  1-indexed page's such marks (`PaintedMark`: a box in the page's user space
  and the colour it is painted in; the caller keeps out stroked shapes with
  straight sides, which are checkboxes or frames). `targets` decides which marks start a text
  line: both extents 0.15 to 0.5 of the item's font size, ending no more than
  two em before the item and at most half a point inside it, centred between
  its baseline and 0.8 em above it, painted in a dark neutral, in the item's
  colour or in the colour of most of the page's text, no other text on that
  baseline ending within three em before the mark, one mark per item. Each
  such mark becomes a `•` item just before the first item of its line, on
  that line's baseline and otherwise a copy of that item (font, size, marked
  content), which the reader's list detection takes like a bullet character.
  Font statistics and folio decisions are made before the bullets are added,
  and a bullet is never a folio. `pages_markdown` is
  `pages_markdown_with_marks` without marks, so its output is unchanged, as is
  every other reading. Markitai's layout reader applies `targets` to its own
  lines. Three added tests cover the rule's colour, size, position and
  neighbour conditions and the page reader's output with and without marks;
  of 13 mutations of the rule and of the injection, 12 fail them and the
  other (a centre below the baseline) is already excluded by the window of
  candidate lines. The isolated copy's unit tests give 1,624 passed and the
  same 21 failed.

- `src/lib.rs`, `src/extractor/{mod,content_stream,content_decode}.rs`,
  `src/detector.rs`, `src/detector/content_scan.rs`: one read of a page's
  content for every reading of it. Markitai's own inspection expands and
  parses each page's content streams anyway (visibility, images, ruled
  tables, painted bullets); the text walk then expanded, copied and parsed
  the same streams again, and the OCR signals expanded them a third time
  for their byte scan. `PageContent::read(doc, id, limit)` reads a page's
  content as `Document::get_page_content_with_limit` does, with the same
  bytes or the same error, and keeps where each stream lies in it.
  `LoadedPdf::keep_page_runs(page, id, content, decoded)` is given that
  content and its `Content::decode`: it scans the OCR signals from the
  streams (`page_ocr_signals_from`, `analyze_page_content_from`; the
  `scan_page_content` the scan reads them through takes them instead of
  expanding the page's `/Contents` itself) and walks the page's runs from
  `decoded` (`read_page_runs` takes an optional decode), keeping both in
  the `PageRunCache` for the next readings, which then neither expand nor
  parse the page. The runs are kept only when the walk would read the
  same: the content was read under the walk's own 64 MiB bound, holds no
  comment the walk strips before it parses (`has_pdf_comment` follows
  `strip_pdf_comments`'s states exactly; `walk_reads_as_decoded`), and no
  more operators than it decodes (a page of no more bytes than the
  million-operator bound cannot hold more, so only longer pages are
  counted); runs moved into the cache count against its bound as copies
  did (`keep_text`). `id` must be the page's object, else nothing is
  kept. `strip_pdf_comments` returns its input borrowed when it holds no
  comment instead of copying it. `forget_page_runs` also forgets the
  signals. The reading of the pages' Markdown takes a page's kept signals
  instead of scanning it. Seven added tests compare `PageContent::read`
  with lopdf's function, error for error (an unknown filter read as it
  is; a bound cut short by a decompression, by a stream without a filter
  and by a stream read as it is, also on a page's last stream); fed runs
  and signals with a
  document's own walk and scan (wrong page object, other bound, kept
  twice, a comment); the fed scan with its own on six pages (hidden text
  layers in streams and forms, a caption, no image, three streams of
  which one has an unknown filter); that kept signals are read and
  forgotten; the borrowed strip on twelve inputs; the walk's decode test
  at the comment and operator bounds; and the cache bound for moved runs.

- `src/lib.rs`: a file under 256 KiB is parsed on one thread
  (`PARALLEL_LOAD_MIN_BYTES`). lopdf, built with its `rayon` feature,
  parses objects on rayon's global pool: a thread per core started in the
  process, each spinning a while whenever it runs out of work. A
  one-thread pool of the load's own, gone with the load, runs the same
  parse in order. In processes that load one file (the copy's release
  build, 18-core Apple M5 Max): under 100 KB, 8.2 → 3.1 ms of CPU and a
  0.63 → 0.39 ms load; 100–250 KB, 11.8 → 4.3 ms CPU for a 1.1 → 1.5 ms
  load; 0.5–1 MB, 22.6 → 10.2 ms CPU, 2.2 → 7.0 ms load; 14 MB, 419 →
  262 ms CPU, 47 → 241 ms load. Larger files keep the pool. The objects
  loaded are the same (the lenient load fails no object and collects them
  by number), except that an object two object streams hold and the
  cross-reference table does not place is taken from the first stream in
  object order instead of whichever thread read first. A test records the
  pool size of every load and checks a small and a large file.

- `src/tables/detect_rects.rs`: `UnionFind::oversized` tests a component
  against `MAX_CLUSTER_RECTS` only when there are that many rects. The
  test ran for every pair of rects compared, and its `find` was the
  function with the most samples of its own in a profile of PDF
  conversion. A lookup only compresses paths and changes no root, so the
  clusters and their order are the same. An added test checks a chain of
  rects below, at and above the cap.

  Measured on `e0c890c` with `cargo build --release -p markitai-cli`
  (rustc 1.98.1, macOS 27.0.1, 18-core Apple M5 Max): the CLI is
  21,980,080 bytes before and 21,996,656 after the three items (+16,576,
  the one-thread pool's code). The 406 PDFs of the R41 Chrome and Quartz
  corpora and the R48 extra and stress sets, six large ones (0.2–14 MB)
  and seven scanned or mixed PDFs converted with local OCR give
  byte-identical Markdown, assets, JSON results (warnings included) and
  stderr. Paired, alternating runs over the 406 text-layer PDFs, five
  rounds: CPU −32.4% and wall −6.1% (per round −32.0..−33.7% and
  −5.9..−6.6%), against −0.3..+0.7% and −0.1..+0.5% for a byte copy of
  the base binary. The isolated copy's unit tests give 1,633 passed and the
  same 21 failed. Of 25 mutations of the three items and of Markitai's use
  of them, 21 fail tests (20 the added ones, one an existing markitai-core
  test); two are equivalent (the byte shortcut at twice the bound, since an
  operator takes two bytes with its delimiter; the cap shortcut at one rect
  more) and two only lose the saving (Markitai not passing its decode on,
  or reading under another bound).
- Right-to-left lines in reading order (`src/base_direction.rs`, new, `mod
  base_direction` in `src/lib.rs`; `src/text_utils.rs`, `src/bidi.rs`,
  `src/extractor/mod.rs`, `src/extractor/layout.rs`,
  `src/extractor/content_stream.rs`):
  - A line holding right-to-left letters takes its base direction from its
    paragraph's alignment (`aligned_bases`): lines linked into paragraphs
    vote by the edge they share, a one-line paragraph by the lines around
    it; the upstream letter rule (`rtl_line_base`) decides where the layout
    says nothing. Both the fragment merge and line assembly
    (`sort_lines_items`, used by `group_single_column`) take the decision,
    from their own lines. Pages without right-to-left letters take the old
    path after one scan.
  - The merge joins the fragments of such a line only between neighbours on
    the page, so no item covers the line between the two ends of a turn in
    the reading.
  - `logical_line_order`: a punctuation run at an end of the line, and one
    of painted glyphs or of sentence punctuation, goes where the algorithm
    put its characters when it keeps each item's characters together
    (otherwise the upstream neighbour placement stays); sentence
    punctuation between a space after a Latin word and the left end of a
    right-to-left word of a left-to-right line closes the right-to-left
    phrase (`seam_punctuation`).
  - Bracket glyphs (`BracketGlyphs`): pages marking `/ReversedChars` decode
    them as written (no un-mirroring); text stored in reading order whose
    brackets face its letters the wrong way (`brackets_mirrored_in_text`)
    is un-mirrored at odd levels (`unmirror_odd_levels`).
  - Runs whose pen walks back over their glyphs (negative character
    spacing), whose offsets put glyphs behind their start, or that are shown
    with an em or more of character spacing are placed by their glyphs'
    boxes (`glyph_extent`), take no word or column gap from an offset after
    a backward string, and such strings vote for storage in reading order.
  - The glyph-run word-gap floor leaves gaps of an em or more out of its
    sample.
  - `logical_line_order` gathers each caller's runs and reads them in one
    non-generic body (`line_order_of`), which was compiled once per item
    type before.
  Measured on `c7fea20` (rustc 1.98.1, macOS 27.0.1, Apple M5 Max,
  `cargo build --release -p markitai-cli`): the CLI is 22,046,272 bytes
  before and 22,029,776 after (`__text` 15,260,184 → 15,253,272). Of 406
  corpus PDFs only the six holding right-to-left text change; paired,
  alternating runs over 422 PDFs (the corpora and 16 authored right-to-left
  pages), five rounds: wall −0.10% and CPU −0.34..+0.24% per round, against
  +0.05% and −0.22..+0.04% for a byte copy of the base binary. The isolated
  copy's unit tests give 1,658 passed and the same 21 failed (25 added).
  Each of 39 mutations of the rules fails a test of the copy, and three of
  them, made in place, markitai-core's right-to-left fixture test as well.

- `src/extractor/fonts.rs`, `src/extractor/content_stream.rs`,
  `src/extractor/xobjects.rs`, `src/types.rs`: a font that is an indirect
  object is read once per document. `page_fonts` lists a page's fonts as
  `Document::get_page_fonts` does, with the object id of each, given only
  when that id resolves to the very dictionary listed; `get_form_fonts`
  returns the ids of a form's fonts. `build_font_encodings` and
  `build_font_widths` keep what they read of a font with an id in the
  document's `FontStyleCache` (`FontReadings`) and every later listing,
  by any page or form under any name, takes it; a font written in place
  is read where it is listed, as before. Each reading is a function of
  the font dictionary within its document, the encoding of the CMaps too:
  readings asked for with other CMaps start over. They are bounded at
  2^18 entries (a font and each code its encoding or width table lists),
  past which fonts are read at each listing again. A page's encodings
  share the kept ones (`PageFontEncodings` holds `Arc`s). lopdf's own
  encoding of a font, which parses its ToUnicode CMap again, is resolved
  only when a string first falls back to it (`LopdfEncodings`), the last
  of the resources whose names read alike giving it as before.
  `parse_encoding_dictionary` reads `/Differences` in place and removes a
  code's earlier reading only when it was named before. The debug lines
  of `parse_encoding_dictionary` are written when a font is read, no
  longer for every page that lists it.

- `src/extractor/xobjects.rs`: the text walk decompresses and decodes a
  Form XObject once per document (`FormContents`, in the same cache),
  under the same bounds as before; a form it skips is kept as skipped. At
  most 64 KiB of form content is kept: decoded content takes about 32
  times its bytes over the corpora below (100 times at most), and nearly
  every form there is under a hundred bytes.

- `src/detector.rs`, `src/detector/content_scan.rs`: the OCR signals
  borrow the font and XObject dictionaries of a page's resources instead
  of copying them, and the byte scan tries a byte only against the
  operators it begins (an operator matches only where its first byte is,
  so the chain's first match is unchanged). The scan itself stays a byte
  scan: lopdf's parsed strings hold decoded bytes, and the scan measures
  a shown literal string by its bytes as written (`show_operand_text_bytes`),
  which differ wherever an escape is written; 40 of the 406 text PDFs
  below show such strings (`escape_census.py`).

  Measured on `c7fea20` with `cargo build --release -p markitai-cli`
  (rustc 1.98.1, macOS 27.0.1, 18-core Apple M5 Max): the CLI stays
  22,046,272 bytes (`__text` +7,956 bytes). The 406 text PDFs (R41 Chrome
  and Quartz, R48 extra and stress), six large ones (0.2–14 MB), three
  synthetic form-heavy ones and seven scanned or mixed PDFs converted with
  local OCR give byte-identical Markdown, assets, JSON results and stderr.
  Paired, alternating runs, five rounds, against a byte copy of the base
  binary: the 406 text PDFs CPU −1.9% (per round −1.9..−2.7%, copy
  −0.4..+0.5%) and wall −0.7% (−0.6..−1.5%, copy −0.5..+0.3%); the three
  form-heavy files CPU −33.3% (−27.5..−33.8%, copy −1.3..+1.0%); the six
  large files CPU −4.4% (−2.7..−8.8%), whose range touches the copy's
  (−2.7..+0.8%), so no claim is made for them. Peak memory of
  the large and form-heavy files is within −4.8..+0.5%. The isolated copy's unit tests give 1,645 passed (12
  added) and the same 21 failed. All 25 mutations of the conditions above
  fail at least one test.

- `src/tounicode.rs`: the ToUnicode CMaps of fonts listed by a Form
  XObject are collected when the Form's `/Resources` is an indirect object
  (it was skipped with every font in it), and in the fast mode of the region
  readers too, with that mode's fallback policy. Such a font's strings fell
  to the guesses for fonts without a CMap: a short two-byte string reads as
  UTF-16BE (`Papers` as `1BQFST`, MuPDF `insert_htmlbox` output). The test
  in `src/extractor/xobjects.rs` fails on the unmodified file.

- `src/extractor/links.rs`: a link action's `/URI` that is an indirect
  string object (Quartz) is read; it was read as no URI.

- `src/extractor/links.rs`, `src/extractor/mod.rs` (the two call sites in
  `extract_positioned_text_impl`): an AcroForm value is read beside the page
  text labelling its widget (the nearest run on its row to the left with no
  widget between, else just above it; a check box's or radio button's first
  on its right), inserted among the items after that run so the line reads
  `1. First name: Maria`; check boxes and radio buttons show `☒`/`☐` from
  their `/AS`; kind, flags, value and options are inherited by widgets; a
  choice shows its `/Opt` display text; strings are decoded as text strings
  (UTF-16 values were read as Latin-1); password fields and push buttons
  show nothing (a password value was printed); a multi-line value runs on.
  A widget no text labels keeps its rectangle under its `/TU`, else the last
  part of its name, instead of the full dotted name. A FreeText annotation's
  lines become text items at their place in the page's item order
  (`add_page_annotations`). `extract_form_fields` returns the crate-private
  `FormValue`; no public API changes.
- `src/markdown/convert.rs` (`find_isolated_lines`): a line holding a form
  value is no isolated-line heading candidate (`Name: Charles Babbage` set
  apart from its neighbours read as `## Name: …`).
- `src/types.rs`: a footnote's mark opening its line, smaller and raised, is
  set apart from the note's text by the gap that separates them
  (`1 Corresponding author`).

  Run in the isolated copy, the crate's unit tests give 1,683 passed (7
  added) and the same 21 failed.

- `src/markdown/convert.rs`, `src/markdown/heading.rs`: three or more
  consecutive lines at one heading level at wrap spacing with more than 30
  words are one paragraph, not a heading per line (an abstract set larger
  than the body text); a line at least 1.1 times the body size wholly in an
  upright face other than the body's (`document_body_font`, now visible to
  the module) is a strong signal for the standalone-heading rule; a line
  larger than the line above is no list continuation. Both tests fail
  without the change.

- `src/markdown/classify.rs`: a check box or check mark followed by a
  space starts a list item that keeps the mark (`- ✅ True HEPA filter`).

  Run in the isolated copy, the crate's unit tests give 1,676 passed (4
  added) and the same 21 failed.

- `src/tounicode.rs`: the binary CMap reader follows the pdf.js format
  (each record's first entry written in full, later entries as deltas from
  the previous end, CIDs as signed deltas, codespace records read); the
  upstream reader read every entry as a first one, so no built-in encoding
  or UCS2 CMap parsed. A Type0 font without ToUnicode whose encoding is a
  CMap other than Identity-H/V (built-in, or a stream with its `usecmap`)
  gets a reading of its own (`PredefinedReading`: code → CID through the
  encoding, CID → Unicode through `Adobe-<Ordering>-UCS2`), stored under a
  key derived from the encoding and the collection with the high bit set
  (`predefined_cmap_key`), built in fast mode too. `EncodingCMap` keeps
  every codespace range (byte-wise ranges, codes of one to four bytes) and
  32-bit codes; a CMap with a predefined reading splits strings by that
  codespace and is never abandoned for another reading. The collections are
  held by CID (`CollectionCMap`) and the parsed CMaps cached for the
  process. A font with a ToUnicode CMap whose encoding is such a CMap takes
  that reading as its fallback (`font_cmap_entry`), and as its reading when
  the ToUnicode CMap is sparse. Identity-encoded fonts keep their readings: the UCS2 CMaps are
  not applied to them (`build_cmap_from_cid_system_info` keeps Korea1 only,
  `build_fallback_tounicode_from_encoding` returns none for Identity), and
  `adobe_korea1.rs` is not replaced (the bcmap differs in 38 CIDs and has
  537 multi-character readings). A document's CMap names are restricted to
  letters, digits and hyphens before a file is looked up.
- `src/extractor/fonts.rs`, `content_stream.rs`, `xobjects.rs`: such a
  font's strings decode through its reading (`font_cmap_key`, which falls
  back to `get_font_file2_obj_num`; the decode path skips the byte and
  two-byte guesses). `src/types.rs` (`FontWidthInfo::cid_codes`),
  `fonts.rs` (`compute_string_width_ts`), `content_stream.rs`
  (`shown_glyph_count`, `estimated_string_advance_ts`, `glyph_extent`) and
  `word_gaps.rs` split such a font's strings by its codespace and measure
  each code by the CID it selects.
- `src/text_quality.rs`, `src/lib.rs`: per-page Markdown leaves out the runs
  no reading decodes (`drop_undecodable_runs`: a strong span signal, U+FFFD
  at least half of the run, or a U+FFFD pair without letters) and needs OCR
  for a page only when the runs kept are unreliable, the loss is more than
  half of its characters or fewer than 20 letters and digits remain; a font
  naming glyphs by index (`has_gid`) condemns a page only under that same
  floor; the Markdown check no longer counts U+FFFD, which the runs' own
  analysis weighs. `PagesExtractionResult::omitted_text_by_page`
  (`PageOmittedText`) reports what a page that stands left out, and
  `LoadedPdf::text_with_positions_and_rotations` leaves out the same runs.
  `src/predefined_cmap_tests.rs` and the tests in `tounicode.rs` and
  `text_quality.rs` cover thirteen encodings, the codespace, the UTF-16
  surrogate codes, widths against the Identity-H equivalent, an embedded
  CMap with `usecmap`, a sparse ToUnicode CMap over a predefined encoding,
  and runs and pages dropped or kept; seven of the eight page tests fail on
  the unmodified files (the eighth guards a page that still needs OCR).

  Run in the isolated copy, the crate's unit tests give 1,702 passed (19
  added) and the same 21 failed.
- `src/extractor/fonts.rs` (`mark_undefined_codes`,
  `LopdfEncodings::reads_by_default`): a simple font that names neither an
  `/Encoding` nor a `/ToUnicode` CMap is read by lopdf through the standard
  encoding, which leaves out every code it does not define without a trace;
  such a code now reads as U+FFFD, a NUL or whitespace control still as
  nothing. An embedded TrueType subset whose ToUnicode was lost (ReportLab's
  CJK subsets use codes 1–31 and 128 and up) had silently lost its title and
  paragraphs while the page kept the few codes the standard encoding defines
  as Latin punctuation; its runs are now counted by `drop_undecodable_runs`
  and the page needs OCR. CID fonts and fonts whose `/Differences` name
  glyphs nothing identifies (counted by `unidentified_glyphs`) read as
  before. A test in `fonts.rs` covers marked, mixed and defined codes; the
  isolated copy gives 1,726 passed and the same 21 failed.
- `src/extractor/fonts.rs` (`extract_text_from_operand`'s code-by-code
  reading through a font's own encoding map,
  `LopdfEncodings::reads_by_default`): the same kind of font whose embedded
  TrueType program has a blank glyph (its space) is read code by code
  through that program, which skipped every control code nothing maps. A
  ReportLab Greek subset draws its letters with codes 1–31, so a paragraph
  read as its commas and full stops alone and the page asked for nothing.
  In a simple font that names neither an encoding nor a ToUnicode CMap,
  such a code now reads as U+FFFD (a NUL or whitespace control still as
  nothing), so the run is counted by `drop_undecodable_runs`; an
  `/Encoding` or `/ToUnicode` entry whose value is `null` names nothing. A
  test with a three-glyph program covers it; the isolated copy gives 1,733
  passed and the same 21 failed.
- `src/tables/detect_lines.rs` (`detect_tables_from_lines_inner`, row
  edges): when a page's columns come from drawn vertical borders, a
  horizontal rule above or below every border's reach (by more than 3 pt) is
  no row edge of that grid, provided three row edges remain. A ruled grid
  followed on its page by a table with only a header rule (ReportLab's
  `LINEBELOW` on row 0, wider than the grid) had the band down to that rule
  added as a row, which took the next table's header (`||Owner||Due
  date||Status|`) and left its body as one paragraph. A test in
  `detect_lines.rs` covers the case and fails without the change; the
  isolated copy gives 1,727 passed and the same 21 failed.
- `src/tables/detect_heuristic.rs` (`is_word_grid_table`, applied to every
  hypothesis `detect_tables_with_page_width` returns): five columns or more,
  seven in ten filled cells one word, and the runs of a row closer than 1.5
  body ems (median gap) are the words of justified columns, not a table
  (`f-newspaper.pdf` page 2 was read as 10 rows of 12 one-word cells).
- `src/markdown/{mod,analysis,convert}.rs`, `src/lib.rs` (the document
  font statistics and the per-page options, two short hunks): the new
  `MarkdownOptions::heading_tiers` (default `None`) carries the document's
  heading ladder, `analysis::document_heading_tiers`:
  `compute_heading_tiers`'s rules (now `heading_tiers_of`, unchanged for
  page lines) over each page's runs grouped by baseline and parted at
  three-em gaps, single-character runs aside, when the text spans two
  pages or more. A page whose corrected base size is the document's and
  whose own tiers are all on the ladder ranks by it (`heading_tiers` in
  `convert.rs`, both entry points); otherwise it keeps its own tiers.
  `paper.pdf` read `3 Method` as `#` on page 2 under `## 2 Related Work`.
- `src/extractor/layout.rs` (`sparse_columns`, called where the page
  grouping would read one column): a page of 12 to 19 runs splits at its
  widest gap between run extents (24pt or more, clear of the outer tenths,
  crossed by none), three runs on three baselines each side, the sides
  overlapping over two fifths of the text height, and, where half the
  shorter side's lines share the other's baselines, both sides prose; the
  columns read through `order_columns_with_policy` as a validated band.
  `detect_columns` itself, and so table detection, is unchanged.

  Run in the isolated copy, the crate's unit tests give 1,687 passed (4
  added) and the same 21 failed. Each added test fails without its change.

- `src/detector/content_scan.rs`, `src/detector.rs`: the executed-content
  scan also tells whether a page's hidden text layer is, by its geometry, a
  transcript of the images it lies on — an OCR text layer over a scan
  (`ContentScanState::transcript`, `ExecutedContent::transcript`,
  `PageAnalysis::ocr_layer`, `PageOcrSignals::ocr_layer`). All of: the page
  shows only a hidden layer (complete evidence, images covering half the
  page) and every text-showing operator ran in mode 3 (any mode-7 or
  visible operator refuses it); every operator placed (font size set, text
  object positioned) and on the page; the left half of each estimated glyph
  box (half an em per byte, so a two-byte code's box is twice its glyph)
  within one cell of the image coverage grid and the images covering 90% of
  the cells of the layer's bounding box; at most a tenth of the operators
  below 2 points or above a quarter of the page height (effective size, text
  matrix and CTM included); at most 400 bytes per square inch of image and
  glyph boxes covering the images at most three times over. The producer
  plays no part. The scan records the image drawn when exactly one image
  XObject is (`image_landed`, `xobject_id`) and the cells the layer's text
  touches. Classification is unchanged: such a page is still
  `has_invisible_text_layer` and `invisible_text_layer` for
  `detect_pdf_type` and `process_pdf`, which read it as a raster (their
  whole-document reading would otherwise skip mode 3 on a text page).
- `src/lib.rs`, `src/extractor/mod.rs`: per-page Markdown reads the OCR
  signals of the pages returned before their text, and reads a transcript
  page with its mode-3 text (`with_invisible_text_pages`, which
  `read_page_text` consults; the page-run cache does not serve such a
  reading). The layer's text stands for the page when it carries at least
  `OCR_LAYER_MIN_ALNUM` letters and digits, is no garbage and passes the
  page's text-quality, decoding, glyph-identity and vector-text checks;
  otherwise the page reads as before (empty, `invisible_text_layer`). Its
  Markdown is read without heading, code, bold, italic or underline
  detection, and transcript pages do not set the document's body size.
  `PagesExtractionResult::ocr_layer_by_page` (`PageOcrLayer`: page, page
  box, the cells the text surely and possibly covers, the image and its
  matrix) reports the pages read so. `src/ocr_layer_tests.rs` and
  `src/detector/content_scan_transcript_tests.rs` cover accepted layers
  (Tesseract-style, in a form, image drawn after, turned page, `Tm`-scaled
  size), refused ones (small image, a line off the scan, off the page,
  visible or mode-7 text, tiny, huge, unplaced, stuffed), the quality
  fallback, font statistics and page selection; each of three mutations
  (quality floor, heading switch, font statistics) fails a test.

  Run in the isolated copy, the crate's unit tests give 1,716 passed (14
  added) and the same 21 failed.

- `src/extractor/mod.rs`, `src/lib.rs`: besides neighboring-page content (ten
  or more wordy items off the visible page box), a word run of four or more
  characters whose whole extent lies more than 6 points outside the box, and
  that does not continue an on-page line, is left out on its own: a viewer
  never shows it, and a single such line is a way to hide text. Short glyph
  fragments stay. `PagesExtractionResult::off_page_text_by_page` reports, per
  returned page, how many items were left out either way, so the caller can
  warn. Covered by `crates/markitai-core/src/formats/pdf/page_tests.rs`
  (`text_drawn_outside_the_crop_box_is_left_out_with_a_warning`, upright and
  `/Rotate 90`).

  Run in the isolated copy, the crate's unit tests give 1,720 passed and the
  same 21 failed.

- `src/extractor/content_stream.rs`: in a `TJ` array, a space glyph that starts
  the string right after an offset wrote a word break (justified text widens
  each break with an offset before its space glyph, `<73> -130 <20>`) is that
  break, so the words are joined by one space, not two. Consecutive space glyphs
  stay. Covered by `crates/markitai-core/src/formats/pdf/page_tests.rs`
  (`a_justified_word_break_is_one_space`); the crate's unit tests in the isolated
  copy give 1,720 passed and the same 21 failed.

- `src/detector.rs`, `src/detector/content_scan.rs`: per-page Markdown no
  longer routes a page to OCR for a template image the page only binds: when
  the executed content was read completely (`ExecutedContent::complete`) and
  drew no image, `PageAnalysis::template_image_undrawn` clears
  `template_image_needs_ocr`. `has_template_image` itself still describes the
  bound pixels, as upstream's tests require, and whole-document classification
  is unchanged. Covered by `page_tests.rs`
  (`a_photo_the_page_binds_but_never_draws_does_not_make_it_a_scan`); the
  crate's unit tests in the isolated copy give 1,720 passed and the same 21
  failed.

- CJK layout (a Chinese form printed by iText). Covered by
  `crates/markitai-core/src/formats/pdf/cjk_layout_tests.rs` with the authored
  fixtures in `crates/markitai-core/src/formats/pdf/fixtures/cjk-course/` (an
  invented course enrolment form set in the same layout shapes).
  - `src/extractor/fonts.rs`, `src/types.rs`: the descriptor's FixedPitch flag
    yields to the width table when the embedded program does not confirm it
    (`FontStyle::fixed_pitch_by_program`): two different advances make the
    face proportional, full-width glyphs alone say nothing. A CID font's
    written `/DW` counts as one of its advances
    (`FontWidthInfo::default_width_written`), and a table whose one advance
    is 0.9 em or more (`Advances::FullWidth`) or half an em
    (`Advances::HalfWidth`, the Latin half of a CJK face) is no evidence of
    fixed pitch.
    iText flags Microsoft YaHei fixed-pitch, and SimSun as Word writes it lists
    only its 500-unit Latin glyphs, its ideographs at `/DW 1000`: both set every
    CJK line as inline code or a fenced block. A text decoded through any
    reading loses its Unicode noncharacters, the ligature joiner
    (`bidi::GLYPH_JOINER`) aside: iText maps CID 0 to `<ffff>`.
  - `src/extractor/fonts.rs`: `CMapDecisionCache::consider` charges a reading
    three points per code of each string it reads as nothing while the other
    reads it, and `text_score` counts general, CJK and full-width punctuation
    for neither reading: a Word-exported 楷体_GB2312 subset whose remap read its
    prose as nothing and its `…` leaders as `措` won over a correct ToUnicode
    CMap, and the page went to OCR as garbled.
  - `src/tounicode.rs`: the reverse map of an embedded TrueType cmap skips
    noncharacters and glyph 0 (a format 4 subtable's final segment maps U+FFFF
    to the missing glyph).
  - `src/markdown/classify.rs`, `convert.rs`, `heading.rs`, `preprocess.rs`:
    word counts count three CJK characters a word (`text_words`); a heading
    candidate that reads as a sentence (`reads_as_sentence`) is no heading,
    nor, below 1.2 times the body size, a `label：value` field
    (`reads_as_field`). `1．`, `1）`, `1、` and `（1）` open list items, written
    `- 1）…`. A line ending in CJK text four em short of its column (the
    lines overlapping it) ends its paragraph, a line with runs four em apart
    stands alone, and the line after a CJK line that reaches its column's
    edge mid-sentence continues it within 2.6 lines, a list item's too
    (`cjk_line_breaks`, both renderers).
  - `src/tables/detect_lines.rs`: `build_segmented_header_tables`, a header
    row between two rules of the same three or more abutting segments, over
    unruled rows whose wrapped cells join the row they surround; such a table
    takes its band from the other line-table readings of the page.
  - `src/markdown/postprocess.rs`: a bare URL ends before closing emphasis
    marks and before CJK text, and a bare number the reader set as a heading
    is no folio.
  - `src/extractor/layout.rs`: an edge number set at 20 pt or more
    (`DISPLAY_NUMBER_SIZE`) is no page-number candidate: a report's year
    across its cover in 48 pt was removed.

  Run in the isolated copy (optional and dev-only dependencies removed, the
  workspace's `Cargo.lock`, lopdf and htmd patched to their vendored copies),
  the crate's unit tests give 1,725 passed (5 added) and the same 21 failed as
  the unmodified files, by name; the `pdf2md` binary's one failure
  (`items_json_uses_supplied_pdf_password`) is unchanged.

- `src/lib.rs` (`load_document_bytes`): a file below
  `PARALLEL_LOAD_MIN_BYTES` loads on a one-thread pool of its own; that thread
  now loads under the calling thread's lopdf decompression budget
  (`lopdf::current_decompress_budget`, `with_current_decompress_budget`), so
  the document's object streams draw from it as a larger file's do.

  Run in the isolated copy (prepared as above), the crate's unit tests give
  1,725 passed and the same 21 failed as the unmodified files, by name.

The page-level OCR, font decoding, repair, limits and reliability routing remain
the upstream paths, except as listed above. Markitai's own visibility warnings and layout agreement
checks remain enabled. The only new public APIs are `TextLine::text_with_markup`,
`PageContent` (`read`, `bytes`),
`LoadedPdf` (`load_mem`, `document`, `as_loaded_by_lopdf`, `keep_page_runs`, `pages_markdown`,
`pages_markdown_with_marks`, `text_with_positions_and_rotations`,
`forget_page_runs`), `painted_bullets` (`PaintedMark`, `targets`),
`glyph_names::glyph_to_unicode`, `PageOmittedText` and the
`PagesExtractionResult::omitted_text_by_page` field; no optional runtime
dependency is added.
`glyph_names::glyph_to_unicode` and the `MarkdownOptions::heading_tiers`
field; no optional runtime dependency is added.
`glyph_names::glyph_to_unicode`, `PageOmittedText`, `PageOcrLayer` and the
`PagesExtractionResult::omitted_text_by_page`, `ocr_layer_by_page` and
`off_page_text_by_page` fields; no optional runtime dependency is added.
Opacity, masks, occlusion, full text clipping and mixed-visibility marked content
are not claimed to be solved by this patch.

Markitai authors its own complete PDF regressions in
`crates/markitai-core/src/formats/pdf/policy_tests.rs`: two/40 pages containing
72/1,440 paragraphs; actual folios; graphics-state nesting; all four text-show
operators and preserved glyph positions; inherited nested Forms; hidden
`ActualText`; and failure of the plain-text fallback for invisible-only pages.
The old archived reproduction is retained independently in project validation
evidence. Build and test results are recorded only after the coordinator runs
the integrated gates.

## 1.25.2

The copy moved from 1.25.1 to 1.25.2 (2026-10-22) by a three-way merge of
the changes above onto the new package, without conflicts: upstream changed
`src/extractor/scripts.rs` (a run of a script is sized by its letters and
digits, so a symbol-font sign a design size above them does not take it past
a script's size), `src/tounicode.rs` and a comment in `src/lib.rs`. Two local
edits go with it:

- `Cargo.toml` requires lopdf 0.46.0, the vendored copy's version, where the
  package asks for 0.45.0; the API pdf-inspector uses is unchanged.
- `src/extractor/scripts.rs`: upstream's
  `a_sign_set_a_size_above_its_digits_keeps_the_run_a_script` expects a lone
  minus at 0.78 of the text and raised 0.36 em to be no script; within
  `SCRIPT_MAX_SHIFTED_RATIO` (a browser's `<sup>` size, above) it is one here,
  so the test expects that, and no script for the same sign at 0.88.

Run in an isolated copy with the vendored lopdf patched in (`cargo test --lib`,
default features), the crate's unit tests give 1,732 passed and the same 21
failed by name as the 1.25.1 copy (1,727 passed).


## CJK paragraphs and lone steps (parity round 4)

- `src/markdown/convert.rs` (both renderers): `cjk_line_breaks` also ends a
  paragraph at a line of other text ending a sentence (`.`, `!`, `?`) more
  than four ems short of its column when the next line does not go on in
  lower case (a short page of one- and two-line paragraphs made the
  paragraph gap the median, and the threshold read it as leading);
  `lone_cjk_enumerator`: a step numbered `2、`/`3．` with no list item within
  three lines and no lead-in line ending in a colon above it is a paragraph
  of its own, not `- 2、…`; `join_line`: a wrapped CJK line (`cjk_wraps`)
  joins the next without a space when CJK text stands on both sides, and
  the emphasis closing one line and opening the next becomes one.

  Run in the isolated copy (as above), the crate's unit tests give 1,732
  passed and the same 21 failed by name.

## Symbol fonts and rules drawn in segments (parity round 4)

- `src/extractor/fonts.rs`: `clean_symbol_pua` takes the font's name; in a
  Symbol, Wingdings, Wingdings 2/3 or Webdings font (`symbol_family`, subset
  tag and style suffix aside) a U+F0xx code maps through
  `symbol_font_char` (the Adobe Symbol encoding less bracket and radical
  pieces; Wingdings bullets, check boxes and pointing hands, as Python
  markitai 1.3.0 maps them) or is dropped, instead of reading as the Latin
  letter of its byte (`C`, `v` for Word's icon bullets, `-` for a minus).
- `src/markdown/classify.rs`: the dingbats those bullets map to
  (`❖ ◆ ◇ ■ ▪ ➢`) followed by a space open list items like `•`.
- `src/extractor/underline.rs`: `abutting_chains` joins rules meeting end to
  end on one level (found among every rule drawn, before those near no text
  are set aside); a rule whose chain runs past an item by more than three
  quarters of an em is no underline of it (a table's top rule drawn a
  segment per column right under a heading gave `# <u>…</u>`).

  Run in the isolated copy (as above), the crate's unit tests give 1,735
  passed (3 added) and the same 21 failed by name.

## Raised and lowered marks (2.0 parity, Q1)

- `src/extractor/mod.rs`: `merge_page_text_items` does not merge two runs of a
  line across a short run of smaller type of another line set in the gap
  between them (`mark_in_gap`: at least `MERGE_SCRIPT_SHIFT` and at most
  `GAP_MARK_MAX_SHIFT` (0.75) of the larger size above or below the line, no
  larger than 0.9 of it, at most 12 characters). reportlab's `<super>` (a
  text rise of half the line's size) and LibreOffice's footnote anchors sit
  far enough up to group into a line of their own; merged, the runs held the
  mark's place as a double space (`5.6 m  on`) and the mark had no word to
  hang from, so it was dropped or read as the label of the line below.
- `src/extractor/scripts.rs`: a run dropped up to
  `SCRIPT_MAX_TRAILING_DROP` (0.55 em, past `SCRIPT_MAX_DROP`'s 0.45) is a
  subscript only after the word it touches (reportlab's `<sub>`: `CO₂`),
  never under or before a glyph (a sum's lower limit).
- `src/extractor/layout.rs`: `raised_label` keeps an edge number that is a
  footnote's number or mark (smaller than a line of words it touches, raised
  0.15 to 0.6 of that line's size, before its first word or after a word)
  out of the folio removal: LibreOffice's last footnote at the foot of a page
  lost its number.

  Run in the isolated copy (as above), the crate's unit tests give 1,744
  passed (3 added) and the same 21 failed by name.

## Sentence ends in a column of two (2.0 parity, Q2)

- `src/markdown/convert.rs`: `cjk_line_breaks` measures a line of other text
  ending a sentence against the lines starting at its own left edge, not
  against every line overlapping it: a title centred across two columns
  reached past the left column's edge, so a wrapped line of that column
  ending in a full stop ended its paragraph although the next word could not
  have fitted on it. CJK lines keep the old measure.

  Run in the isolated copy (as above), the crate's unit tests give 1,745
  passed (1 added) and the same 21 failed by name.

## Spaced hyphens and dashes (2.0 parity, r3)

- `src/markdown/postprocess.rs`: `fix_hyphenation` no longer rewrites every
  `letter - letter` as `letter-letter`. A hyphen set between spaces stays as
  the page prints it (`Monday - Friday`, `Gazette - Spring Issue`), as Python
  markitai 1.2.0 reads it; the rule fired on every page markitai's layout
  leaves to this reader's Markdown. Line-end breaks (`de- fendant`) still go
  through `dehyphenate_line_breaks`. The upstream tests that expected the
  rewrite (`Limoeiro - Norte`, `São - Paulo`, `one - two and three - four`)
  now expect the text unchanged and are folded into one test.
- `src/types.rs` (`needs_space_between`) and `src/tables/cell_text.rs`
  (`join_cell_items`): a run that is a lone hyphen keeps a space on both sides
  when `spaced_dash` finds it a word space (`SPACED_DASH_GAP`, 0.13 em, up to
  3 em) from the runs before and after it on its baseline; a hyphen touching
  either word, or on another baseline, joins them as before (`lower-cost`).
  The upstream test `centered_delimiters_inside_substantive_text_are_preserved`
  draws its hyphens a third of an em from their words and now expects
  `Result - 42 - approved`; `test_join_cell_items_hyphen_no_space` moves its
  hyphen to touch both words.

  Run in the isolated copy (as above), the crate's unit tests give 1,745
  passed (2 added, 2 folded) and the same 21 failed by name.
- `src/types.rs` (`needs_space_between`, `list_marker_run`): a list marker
  run opening its line (a bullet, or a number of up to three digits with an
  optional `.` or `)`) gets a space before the text when a gap of 0.12 em or
  more follows it. ReportLab's ListFlowable draws its markers at 12 pt beside
  10 pt text and a little lower, so the text read as a subscript of the
  marker: `•Item` (then a `## •Item` heading) and `1.Item`.
- `src/markdown/convert.rs` (`hanging_text_x`, `outdented_after_gap`, both
  renderers): after a list item whose bullet is a run of its own with the
  text hanging to its right, a line back at the bullet's column (left of the
  text by more than half an em) and more than 1.5 em below the line above
  ends the list instead of joining the last item. The paragraph threshold
  can't decide it: on a page with one paragraph gap it falls back to a
  measure above ReportLab's spacing.

  Run in the isolated copy (as above), the crate's unit tests give 1,745
  passed and the same 21 failed by name.

## Its own workspace

`Cargo.toml` ends with an empty `[workspace]` table, marked `markitai`, so this
crate is a workspace of its own wherever the checkout sits. Without it Cargo
looks past the root that excludes this crate, and a checkout inside another
Cargo workspace (a worktree under `.claude/worktrees`) fails.

## Binary size compaction (Wave 3A)

- `build.rs`, `Cargo.toml`, `src/tounicode.rs`: replaced `include_dir!` over
  `external/bcmaps/` (~1.14 MiB uncompressed) with a build-time solid Brotli
  archive (`OUT_DIR/bcmaps.br`, `quality = 10`, `lgwin = 22` in release,
  ~378 KiB; `quality = 6` in debug) and zero-relocation byte-sorted index
  (`OUT_DIR/bcmaps_index.rs`), decompressed lazily once via `OnceLock` using
  `brotli-decompressor 6` (already linked by `lopdf`/`reqwest`). Removed
  `include_dir` and `include_dir_macros`.
- `src/glyph_names.rs`, `src/glyph_names/lookup.rs`,
  `src/glyph_names/delta_names.rs`: replaced the second ~70 KiB Adobe Glyph
  List table with a 451-entry delta table (`~5.5 KiB`, overrides + extras +
  `0xFFFF` tombstones) falling back to `lopdf::glyph_code_from_name`.
  `sorted_names.rs` stays under `#[cfg(test)]` so `scripts/sorted_glyph_names.py
  --check` remains green; all 248,737 probes in `glyph_names::lookup::tests`
  pass identically.

  Run in the isolated copy (`--lib`), before and after both give 1,745 passed
  and the exact same 21 failed by name.

## TeX math glyphs, sparse ToUnicode preservation, and display-math table filtering (r4)

- `src/glyph_names.rs` (`tex_math_glyph`): decode TeX Computer Modern / AMS
  Type1 math glyph names absent from the Adobe Glyph List (`epsilon1`,
  `lessmuch`, `greatermuch`, `latticetop`, `lscript`, `star`, `similarequal`,
  `mapsto`, `circledot`, etc.) after AGL and `uni`/`u` lookups, eliminating
  `U+FFFD` replacement characters in LaTeX/arXiv PDFs without altering AGL
  table entries.
- `src/tounicode.rs` (`cmap_entry`): do not let a font-program fallback
  overwrite a sparse (`< 10` entries) `ToUnicode` CMap when the fallback
  degrades any valid non-PUA `ToUnicode` mapping into Private Use Area code
  points (e.g. a 1-glyph subset font mapping `<0001> -> α` whose TrueType
  Windows-Symbol cmap maps GID 1 to `U+F001`).
- `src/tables/detect_heuristic.rs` (`is_display_math_equation`, Validation 10):
  reject 2–6 row borderless heuristic tables that lack a plain-prose header row
  and are dominated by mathematical operators/alphanumeric symbols or math
  fonts with equation operators or unbalanced brackets across columns, keeping
  display equations (e.g. PPO/DPO/GRPO) as text while retaining real benchmark
  and comparison tables.

  Run in the isolated copy (`--no-fail-fast`), before gives 1,747 passed and
  after gives 1,750 passed (+3 new tests), with the exact same 21 failed by
  name.

## CFF/Type1C built-in encodings and narrow multi-column gutter layout (r5)

- `src/extractor/type1.rs` (`cff_builtin_encoding`) and `src/extractor/fonts.rs`
  (`type1_builtin_encoding`, `type1_program_under_no_named_base`): when a Type 1
  font whose `/Encoding` names no `/BaseEncoding` embeds a bare CFF/Type1C
  program in `/FontFile3` rather than PFB `/FontFile` (e.g. TeX `cmbx12`/`cmr9`
  subsets in `pdf.js_issue6132.pdf`), read the CFF Top DICT `Encoding` table
  (StandardEncoding, Format 0, Format 1, and supplemental entries, rejecting
  CID-keyed `ROS` fonts and ExpertEncoding) and resolve each GID via
  `ttf_parser::cff::Table::glyph_name` so unmentioned ligature codes (`ff`, `fi`,
  `fl`, `ffi`, `ffl`) decode cleanly beneath `/Differences`.
- `src/extractor/layout.rs` (`identify_spanning_lines`,
  `order_columns_with_policy`): lower `min_gutter_gap` from
  `(font_size * 1.1).max(8.0)` to `(font_size * 0.75).max(8.0)` so narrow
  8–10 pt LaTeX `wrapfigure` and tight two-column gutters split cleanly while
  keeping 12 pt justified headings (`~6.5 pt` gaps) intact; require vertical
  corroboration from a nearby right-column item for narrow/moderate gaps
  (`< (font_size * 1.5).max(16.0)`) so a single-column `\paragraph` `1em` run-in
  skip far below a multi-column figure stays spanning; when only one column has
  stragglers strictly below `col_bottom` alongside full-width `below_spanning`
  prose, merge them into `below_spanning` in descending Y order so short
  trailing lines and headings stay in reading order.

  Run in the isolated copy (`--no-fail-fast`), before gives 1,750 passed and
  after gives 1,754 passed (+4 new tests), with the exact same 21 failed by
  name.
- `src/extractor/layout.rs` (`identify_spanning_lines`, r6): keep the
  descending-Y-sorted `indexed` slice and replace the per-line `O(N)` full-page
  corroboration scan with an `O(log N + k)` `partition_point` Y-window slice
  scan so dense pages stay linearithmic without changing corroboration
  semantics. Run in the isolated copy (`--no-fail-fast`), before and after both
  give 1,754 passed with the exact same 21 failed by name.

## Outline index

For an Identity CID subset without a Unicode map, check both the original
slot and the outline for every drawn glyph in supported Latin Modern and
AR PL UKai subsets. Require at least six matches. With a map, keep all
valid entries. For a control destination that is still unresolved after
the normal repairs, recognize standard letter ligatures by their outline
alone, since subsetters may renumber them. A signature match is a heuristic.
Missing or ambiguous signatures do not supply a character.

`src/glyph_fallback/index.dat` is a sorted set of 64-bit little-endian
words. Each word holds a 43-bit drawing signature and one 21-bit Unicode
scalar. The offline builder discards conflicting keys. The index contains
no drawing commands, font programs or document data. Neither a font
installation nor a network connection is used at runtime.

To reproduce, verify these archives by SHA-256 and place the indicated
font files in one flat directory named by `$FONT_INPUTS`.

- [Latin Modern 2.005](https://ctan.org/pkg/lm), GUST Font License.
  Use the 72 OTF files in `fonts/lm.zip`, SHA-256
  `71c48809cb50fbfe09c8eddaa251398957c7b243acdf69f7f807268f0d42c939`.
- [AR PL UKai](https://packages.debian.org/bookworm/fonts-arphic-ukai),
  Arphic Public License. Use `ukai.ttc` from
  `fonts-arphic-ukai_0.2.20080216.2-5_all.deb`, SHA-256
  `b9db73184895b067f7911f9adbf3b137df99c2d4ec5425b4ad779a9834b7110b`.
- [Roboto 2.136](https://github.com/googlefonts/roboto-2/releases/tag/v2.136),
  Apache License 2.0. Use the 18 TTF files in `roboto-hinted.zip`
  (ligatures only), SHA-256
  `c4528791de55ade3d6c698738a70b457311e4dd296c5a3318aa729874067fa6a`.

From this directory, with `TTF_PARSER_RLIB` pointing to the compiled
`ttf-parser` 0.25.1 rlib and `$OUT` a temporary directory, check the
regenerated bytes directly.

```sh
rustc --edition 2021 -O --extern "ttf_parser=$TTF_PARSER_RLIB" tools/glyph_index.rs -o "$OUT/glyph-index"
"$OUT/glyph-index" "$FONT_INPUTS"/* > "$OUT/index.dat"
cmp "$OUT/index.dat" src/glyph_fallback/index.dat
```

### Native page readings

`LoadedPdf::read_pages_with_marks` returns Markdown and page diagnostics
without a second table and column inventory. Font statistics, page-number
masks and table rendering are unchanged. The caller supplies the marks on
the calling thread. The rendering of decoded pages runs in bounded windows
of up to 32 pages, collected in order. The general report retains its
layout counts and handles repeated and out-of-range page requests lazily.
`into_lopdf_document` transfers ownership under the same identity check as
`as_loaded_by_lopdf`, so filtering can reuse the original objects.

### Inherited Form resources

When a painting Form omits its resource dictionary, resolve nested forms
through the caller's resources. An explicit empty dictionary stays empty.
Use the active invocation path for cycle detection so a second placement
of the same form can still be read.

### Borrowed typography

Compute the page number mask on the original runs, then borrow the
surviving text for font statistics and heading tiers. Pages without
numeric edge candidates need no row grouping for folio checks.
The table reader still receives the original numeric cells and mask.

### Word spacing and table cells

The content reader accounts for trailing word spacing when a `TJ`
adjustment moves to a separate run. This keeps a large `Tw` gap between
two cells from extending the painted text of the first cell into the
second. Ruled tables use the same check for separate bulleted lines
whether the boundaries come from strokes or filled rectangles.

Text extraction shares its page map with the marked-content reader.

### Incremental rewrite reuse, zero-alloc scans, and table/glyph fidelity

- `src/lib.rs`, `src/extractor/mod.rs`: `RewriteParts`, `SavedPageRuns`,
  `into_rewrite_parts`, `from_rewrite_parts`, `read_selected_pages_with_marks`,
  and `PageRunCache::remove_page` let Pass 2 reuse unchanged parsed pages.
  `extract_pages_markdown_from_doc` caches computed `PageOcrSignals` in `runs`
  and discovers/caches unselected OCR-transcript pages when `pages.is_some()`
  so partial re-reads stay consistent with full-document typography.
- `src/detector.rs`, `src/detector/content_mask.rs`,
  `src/detector/content_scan.rs`: `ByteSet` lookup masks, `OP_START_TABLE`,
  zero-alloc `collect_hex_bytes`, `decode_name_escapes_cow`, and optional
  vector-output skipping in `scan_masked_content`.
- `src/tounicode.rs`: zero-alloc `destination_ref` / `lookup_code_ref` /
  `lookup_code_value_ref` / `CollectionCMap::destination_ref` and
  `char_is_control_dest`.
- `src/extractor/content_stream.rs`, `src/extractor/fonts.rs`,
  `src/extractor/mod.rs`: `shown_extent` for wide-`Tc` blank+mark runs,
  Wingdings `0x9F => '•'`, and `ligature_overlap_space` phantom-space stripping.
- `src/glyph_fallback.rs`: skip retained blank Latin Modern CFF glyphs
  (`CFFError::ZeroBBox`), matching the `UKai` TrueType drawn-glyph contract.
- `src/markdown/classify.rs`, `src/types.rs`, `src/markdown/mod.rs`:
  `is_cjk_print_run` keeps CJK publishing faces out of inline code;
  `lines_with_enclosing_frames` synthesizes missing outer walls for enclosing
  table rectangles with finite/deduplicated rects and bounded axis-line scans.
- `src/tables/detect_heuristic.rs`, `src/tables/detect_lines.rs`,
  `src/tables/detect_rects.rs`: `merge_bullet_continuation_rows` folds wrapped
  continuations in bullet grids while preserving the 2-row table minimum;
  `build_open_edge_grid_table_for_rules` enforces closed-box outer wall checks;
  `assign_items_to_grid` sorts within baseline bands.

### Booktabs table recovery, spacing metrics, multi-column reading order, and text-trust fixes

- `src/tables/detect_lines.rs`, `src/tables/mod.rs`, `src/markdown/mod.rs`:
  `build_booktabs_table` and `detect_booktabs_tables_from_lines` recover
  horizontal-rule-only (LaTeX `booktabs` and academic) tables using a 1pt
  X-occupancy histogram on multi-fragment body rows with deep-valley refinement
  (splitting outlier/equation-bridged columns), header-only column retention,
  `\cmidrule` band separation, superscript folding in logical baseline order,
  empty-margin column pruning, and Roman-numeral caption splitting (`TABLE I`,
  `TABLE II`), while rejecting 2-column ruled prose, segmented row-rule grids,
  and physical vertical-divider grids (`band_xs >= 3`). Step 2 thin-rect rule
  synthesis routes sparse horizontal rules (`vert_thin < 3`) exclusively to
  `detect_booktabs_tables_from_lines` so decorative page rules never trigger
  implicit horizontal-segment grids.
- `src/extractor/word_gaps.rs`, `src/extractor/xobjects.rs`,
  `src/extractor/fonts.rs`: `check_cid_space` checks both `bfchar` and
  `bfrange` mappings (including Form XObject CID fonts) so subset fonts
  placing an ordinary letter at CID 32/3 via `bfrange` do not inflate
  `word_gap_threshold` and glue words together; `parse_simple_font_widths`
  resets bogus `space_width` on proportional custom-encoded TeX Type1 subsets
  without `/BaseEncoding` while leaving glyph advances and monospace fonts
  unchanged.
- `src/detector.rs`, `src/lib.rs`, `src/text_quality.rs`: expose
  `PageOcrSignals::has_covering_image` so digital pages with a high-resolution
  non-covering inline figure/screenshot and substantial clean decoded text
  (`tally.readable >= 150`) are not misclassified as scanned; discount
  space-separated TOC dot leaders (`. . .`) in `is_garbage_text` and exclude
  hyphenated uppercase/hex serial/product keys and UUIDs from
  `CipherGarbleStats`.
- `src/transcript_columns.rs`, `src/lib.rs`, `src/extractor/layout.rs`:
  percentile-based `word_gutter` tolerates minor OCR-box overshoot while
  rejecting deep crossing spans; `same_text_prose` lets OCR-layer pages without
  vector/struct table geometry bypass spurious heuristic pipe tables;
  `independent_panel_columns`, `columns_have_short_prose_cards`, and
  `split_synchronized_footnote_band` (with above-body figure-caption promotion
  and lowered `try_banded_layout` floor) preserve multi-column panel, card, and
  body-before-footnote reading order.

### Subquadratic segmented booktabs envelope and rule-span indexing (r4)

- `src/tables/detect_lines.rs` (`SingleSpanIndex`, `span_bucket_key`,
  `logical_rules_with_segmented_envelopes`, `group_rules_by_span`): replaced
  the unbounded `O(N^2)` linear scan in `logical_rules_with_segmented_envelopes`
  with an exact `O(N log N)` 2D tolerance-bucket spatial index (using prefix/suffix
  min/max binary search inside adjacent buckets so even adversarial same-bucket
  spans stay `O(log k)` per query) and upgraded `group_rules_by_span` to an
  exact `O(N)` 1-group-per-bucket adjacent-9 lookup preserving identical
  tie-breaking. Added `test_segmented_envelope_index_matches_naive_and_scales_subquadratically`.
  Run in the isolated copy (`--no-fail-fast`), before gives 1,802 passed (`--lib`)
  and after gives 1,803 passed (`--lib`, +1 added), with the exact same 22 failed
  test names across `--lib` (21) and `--bin pdf2md` (1).
