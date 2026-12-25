---
website: false
---

# Native PDF text, layout and page OCR

PDF extraction runs natively in Rust (`pdf-inspector` for text/layout and reliability verdicts, `lopdf` for bounded inspection and embedded images, CoreGraphics or `hayro` for page rendering) with zero Python or external binaries. Pages are delimited internally by `<!-- Page number: N -->`, omitted from final Markdown unless `--page-markers` (`output.page_markers=true`) is set.

For eligible searchable scans, the reader uses the gap between two dense prose columns to recover reading order. For individually positioned words, this requires a continuous gap through the body of the page. When it recognises a regular sequence of marginal line numbers in the gap, the Markdown source retains their labels and vertical positions in a `<!-- Source lines (number@PDF-y): … -->` comment. Positions use the PDF page coordinate system. Labels may have gaps or misread digits. Check the page image when citing by line number. Wide elements spanning the gap and complex tables can still make the reading order ambiguous.

In bookmarked books with two distinct columns, the reader can restore column order when the letters of every block match the printed columns. A table moves as one block. Separate bullet markers can restore list boundaries, and a bold margin label beside an italic note can become a block quote. Check the original when a table spans both columns or the text layer has gaps.

For embedded fonts with missing character maps, the reader can identify some Latin Modern and AR PL UKai subsets and some Roboto ligatures by glyph shape. It can also correct stale character names in some older Polish Type 1 fonts when the letter shapes match within the font. Unrecognised fonts and incorrect text behind scans can still yield errors.

The reader can recover heading levels from bookmarks that match visible headings. If a prominent cover title appears again on the first bookmarked page, directly above a smaller top-level section heading, both copies can appear as level-one headings (`#`). The section below starts at level two (`##`).

When the printed contents agree with the PDF bookmarks, entries can become nested Markdown links with one label for the number and title. Printed page numbers stay beside the links. For destinations attached to headings, the reader uses GitHub-style heading fragments so the title can display without a raw HTML anchor. Other Markdown viewers may assign different IDs. A destination without a clear heading can still use an HTML anchor or remain plain text.

For some CJK publications the reader also separates cover titles from author lines, suppresses page numbers and joins wrapped prose and printed web addresses. A missing character or a label overprinted by another label may still be ambiguous. Check the original page for graph geometry and spatial relationships.

## Hidden text policy

`security.pdf_sanitize` guards extracted text for both local and downloaded PDFs (including text passed to OCR, screenshots, and LLM enhancement) without altering original PDF bytes or screenshots:

| Mode | Behavior |
|---|---|
| `off` | Keeps native reader visibility rules (`Tr 3`/`Tr 7` invisible text remains omitted) and suppresses hidden-text security notices. |
| `warn` *(default)* | Strips transparent text (opacity `<= 0.01`), micro-text (`<= 1 pt` effective size after transform/Form matrices), white text over white or near-white backgrounds, and confirmed invisible text on matching solid fills. Emits one notice naming pages and quoting up to 80 chars of omitted text. Retains white text whose background could not be verified, with a notice. |
| `remove` | Same as `warn`, plus strips unverifiable white text and inspects ambiguous paint (soft masks, blending, unsupported color spaces), reporting filtered run counts per page. |

- On a solid panel, even opaque black text can disappear. In `warn` and `remove`, the reader compares the page with the candidate text muted and with contrasting ink. It only drops a matching run when muting it leaves the rendering unchanged and a control shows the glyphs in the expected position. This check can miss complex backgrounds, unusual colors, and pages that exceed the rendering budget.
- The reader can recover a visibly bright label in a PDF Form XObject when it is at least as large as typical text and stands on its own line or clearly apart from other text on the same line. For warning icons, a smaller uppercase caption may join the exclamation mark at the start of the note if its position is unambiguous and removing the caption changes the rendered pixels. Unverified captions may be omitted.
- Visible duplicates of the same words are retained; text show advances/clipping stay intact so visible text alignment is preserved.
- Accepted searchable-scan OCR layers are not stripped by `pdf_sanitize`. Bounded text filtering is not a full PDF sanitizer (does not inspect attachments, annotations, links, or visible prompt injections); use `--ocr` when pixels must be the sole text source.

## Downloaded PDFs

Static and `auto` URL fetches stream PDF responses directly into the native PDF pipeline (identified by the PDF type or a bounded header check on generic responses or PDF paths) without a temp file or second download. Browser (`-s playwright`) PDFs stream through the same authenticated CDP session. Redirected final URLs are redacted; PDFs are never cached as HTML text entries. Downloaded PDFs support `--ocr` and `--screenshot` (unlike webpage `--screenshot-only`, PDF `--screenshot-only` keeps extracted Markdown; URL `--pure` sends text only to LLMs).

A download served as plain text or HTML can still be read as a PDF when the bytes contain a PDF header, an object, a cross-reference marker and an end marker. A literal header alone does not trigger this conversion. A warning identifies the conflicting response type. Failed downloads can report an empty PDF, the binary type received or signs of truncation. Some figure captions link back to the source page with `#page=N`. These links use the supplied URL and omit addresses with credentials, sensitive path components or a query.

## Searchable scans and where each page's text came from

### Searchable scans

PDFs created by scanning software often embed an invisible OCR text layer over each page image. Markitai validates that the layer aligns spatially with printed regions on the page image:

- **Aligned:** Reuses the embedded OCR layer with an informational warning naming the producer; skips redundant local OCR. Uncheckable image encodings (JBIG2, CCITT fax, JPEG 2000) or multi-image pages still reuse the layer with a note.
- **Misaligned / suspicious:** Discards the layer and classifies the page as a scan (`--ocr` required).
- To ignore embedded OCR layers and force fresh recognition, pass `--ocr --config-json '{"ocr":{"per_page_routing":false}}'`.

### Where each page's text came from

In `--json` and `-f json` output, PDF items report per-page `page_sources`:
- `text` — extracted from native PDF text operators (or accepted searchable-scan layer)
- `ocr` — recognized from rendered page pixels
- `mixed` — combined native text and OCR

## Layout, text decoding and limits

The native reader closes typographic gaps in two-character Han section headings such as `引 言`. When page markers are removed, it can rejoin a split Chinese paragraph or a tight bullet list across consecutive text pages. It keeps the break across skipped pages, OCR pages and slides.

By default, matching parts of a table can be joined across pages. With `--page-markers` or the `rag` profile, each part stays on its source page so the page number applies to the correct rows. This applies to local files, URLs and `.urls` lists. A continuation without a printed header gets an empty header to keep the first record in the table body.

An aligned publication block can form one table with a column for each author or editor and the corresponding institution below, including empty cells. For ruled tables the reader can distinguish a grouped header from its subcolumns. Separate bullet items stacked in one cell keep a line break between them. Unclear alignment, merged cells, and text split across columns can still confuse the reading order. Check those tables against the source when the relationships matter.

| Area | Native behavior & known limits |
|---|---|
| **Layout & furniture** | Reconstructs multi-column reading order (including narrow `wrapfigure` and two-column gutters with vertical corroboration so single-column run-in paragraphs stay intact), headings (excluding secondary body font sizes and multi-sentence prose blocks from heading tiers), lists, ruled/horizontal-ruled/Form-XObject tables, and tall-row multi-page table continuations after page-reliability checks; rejects display-math equations from borderless heuristic tables. Applies document-wide vocabulary-, inflectional-stem-, and bound-suffix-backed dehyphenation across inline, single-newline, and column wraps, escapes literal `|` inside table cells, avoids misclassifying parenthesized conditional-probability bars (`p(y | x)`) as pipe tables, and shares one emphasis span across adjacent italic/bold base and subscript/superscript runs (`*W<sub>0</sub>*`). Strips standalone folios (`Page 3 of 10`), repeated running headers/footers (8–160 chars ignoring digits, appearing at top/bottom fifth across `>= 2` pages), and 90°/270° rotated outer-margin stamps (such as arXiv/preprint identifiers) outside the upright body column. Keeps substantive prose starting with `Page N`. |
| **Type3, math & CJK fonts** | Handles mirrored Skia/Chrome Type3 `FontMatrix`/`FontBBox` baselines, decodes TeX Computer Modern/AMS Type1 math glyph names (`epsilon1`, `lessmuch`, `latticetop`, etc.), reads built-in encodings from both Type1 `/FontFile` and CFF/Type1C `/FontFile3` programs when `/Encoding` omits `/BaseEncoding` (recovering ligatures such as `fi`/`fl`/`ffi`), and preserves valid sparse subset `ToUnicode` CMaps over PUA TrueType fallbacks. Decodes non-embedded Shift-JIS, GBK, Big5, UHC, and Unicode CMap CJK fonts directly. Unmapped/glyph-index-only text runs emit a warning (or `suspected_garbled_text` if most of a page fails) recommending `--ocr`. |
| **Links & blocks** | Preserves URI links and matches internal destinations to visible headings and numbered figure captions where possible. Code and literal blocks stay protected. Markdown metacharacters are escaped only where needed. |
| **RTL & scripts** | Preserves logical/visual ordering cues where font metadata allows; complex bidi layouts remain a known fidelity boundary. |
| **Forms & encryption** | Extracts AcroForm field values where present; owner-password-only PDFs decrypt automatically with the empty user password; open-password encrypted PDFs fail explicitly (no password flag). |
| **Embedded images & charts** | Extracts referenced embedded images, conservative vector bar/line chart crops (including Form XObject vector charts using `ICCBased`/`CalRGB`/`CalGray` color spaces and side-by-side subfigure bands), and composited figure crops for Form XObjects holding masked (`/SMask`/`/Mask`/`ImageMask`) raster images into `.markitai/assets/`. Placement of unlocated floating images and complex multi-span PDF tables remain open compatibility work. |

## Page OCR and screenshots

- **Routing:** Under default `ocr.per_page_routing=true`, `--ocr` runs only on pages lacking usable native text (scanned, image-only, garbled, or rejected OCR layers), preserving clean digital pages with their headings, links, and tables. Set `ocr.per_page_routing=false` to OCR every page.
- **Local vs VLM:** Without `--llm`, pages use [local OCR](ocr.md) (Paddle or macOS Vision). With `--llm`, scanned pages go to the vision model unless `MARKITAI_NO_VLM_OCR=1` forces local OCR text first.
- **Text only** — [`--text-only`](images.md#text-only) keeps headings and tables recovered from the PDF text. It omits frontmatter, picture links and image descriptions.
- **Rendering & budgets:** Renders at 150 DPI via [PDF rendering](pdf-rendering.md) (auto-scales down via `fitting_dpi` for oversized posters up to 200×200 in. so they fit the 32 MP per-page cap). Screenshots save under `.markitai/screenshots/<file>.pageNNNN.jpg` and pass through configured `image.*` compression. Missing/unreadable pages keep their slot with an explicit warning.
- **Benchmarks & CI gates:** Cross-tool accuracy, speed, cold-start, and footprint evaluations across 1,703 PDFs plus Tier 1 `pdf_structural_gate` reproduction steps live in [PDF Benchmarks](pdf-benchmarks.md).
