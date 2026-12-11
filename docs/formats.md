# Document formats and conversion contracts

The Rust engine parses documents locally and returns a `Document` (Markdown, metadata, embedded asset bytes, explicit warnings) without writing files or making network calls inside format adapters. Output naming, profiles, remote policies, and LLM enhancement happen downstream.

## Implemented readers

| Formats | Reader | Behavior & Key Rules |
|---|---|---|
| `TXT`, `MD`, `MARKDOWN` | Native text decoder | Preserves text and existing frontmatter; detects BOM, UTF-8, GB18030/GBK, Big5, Shift_JIS, EUC-JP, EUC-KR, else Windows-1252 |
| `HTML`, `HTM`, `XHTML` | `scraper` + `htmd` | Charset prescan, article selection, site readers, chrome removal, code/math/footnotes ([HTML](html.md)) |
| `CSV`, `TSV` | `csv` | Sniffs `,`, `;`, tab, or `|`; keeps widest row (escapes `|`, `\`, newlines; avoids padding explosion on sparse wide rows) |
| `IPYNB` | `serde_json` | Markdown, fenced code, raw cells; stdout/display/image/error outputs (`40+40` line cap, `500` char/line, `4 MiB` text / `64 MiB` images); markdown attachments become assets; never executes code |
| `JSON`, `XML` | `serde_json` / `quick-xml` | Pretty-printed JSON (flat fallback if indenting exceeds 64 MiB & 8× input). Structured XML outline + small source fence; rejects DTDs and deep-nesting bombs |
| `EML`, `MSG` | `mail-parser` / `cfb` | Email headers, body selection, CID image binding, bounded attachments ([Email](#email-eml-and-msg)) |
| `RST`, `ORG`, `TEX`, `LATEX` | Native markup readers | Headings, lists, code, math, links, rectangular tables; unsupported constructs retained with warnings ([Markup](#markup-rst-org-and-tex)) |
| `JPEG`, `PNG`, `GIF`, `BMP`, `TIFF`, `WebP`, `SVG`, `HEIC`, `HEIF`, `AVIF` | Native decoders + OCR/LLM | Standalone OCR/vision, multi-page TIFF, SVG rasterization, HEIF/AVIF ([Images](images.md)) |
| `DOC`, `DOCX`, `DOCM`, `DOT*` | `anydoc` | Headings, lists, tables, links, formulas, notes, `w:altChunk` (HTML/MHT/RTF/TXT/DOCX up to depth 3), Symbol/Wingdings mapping, monospaced code blocks, legacy form fields, accepted tracked changes, floating anchored pictures separated from surrounding prose; skips hidden text (`w:vanish`), headers/footers, comments (warns count). Includes bounded OLE FAT repair for macOS TextEdit Word 97 files; Word 6.0/95 (`0xA5DC`) fails explicitly as unsupported |
| `PPT`, `PPS`, `POT`, `PPTX`, `PPTM`, `PPSX`, `PPSM`, `POTX`, `POTM` | `anydoc` / PresentationML | Optional slide markers, hidden-slide markers, titles, bullets, grouped shapes, tables, images, Symbol/Wingdings font mapping, cached chart data, SmartArt lists, speaker notes (including notes tables, charts, SmartArt, and embedded objects, omitting empty notes headings), comments; PowerPoint 95 fails explicitly as unsupported |
| `XLS`, `XLSX`, `XLSM`, `XLSB`, `XLT*` | `anydoc` | Number formats, cell links, notes, uncalculated formula text, single-sheet name recovery; hidden sheets/rows/cols omitted with warnings |
| `ODT`, `ODS`, `ODP`, `RTF`, `OTT/OTS/OTP` | `anydoc` | Shared Markdown renderer; ODP optional slide markers; ODS extracts `<office:annotation>` cell notes under `### Notes`, merges single-value banner rows as paragraphs and drops all-empty columns; ODT resolves embedded ODF spreadsheet/text `<draw:object>` sub-documents and separates floating anchored images from prose; RTF honors `\*` ignorable destination suppression only at group start per RTF 1.9 |
| `NUMBERS` | `iwork` (ZIP or dir package) | Ordered sheets & tables, saved values (no formula eval), explicit bounds ([Numbers](numbers.md)) |
| `EPUB` | `anydoc` + OPF | Spine content, OPF metadata to frontmatter, cover image, ruby `base(reading)`, numbered book-wide footnotes, clean anchor placement (`<a id="..."></a>`) |
| `PDF` | `pdf-inspector` + `lopdf` | Per-page layout, hidden-text sanitization, links, embedded images, chart crops, CoreGraphics/hayro rendering & OCR ([PDF](pdf.md)) |

### Text encodings

- **TXT/MD/CSV/TSV:** BOM (UTF-8, UTF-16LE/BE) → valid UTF-8 → scored East Asian candidates (GB18030, Big5, Shift_JIS, EUC-JP, EUC-KR requiring score `>= 0.7` and lead `>= 0.2`) → Windows-1252 fallback (warns if East Asian was plausible). No manual encoding flag.
- **HTML:** BOM → `<meta charset>` / `Content-Type` prescan (first 1,024 B); valid non-ASCII UTF-8 overrides stale declarations; invalid bytes become `U+FFFD` with warning.

### Formatting and escaping rules

- **Line breaks & escaping:** Manual line breaks emit two trailing spaces; text is escaped only where Markdown would parse syntax; adjacent same-style runs merge; Unicode superscripts/subscripts (`10⁻³`, `H₂O`) convert only when every character in the run has a Unicode form.
- **Tables:** Merged cells keep content at origin (covered cells empty, warned). In Word, row 1 is a Markdown header only when marked as a repeated header row; otherwise the header row is blank. Single-column layout tables containing nested blocks unwrap into document blocks; nested tables inside data cells flatten to one line per row.
- **Anchors:** Referenced bookmarks/anchors emit `<a id="..."></a>` on a separate line before the target block (inline inside table cells); unused anchors are dropped.

## Email (EML and MSG)

Both readers emit `# Email Message`, header lines (escaped angle brackets, collapsed controls), `## Content`, and `## Attachments` (when present) without network calls.

### EML

- **Body:** Prefers HTML over plain text (never picks `Content-Disposition: attachment`, unknown dispositions per RFC 2183 §2.8, or attached `message/rfc822`). Inside `multipart/related`, honors `start` CID or falls back to member 0.
- **CID image binding:** Binds real HTML `img` `cid:` targets to unique declared `image/*` parts in the same `multipart/related` scope (exact match, else unique ASCII case-insensitive). Unresolved CIDs stay as `cid:` with warnings and never resolve against local files.
- **Attachments:** Listed as ``- [label](.markitai/assets/...) (size)``. Unbound valid `image/*` attachments get an indented preview subject to compression/filtering while original download bytes stay untouched. Explicit `attachment` dispositions keep their download even if also shown via CID. Attached `message/rfc822` renders one level deep as a blockquote (attachments named only, no deeper nesting).
- **Bounds:** Max `100 MiB` input, `4,096` parts, `64` nesting levels (checked before parse), `128 MiB` decoded MIME content.

### MSG (Outlook CFB)

- **Body & headers:** Subject becomes title; From/To/Cc/Bcc/Date preserved in metadata (FILETIME → UTC RFC 3339). Body precedence: Unicode text → ANSI text (declared code page) → HTML (Internet code page) → compressed RTF (`0x10090102`, `MELA`/`LZFu`: `\fromhtml1` encapsulated HTML with CID binding or native RTF via `anydoc`). Invalid UTF-16 errors rather than silently corrupting.
- **Attachments & CID:** By-value attachments extract verbatim with safe ordinal-prefixed basenames; HTML `cid:` matches attachment Content-IDs. Only `PidTagAttachmentHidden=true` + `PidTagAttachFlags` (`0x00000004`, not `0x00000001`) + HTML CID use omits the separate download link. External/OLE/embedded-message attachments emit warnings; calendar/contact properties are not yet decoded.
- **Bounds:** `256 MiB` compound file, `128 MiB` total property streams, `16 MiB` text/HTML property, `64 MiB` binary attachment, `1 MiB` property table, `16,384` CFB entries, `1,024` recipients/attachments each.

## Markup (RST, Org and TeX)

Implemented in `crates/markitai-core/src/formats/markup.rs` with zero external runtimes. Never executes code, expands macros, follows `include`, or reads adjacent image files (image references stay links). Recursion capped at `64` levels; unsupported directives/environments retain their source with warnings.

| Format | Supported | Preserved as source / Unsupported |
|---|---|---|
| **reStructuredText** | Section underlines/overlines (capped at H6), inline literals, hyperlinks, substitutions, footnotes, code/math/image/figure/admonition directives, definition lists, rectangular grid/simple tables | `include`, raw/unknown directives, spanned/irregular tables, indirect refs, complex option lists |
| **Org** | Starred headings, `#+TITLE/AUTHOR/DATE` metadata, links/images, inline styles, footnotes, tables (auto blank header if headerless), src/example/quote/verse/export blocks, `: ` example lines, TeX math | Babel evaluation, table formulas, agenda/TODO state, transclusion, property inheritance |
| **TeX / LaTeX** | `document` body + preamble title/author, sections, text styles, escaped symbols, comments, verbatim/listings/minted, nested lists, links/images/captions, quotes, rectangular `tabular`, `$…$` / display math | Macro expansion, conditionals, counters, citation/ref resolution, `\include`, spanned tables, full AMS semantics |

## Explicit remaining limits and principles

- **Remaining limits:** Office page screenshots require external LibreOffice (spreads export every sheet including hidden/empty, not print pagination; Numbers has no screenshots/OCR). HEIF inter-predicted sequences, 16-bit HEIF, and AVIF `iovl` overlays error explicitly. Older non-Windows-1252 XLS code pages, complex PDF tables, and unlocated PDF images remain open fidelity gaps.
- **Principles:** Malformed/unsupported inputs return explicit errors (never written as Markdown). Native readers never call remote OCR or download remote images. HTML relative URLs resolve against the source URL (or `<base href>`/canonical for saved pages); `javascript:` links drop their destination while keeping visible text.
