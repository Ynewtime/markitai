---
website: false
---

# Images and shared assets

Markitai decodes raster and vector images natively in Rust, compresses/deduplicates embedded assets, and optionally runs local OCR or LLM image analysis (`--alt`, `--desc`).

## Standalone inputs

Supported standalone image formats: `JPEG`, `PNG`, `GIF`, `BMP`, `TIFF` (multi-page), `WebP`, `SVG`, `HEIC`/`HEIF`, `AVIF`.

- Without `--ocr` or `--llm`, a valid standalone image has no text to extract and is skipped cleanly (`exit 0`, `--json` `skip_reason: "image_only"`, no output or ownership files written). Empty files or detected damage produce an error. This check reads bounded headers and trailers, including HEIF/AVIF type boxes, the first directory and data ranges of TIFF files up to 1 MiB, and SVG structure up to 64 KiB. It does not decode pixels, so a later decode can still fail.
- With `--ocr`, local OCR extracts text (or VLM OCR with `--llm` unless `MARKITAI_NO_VLM_OCR=1`).
- With `--llm`, the image is sent to a vision-capable model (see [LLM](llm.md)).

## Text only

```sh
markitai scan.png --ocr --text-only
markitai scanned.pdf --ocr --text-only -o out/
```

`--text-only` (`output.text_only=true`, inverse `--no-text-only`) omits YAML frontmatter, generated image titles, picture links and descriptions for standalone images and PDFs. The text retains structure recovered from the document, including PDF headings and tables.

## Format specifics

| Format | Native behavior & limits |
|---|---|
| **HEIF / HEIC / AVIF** | System ImageIO on macOS; pure-Rust decoders (`heifer` HEVC, `rav1d` AV1) on Windows/Linux. Inter-predicted HEIF sequences, 16-bit extended HEIF, and AVIF `iovl` overlays fail with an explicit unsupported error. |
| **Multi-page TIFF** | Supports 8-bit indexed palettes. Preserves the original download and renders every page preview with EXIF orientation applied before local OCR or vision LLM requests. Bounded by page, pixel, and encoded-byte caps (oversized files fail rather than omitting pages). |
| **SVG** | Rasterized in process (`resvg`) under pixel and dimension limits. The standard SVG 1.1 public declaration is ignored without loading a DTD. Other document types and external resource references remain disabled. Local OCR can use a uniquely aligned visible text label to disambiguate similar characters. |
| **EMF / WMF (Windows metafiles)** | Embedded Office metafiles convert via isolated LibreOffice (same sandboxed profile as [Office rendering](pdf-rendering.md#office-page-rendering)) when available, else omitted with a warning. |

## Embedded assets and filtering

Referenced images extracted from documents (DOCX, PPTX, PDF, EPUB, HTML, EML/MSG, IPYNB) pass through one shared pipeline:

- **Naming:** Saved under `.markitai/assets/<content-hash>.<ext>` (or visible `assets/` under `rag`/`obsidian` profiles), deduplicated by content hash. Unreferenced archive images are omitted.
- **Compression & sizing:** Controlled by `image.compress` (default `true`), `image.format` (`jpeg` default, `webp`, `png`), `image.quality` (`75`; applies to JPEG and lossy WebP with lossless alpha, ignored by PNG), `image.max_width` (`1920`).
- **Filtering:** `image.filter` drops tiny icons/spacers (`min_width`, `min_height`, `min_area: 5000`, `deduplicate: true`). Original email attachments keep their raw downloads separate from filtered body previews.
- **Resource bounds:** Enforces pixel-count, dimension, and encoded-byte ceilings before decoding to prevent decompression bombs.

## Images on stdout

Without `-o`, referenced images cannot use relative `.markitai/assets/` paths safely. By default they persist in a content-addressed store under `MARKITAI_HOME/assets/blobs/` and are linked via absolute `file://` URIs (local machine only). Use `-o out/` for portable relative paths.

| Key | Default | Effect |
|---|---|---|
| `image.stdout_persist` | `true` | Persist stdout images and emit `file://` links; `false` leaves relative `.markitai/` links and warns once |
| `image.stdout_persist_dir` | `~/.markitai/assets` | Store directory (`blobs/` beneath); default follows `MARKITAI_HOME`, custom paths stay literal |
| `image.stdout_fetch_external` | `false` | Accepted compatibility key; no effect (terminal inline images are not implemented) |

## Image enrichment

`--alt` (`image.alt_enabled`) and `--desc` (`image.desc_enabled`) require `--llm` and analyze referenced images using the shared LLM runtime and document request/cost budgets:

```sh
markitai report.docx --llm --alt --desc -o out/
```

- **Order & pure mode:** Image enrichment runs after base extraction; enhanced alt text rewrites Markdown image labels and `--desc` writes `images.json` (and history archive records when `--record-history` or `serve` is active). `--pure` suppresses frontmatter without disabling explicitly requested `--alt`/`--desc`.
- **Failures:** Failed image analysis logs a warning and keeps the original alt text (does not fail the whole document unless `llm.on_failure=fail`). Unresolved `cid:` or missing external images never produce fabricated analysis records.
- **Output schema (`images.json`):** Written under `.markitai/assets/images.json` (or `assets/images.json` in `rag`/`obsidian` profiles) recording `source`, content-addressed `path`, `alt`, `description`, `extracted_text`, and `llm_usage`.
