---
website: false
---

# Numbers tables

The native reader converts modern `.numbers` ZIP archives and directory packages in Rust via vendored `iwork` (`vendor/iwork`), without Numbers, Python, or network access.

## Scope and value formatting

- **Structure:** Sheets emit `# Sheet` in reference order; tables emit `## Table` in drawable order (deduplicated by object ID, never name). Single-header unmerged tables render as Markdown pipe tables; complex/merged tables render as HTML preserving `rowspan`/`colspan` (overlapping/out-of-bounds merges error).
- **Values:** Retains text, blanks, booleans, saved numbers (decimal128 mantissa, fixed precision up to 34 decimal places rounded half away from zero, saved scientific formats, `% × 100`, 3-letter currency codes like `USD 12.50`, large exponents in scientific notation), ISO dates (no invented timezone/fractional seconds), and durations (seconds). Formula cells emit **saved cached values** (not recalculated; warned); error cells emit `#ERROR!`. Hidden/filtered rows stay in stored order with a warning.
- A plain text cell with a missing entry in a populated shared string table is left blank. A warning counts these cells. A missing dictionary or broken formula reference still produces an error.
- **Metadata:** Records `sheet_count`, `table_count`, `numbers_value_mode: saved-values`, and `numbers_tables` (dimensions, header/footer counts, cached-formula count, 1-based merge ranges).
- **Not supported:** Charts, images, shapes, text boxes (omitted with warning), rich-text styling, conditional/locale/accounting formatting, screenshots/OCR, encrypted files, legacy XML/pre-BNC files, and `Index.zip`-only packages.

## Resource bounds

| Resource | Limit |
|---|---|
| Input ZIP / expanded ZIP / directory package bytes | `128 MiB` each |
| ZIP entries / directory descendants (incl. `.DS_Store`) | `4,096` (max path depth `8`) |
| Single entry / file / IWA stream / rendered table body | `32 MiB` |
| Combined expanded IWA streams / side-list payloads | `64 MiB` each |
| Normalized Snappy block / single cell text | `64 KiB` / `1 MiB` |
| IWA objects / sheets / tables | `100,000` / `1,024` / `1,024` |
| Rows / cols per table / total declared positions | `100,000` / `1,024` / `2,000,000` |
| Conservative decoded-cell estimate | `256 MiB` |

Some writers store larger Snappy blocks. The reader checks all declared lengths against the IWA stream limits before decoding, validates the objects, then splits those streams into blocks of at most `64 KiB` in memory. The normalized entries and package must still fit the limits above. The original files are unchanged.

ZIP archives reject duplicate names, path traversal, non-regular entries, and encryption without extracting to disk. Directory packages inventory entries first, reject internal symlinks/special files, open with `O_NOFOLLOW | O_NONBLOCK` on Unix, and re-verify file metadata before decoding (keep packages static during conversion).
