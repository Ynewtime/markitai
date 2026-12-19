---
website: false
---

# PDF and Office page rendering

Page images for PDF screenshots, scanned-page OCR, and Office page capture (`LibreOffice → PDF → pixels`) are rasterized in process with no Python, browser, or external PDF CLI.

## PDF rendering backends

| Platform | Backend | Notes |
|---|---|---|
| **macOS** | CoreGraphics | System PDF renderer (annotations not drawn; centres page in rounded-up bitmap) |
| **Windows, Linux** | `hayro` (0.8.0, pinned) | Pure Rust, built in; draws annotation appearances; max side `65,535 px` |
| **macOS (`--features markitai-core/portable-media`)** | Both | CoreGraphics default; `MARKITAI_PDF_RENDERER=portable` selects `hayro` (unknown/unbuilt backend errors) |

### Shared PDF raster contract

- **Dimensions & DPI:** Validates 1-based page number and `CropBox ∩ MediaBox` with quarter-turn rotation before allocating pixels. Default `150 DPI`; oversized posters (up to 200×200 in.) automatically scale down (`fitting_dpi`) to stay within the **32 MP per-raster limit** rather than failing.
- **Bounds:** `500 MiB` max input with `%PDF-` header in first KiB; `128 MB` RGBA + `96 MB` RGB max per raster. Open-password encrypted PDFs fail explicitly (owner-password-only files decrypt via vendored `lopdf` / empty user password). Sessions are single-threaded and have no hard internal timeout.
- **`hayro` fonts & CMaps:** Uses embedded PDF fonts first, PDFium's Foxit substitutes (`~264 KB`, BSD-3-Clause) for non-embedded Latin standard fonts, 61 embedded Adobe CMaps (`~251 KB`, BSD-3-Clause), and host CJK fonts (SimSun, YaHei, Noto CJK, Source Han, IPA, Nanum, etc.) looked up once per process for non-embedded CID fonts. Non-embedded non-Latin simple fonts and knockout transparency groups are not fully supported. Validation tools live in `docs/validation/drivers/portable-raster-r1/`.

## Office page rendering

Native Rust always extracts Office text without LibreOffice. Page screenshots (`--screenshot`, `rich` preset) and VLM OCR (`--ocr --llm`) optionally export PDF via an installed LibreOffice (`soffice`), then render pages with the platform PDF backend above. `--ocr` alone does **not** render or locally OCR Office documents (their text is already native).

```sh
markitai report.docx --screenshot --no-llm -o out/
markitai workbook.xlsx --screenshot-only --no-llm -o out/
```

### Supported formats and missing-LibreOffice behavior

| Category | Formats | Missing LibreOffice |
|---|---|---|
| **Word / Text** | `doc`, `docx`, `docm`, `odt`, `rtf`, `dot*`, `ott` | Converts native text with one warning (install hint); only `--screenshot-only` fails |
| **Presentations** | `ppt`, `pps`, `pot`, `pptx`, `pptm`, `ppsx`, `ppsm`, `odp`, `potx`, `potm`, `otp` | Same; exports all slides including hidden/blank (notes disabled), verifying exact slide count |
| **Workbooks** | `xls`, `xlsx`, `xlsm`, `xlsb`, `ods`, `xlt*`, `ots` | Same; uses `calc_pdf_Export` with `SinglePageSheets=true` (one full canvas per sheet, including hidden/empty sheets; ignores print areas/pagination; verifies exact sheet count) |
| **Numbers** | `.numbers` | Screenshots and OCR are **unsupported** even with LibreOffice (table text extraction works natively) |

### Isolation and resource bounds

- **Discovery:** Searches absolute `PATH` entries and standard install dirs (prefers `soffice.com` over `soffice.exe` on Windows); never invokes a shell or document-local binary. `doctor` reports availability (`doctor --fix` does not install LibreOffice).
- **Private profile:** Runs with `-env:UserInstallation=<private temp URL>`, stripped env (no LLM keys), macros disabled, and external/linked content blocked (`BlockUntrustedRefererLinks`, `DisableActiveContent`). Never mutates the original file.
- **Process & size caps:** Max **2 concurrent exports**, **120 s** deadline (kills entire Unix process group / Windows Job Object on timeout or exit), **100 MiB** input & **100 MiB** output budget, **1,000** slides/sheets/pages, **16,384** workbook ZIP entries, **32 MiB** sheet-index XML (depth `128`). Oversized sheets fail pixel budgets explicitly rather than silently cropping.
- **Fidelity note:** Layout depends on installed fonts and LibreOffice version; inspect screenshots when visual layout matters.
