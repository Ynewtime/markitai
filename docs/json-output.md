---
website: false
---

# JSON output

`-f json` (`--format json`, `output.format: "json"`) emits each converted document as a versioned JSON object instead of requiring Markdown/frontmatter parsing. (`--json` is the separate run status envelope; both combine via `-f json --json -o out/`.)

```sh
markitai report.pdf -f json                    # document JSON to stdout
markitai report.pdf -f json -o out/            # out/report.pdf.json beside out/report.pdf.md
markitai report.pdf -f json -o out/result.json # exact name: result.json + result.md
markitai ./docs -f json -o out/                # per-file JSON + out/markitai.index.json
```

`markitai serve` exposes the same object at `GET /api/jobs/{job_id}/items/{item_id}/document` (`features.document_json`).

## Stability rules

- **`schema_version: "1.0"`:** 1.x versions only **add** keys (no removals, renames, or type changes); ignore unknown keys.
- **Complete key presence:** Every field below is always present (`null` when inapplicable/unknown, `[]` when empty), in deterministic order.
- **Paths:** Relative `/` paths beside the JSON file, or `file://` URIs for stdout.
- **Schemas:** [`schema/document-v1.schema.json`](schema/document-v1.schema.json) and [`schema/index-v1.schema.json`](schema/index-v1.schema.json) (JSON Schema 2020-12, pinned by unit tests).

## Document fields

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | `"1.0"` |
| `tool.{name,version,commit}` | string | `markitai`, version, short build commit (`unknown` outside checkout) |
| `source.{kind,path,url,name,type,size,sha256}` | object | `"file"\|"url"`, path or redacted URL, output name, detected lowercase ext, size/SHA-256 (null for URL/Numbers dir) |
| `status`, `skip_reason` | string \| null | `"completed"\|"skipped"`; `"image_only"\|"exists"\|null` (failed items produce no document) |
| `title`, `properties` | string \| null, object | Document title and ordered frontmatter map |
| `markdown.{base,llm}`, `text` | string \| null | Base Markdown, enhanced Markdown (or `null`), plain text of final body (tabs between cells) |
| `pages[]` | list | Per page/slide: `{number, text, markdown, images[], screenshot}` (`[]` for unpaged formats) |
| `images[]` | list | Linked body images (excl. screenshots): `{path, alt, description, text, page}` |
| `tables[]` | list | Pipe tables in final body: `{page, header[], rows[][]}` |
| `notices[]` | list | Warnings/info in order: `{code, level ("warning"\|"info"), message, items[]}` |
| `usage` | object | `{requests, input_tokens, output_tokens, cost_usd, cost_complete, models[{model, requests, input_tokens, output_tokens, cost_usd}]}` |
| `timings.duration_s` | number | Duration in seconds (ms precision) |
| `outputs.{markdown,llm_markdown,assets[],screenshots[]}` | object | Written file paths (`null` for stdout / unwritten) |

### Notice codes

Codes are append-only (match on `code`, not prose):

| Family | Codes (`warning` unless noted) |
|---|---|
| **PDF** | `pdf.page_without_text`, `pdf.page_plain_text` *(info)*, `pdf.page`, `pdf.images_after_text` *(info)*, `pdf.embedded_image`, `pdf.layout`, `pdf.hidden_text` |
| **OCR & text-only** | `ocr.no_text`, `ocr.unread`, `ocr.capped`, `ocr.unavailable`, `text_only.no_text` |
| **LLM & cache** | `llm.enhancement_failed`, `llm.no_model_succeeded`, `llm.answer_retried` *(info)*, `llm.answer_rejected`, `llm.cache_unavailable`, `llm.cache_entry_ignored`, `llm.text_fallback`, `llm.cost_incomplete` |
| **Images** | `image.analysis_failed`, `image.not_localized`, `image.webp_as_jpeg` *(2.0.0 legacy)* |
| **Office & tables** | `office.renderer_missing`, `office.page`, `office.screenshot_format` *(info)*, `office.count_verified` *(info)*, `spreadsheet.hidden_sheet` *(info)*, `spreadsheet.screenshot_scope` *(info)*, `spreadsheet.font_color` *(info)*, `spreadsheet.numbers_formatting` *(info)*, `spreadsheet.rendering`, `spreadsheet.numbers_objects`, `word.picture_records`, `table.merged_cells`, `table.malformed` |
| **Mail / Web / Other** | `mail.eml`, `mail.msg`, `browser.screenshot_failed`, `browser.selector_timeout`, `fetch.x_mirror_fallback`, `cloudflare.not_used`, `other` |

## Batch index (`markitai.index.json`)

Written alongside per-file JSONs in directory/URL batches (resumed runs update newly converted items while keeping earlier entries):

```json
{
  "schema_version": "1.0",
  "tool": {"name": "markitai", "version": "2.7.0", "commit": "3efaa92"},
  "items": [
    {"source": "a.pdf", "status": "completed", "document": "a.pdf.json",
     "markdown": "a.pdf.md", "error": null, "skip_reason": null}
  ]
}
```
