---
website: false
---

# Local image OCR

Local OCR runs offline once models are present, with zero LLM calls:

```sh
markitai scan.png --ocr --no-llm
markitai scanned.pdf --ocr --no-llm -o out/
```

## Backends

| Backend | Availability | Selection | Key Behavior |
|---|---|---|---|
| **Portable Paddle** *(default on all platforms)* | macOS, Linux, Windows | Default (`MARKITAI_OCR_BACKEND=paddle`) | In-process inference with verified ONNX models (`markitai doctor --fix`) |
| **macOS Vision** | macOS only (fails in VMs & under Rosetta 2) | `MARKITAI_OCR_BACKEND=vision` | Runs in a dedicated helper process `markitai-vision-reader` (killed & restarted if Apple Vision hangs; 15 min fallback timeout when helper absent). First run compiles OS models (~20 s). |

`MARKITAI_OCR_ENGINE=qppocr` selects the alternate portable engine variant (adds `ppocr-lcnet-textline-ori` orientation model).

On Apple silicon, the default Paddle reader tries Metal for detection, line direction, multilingual recognition and Korean recognition. Other recognizers use the CPU. The reader checks the device output and falls back to the CPU if setup or inference fails. Floating-point differences can change a close recognition decision.

Set `MARKITAI_OCR_DEVICE=cpu` **before starting Markitai** to use CPU inference for these models. This leaves the Vision backend and the alternate engine selection unchanged. Use `MARKITAI_OCR_TRACE=1` to see which models use Metal and the time spent on each stage.

## Language selection

Set `ocr.lang` (or `--config-json '{"ocr":{"lang":"ja"}}'`):

| `ocr.lang` spelling | Portable Paddle recognizer | macOS Vision locale |
|---|---|---|
| `en` *(default)* | Multilingual (`ppocrv6-rec-small`), then Korean fallback on unreadable lines | `en-US`, then `zh-Hans`, `ko-KR`, `ja-JP` on failure |
| `en-US`, `en_US` | Multilingual (no default Korean fallback) | `en-US` only |
| `zh`, `zh_cn`, `zh-cn`, `cn`, `ch` | Multilingual (`ppocrv6-rec-small`) | `zh-Hans` |
| `zh_tw`, `zh-tw`, `cht`, `chinese_cht` | Multilingual (`ppocrv6-rec-small`) | `zh-Hant` |
| `ja`, `jp`, `japan` | Multilingual (`ppocrv6-rec-small`) | `ja-JP` (set explicitly on macOS 15 to avoid Chinese recognizer) |
| `ko`, `korean` | Korean (`korean-ppocrv5-rec-mobile`) | `ko-KR` |
| `ar`, `th`, `el`, `ru`/`uk`/`be` (East Slavic/Cyrillic), `fr`/`de`/`es`/`it`/`pt` (Latin), `hi` (Devanagari), `ta`, `te` | Script-specific PP-OCRv5 mobile models (7.8–8.1 MB each) | Supported Vision locale (e.g. `fr-FR`, `de-DE`, `es-ES`, `it-IT`, `pt-BR`, `ar-SA`) |

### The default language

`ocr.lang: "en"` is designed for mixed English/CJK documents without manual switching: Paddle uses the multilingual model (Latin/Chinese/Japanese) plus automatic Korean retry for low-confidence lines; Vision tries `en-US` and falls back across `zh-Hans`, `ko-KR`, and `ja-JP`. Use `en-US` to lock strict English.

### Languages

Unsupported `ocr.lang` values return an explicit error rather than silently falling back. Both backends use sustained runs of prose to distinguish narrow column gaps from spaces between short table cells. A separate header, footer, figure or table can span the columns. When a clear horizontal gap separates it from two columns of prose, the reader can finish the left column before starting the right. Both backends normalize orientation (0°/90°/180°/270° rotated pages), group reading order across lines/columns, and preserve code/number/table-cell spacing where layout cues allow—but OCR does not guarantee exact punctuation, code indentation, or handwriting fidelity.

## The portable engine

### Models

Models download once from verified URLs (checked by exact byte size and SHA-256) into `MARKITAI_HOME/models/ocr/`:

| Role | Model | Size |
|---|---|---:|
| Text detection | `ppocrv6-det-small` | 9.9 MB |
| Line orientation (0°/180°) | `ppocr-cls-mobile-v2` (or `ppocr-lcnet-textline-ori` with `qppocr`) | 0.6–1.0 MB |
| Recognition (default / Latin / CJK) | `ppocrv6-rec-small` | 21.2 MB |
| Recognition (Korean) | `korean-ppocrv5-rec-mobile` | 13.5 MB |
| Recognition (other scripts) | PP-OCRv5 mobile (Arabic, Thai, Greek, East Slavic, Cyrillic, Latin, Devanagari, Tamil, Telugu) | 7.8–8.1 MB ea. |

### Model lifecycle and offline setup

| State | Normal `--ocr` | `markitai doctor --fix` |
|---|---|---|
| **Missing** | Downloads on demand (offline error prints URL, size, SHA-256, and manual target path; manual files must be user-private) | Pre-downloads missing models safely without clobbering concurrent files |
| **Ready** | Verifies bytes on load; reuses compiled graphs in-process | Keeps existing models |
| **Corrupt** | Refuses and recommends `doctor --fix` (never silently overwrites) | Replaces damaged managed files after verifying new size & SHA-256 |
| **Unsafe path** | Rejects symlinks/unsafe permissions before load or download | Refuses and reports path reason |

Prepare models before going offline with `markitai doctor --fix`. Never bypass an unsafe-path error.

For cross-tool OCR accuracy, CJK zero-config results, cold-start/E5RT compile timings, on-disk footprints, and Tier 1 `ocr_image_gate` reproduction, see [Images & Local OCR Benchmarks](ocr-benchmarks.md).
