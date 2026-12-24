---
website: false
---

# Validation tools

Run source gates per [development](../development.md), binding tests per [bindings](../bindings.md), and package checks per [CI](../ci.md).

| Driver | Purpose |
|---|---|
| `drivers/windows-check-round38/check-windows.sh` | Cross-target Windows `clippy`/type check on macOS (stub headers; does not link/run Windows binaries) |
| `drivers/portable-raster-r1/` | PDF renderer comparison (`compare.py`), scanned-PDF generation (`make-scanned.py`), and OCR probes (`ocr-e2e.py`) |
| `drivers/vision-hang/run.py` | macOS Vision helper hang/restart verification |

## Differential checks

```sh
python3 scripts/audit_formats.py --reference /path/to/ref --library target/release/libmarkitai_ffi.dylib --output .local/audits/formats
python3 scripts/benchmark_cli.py --reference /path/to/ref --binary target/release/markitai --output .local/benchmarks/cli.json
cargo test -p markitai-core --locked --test integration html_
```

Use `.so` on Linux and `.dll` on Windows; isolate `HOME`/`MARKITAI_HOME`, use repo fixtures/loopback mocks, and store raw evidence (including external HTML extraction corpora such as WebMainBench, WCXB, Defuddle, Readability, and AEB) under ignored `.local/`.
