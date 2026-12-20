---
website: false
---

# Native language bindings

Python, Node.js, and Go bindings invoke `markitai-core` in process (no CLI subprocess or Python conversion runtime). All three share one request/result contract while offering idiomatic APIs and errors.

## Installation

| Language | Minimum | Build Command | Output |
|---|---|---|---|
| **Python** | CPython 3.10 (ABI3) | `pip install markitai` / `uv tool install markitai` (or `maturin build --release --locked` in `bindings/python`) | `markitai-<ver>-cp310-abi3-<plat>.whl` |
| **Node.js** | Node 18 (Node-API 8) | `npm --prefix bindings/node run build && npm pack` | `markitai-<ver>.tgz` (`markitai.node`) |
| **Go (macOS/Linux)** | Go 1.23 + cgo + C linker | `cargo build --release --locked -p markitai-ffi` | `target/release/libmarkitai_ffi.{dylib,so}` |

Six-platform PyPI wheels ship for macOS 11+ (arm64/x86_64), Linux glibc 2.28+ (x86_64/arm64), and Windows (x64/arm64), bundling `markitai`, `markitai-mcp`, and the `markitai` Python package (extras like `markitai[ocr]` are accepted no-ops). Windows Go/cgo packages are not delivered.

## Shared contract and adapter differences

All adapters exchange the core conversion envelope (`source`, `markdown`, `llm_markdown`, `metadata`, `assets`, `screenshots`, `images`, `cost_usd`, `llm_usage`, `warnings`, `skip_reason`, `duration_s`). Bindings do not run general `auto` remote reader fallbacks (`defuddle`, `jina`, `cloudflare`) or CLI batch resume state; public, non-credentialed X status login tombstones follow the `api.vxtwitter.com` fallback and opt-out rules in [Fetch Policy](fetch-policy.md#remote-readers-and-local-only-urls).

| Concern | Python | Node.js | Go |
|---|---|---|---|
| **Config helpers** | `markitai.config` typed models backed by native JSON schema/normalization | Plain `config` object | `Options.Config` map |
| **Errors** | Maps native codes to `ValueError`, `FileNotFoundError`, `IsADirectoryError`, `OSError`, `FetchError`, `NoModelConfiguredError`, `ConversionError` | `ConversionError` (with `.code`); `TypeError` for bad JS shapes | `*ConversionError` (with `.Code`); standard Go errors for JSON/ABI |
| **Defaults** | `config=None` loads user config; `{}` uses built-in defaults | Omitted/`undefined` → `{}`; `null` rejected | `nil` `*Options` uses defaults |
| **Sync / Async** | `convert()` refuses running asyncio loop (use `await aconvert()`) | `await convert()` (async libuv worker) / `convertSync()` | `Convert()` blocks goroutine (concurrency safe) |

## Python

End-user Python API usage (`convert()`, `aconvert()`, `ConversionOutput`, exceptions) is in [Python API](python-api.md). Internally, config model assignments normalize before conversion rather than on every attribute write. Run tests with isolated state: `HOME="$PWD/.local/test-user-home" MARKITAI_HOME="$PWD/.local/test-home" pytest bindings/python/tests`.

## Node.js

```javascript
const { convert, convertSync, ConversionError } = require("markitai");
const out = await convert("report.md", { config: {}, llm: false });
```

TypeScript declarations ship with the package. `MARKITAI_BUILD_PROFILE=debug|dist` overrides the Cargo profile at build time. Test with isolated `HOME`/`MARKITAI_HOME`: `npm --prefix bindings/node test`.

## Go and C ABI

Uses cgo against `bindings/c/markitai.h` (module `markitai.local/go` via local `replace`). `ConvertJSON` exposes the raw JSON envelope; optional string fields are pointers to preserve `null` vs `""`.

```go
out, err := markitai.Convert("report.md", &markitai.Options{
    Config: map[string]any{},
    LLM:    markitai.Bool(false),
})
```

Test dynamically: `cargo build --release --locked -p markitai-ffi && (cd bindings/go && go test -race ./...)`.

### Static Go package

Build with `-tags markitai_static` using target-specific `native/<goos>_<goarch>/libmarkitai_ffi.a` (`darwin_arm64` and `linux_amd64` glibc only; other OS/arch targets error). Package with `scripts/package_go_static.py`, supplying `--archive`, `--native-static-libs`, `--metadata`, and a `--build-record` JSON with keys:

- `status`: `"passed"`, `source_unchanged`: `true`
- `source_revision`: 40-char clean `HEAD` matching `--source-revision`
- `source_files`: every `git ls-files` path mapped to `{"bytes", "sha256"}`
- `archive`, `native_static_libs`, `metadata`: `{"bytes", "sha256"}` of each input

The static package links to system libraries. On macOS these include Vision, Metal, Foundation, ImageIO, CoreGraphics, CoreFoundation, Security, ObjC, iconv and the C and math libraries. Linux needs `libgcc_s`, `libm` and `libc` matching the build's glibc. On macOS, a library using Vision OCR requires `markitai-vision-reader` beside it ([local OCR](ocr.md)).
