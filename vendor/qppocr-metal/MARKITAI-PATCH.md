# Markitai's Metal execution backend

The runtime and shaders come from qppocr-metal 0.5.0 by qinwh, under the
Apache License 2.0 option (LICENSE-APACHE). UPSTREAM.json records the
published archive hash, the upstream commit and original file hashes.
Markitai builds the library on Apple Silicon with portable OCR. The models
are verified by the same reader that supplies the CPU sessions.

The following changes apply to this copy.

- Cargo.toml and src/backend/mod.rs isolate this package from the workspace
  and link Metal without the unused MetalPerformanceShaders framework.
  Markitai's executables delay framework initialization.
- src/backend/mod.rs omits test-only modules for benchmarks and kernel probes.
  The default threshold for sharing one allocation across cached plans is
  768 MiB for detection, 640 MiB for recognition, and 320 MiB for each other
  model. This threshold does not bound the peak size of the active inference
  arena.
- src/backend/session.rs gates per-plan and static-upload messages on the
  existing diagnostic switches. It uses the atomic method available at the
  project's minimum Rust version. It looks up previously uploaded weight
  regions by hash and keeps at most 256 recent shape plans for a single
  allocation. A new allocation retires the old plans. Oversized allocations
  retain only the active plan.
- src/lib.rs drops a stale development-stage description. Runtime shaders
  are unchanged. No benchmark kernels or model files are included.

The graph adaptation and CPU fallback live in
`crates/markitai-core/src/ocr/paddle/metal.rs` and `metal/graph.rs`.
When updating the planner, check scalar attention, classifier clipping
and bias broadcasting, and the Korean recognizer's channels-last view
against the CPU models.
