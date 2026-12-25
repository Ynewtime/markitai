//! Explicit first use of the macOS frameworks behind OCR, HEIF/AVIF decoding
//! and PDF rasterization.
//!
//! Re-exported from `markitai-vision` so `markitai-core` and `markitai-vision`
//! share a single per-process table of opened frameworks and Rosetta detection.

pub(crate) use markitai_vision::system_frameworks::{Framework, open, translated};
