//! Single integration test binary for `markitai-core`.
//!
//! `Cargo.toml` disables automatic test discovery (`autotests = false`) so the
//! core integration suite links once instead of once per `tests/*.rs` file.
//! `conversion.rs` is included at the crate root so its `conversion/*.rs`
//! submodules keep their existing paths and `super::*` imports; every other
//! top-level `tests/*.rs` file is declared as a module below, and
//! `every_test_file_is_a_module` fails if a new file is not registered here.

include!("conversion.rs");

mod fixture_io;
mod html_perf_stress;
mod html_structural_gate;
mod html_turndown_conformance;
mod least_busy;
mod mail_attachments;
mod mail_numbers_gate;
mod markup_structured_gate;
mod metric_routing;
mod ocr_image_gate;
mod office_structural_gate;
mod pdf_structural_gate;
mod public_fetch;
mod public_fetch_proxy;
mod publication;
mod spa_domains;

#[test]
fn every_test_file_is_a_module() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let source = include_str!("integration.rs");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        if matches!(stem, "integration" | "conversion") {
            continue;
        }
        let decl = format!("mod {stem};");
        if !source.lines().any(|line| line.trim() == decl) {
            missing.push(stem.to_owned());
        }
    }
    assert!(
        missing.is_empty(),
        "crates/markitai-core/tests/*.rs not declared in tests/integration.rs: {missing:?}"
    );
}
