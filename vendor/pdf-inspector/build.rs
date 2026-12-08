//! markitai: pack and Brotli-compress `external/bcmaps/*.bcmap` into a single
//! solid blob at build time so the ~1.14 MiB of predefined CJK CMaps shrink to
//! ~378 KiB in release binaries (and ~378 KiB even after outer `.tar.xz`/`.dmg`
//! compression), while keeping `pdf-inspector` free of `include_dir`.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let bcmaps_dir = manifest_dir.join("external").join("bcmaps");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));

    let mut files: Vec<(String, PathBuf)> = fs::read_dir(&bcmaps_dir)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", bcmaps_dir.display()))
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let name = entry.file_name().into_string().ok()?;
            if !name.ends_with(".bcmap") {
                return None;
            }
            Some((name, path))
        })
        .collect();

    // Deterministic byte-order sort for reproducible builds and binary search.
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut raw = Vec::new();
    let mut names = Vec::new();
    let mut entries: Vec<(u16, u16, u32, u32)> = Vec::with_capacity(files.len());

    for (name, path) in &files {
        println!("cargo:rerun-if-changed=external/bcmaps/{name}");
        let bytes =
            fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        let name_start = u16::try_from(names.len()).expect("bcmap names fit in u16");
        names.extend_from_slice(name.as_bytes());
        let name_end = u16::try_from(names.len()).expect("bcmap names fit in u16");
        let data_start = u32::try_from(raw.len()).expect("bcmap data fits in u32");
        raw.extend_from_slice(&bytes);
        let data_end = u32::try_from(raw.len()).expect("bcmap data fits in u32");
        entries.push((name_start, name_end, data_start, data_end));
    }

    // Quality 10 (lgwin 22) matches across 40-54 KiB CJK CMap families (~378 KiB,
    // smaller than even outer xz compression of the raw files); quality 6 keeps
    // unoptimized debug builds fast (~50 ms).
    let is_debug = env::var("PROFILE").as_deref() == Ok("debug");
    let quality: u32 = if is_debug { 6 } else { 10 };
    let lgwin: u32 = 22;

    write_compressed(&out_dir.join("bcmaps.br"), &raw, quality, lgwin);
    write_index(&out_dir.join("bcmaps_index.rs"), raw.len(), &names, &entries);
}

fn write_compressed(path: &Path, raw: &[u8], quality: u32, lgwin: u32) {
    let file = File::create(path)
        .unwrap_or_else(|err| panic!("failed to create {}: {err}", path.display()));
    let mut writer = brotli::CompressorWriter::new(BufWriter::new(file), 4096, quality, lgwin);
    writer
        .write_all(raw)
        .unwrap_or_else(|err| panic!("failed to brotli-compress bcmaps: {err}"));
    writer
        .flush()
        .unwrap_or_else(|err| panic!("failed to flush brotli bcmaps: {err}"));
}

fn write_index(path: &Path, raw_len: usize, names: &[u8], entries: &[(u16, u16, u32, u32)]) {
    let mut out = BufWriter::new(
        File::create(path)
            .unwrap_or_else(|err| panic!("failed to create {}: {err}", path.display())),
    );
    writeln!(out, "pub(super) const RAW_LEN: usize = {raw_len};").unwrap();
    write!(out, "pub(super) const NAMES: &[u8] = b\"").unwrap();
    for &b in names {
        assert!(b.is_ascii_graphic() && b != b'"' && b != b'\\');
        out.write_all(&[b]).unwrap();
    }
    writeln!(out, "\";").unwrap();
    writeln!(
        out,
        "pub(super) const ENTRIES: &[(u16, u16, u32, u32)] = &["
    )
    .unwrap();
    for &(ns, ne, ds, de) in entries {
        writeln!(out, "    ({ns}, {ne}, {ds}, {de}),").unwrap();
    }
    writeln!(out, "];").unwrap();
    out.flush().unwrap();
}
