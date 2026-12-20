// Links the same delay-initialized macOS frameworks and Linux packed relative
// relocations as `markitai-core`, and gzip-compresses `openapi.json` into
// `OUT_DIR` so the binary embeds ~25 KiB instead of ~156 KiB.
use std::{env, fs, io::Write, path::PathBuf};

#[allow(dead_code)]
#[path = "../markitai-core/build.rs"]
mod core_build;

fn compress_openapi() {
    use flate2::{Compression, write::GzEncoder};

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let source = manifest_dir.join("src/server/openapi.json");
    println!("cargo:rerun-if-changed={}", source.display());
    let raw = fs::read(&source).unwrap_or_else(|error| {
        panic!("cannot read {}: {error}", source.display());
    });
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder
        .write_all(&raw)
        .expect("gzip compression of openapi.json failed");
    let compressed = encoder
        .finish()
        .expect("gzip finish of openapi.json failed");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("openapi.json.gz"), compressed)
        .expect("cannot write compressed openapi.json.gz");
}

fn utf16_nul(text: &str) -> Vec<u8> {
    text.encode_utf16()
        .chain(std::iter::once(0))
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn pad4(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

fn encode_version_node(
    key: &str,
    text_value: bool,
    value: &[u8],
    value_len: u16,
    children: &[Vec<u8>],
) -> Vec<u8> {
    let mut out = vec![0u8; 6];
    out.extend_from_slice(&utf16_nul(key));
    pad4(&mut out);
    out.extend_from_slice(value);
    for child in children {
        pad4(&mut out);
        out.extend_from_slice(child);
    }
    let total = u16::try_from(out.len()).expect("VS_VERSION_INFO node exceeds u16");
    out[0..2].copy_from_slice(&total.to_le_bytes());
    out[2..4].copy_from_slice(&value_len.to_le_bytes());
    out[4..6].copy_from_slice(&u16::from(text_value).to_le_bytes());
    out
}

fn build_windows_version_res(version: &str, major: u16, minor: u16, patch: u16) -> Vec<u8> {
    let mut fixed = [0u8; 52];
    let file_ms = (u32::from(major) << 16) | u32::from(minor);
    let file_ls = u32::from(patch) << 16;
    fixed[0..4].copy_from_slice(&0xFEEF_04BDu32.to_le_bytes()); // dwSignature
    fixed[4..8].copy_from_slice(&0x0001_0000u32.to_le_bytes()); // dwStrucVersion
    fixed[8..12].copy_from_slice(&file_ms.to_le_bytes()); // dwFileVersionMS
    fixed[12..16].copy_from_slice(&file_ls.to_le_bytes()); // dwFileVersionLS
    fixed[16..20].copy_from_slice(&file_ms.to_le_bytes()); // dwProductVersionMS
    fixed[20..24].copy_from_slice(&file_ls.to_le_bytes()); // dwProductVersionLS
    fixed[24..28].copy_from_slice(&0x0000_003Fu32.to_le_bytes()); // dwFileFlagsMask
    fixed[32..36].copy_from_slice(&0x0004_0004u32.to_le_bytes()); // VOS_NT_WINDOWS32
    fixed[36..40].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // VFT_APP

    let entries = [
        ("CompanyName", "Ynewtime"),
        ("FileDescription", "Markitai CLI"),
        ("FileVersion", version),
        ("InternalName", "markitai.exe"),
        ("LegalCopyright", "Copyright (c) 2026 Ynewtime"),
        ("OriginalFilename", "markitai.exe"),
        ("ProductName", "Markitai"),
        ("ProductVersion", version),
    ];
    let string_nodes: Vec<Vec<u8>> = entries
        .into_iter()
        .map(|(k, v)| {
            let encoded = utf16_nul(v);
            let units = u16::try_from(encoded.len() / 2).expect("version string too long");
            encode_version_node(k, true, &encoded, units, &[])
        })
        .collect();
    let string_table = encode_version_node("040904b0", true, &[], 0, &string_nodes);
    let string_file_info = encode_version_node("StringFileInfo", true, &[], 0, &[string_table]);

    let translation = [0x09u8, 0x04, 0xB0, 0x04]; // en-US (0x0409), Unicode (0x04B0)
    let var_node = encode_version_node("Translation", false, &translation, 4, &[]);
    let var_file_info = encode_version_node("VarFileInfo", true, &[], 0, &[var_node]);

    let version_info = encode_version_node(
        "VS_VERSION_INFO",
        false,
        &fixed,
        52,
        &[string_file_info, var_file_info],
    );

    let mut res = Vec::with_capacity(64 + version_info.len() + 4);
    // 32-byte empty 32-bit .res header required by cvtres / link.exe / lld-link.
    res.extend_from_slice(&0u32.to_le_bytes()); // DataSize
    res.extend_from_slice(&32u32.to_le_bytes()); // HeaderSize
    res.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00]); // TYPE = 0
    res.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00]); // NAME = 0
    res.extend_from_slice(&[0u8; 16]); // DataVersion..Characteristics

    // RT_VERSION (16), ID 1, en-US (0x0409), MOVEABLE | PURE (0x0030).
    let data_size = u32::try_from(version_info.len()).expect("version info too large");
    res.extend_from_slice(&data_size.to_le_bytes());
    res.extend_from_slice(&32u32.to_le_bytes());
    res.extend_from_slice(&0xFFFFu16.to_le_bytes());
    res.extend_from_slice(&16u16.to_le_bytes());
    res.extend_from_slice(&0xFFFFu16.to_le_bytes());
    res.extend_from_slice(&1u16.to_le_bytes());
    res.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    res.extend_from_slice(&0x0030u16.to_le_bytes()); // MemoryFlags
    res.extend_from_slice(&0x0409u16.to_le_bytes()); // LanguageId
    res.extend_from_slice(&0u32.to_le_bytes()); // Version
    res.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    res.extend_from_slice(&version_info);
    pad4(&mut res);
    res
}

fn emit_windows_version_resource() {
    let version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION");
    let major: u16 = env::var("CARGO_PKG_VERSION_MAJOR")
        .expect("CARGO_PKG_VERSION_MAJOR")
        .parse()
        .expect("valid major version");
    let minor: u16 = env::var("CARGO_PKG_VERSION_MINOR")
        .expect("CARGO_PKG_VERSION_MINOR")
        .parse()
        .expect("valid minor version");
    let patch: u16 = env::var("CARGO_PKG_VERSION_PATCH")
        .expect("CARGO_PKG_VERSION_PATCH")
        .parse()
        .expect("valid patch version");
    let res = build_windows_version_res(&version, major, minor, patch);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let res_path = out_dir.join("markitai-version.res");
    fs::write(&res_path, res).expect("cannot write markitai-version.res");
    println!("cargo:rustc-link-arg-bin=markitai={}", res_path.display());
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../markitai-core/build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC_LINKER");
    compress_openapi();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            emit_windows_version_resource();
        }
        return;
    }
    core_build::link_executable();
}
