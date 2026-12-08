// Links the same delay-initialized macOS frameworks and Linux packed relative
// relocations as `markitai-core`, and gzip-compresses `openapi.json` into
// `OUT_DIR` so the binary embeds ~25 KiB instead of ~156 KiB.
use std::{env, fs, io::Write, path::PathBuf, process::Command};

#[allow(dead_code)]
mod core_build {
    include!("../markitai-core/build.rs");
}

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

/// Whether this rustc links a native executable with packed relative
/// relocations (`DT_RELR`) that the C library here applies.
fn packs_relocations() -> bool {
    let (Ok(host), Ok(target)) = (env::var("HOST"), env::var("TARGET")) else {
        return false;
    };
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        return false;
    };
    if host != target {
        return false;
    }
    let source = out.join("relr_probe.rs");
    let probe = out.join("relr_probe");
    let program = r#"
static WORDS: [&str; 3] = ["packed", "relative", "relocations"];
fn main() {
    let word = WORDS[std::hint::black_box(2)];
    std::process::exit(if word == "relocations" { 0 } else { 1 });
}
"#;
    if fs::write(&source, program).is_err() {
        return false;
    }
    let mut rustc = Command::new(env::var("RUSTC").unwrap_or_else(|_| "rustc".into()));
    rustc.args([
        "--edition",
        "2021",
        "--crate-type",
        "bin",
        "--target",
        &target,
    ]);
    if let Ok(flags) = env::var("CARGO_ENCODED_RUSTFLAGS") {
        rustc.args(flags.split('\x1f').filter(|flag| !flag.is_empty()));
    }
    if let Ok(linker) = env::var("RUSTC_LINKER") {
        rustc.arg(format!("-Clinker={linker}"));
    }
    rustc
        .arg("-Clink-arg=-Wl,-z,pack-relative-relocs")
        .arg("-o")
        .arg(&probe)
        .arg(&source);
    rustc.output().is_ok_and(|output| output.status.success())
        && fs::read(&probe).is_ok_and(|image| has_relr(&image))
        && Command::new(&probe)
            .output()
            .is_ok_and(|output| output.status.success())
}

fn has_relr(image: &[u8]) -> bool {
    const PT_DYNAMIC: u32 = 2;
    const DT_RELR: u64 = 36;
    let u16_at = |at: usize| {
        image
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |at: usize| {
        image
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let u64_at = |at: usize| {
        image
            .get(at..at + 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    };
    if image.get(..6) != Some(b"\x7fELF\x02\x01") {
        return false;
    }
    let (Some(phoff), Some(phentsize), Some(phnum)) = (u64_at(0x20), u16_at(0x36), u16_at(0x38))
    else {
        return false;
    };
    (0..usize::from(phnum)).any(|index| {
        let header = phoff as usize + index * usize::from(phentsize);
        if u32_at(header) != Some(PT_DYNAMIC) {
            return false;
        }
        let (Some(offset), Some(size)) = (u64_at(header + 0x08), u64_at(header + 0x20)) else {
            return false;
        };
        (offset as usize..(offset + size) as usize)
            .step_by(16)
            .map_while(u64_at)
            .take_while(|&tag| tag != 0)
            .any(|tag| tag == DT_RELR)
    })
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../markitai-core/build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC_LINKER");
    compress_openapi();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") && packs_relocations() {
            println!("cargo:rustc-link-arg=-Wl,-z,pack-relative-relocs");
        }
        return;
    }
    core_build::delay_frameworks();
}
