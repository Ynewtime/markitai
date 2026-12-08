//! Builds libwebp's lossy encoder and `markitai_webp.c` into one static
//! library, the way libwebp's CMake build does: on x86 the SSE4.1 and AVX2
//! files are compiled for those instruction sets and chosen at run time
//! (`src/dsp/cpu.c`); NEON is part of every aarch64 target. MSVC's cl
//! enables these intrinsics without flags; clang-cl needs them as clang does.
//! Outside Windows `WEBP_USE_THREAD` is defined, as in libwebp's own builds
//! and Pillow's, so its one-time table set-up takes a pthread lock; libwebp
//! takes none on Windows, where markitai's first encode runs alone instead
//! (`markitai-core`'s `images/webp.rs`).
use std::{env, fs, path::Path, path::PathBuf};

fn sources(directory: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
        .map(|entry| entry.expect("vendored source entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "c"))
        .collect();
    files.sort();
    files
}

fn watch_files(root: &Path, directory: &str) {
    let mut stack = vec![root.join(directory)];
    let mut watched = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        {
            let path = entry.expect("vendored source entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("c" | "h")
            ) {
                watched.push(path);
            }
        }
    }
    watched.sort();
    for path in watched {
        let rel = path.strip_prefix(root).unwrap_or(&path);
        println!("cargo:rerun-if-changed={}", rel.display());
    }
}

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH");
    let x86 = matches!(arch.as_str(), "x86" | "x86_64");
    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let mut files = vec![root.join("markitai_webp.c")];
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=markitai_webp.c");
    watch_files(&root, "src");
    watch_files(&root, "sharpyuv");
    for directory in ["src/enc", "src/dsp", "src/utils", "sharpyuv"] {
        files.extend(sources(&root.join(directory)));
    }

    let build = || {
        let mut build = cc::Build::new();
        build.include(&root).define("NDEBUG", None).warnings(false);
        if !windows {
            build.define("WEBP_USE_THREAD", None);
        }
        if !build.get_compiler().is_like_msvc() {
            build.flag("-fvisibility=hidden");
            if x86 {
                build
                    .define("WEBP_HAVE_SSE41", None)
                    .define("WEBP_HAVE_AVX2", None);
            }
        }
        build
    };
    let mut main = build();
    let compiler = main.get_compiler();
    if x86 && (!compiler.is_like_msvc() || compiler.is_like_clang_cl()) {
        for (suffix, flag) in [("_sse41.c", "-msse4.1"), ("_avx2.c", "-mavx2")] {
            let (special, rest): (Vec<_>, Vec<_>) = files
                .into_iter()
                .partition(|path| path.to_string_lossy().ends_with(suffix));
            files = rest;
            for object in build().flag(flag).files(&special).compile_intermediates() {
                main.object(object);
            }
        }
    }
    main.files(&files).compile("markitai_webp");
}
