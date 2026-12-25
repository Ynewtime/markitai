//! Tier 1 in-repo synthetic CI gate for Images & Local OCR contracts.
//!
//! 100% synthetic, deterministic, sub-second, zero model downloads, and
//! platform-neutral (runs on macOS, Linux, and Windows). Covers:
//! - Standard 600-DPI A4 flatbed scans (`4961x7016` = 34.81 MP) decoding,
//!   preview sizing/scaling, and conversion within bounded memory budgets.
//! - Pre-allocation decompression-bomb & >64 MP header rejection across PNG,
//!   BMP, JPEG, and 16-bit RGBA `MAX_DECODED` ceilings.
//! - Multi-format raster/vector decoding (PNG w/ alpha compositing, JPEG, BMP,
//!   GIF, WebP, 1-page & 2-page TIFF, SVG).
//! - EXIF orientation matrix (`1`, `3`, `6`, `8`) dimensions and pixel rotation.
//! - Cross-platform OCR configuration & model-inventory contracts.

use base64::Engine;
use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use markitai_core::{
    ConvertOptions, convert, is_image_extension, local_ocr_available, local_ocr_models,
    ocr_lang_spelling, preview,
};
use serde_json::json;
use std::io::Cursor;
use std::time::{Duration, Instant};

fn offline_image_config(dir: &std::path::Path) -> serde_json::Value {
    json!({
        "cache": { "enabled": false },
        "history": { "record": false },
        "prompts": { "dir": dir.join("prompts") },
        "log": { "dir": null },
        "ocr": { "enabled": false },
        "screenshot": { "enabled": false },
        "llm": { "enabled": false },
        "image": {
            "compress": true,
            "max_width": 1920,
            "alt_enabled": false,
            "desc_enabled": false
        }
    })
}

/// Build a valid 1-bit grayscale PNG of exact dimensions `(width, height)` in
/// milliseconds (~10 KB for 600-DPI A4 `4961x7016`), exercising the real PNG
/// decoder and `>32 MP <= 64 MP` path with zero external fixtures.
fn make_1bit_png(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::One);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().unwrap();
        let row_bytes = (width as usize).div_ceil(8);
        let mut raw = vec![0xFFu8; row_bytes * height as usize];
        // Draw a dark border stripe near the top so the image is non-blank.
        for row in 0..height.min(16) as usize {
            raw[row * row_bytes] = 0x00;
        }
        writer.write_image_data(&raw).unwrap();
    }
    bytes
}

/// Build a valid RFC 1950/1951 zlib stream decompressing to `n` zero bytes
/// using fixed-Huffman `(length=258, distance=1)` back-references in O(n / 2064)
/// slice copies with exact Adler-32.
fn make_valid_zero_zlib(n: u64) -> Vec<u8> {
    assert!(n >= 1);
    let mut out = Vec::with_capacity(((n / 258) * 13 / 8 + 32) as usize);
    // Zlib header: CMF=0x78 (deflate, 32 KiB window), FLG=0x01.
    out.extend_from_slice(&[0x78, 0x01]);
    let mut bits: u32 = 0;
    let mut nbits: u32 = 0;
    let push = |out: &mut Vec<u8>, bits: &mut u32, nbits: &mut u32, val: u32, width: u32| {
        *bits |= val << *nbits;
        *nbits += width;
        while *nbits >= 8 {
            out.push((*bits & 0xFF) as u8);
            *bits >>= 8;
            *nbits -= 8;
        }
    };
    const LIT0: u32 = 0x0C; // fixed Huffman literal 0x00 (reversed 8-bit 00110000)
    const LEN285: u32 = 0xA3; // fixed Huffman length 258 (reversed 8-bit 11000101)
    // 8 back-to-back repeats of (LEN285, dist=0) = 104 bits = 13 bytes = 2,064 zero bytes.
    const PAT_13: [u8; 13] = [
        0xa3, 0x60, 0x14, 0x8c, 0x82, 0x51, 0x30, 0x0a, 0x46, 0xc1, 0x28, 0x18, 0x05,
    ];
    push(&mut out, &mut bits, &mut nbits, 1, 1); // BFINAL = 1
    push(&mut out, &mut bits, &mut nbits, 1, 2); // BTYPE = 01 (fixed Huffman)
    push(&mut out, &mut bits, &mut nbits, LIT0, 8);
    let mut rem = n - 1;
    if rem >= 258 {
        push(&mut out, &mut bits, &mut nbits, LEN285, 8);
        push(&mut out, &mut bits, &mut nbits, 0, 5);
        rem -= 258;
        debug_assert_eq!(nbits, 0);
        let mut big = Vec::with_capacity(256 * PAT_13.len());
        for _ in 0..256 {
            big.extend_from_slice(&PAT_13);
        }
        const BIG_ZEROS: u64 = 256 * 8 * 258;
        while rem >= BIG_ZEROS {
            out.extend_from_slice(&big);
            rem -= BIG_ZEROS;
        }
        while rem >= 8 * 258 {
            out.extend_from_slice(&PAT_13);
            rem -= 8 * 258;
        }
        while rem >= 258 {
            push(&mut out, &mut bits, &mut nbits, LEN285, 8);
            push(&mut out, &mut bits, &mut nbits, 0, 5);
            rem -= 258;
        }
    }
    while rem > 0 {
        push(&mut out, &mut bits, &mut nbits, LIT0, 8);
        rem -= 1;
    }
    push(&mut out, &mut bits, &mut nbits, 0, 7); // end-of-block (256)
    if nbits > 0 {
        out.push((bits & 0xFF) as u8);
    }
    // Adler-32 of `n` zero bytes: s1 = 1, s2 = n % 65521.
    let s1 = 1u32;
    let s2 = (n % 65_521) as u32;
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Build a complete, non-truncated PNG of exact dimensions `(width, height)`
/// and `(color, depth)` whose IDAT stream inflates to all `height` valid
/// filter-0 scanlines (not a truncated stub). Any decoder without pre-decode
/// limits would actually allocate and decode the full buffer.
fn make_valid_zero_png(
    width: u32,
    height: u32,
    color: png::ColorType,
    depth: png::BitDepth,
) -> Vec<u8> {
    let channels: u64 = match color {
        png::ColorType::Grayscale => 1,
        png::ColorType::Rgb => 3,
        png::ColorType::Indexed => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgba => 4,
    };
    let bits_per_sample: u64 = match depth {
        png::BitDepth::One => 1,
        png::BitDepth::Two => 2,
        png::BitDepth::Four => 4,
        png::BitDepth::Eight => 8,
        png::BitDepth::Sixteen => 16,
    };
    let row_bytes = (u64::from(width) * channels * bits_per_sample).div_ceil(8);
    let raw_len = u64::from(height) * (row_bytes + 1);
    let zlib = make_valid_zero_zlib(raw_len);
    let mut bytes = Vec::with_capacity(zlib.len() + 128);
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(color);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().unwrap();
        writer.write_chunk(png::chunk::IDAT, &zlib).unwrap();
        writer.finish().unwrap();
    }
    bytes
}

/// Craft a minimal PNG header with declared `(width, height)` for extreme
/// multi-gigapixel headers (`100_000 x 100_000`) whose uncompressed scanline
/// count would be impractical to materialize in a unit test.
fn make_png_header_bomb(
    width: u32,
    height: u32,
    color: png::ColorType,
    depth: png::BitDepth,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_chunk(
            png::chunk::IDAT,
            &[120, 156, 99, 96, 96, 96, 0, 0, 0, 4, 0, 1],
        )
        .unwrap();
    writer.finish().unwrap();
    bytes
}

fn make_bmp_header_bomb(width: i32, height: i32) -> Vec<u8> {
    let mut bmp = vec![0u8; 54];
    bmp[..2].copy_from_slice(b"BM");
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&width.to_le_bytes());
    bmp[22..26].copy_from_slice(&height.to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp
}

/// Build a complete, spec-compliant baseline grayscale JPEG of exact dimensions
/// `(width, height)` (`<= 65535`). Uses 1-bit Huffman codes (`0` for DC diff 0
/// and `0` for AC EOB) so every 8x8 MCU is two zero bits, producing a genuinely
/// decodable non-truncated JPEG in microseconds (~275 KiB for 9000x8000 = 72 MP).
fn make_valid_gray_jpeg(width: u16, height: u16) -> Vec<u8> {
    let mcus = usize::from(width).div_ceil(8) * usize::from(height).div_ceil(8);
    let entropy_len = (mcus * 2).div_ceil(8);
    let mut jpg = Vec::with_capacity(entropy_len + 160);
    // SOI
    jpg.extend_from_slice(&[0xFF, 0xD8]);
    // DQT (table 0, 8-bit precision, all 1s)
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpg.extend(std::iter::repeat_n(1u8, 64));
    // SOF0 (8-bit precision, 1 grayscale component)
    jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8]);
    jpg.extend_from_slice(&height.to_be_bytes());
    jpg.extend_from_slice(&width.to_be_bytes());
    jpg.extend_from_slice(&[1, 1, 0x11, 0]);
    // DHT DC table 0: 1 code of length 1 -> symbol 0x00 (code = 0)
    jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]);
    jpg.extend(std::iter::repeat_n(0u8, 15));
    jpg.push(0x00);
    // DHT AC table 0: 1 code of length 1 -> symbol 0x00 EOB (code = 0)
    jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]);
    jpg.extend(std::iter::repeat_n(0u8, 15));
    jpg.push(0x00);
    // SOS (1 component, DC=0, AC=0, spectral 0..63, approx 0)
    jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0]);
    // Entropy-coded scan: all zero bits (never contains 0xFF so no byte stuffing needed)
    jpg.resize(jpg.len() + entropy_len, 0x00);
    // EOI
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

/// Insert a minimal big-endian EXIF APP1 segment setting Orientation `tag`
/// right after the JPEG SOI marker (`FF D8`).
fn inject_jpeg_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    assert!(jpeg.starts_with(&[0xFF, 0xD8]));
    let mut app1 = Vec::new();
    app1.extend_from_slice(b"Exif\0\0");
    app1.extend_from_slice(b"MM"); // big-endian TIFF
    app1.extend_from_slice(&42u16.to_be_bytes());
    app1.extend_from_slice(&8u32.to_be_bytes()); // IFD0 offset
    app1.extend_from_slice(&1u16.to_be_bytes()); // 1 IFD entry
    app1.extend_from_slice(&0x0112u16.to_be_bytes()); // Orientation tag
    app1.extend_from_slice(&3u16.to_be_bytes()); // SHORT
    app1.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    app1.extend_from_slice(&orientation.to_be_bytes());
    app1.extend_from_slice(&0u16.to_be_bytes()); // padding
    app1.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0

    let mut out = Vec::with_capacity(jpeg.len() + app1.len() + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Build a minimal `multipart/related` `.eml` referencing `payload` via `cid:img1`,
/// exercising `images::prepare_assets` (decode, EXIF, alpha composite, resize,
/// encode, and `.markitai/assets/` emission) with zero external services.
fn make_cid_eml(filename: &str, mime: &str, payload: &[u8]) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(payload);
    format!(
        "From: sender@test.example\r\n\
         To: reader@test.example\r\n\
         Subject: Synthetic Image Gate\r\n\
         MIME-Version: 1.0\r\n\
         Content-Type: multipart/related; boundary=\"gate-boundary\"\r\n\
         \r\n\
         --gate-boundary\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         \r\n\
         <html><body><p>Synthetic image asset</p><img alt=\"Asset\" src=\"cid:img1\"></body></html>\r\n\
         --gate-boundary\r\n\
         Content-Type: {mime}; name=\"{filename}\"\r\n\
         Content-ID: <img1>\r\n\
         Content-Disposition: inline; filename=\"{filename}\"\r\n\
         Content-Transfer-Encoding: base64\r\n\
         \r\n\
         {encoded}\r\n\
         --gate-boundary--\r\n"
    )
}

#[test]
fn gate_600dpi_a4_scan_decodes_previews_and_converts_within_caps() {
    // Exact standard 600-DPI A4 flatbed scan dimensions (34.81 MP > 32 MP).
    let (w, h) = (4961u32, 7016u32);
    let bytes = make_1bit_png(w, h);

    let size = preview::image_size(&bytes).expect("600-DPI A4 scan must pass preview_size");
    assert_eq!(size.width, f64::from(w));
    assert_eq!(size.height, f64::from(h));

    let thumb = preview::image_png(&bytes, 600).expect("600-DPI A4 scan must render preview PNG");
    let thumb_img = image::load_from_memory(&thumb).unwrap();
    assert_eq!(thumb_img.width(), 600);
    assert!((845..=852).contains(&thumb_img.height()));

    let dir = tempfile::tempdir().unwrap();
    let eml_path = dir.path().join("scan_page.eml");
    std::fs::write(
        &eml_path,
        make_cid_eml("a4_600dpi.png", "image/png", &bytes),
    )
    .unwrap();
    let out_dir = dir.path().join("out");
    let converted = convert(
        eml_path.to_str().unwrap(),
        ConvertOptions {
            output_dir: Some(out_dir.clone()),
            config: Some(offline_image_config(dir.path())),
            ..Default::default()
        },
    )
    .expect("600-DPI A4 scan embedded asset must convert cleanly without exceeding pixel cap");
    assert!(
        converted.warnings.is_empty(),
        "unexpected warnings on 600-DPI A4 scan: {:?}",
        converted.warnings
    );
    assert!(
        converted.markdown.contains(".markitai/assets/"),
        "{}",
        converted.markdown
    );
    let assets_dir = out_dir.join(".markitai/assets");
    let asset = std::fs::read_dir(&assets_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .next()
        .expect("compressed image asset written");
    let saved = image::open(&asset).unwrap();
    assert!(
        saved.width() <= 1920,
        "compressed asset should respect max_width: {}x{}",
        saved.width(),
        saved.height()
    );

    // 8-bit RGB 600-DPI A4 scan (4961x7016 * 3 = 104,419,128 bytes ~ 99.58 MiB <= 256 MiB)
    // must also decode, preview, and downscale cleanly within the memory ceiling.
    let a4_rgb_bytes = make_valid_zero_png(w, h, png::ColorType::Rgb, png::BitDepth::Eight);
    let rgb_size =
        preview::image_size(&a4_rgb_bytes).expect("600-DPI A4 8-bit RGB must pass preview_size");
    assert_eq!(
        (rgb_size.width, rgb_size.height),
        (f64::from(w), f64::from(h))
    );
    let rgb_thumb =
        preview::image_png(&a4_rgb_bytes, 600).expect("600-DPI A4 8-bit RGB must render preview");
    let rgb_thumb_img = image::load_from_memory(&rgb_thumb).unwrap();
    assert_eq!(rgb_thumb_img.width(), 600);
    assert!((845..=852).contains(&rgb_thumb_img.height()));
}

#[test]
fn gate_decompression_bombs_and_over_64mp_headers_rejected_before_allocation() {
    // Sanity-check that `make_valid_zero_png` and `make_valid_gray_jpeg` emit
    // genuine, fully decodable payloads (not truncated stubs that fail for
    // unrelated reasons).
    let valid_small_rgba16 =
        make_valid_zero_png(64, 64, png::ColorType::Rgba, png::BitDepth::Sixteen);
    let small_size = preview::image_size(&valid_small_rgba16).expect("valid 64x64 RGBA16 size");
    assert_eq!((small_size.width, small_size.height), (64.0, 64.0));
    let small_png =
        preview::image_png(&valid_small_rgba16, 64).expect("valid 64x64 RGBA16 preview");
    assert_eq!(
        image::load_from_memory(&small_png).unwrap().dimensions(),
        (64, 64)
    );
    let valid_small_jpg = make_valid_gray_jpeg(64, 64);
    let jpg_small_size = preview::image_size(&valid_small_jpg).expect("valid 64x64 JPEG size");
    assert_eq!((jpg_small_size.width, jpg_small_size.height), (64.0, 64.0));
    let jpg_small_png = preview::image_png(&valid_small_jpg, 64).expect("valid 64x64 JPEG preview");
    assert_eq!(
        image::load_from_memory(&jpg_small_png)
            .unwrap()
            .dimensions(),
        (64, 64)
    );

    // 1. Over-64-MP valid PNG (9000x8000 = 72 MP), BMP (10000x8000 = 80 MP),
    // and valid JPEG (9000x8000 = 72 MP) must be rejected specifically by the
    // 64 MP pixel cap (not by EOF / corrupt stream errors).
    let png_over_64mp = make_valid_zero_png(
        9_000,
        8_000,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
    );
    let bmp_over_64mp = make_bmp_header_bomb(10_000, 8_000);
    let jpg_over_64mp = make_valid_gray_jpeg(9_000, 8_000);

    for (label, bytes) in [
        ("png-72mp", png_over_64mp.as_slice()),
        ("bmp-80mp", bmp_over_64mp.as_slice()),
        ("jpg-72mp", jpg_over_64mp.as_slice()),
    ] {
        let size_err = preview::image_size(bytes)
            .expect_err(&format!("{label}: preview::image_size must reject >64 MP"))
            .to_string();
        assert!(
            size_err.contains("64 million") && size_err.contains("pixel limit"),
            "{label}: unexpected image_size error: {size_err}"
        );
        let decode_err = preview::image_png(bytes, 400)
            .expect_err(&format!("{label}: preview::image_png must reject >64 MP"))
            .to_string();
        assert!(
            decode_err.contains("64 million") && decode_err.contains("pixel limit"),
            "{label}: unexpected image_png error: {decode_err}"
        );
    }

    // 2. 64 MP 16-bit RGBA (8000x8000 * 8 = 512,000,000 bytes ~ 488.28 MiB > 256 MiB
    // MAX_DECODED) and near-boundary 5793x5793 16-bit RGBA (268,470,792 bytes ~ 256.03 MiB
    // > 256 MiB) use complete, non-truncated IDAT payloads and must fail specifically
    // on the 256 MiB memory cap before allocating pixels, while 5792x5792 16-bit RGBA
    // (268,378,112 bytes ~ 255.95 MiB <= 256 MiB) still passes header validation.
    let png_rgba16_under_cap =
        make_valid_zero_png(5_792, 5_792, png::ColorType::Rgba, png::BitDepth::Sixteen);
    let under_cap_size = preview::image_size(&png_rgba16_under_cap)
        .expect("5792x5792 RGBA16 (255.95 MiB) must pass 256 MiB budget check");
    assert_eq!(
        (under_cap_size.width, under_cap_size.height),
        (5792.0, 5792.0)
    );

    let png_rgba16_64mp =
        make_valid_zero_png(8_000, 8_000, png::ColorType::Rgba, png::BitDepth::Sixteen);
    let png_rgba16_boundary =
        make_valid_zero_png(5_793, 5_793, png::ColorType::Rgba, png::BitDepth::Sixteen);
    for (label, bytes) in [
        ("png-64mp-rgba16", png_rgba16_64mp.as_slice()),
        ("png-boundary-rgba16", png_rgba16_boundary.as_slice()),
    ] {
        let size_err = preview::image_size(bytes)
            .expect_err(&format!(
                "{label}: preview::image_size must fail memory cap"
            ))
            .to_string();
        assert!(
            size_err.contains("256 MiB") && size_err.contains("memory limit"),
            "{label}: unexpected image_size error: {size_err}"
        );
        let decode_err = preview::image_png(bytes, 400)
            .expect_err(&format!("{label}: preview::image_png must fail memory cap"))
            .to_string();
        assert!(
            decode_err.contains("256 MiB") && decode_err.contains("memory limit"),
            "{label}: unexpected image_png error: {decode_err}"
        );
    }

    // 3. Extreme single-axis dimensions (`65_536 x 1` boundary, `64_000_000 x 1`
    // valid PNG/BMP, and `100_000 x 100_000` header) must fail cleanly on the
    // dimension cap before allocating or decompressing pixel data.
    let png_dim_boundary =
        make_valid_zero_png(65_536, 1, png::ColorType::Grayscale, png::BitDepth::Eight);
    let png_64m_strip = make_valid_zero_png(
        64_000_000,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
    );
    let bmp_64m_strip = make_bmp_header_bomb(64_000_000, 1);
    let png_huge =
        make_png_header_bomb(100_000, 100_000, png::ColorType::Rgb, png::BitDepth::Eight);
    for (label, bytes) in [
        ("png-65536-by-1", png_dim_boundary.as_slice()),
        ("png-64m-by-1", png_64m_strip.as_slice()),
        ("bmp-64m-by-1", bmp_64m_strip.as_slice()),
        ("png-10gp", png_huge.as_slice()),
    ] {
        let wall_start = Instant::now();
        let ((size_err, decode_err), cpu_elapsed) = crate::fixture_io::measure_thread_cpu(|| {
            let size_err = preview::image_size(bytes)
                .expect_err(&format!(
                    "{label}: preview::image_size must reject extreme dim"
                ))
                .to_string();
            let decode_err = preview::image_png(bytes, 400)
                .expect_err(&format!(
                    "{label}: preview::image_png must reject extreme dim"
                ))
                .to_string();
            (size_err, decode_err)
        });
        let wall_elapsed = wall_start.elapsed();
        assert!(
            size_err.contains("dimension limit") && size_err.contains("65535"),
            "{label}: unexpected image_size error: {size_err}"
        );
        assert!(
            decode_err.contains("dimension limit") && decode_err.contains("65535"),
            "{label}: unexpected image_png error: {decode_err}"
        );
        assert!(
            cpu_elapsed < Duration::from_millis(250),
            "{label}: rejection took {cpu_elapsed:?} thread CPU (wall {wall_elapsed:?}, expected <250ms CPU)"
        );
        assert!(
            wall_elapsed < Duration::from_secs(2),
            "{label}: rejection took {wall_elapsed:?} wall time (cpu {cpu_elapsed:?}, expected <2s)"
        );
    }

    // Corrupt and empty inputs fail explicitly.
    for bad in [
        b"".as_slice(),
        b"not an image",
        b"\x89PNG\r\n\x1a\ntruncated",
    ] {
        assert!(preview::image_size(bad).is_err());
        assert!(preview::image_png(bad, 200).is_err());
    }
}

#[test]
fn gate_multi_format_decode_alpha_and_multipage_tiff() {
    for ext in [
        "png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "svg", "heic", "heif", "avif",
    ] {
        assert!(is_image_extension(ext), "missing extension {ext}");
    }
    assert!(!is_image_extension("txt"));

    let dir = tempfile::tempdir().unwrap();
    let cfg = offline_image_config(dir.path());

    // 1. RGBA PNG (>= min_area 5000) with transparent + semi-transparent pixels
    // composites cleanly on white.
    let rgba = RgbaImage::from_fn(100, 80, |x, _| {
        if x < 50 {
            Rgba([0, 0, 0, 0])
        } else {
            Rgba([200, 20, 40, 128])
        }
    });
    let mut png_bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(rgba)
        .write_to(&mut png_bytes, ImageFormat::Png)
        .unwrap();
    let png_raw = png_bytes.into_inner();
    let eml_png = dir.path().join("alpha.eml");
    std::fs::write(&eml_png, make_cid_eml("alpha.png", "image/png", &png_raw)).unwrap();
    let out_png = dir.path().join("out_png");
    let res = convert(
        eml_png.to_str().unwrap(),
        ConvertOptions {
            output_dir: Some(out_png.clone()),
            config: Some(cfg.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res.warnings.is_empty(), "{:?}", res.warnings);
    assert!(
        res.markdown.contains(".markitai/assets/"),
        "{}",
        res.markdown
    );
    let saved_jpg = std::fs::read_dir(out_png.join(".markitai/assets"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let rgb = image::open(&saved_jpg).unwrap().into_rgb8();
    assert_eq!(rgb.dimensions(), (100, 80));
    // Transparent left half composited over white (allow slight JPEG tolerance).
    let left_px = rgb.get_pixel(15, 40).0;
    assert!(left_px.iter().all(|&c| c >= 250), "left={left_px:?}");

    // 2. JPEG, BMP, GIF, WebP decode and convert cleanly through preview & asset pipeline.
    let sample = DynamicImage::ImageRgb8(RgbImage::from_fn(100, 80, |x, y| {
        Rgb([(x * 2) as u8, (y * 3) as u8, 180])
    }));
    for (ext, mime, fmt) in [
        ("jpg", "image/jpeg", ImageFormat::Jpeg),
        ("bmp", "image/bmp", ImageFormat::Bmp),
        ("gif", "image/gif", ImageFormat::Gif),
        ("webp", "image/webp", ImageFormat::WebP),
    ] {
        let mut raw = Cursor::new(Vec::new());
        sample.write_to(&mut raw, fmt).unwrap();
        let raw = raw.into_inner();
        let sz = preview::image_size(&raw).unwrap();
        assert_eq!((sz.width, sz.height), (100.0, 80.0), "{ext}");
        let thumb = preview::image_png(&raw, 50).unwrap();
        let thumb_img = image::load_from_memory(&thumb).unwrap();
        assert_eq!(thumb_img.dimensions(), (50, 40), "{ext}");
        let page = dir.path().join(format!("sample_{ext}.eml"));
        std::fs::write(&page, make_cid_eml(&format!("sample.{ext}"), mime, &raw)).unwrap();
        let converted = convert(
            page.to_str().unwrap(),
            ConvertOptions {
                output_dir: Some(dir.path().join(format!("out_{ext}"))),
                config: Some(cfg.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            converted.warnings.is_empty(),
            "{ext}: {:?}",
            converted.warnings
        );
        assert!(
            converted.markdown.contains(".markitai/assets/"),
            "{ext}: {}",
            converted.markdown
        );
    }

    // 3. Multi-page TIFF preview & embedded asset preservation.
    let mut tiff_buf = Cursor::new(Vec::new());
    {
        let mut enc = tiff::encoder::TiffEncoder::new(&mut tiff_buf).unwrap();
        let p1 = vec![240u8; 80 * 80 * 3];
        let p2 = vec![120u8; 80 * 80 * 3];
        enc.write_image::<tiff::encoder::colortype::RGB8>(80, 80, &p1)
            .unwrap();
        enc.write_image::<tiff::encoder::colortype::RGB8>(80, 80, &p2)
            .unwrap();
    }
    let tiff_raw = tiff_buf.into_inner();
    let tiff_sz = preview::image_size(&tiff_raw).unwrap();
    assert_eq!((tiff_sz.width, tiff_sz.height), (80.0, 80.0));
    let tiff_png = preview::image_png(&tiff_raw, 80).unwrap();
    assert_eq!(
        image::load_from_memory(&tiff_png).unwrap().dimensions(),
        (80, 80)
    );
    let tiff_eml = dir.path().join("two_page_tiff.eml");
    std::fs::write(
        &tiff_eml,
        make_cid_eml("two_page.tiff", "image/tiff", &tiff_raw),
    )
    .unwrap();
    let tiff_out = convert(
        tiff_eml.to_str().unwrap(),
        ConvertOptions {
            output_dir: Some(dir.path().join("out_tiff")),
            config: Some(cfg.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tiff_out.warnings.is_empty(), "{:?}", tiff_out.warnings);
    assert!(tiff_out.markdown.contains(".markitai/assets/"));

    // 4. SVG embedded asset stays vector without decoding warnings.
    let svg_raw = br##"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"><rect width="120" height="80" fill="#224488"/></svg>"##;
    let svg_eml = dir.path().join("diagram.eml");
    std::fs::write(
        &svg_eml,
        make_cid_eml("diagram.svg", "image/svg+xml", svg_raw),
    )
    .unwrap();
    let svg_out = convert(
        svg_eml.to_str().unwrap(),
        ConvertOptions {
            output_dir: Some(dir.path().join("out_svg")),
            config: Some(cfg),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(svg_out.warnings.is_empty(), "{:?}", svg_out.warnings);
    assert!(svg_out.markdown.contains(".svg"), "{}", svg_out.markdown);
}

#[test]
fn gate_exif_orientations_applied_consistently() {
    // Build a 120x60 image with distinct corner colors:
    // top-left = red, top-right = green, bottom-left = blue, bottom-right = yellow.
    let base = RgbImage::from_fn(120, 60, |x, y| match (x < 60, y < 30) {
        (true, true) => Rgb([230, 20, 20]),
        (false, true) => Rgb([20, 210, 20]),
        (true, false) => Rgb([20, 20, 220]),
        (false, false) => Rgb([230, 220, 20]),
    });
    let mut raw_jpg = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(base)
        .write_to(&mut raw_jpg, ImageFormat::Jpeg)
        .unwrap();
    let raw_jpg = raw_jpg.into_inner();

    let is_red = |p: [u8; 3]| p[0] > 180 && p[1] < 80 && p[2] < 80;
    let is_yellow = |p: [u8; 3]| p[0] > 180 && p[1] > 180 && p[2] < 80;
    let is_blue = |p: [u8; 3]| p[0] < 80 && p[1] < 80 && p[2] > 180;
    let is_green = |p: [u8; 3]| p[0] < 80 && p[1] > 170 && p[2] < 80;

    // Orientation 1: normal (120x60), top-left = red.
    let o1 = inject_jpeg_exif_orientation(&raw_jpg, 1);
    let sz1 = preview::image_size(&o1).unwrap();
    assert_eq!((sz1.width, sz1.height), (120.0, 60.0));
    let im1 = image::load_from_memory(&preview::image_png(&o1, 240).unwrap())
        .unwrap()
        .into_rgb8();
    assert_eq!(im1.dimensions(), (120, 60));
    assert!(is_red(im1.get_pixel(15, 15).0));

    // Orientation 3: 180 deg (120x60), top-left becomes original bottom-right (yellow).
    let o3 = inject_jpeg_exif_orientation(&raw_jpg, 3);
    let sz3 = preview::image_size(&o3).unwrap();
    assert_eq!((sz3.width, sz3.height), (120.0, 60.0));
    let im3 = image::load_from_memory(&preview::image_png(&o3, 240).unwrap())
        .unwrap()
        .into_rgb8();
    assert_eq!(im3.dimensions(), (120, 60));
    assert!(is_yellow(im3.get_pixel(15, 15).0));

    // Orientation 6: 90 deg CW -> displayed 60x120, top-left becomes original bottom-left (blue).
    let o6 = inject_jpeg_exif_orientation(&raw_jpg, 6);
    let sz6 = preview::image_size(&o6).unwrap();
    assert_eq!((sz6.width, sz6.height), (60.0, 120.0));
    let im6 = image::load_from_memory(&preview::image_png(&o6, 240).unwrap())
        .unwrap()
        .into_rgb8();
    assert_eq!(im6.dimensions(), (60, 120));
    assert!(is_blue(im6.get_pixel(15, 15).0));

    // Orientation 8: 270 deg CW -> displayed 60x120, top-left becomes original top-right (green).
    let o8 = inject_jpeg_exif_orientation(&raw_jpg, 8);
    let sz8 = preview::image_size(&o8).unwrap();
    assert_eq!((sz8.width, sz8.height), (60.0, 120.0));
    let im8 = image::load_from_memory(&preview::image_png(&o8, 240).unwrap())
        .unwrap()
        .into_rgb8();
    assert_eq!(im8.dimensions(), (60, 120));
    assert!(is_green(im8.get_pixel(15, 15).0));
}

#[test]
fn gate_ocr_language_spelling_and_model_inventory_contract() {
    assert_eq!(ocr_lang_spelling("en").as_deref(), Some("en"));
    assert_eq!(ocr_lang_spelling("  ZH_CN ").as_deref(), Some("zh-cn"));
    assert_eq!(ocr_lang_spelling("ja_JP").as_deref(), Some("ja-jp"));
    assert_eq!(ocr_lang_spelling("ko-KR").as_deref(), Some("ko-kr"));
    for bad in [
        "",
        "  ",
        "../../en",
        "en--us",
        "-en",
        "en-",
        &"a".repeat(49),
    ] {
        assert_eq!(ocr_lang_spelling(bad), None, "{bad:?}");
    }

    assert!(local_ocr_available());
    if let Some(models) = local_ocr_models(&json!({"ocr": {"lang": "en"}})).unwrap() {
        assert_eq!(models.len(), 4, "default portable OCR uses 4 core models");
        assert!(models.iter().all(|m| !m.name.is_empty() && m.bytes > 0));
    }

    #[cfg(target_os = "macos")]
    {
        let _ = markitai_core::rosetta_translated();
    }
}
