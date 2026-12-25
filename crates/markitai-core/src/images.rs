//! Bounded image decoding and shared asset preparation.

mod fast_validate;
mod heif;
pub(crate) mod jpeg;
pub(crate) mod resize;
mod svg;
mod tiff;
pub(crate) mod webp;

pub(crate) use heif::signature as heif_signature;
pub(crate) use svg::check_extent as check_svg_extent;
pub(crate) use tiff::{check_extent as check_tiff_extent, signature as tiff_signature};

use crate::{Asset, Document, Error, Result, config, output_profiles};
#[cfg(test)]
use image::Rgb;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// The decoded-pixel limit of rendered pages, canvases, and OCR working images.
pub(crate) const MAX_PIXELS: u64 = 32_000_000;
/// The decoded-pixel limit of standalone raster inputs (accommodates standard
/// 600-DPI A4 flatbed scans at ~35 MP, US Legal at ~43 MP, and 48–50 MP camera
/// photos within `MAX_DECODED` while blocking decompression bombs before
/// allocation). Inputs above `MAX_PIXELS` are downscaled cleanly before OCR.
pub(crate) const MAX_INPUT_PIXELS: u64 = 64_000_000;
/// The maximum width or height of any single raster axis (matches JPEG and PDF
/// `u16::MAX`, comfortably covering 600-DPI A4 scans, 1200-DPI posters, and
/// tall screenshots while rejecting degenerate million-pixel-wide strips).
pub(crate) const MAX_IMAGE_DIM: u32 = 65_535;
pub(crate) const MAX_DECODED: u64 = 256 * 1024 * 1024;

pub(crate) fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODED);
    limits
}

pub(crate) fn limit_error_message(err: &image::ImageError) -> Option<&'static str> {
    match err {
        image::ImageError::Limits(limit) => match limit.kind() {
            image::error::LimitErrorKind::DimensionError => {
                Some("decoded image exceeds 65535-pixel dimension limit")
            }
            image::error::LimitErrorKind::InsufficientMemory => {
                Some("decoded image exceeds 256 MiB memory limit")
            }
            _ => None,
        },
        // `image`'s BMP decoder rejects axes > 65535 as a DecodingError before
        // `ImageDecoder::set_limits` runs.
        image::ImageError::Decoding(decoding)
            if decoding.to_string().contains("Image too large") =>
        {
            Some("decoded image exceeds 65535-pixel dimension limit")
        }
        _ => None,
    }
}

/// Enforce dimension, pixel-count, and decoded byte-size (`MAX_DECODED`) caps
/// BEFORE `DynamicImage::from_decoder` allocates the pixel buffer, and tighten
/// the decoder's remaining `max_alloc` budget via `set_limits`.
pub(crate) fn validate_decoder_budget(
    decoder: &mut impl ImageDecoder,
    limits: &mut image::Limits,
) -> std::result::Result<(u32, u32), &'static str> {
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err("decoded image has empty dimensions");
    }
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err("decoded image exceeds 65535-pixel dimension limit");
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_INPUT_PIXELS {
        return Err("decoded image exceeds 64 million pixel limit");
    }
    let bpp = u64::from(decoder.color_type().bytes_per_pixel());
    let native_bytes = pixels.checked_mul(bpp);
    let total_bytes = decoder.total_bytes();
    let decoded_bytes = match native_bytes {
        Some(native) => native.max(total_bytes),
        None => return Err("decoded image exceeds 256 MiB memory limit"),
    };
    if decoded_bytes > MAX_DECODED || limits.reserve(decoded_bytes).is_err() {
        return Err("decoded image exceeds 256 MiB memory limit");
    }
    if let Err(err) = decoder.set_limits(limits.clone()) {
        return Err(
            limit_error_message(&err).unwrap_or("decoded image exceeds 256 MiB memory limit")
        );
    }
    Ok((width, height))
}

fn map_decode_error(err: image::ImageError) -> Error {
    match limit_error_message(&err) {
        Some(msg) => error(msg),
        None => error(err),
    }
}

pub(crate) struct VisionImage {
    pub mime: &'static str,
    pub bytes: Vec<u8>,
}

/// Image extensions (without the dot) read as images.
pub const IMAGE_EXTENSIONS: &[&str] = &[
    "jpeg", "jpg", "png", "webp", "gif", "bmp", "tiff", "tif", "svg", "heic", "heif", "avif",
];

pub fn is_image_extension(extension: &str) -> bool {
    let extension = extension.trim_start_matches('.');
    IMAGE_EXTENSIONS
        .iter()
        .any(|ext| ext.eq_ignore_ascii_case(extension))
}

fn error(error: impl std::fmt::Display) -> Error {
    Error::Conversion(format!("Cannot decode or encode image: {error}"))
}

#[derive(Debug, Clone, Copy)]
enum DecodedFormat {
    Raster(ImageFormat),
    Heif(heif::Info),
}

fn decode(bytes: &[u8]) -> Result<(DynamicImage, DecodedFormat)> {
    let (mut image, format, orientation) = decode_pixels(bytes)?;
    image.apply_orientation(orientation);
    Ok((image, format))
}

fn decode_pixels(bytes: &[u8]) -> Result<(DynamicImage, DecodedFormat, Orientation)> {
    if heif::signature(bytes) {
        let decoded = heif::decode(bytes)?;
        return Ok((
            decoded.image,
            DecodedFormat::Heif(decoded.info),
            Orientation::NoTransforms,
        ));
    }
    let mut reader = ImageReader::new(ImageBytes::new(bytes)).with_guessed_format()?;
    let format = reader
        .format()
        .ok_or_else(|| error("unrecognized image format"))?;
    let mut limits = decode_limits();
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(map_decode_error)?;
    validate_decoder_budget(&mut decoder, &mut limits).map_err(error)?;
    let orientation = decoder.orientation().map_err(map_decode_error)?;
    let image = DynamicImage::from_decoder(decoder).map_err(map_decode_error)?;
    Ok((image, DecodedFormat::Raster(format), orientation))
}

/// Whether an orientation exchanges width and height.
fn turned(orientation: Orientation) -> bool {
    use image::metadata::Orientation::{Rotate90, Rotate90FlipH, Rotate270, Rotate270FlipH};
    matches!(
        orientation,
        Rotate90 | Rotate90FlipH | Rotate270 | Rotate270FlipH
    )
}

/// The image a preview shows: a TIFF's first page or a HEIF/AVIF container's
/// primary image, oriented, under the decoding limits.
pub(crate) fn decode_preview(bytes: &[u8]) -> Result<DynamicImage> {
    if tiff::signature(bytes) {
        return tiff::Pages::new(bytes)?.decode(0);
    }
    decode(bytes).map(|(image, _)| image)
}

/// The displayed size of that image. Raster headers suffice; HEIF and AVIF
/// are decoded, since their crop and rotation properties decide it.
pub(crate) fn preview_size(bytes: &[u8]) -> Result<(u32, u32)> {
    if heif::signature(bytes) {
        let image = heif::decode(bytes)?.image;
        return Ok((image.width(), image.height()));
    }
    if tiff::signature(bytes) {
        return tiff::Pages::new(bytes)?.size(0);
    }
    let mut reader = ImageReader::new(ImageBytes::new(bytes)).with_guessed_format()?;
    if reader.format().is_none() {
        return Err(error("unrecognized image format"));
    }
    let mut limits = decode_limits();
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(map_decode_error)?;
    let (width, height) = validate_decoder_budget(&mut decoder, &mut limits).map_err(error)?;
    Ok(
        if turned(decoder.orientation().map_err(map_decode_error)?) {
            (height, width)
        } else {
            (width, height)
        },
    )
}

fn dimension(cfg: &Value, key: &str, fallback: u32) -> u32 {
    cfg.pointer(key)
        .and_then(Value::as_u64)
        .unwrap_or(u64::from(fallback))
        .min(u64::from(u32::MAX)) as u32
}

fn filtered_dims(width: u32, height: u32, cfg: &Value) -> bool {
    width < dimension(cfg, "/image/filter/min_width", 50)
        || height < dimension(cfg, "/image/filter/min_height", 50)
        || u64::from(width) * u64::from(height)
            < cfg
                .pointer("/image/filter/min_area")
                .and_then(Value::as_u64)
                .unwrap_or(5000)
}

/// Target extension when `encode_with_threads` is guaranteed to succeed for an
/// already-validated image of displayed dimensions `(width, height)`. Used when
/// encoded asset bytes will not be persisted, cached, or sent to a VLM, so
/// Markdown rewrites, filtering, and warnings match 100% without dead resizing
/// or re-encoding.
fn fast_encodable_extension(
    width: u32,
    height: u32,
    color: image::ColorType,
    cfg: &Value,
    force_png: bool,
) -> Option<&'static str> {
    if width == 0 || height == 0 {
        return None;
    }
    let max_width = dimension(cfg, "/image/max_width", 1920).max(1);
    let max_height = dimension(cfg, "/image/max_height", 99999).max(1);
    let (out_w, out_h) = if !force_png && (width > max_width || height > max_height) {
        resize::fit((width, height), max_width, max_height)
    } else {
        (width, height)
    };
    if out_w == 0 || out_h == 0 {
        return None;
    }
    let format = if force_png {
        "png"
    } else {
        cfg.pointer("/image/format")
            .and_then(Value::as_str)
            .unwrap_or("jpeg")
    };
    let pixels = u64::from(out_w).checked_mul(u64::from(out_h))?;
    match format {
        "png" => {
            if matches!(color, image::ColorType::Rgb32F | image::ColorType::Rgba32F) {
                return None;
            }
            // Worst-case PNG raw scanline payload (bpp * pixels + 1 filter byte/row)
            // plus generous zlib/chunk framing margin must fit within MAX_ENCODED.
            let bpp = u64::from(color.bytes_per_pixel()).max(1);
            let raw = pixels.checked_mul(bpp)?.checked_add(u64::from(out_h))?;
            let bound = raw.checked_add(raw / 16 + 4096)?;
            (bound <= tiff::MAX_ENCODED as u64).then_some("png")
        }
        "webp" => (out_w <= 16_383 && out_h <= 16_383 && pixels <= (tiff::MAX_ENCODED as u64) / 4)
            .then_some("webp"),
        _ => (out_w <= 65_535 && out_h <= 65_535).then_some("jpg"),
    }
}

/// Whether `image` is 8-bit RGBA with every pixel fully opaque.
fn opaque_rgba(image: &DynamicImage) -> bool {
    image
        .as_rgba8()
        .is_some_and(|rgba| rgba.pixels().all(|pixel| pixel.0[3] == 255))
}

fn rgb_on_white(image: &DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let converted;
    let rgba = match image.as_rgba8() {
        Some(rgba) => rgba,
        None => {
            converted = image.to_rgba8();
            &converted
        }
    };
    let (width, height) = rgba.dimensions();
    let mut out = vec![0u8; (width as usize) * (height as usize) * 3];
    for (src, dst) in rgba
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0.iter_mut())
    {
        // The numerator is at most 255 * 255 + 127, including the
        // completely opaque and transparent cases. Keep the lanes narrow.
        let alpha = u16::from(src[3]);
        let white = 255 * (255 - alpha) + 127;
        for i in 0..3 {
            dst[i] = ((u16::from(src[i]) * alpha + white) / 255) as u8;
        }
    }
    RgbImage::from_raw(width, height, out).expect("pixels fill the buffer")
}

fn encode(
    image: &DynamicImage,
    cfg: &Value,
    force_png: bool,
) -> Result<(Vec<u8>, &'static str, &'static str)> {
    encode_with_threads(
        image,
        cfg,
        force_png,
        tiff::MAX_ENCODED,
        resize::Workers::Scoped(4),
    )
}

fn encode_limited(
    image: &DynamicImage,
    cfg: &Value,
    force_png: bool,
    limit: usize,
) -> Result<(Vec<u8>, &'static str, &'static str)> {
    encode_with_threads(image, cfg, force_png, limit, resize::Workers::Scoped(4))
}

fn encode_with_threads(
    image: &DynamicImage,
    cfg: &Value,
    force_png: bool,
    limit: usize,
    resize_threads: resize::Workers,
) -> Result<(Vec<u8>, &'static str, &'static str)> {
    let width = dimension(cfg, "/image/max_width", 1920).max(1);
    let height = dimension(cfg, "/image/max_height", 99999).max(1);
    let format = if force_png {
        "png"
    } else {
        cfg.pointer("/image/format")
            .and_then(Value::as_str)
            .unwrap_or("jpeg")
    };
    let quality = dimension(cfg, "/image/quality", 75).clamp(1, 100) as u8;
    let lossy = format != "png";
    let resized;
    let image = if !force_png && (image.width() > width || image.height() > height) {
        // JPEG has no alpha and lossy WebP leaves out an alpha channel that
        // is opaque everywhere, so such a picture is resized as the RGB it
        // becomes, on several threads and to the same bytes `image` gives.
        let (new_width, new_height) = resize::fit((image.width(), image.height()), width, height);
        let lossy = lossy && (new_width, new_height) != (image.width(), image.height());
        resized = match image {
            DynamicImage::ImageRgb8(rgb) if lossy => {
                DynamicImage::ImageRgb8(resize::lanczos3_rgb_with_threads(
                    rgb.as_raw(),
                    rgb.width(),
                    rgb.height(),
                    3,
                    new_width,
                    new_height,
                    resize_threads,
                ))
            }
            DynamicImage::ImageRgba8(rgba) if lossy && opaque_rgba(image) => {
                DynamicImage::ImageRgb8(resize::lanczos3_rgb_with_threads(
                    rgba.as_raw(),
                    rgba.width(),
                    rgba.height(),
                    4,
                    new_width,
                    new_height,
                    resize_threads,
                ))
            }
            DynamicImage::ImageRgba8(rgba) if lossy => DynamicImage::ImageRgba8(
                resize::lanczos3_packed::<4, _>(rgba, new_width, new_height, resize_threads),
            ),
            DynamicImage::ImageLuma8(gray) if lossy => DynamicImage::ImageLuma8(
                resize::lanczos3_packed::<1, _>(gray, new_width, new_height, resize_threads),
            ),
            DynamicImage::ImageLumaA8(gray) if lossy => DynamicImage::ImageLumaA8(
                resize::lanczos3_packed::<2, _>(gray, new_width, new_height, resize_threads),
            ),
            _ => image.resize(width, height, image::imageops::FilterType::Lanczos3),
        };
        &resized
    } else {
        image
    };
    let mut buffer = EncodedBuffer {
        inner: Cursor::new(Vec::new()),
        limit,
    };
    let (extension, mime) = match format {
        "png" => {
            image
                .write_to(&mut buffer, ImageFormat::Png)
                .map_err(error)?;
            ("png", "image/png")
        }
        "webp" => {
            webp::encode(image, quality, &mut buffer).map_err(error)?;
            ("webp", "image/webp")
        }
        _ => {
            let owned;
            let rgb = match image {
                DynamicImage::ImageRgb8(rgb) => rgb,
                _ => {
                    owned = rgb_on_white(image);
                    &owned
                }
            };
            jpeg::encode_rgb(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                quality,
                &mut buffer,
            )
            .map_err(error)?;
            ("jpg", "image/jpeg")
        }
    };
    Ok((buffer.inner.into_inner(), extension, mime))
}

struct EncodedBuffer {
    inner: Cursor<Vec<u8>>,
    limit: usize,
}
impl Write for EncodedBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self
            .inner
            .position()
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.limit as u64)
        {
            return Err(std::io::Error::other("Encoded image byte budget exceeded"));
        }
        self.inner.write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl Seek for EncodedBuffer {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(position)
    }
}

/// The reader every image and TIFF decode reads through: a byte slice whose
/// first bytes may be replaced by a TIFF header that points at another page's
/// directory (see `tiff::page_reader`). The decoders are generic over their
/// reader and compiled again for every reader type, so one type for all of
/// them keeps one copy of each, where a `Cursor` here beside the TIFF page
/// reader kept two (about 60 KB of code).
pub(crate) struct ImageBytes<'a> {
    bytes: &'a [u8],
    header: [u8; 16],
    header_len: usize,
    // Only for an indexed TIFF page (see tiff::palette_reader).
    palette_byte: Option<usize>,
    position: u64,
}

impl<'a> ImageBytes<'a> {
    /// The bytes as they are, read as a `Cursor` over them reads.
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            header: [0; 16],
            header_len: 0,
            palette_byte: None,
            position: 0,
        }
    }
}

impl Read for ImageBytes<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let source = self.fill_buf()?;
        let count = out.len().min(source.len());
        out[..count].copy_from_slice(&source[..count]);
        self.consume(count);
        Ok(count)
    }

    /// Copies the rest at once, as a `Cursor` does, rather than through the
    /// default's growing reads.
    fn read_to_end(&mut self, out: &mut Vec<u8>) -> std::io::Result<usize> {
        let start = out.len();
        loop {
            let source = self.fill_buf()?;
            if source.is_empty() {
                return Ok(out.len() - start);
            }
            out.extend_from_slice(source);
            let count = source.len();
            self.consume(count);
        }
    }
}

impl BufRead for ImageBytes<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        let position = usize::try_from(self.position).unwrap_or(usize::MAX);
        if position < self.header_len {
            return Ok(&self.header[position..self.header_len]);
        }
        if let Some(at) = self.palette_byte {
            if position < at {
                return Ok(&self.bytes[position..at]);
            }
            if position == at {
                return Ok(&[1]); // BlackIsZero
            }
        }
        Ok(self.bytes.get(position..).unwrap_or_default())
    }

    fn consume(&mut self, amount: usize) {
        self.position = self.position.saturating_add(amount as u64);
    }
}

impl Seek for ImageBytes<'_> {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(delta) => (self.bytes.len() as u64).checked_add_signed(delta),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
        }
        .ok_or_else(|| {
            // The messages a `Cursor` and the TIFF page reader gave.
            let message = if self.header_len == 0 {
                "invalid seek to a negative or overflowing position"
            } else {
                "invalid TIFF seek"
            };
            std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
        })?;
        self.position = position;
        Ok(position)
    }
}

fn notice(doc: &mut Document, message: &str) {
    if !doc.warnings.iter().any(|existing| existing == message) {
        doc.warnings.push(message.into());
    }
}

/// Mail downloads retain their payload/name regardless of image settings.
/// Only an actual image use needs a separate preview of an original download;
/// ordinary CID pictures still have one prepared asset. This provenance comes
/// from the mail parser, never from a Markdown string or a filename suffix.
#[cfg(test)]
pub(crate) fn prepare_mail_assets(doc: &mut Document, cfg: &Value, originals: &HashSet<String>) {
    prepare_mail_assets_with_mode(doc, cfg, originals, true);
}

pub(crate) fn prepare_mail_assets_with_mode(
    doc: &mut Document,
    cfg: &Value,
    originals: &HashSet<String>,
    retain_bytes: bool,
) {
    if doc.assets.is_empty() {
        return;
    }
    let references = output_profiles::image_references(&doc.markdown);
    let image_names: HashSet<_> = references
        .iter()
        .filter_map(|target| crate::image_enrichment::asset_name(target))
        .collect();
    if doc
        .assets
        .iter()
        .all(|asset| originals.contains(&asset.name) && !image_names.contains(&asset.name))
    {
        return;
    }
    // A prepared name always appends a dot/suffix to its input. Reserve the
    // entire fresh basename family, including names that already have more
    // than one suffix, so neither compression nor extension correction can
    // collide with an original download or another preview. Fresh basenames
    // are ASCII: reserve ASCII case aliases for portable filename allocation
    // without folding the identity used to match any original attachment.
    let mut families: HashSet<_> = doc
        .assets
        .iter()
        .map(|asset| {
            asset
                .name
                .split('.')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase()
        })
        .collect();
    let mut next = 0usize;
    let mut preview_name = |source: &str| loop {
        next += 1;
        let base = format!("mail-preview-{next}");
        if families.insert(base.clone()) {
            let extension = Path::new(source)
                .extension()
                .and_then(|value| value.to_str())
                .filter(|extension| is_image_extension(extension));
            break match extension {
                Some(extension) => format!("{base}.{}", extension.to_ascii_lowercase()),
                None => base,
            };
        }
    };
    let mut downloads = Vec::new();
    let mut previews = Vec::new();
    let mut moves = HashMap::new();
    let mut copies = HashMap::new();
    for mut asset in std::mem::take(&mut doc.assets) {
        if originals.contains(&asset.name) {
            if image_names.contains(&asset.name) {
                let name = preview_name(&asset.name);
                copies.insert(asset.name.clone(), format!(".markitai/assets/{name}"));
                previews.push(Asset {
                    name,
                    bytes: asset.bytes.clone(),
                });
            }
            downloads.push(asset);
        } else {
            let name = preview_name(&asset.name);
            moves.insert(
                format!(".markitai/assets/{}", asset.name),
                format!(".markitai/assets/{name}"),
            );
            asset.name = name;
            previews.push(asset);
        }
    }
    let mut prepared = Document {
        markdown: output_profiles::rewrite_asset_references(&doc.markdown, &moves),
        assets: previews,
        warnings: std::mem::take(&mut doc.warnings),
        ..Default::default()
    };
    let image_copies: HashMap<_, _> = references
        .into_iter()
        .filter_map(|target| {
            let name = crate::image_enrichment::asset_name(&target)?;
            let next = copies.get(&name)?;
            // This is a complete URI, not a raw filename. Keep its suffix
            // before percent decoding; an escaped '?' or '#' belongs to the path.
            let suffix = target.find(['?', '#']).map_or("", |index| &target[index..]);
            let next = format!("{next}{suffix}");
            Some((target, next))
        })
        .collect();
    prepared.markdown =
        output_profiles::rewrite_image_uri_targets(&prepared.markdown, &image_copies);
    prepare_assets_with_mode(&mut prepared, cfg, retain_bytes);
    downloads.extend(prepared.assets);
    doc.assets = downloads;
    doc.markdown = prepared.markdown;
    doc.warnings = prepared.warnings;
}

/// Prepare embedded raster assets without touching the input or fetching URLs.
/// What decoding, filtering and compressing one embedded image comes to.
struct Converted {
    heif: Option<heif::Info>,
    outcome: Outcome,
}

enum Outcome {
    Filtered,
    Encoded(Vec<u8>, &'static str),
    EncodeFailed,
    Relabeled(&'static str),
}

/// `None` when the image cannot be decoded within the native limits.
fn convert(bytes: &[u8], cfg: &Value, retain_bytes: bool) -> Option<Converted> {
    convert_with_threads(bytes, cfg, resize::Workers::Scoped(4), retain_bytes)
}

fn convert_with_threads(
    bytes: &[u8],
    cfg: &Value,
    resize_threads: resize::Workers,
    retain_bytes: bool,
) -> Option<Converted> {
    // Fast streaming validation when pixels will not be kept: avoids full-frame
    // pixel allocation, row unfiltering, IDCT, and YCbCr->RGB while verifying
    // full PNG CRC32/zlib/filter-bytes or baseline JPEG Huffman MCU entropy.
    // Falls back to `decode_pixels` on any anomaly or unsupported feature so
    // verdicts match 100%.
    if !retain_bytes
        && let Some(validated) = fast_validate::validate_raster_fast(bytes)
        && validated.width <= MAX_IMAGE_DIM
        && validated.height <= MAX_IMAGE_DIM
    {
        let (width, height) = if turned(validated.orientation) {
            (validated.height, validated.width)
        } else {
            (validated.width, validated.height)
        };
        if filtered_dims(width, height, cfg) {
            return Some(Converted {
                heif: None,
                outcome: Outcome::Filtered,
            });
        }
        let compress = config::enabled(cfg, "/image/compress");
        if !compress {
            return Some(Converted {
                heif: None,
                outcome: Outcome::Relabeled(validated.format.extensions_str()[0]),
            });
        }
        if let Some(ext) = fast_encodable_extension(width, height, validated.color, cfg, false) {
            return Some(Converted {
                heif: None,
                outcome: Outcome::Encoded(Vec::new(), ext),
            });
        }
    }
    // A well-formed header and chunk/marker framing do not guarantee a
    // decodable pixel stream. Keep the same verdict for every destination.
    let (mut image, format, orientation) = decode_pixels(bytes).ok()?;
    let (width, height) = if turned(orientation) {
        (image.height(), image.width())
    } else {
        (image.width(), image.height())
    };
    let (heif, raster) = match format {
        DecodedFormat::Heif(info) => (Some(info), None),
        DecodedFormat::Raster(format) => (None, Some(format)),
    };
    if filtered_dims(width, height, cfg) {
        return Some(Converted {
            heif,
            outcome: Outcome::Filtered,
        });
    }
    let compress = config::enabled(cfg, "/image/compress");
    let outcome = match raster {
        Some(format) if !compress => Outcome::Relabeled(format.extensions_str()[0]),
        _ => {
            // Skip rotation, resizing and encoding if only the resulting
            // Markdown target will be used. Unusual sizes still try the encoder.
            if !retain_bytes
                && let Some(ext) =
                    fast_encodable_extension(width, height, image.color(), cfg, !compress)
            {
                Outcome::Encoded(Vec::new(), ext)
            } else {
                image.apply_orientation(orientation);
                match encode_with_threads(&image, cfg, !compress, tiff::MAX_ENCODED, resize_threads)
                {
                    Ok((bytes, extension, _)) => {
                        Outcome::Encoded(if retain_bytes { bytes } else { Vec::new() }, extension)
                    }
                    Err(_) => Outcome::EncodeFailed,
                }
            }
        }
    };
    Some(Converted { heif, outcome })
}

/// Images decoded at once: each holds its decoded pixels (up to
/// `MAX_DECODED`) while it is converted. Image conversion and the
/// resampling of individual rows share this budget.
const CONVERT_THREADS: usize = 8;

#[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
fn shared_image_pool() -> Option<std::sync::Arc<rayon::ThreadPool>> {
    static POOL: std::sync::OnceLock<Option<std::sync::Arc<rayon::ThreadPool>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let budget = crate::available_parallelism().min(CONVERT_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(budget)
            .build()
            .ok()
            .map(std::sync::Arc::new)
    })
    .clone()
}

/// Fast non-cryptographic fingerprint for in-memory asset deduplication.
/// Always paired with exact `&[u8]` equality on hash bucket hits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AssetFingerprint {
    len: usize,
    crc32: u32,
}

impl AssetFingerprint {
    #[inline]
    fn of(bytes: &[u8]) -> Self {
        Self {
            len: bytes.len(),
            crc32: crc32fast::hash(bytes),
        }
    }
}

/// Inspect each payload once. An absent result needs a decode, while a
/// completed but invalid raster follows the normal warning and fallback path.
enum Embedded {
    Unchanged,
    Tiff,
    Raster,
    Decoded(Option<Converted>),
}

impl Embedded {
    fn inspect(asset: &Asset, deduplicate: bool) -> (Self, Option<AssetFingerprint>) {
        let bytes = &asset.bytes;
        let raster = image::guess_format(bytes).is_ok() || heif::signature(bytes);
        if !raster
            && !Path::new(&asset.name)
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(is_image_extension)
        {
            return (Self::Unchanged, None);
        }
        let kind = if tiff::signature(bytes) {
            Self::Tiff
        } else if !raster && svg::is_svg(bytes) {
            Self::Unchanged
        } else {
            Self::Raster
        };
        (kind, deduplicate.then(|| AssetFingerprint::of(bytes)))
    }
}

/// Per-fingerprint deduplication bucket. Uses a tiny inline `Vec` for the
/// normal non-colliding case and promotes to a randomized full-content keyed
/// map once a `(len, crc32)` bucket exceeds `PROMOTE_THRESHOLD`, preventing
/// quadratic comparison DoS on crafted CRC32 collisions while always verifying
/// exact `&[u8]` equality.
enum DedupBucket<V> {
    Small(Vec<V>),
    Hashed {
        state: std::collections::hash_map::RandomState,
        map: HashMap<u64, Vec<V>>,
    },
}

const DEDUP_PROMOTE_THRESHOLD: usize = 4;

impl<V> Default for DedupBucket<V> {
    fn default() -> Self {
        Self::Small(Vec::new())
    }
}

impl<V> DedupBucket<V> {
    fn find<'a, 'b, F>(&'a self, bytes: &[u8], resolve: F) -> Option<&'a V>
    where
        F: Fn(&V) -> &'b [u8],
    {
        use std::hash::BuildHasher;
        match self {
            Self::Small(items) => items.iter().find(|item| resolve(item) == bytes),
            Self::Hashed { state, map } => {
                let h = state.hash_one(bytes);
                map.get(&h)?.iter().find(|item| resolve(item) == bytes)
            }
        }
    }

    fn insert<'b, F>(&mut self, bytes: &[u8], value: V, resolve: F)
    where
        F: Fn(&V) -> &'b [u8],
    {
        use std::hash::BuildHasher;
        match self {
            Self::Small(items) => {
                if items.len() < DEDUP_PROMOTE_THRESHOLD {
                    items.push(value);
                    return;
                }
                let state = std::collections::hash_map::RandomState::new();
                let mut map: HashMap<u64, Vec<V>> = HashMap::with_capacity(items.len() + 1);
                for existing in items.drain(..) {
                    let h = state.hash_one(resolve(&existing));
                    map.entry(h).or_default().push(existing);
                }
                let h = state.hash_one(bytes);
                map.entry(h).or_default().push(value);
                *self = Self::Hashed { state, map };
            }
            Self::Hashed { state, map } => {
                let h = state.hash_one(bytes);
                map.entry(h).or_default().push(value);
            }
        }
    }
}

/// Prepare only the first occurrence of each raster in parallel. Keep one
/// slot per asset so resolution and notices still follow document order.
fn convert_ahead(
    assets: &[Asset],
    plans: &mut [(Embedded, Option<AssetFingerprint>)],
    cfg: &Value,
    retain_bytes: bool,
) {
    let mut seen: HashMap<AssetFingerprint, DedupBucket<usize>> = HashMap::new();
    let mut todo: Vec<_> = assets
        .iter()
        .enumerate()
        .zip(plans)
        .filter_map(|((idx, asset), (kind, fp))| {
            if !matches!(kind, Embedded::Raster) {
                return None;
            }
            if let Some(fp) = *fp {
                let bucket = seen.entry(fp).or_default();
                if bucket
                    .find(&asset.bytes, |&prev| &assets[prev].bytes)
                    .is_some()
                {
                    return None;
                }
                bucket.insert(&asset.bytes, idx, |&prev| &assets[prev].bytes);
            }
            Some((&asset.bytes, kind))
        })
        .collect();
    let budget = crate::available_parallelism().min(CONVERT_THREADS);
    let workers = budget.min(todo.len());
    if workers < 2 {
        return;
    }
    if todo.len() > workers {
        // Workers pop the largest images first.
        todo.sort_unstable_by_key(|(bytes, _)| bytes.len());
    }
    let pending = std::sync::Mutex::new(todo);
    let work = |resize_threads: resize::Workers| loop {
        let next = pending.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let Some((bytes, slot)) = next else { break };
        *slot = Embedded::Decoded(convert_with_threads(
            bytes,
            cfg,
            resize_threads.clone(),
            retain_bytes,
        ));
    };
    // Keep the number of live decoded images bounded even when a resize
    // yields its thread. Workers that run out of images can pick up bands
    // of a larger image instead. Never borrow the global Rayon pool.
    let fallback = || {
        let limit = (budget / workers).clamp(1, 4);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| work(resize::Workers::Scoped(limit)));
            }
        });
    };
    #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
    if let Some(pool) = shared_image_pool() {
        let resize_mode = if retain_bytes && config::enabled(cfg, "/image/compress") {
            resize::Workers::Pool(pool.clone())
        } else {
            resize::Workers::Scoped(1)
        };
        pool.scope(|scope| {
            for _ in 0..workers {
                let resize_mode = resize_mode.clone();
                scope.spawn(move |_| work(resize_mode));
            }
        });
    } else {
        fallback();
    }
    #[cfg(all(target_os = "macos", not(feature = "portable-ocr")))]
    fallback();
}

/// `emf` or `wmf` when `bytes` are a Windows metafile: an Enhanced Metafile
/// (`EMR_HEADER` with the " EMF" signature), or a Windows Metafile (placeable,
/// or a standard header).
pub(crate) fn metafile(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 44 && bytes[..4] == [1, 0, 0, 0] && &bytes[40..44] == b" EMF" {
        return Some("emf");
    }
    let placeable = bytes.starts_with(&[0xD7, 0xCD, 0xC6, 0x9A]);
    let standard = bytes.len() >= 18
        && matches!(bytes[..2], [1, 0] | [2, 0])
        && bytes[2..4] == [9, 0]
        && matches!(bytes[4..6], [0, 1] | [0, 3]);
    (placeable || standard).then_some("wmf")
}

/// A PNG LibreOffice drew of a metafile is its whole page, the picture small
/// on it: cropped to what is drawn (anything not white), with a margin. The
/// PNG as it is when nothing is drawn, when it is all picture, or when it
/// cannot be read.
fn trim_page(png: Vec<u8>) -> Vec<u8> {
    const MARGIN: u32 = 12;
    let Ok(image) = image::load_from_memory_with_format(&png, ImageFormat::Png) else {
        return png;
    };
    let rgba = image.to_rgba8();
    let drawn = |pixel: &image::Rgba<u8>| pixel.0[3] > 8 && pixel.0[..3].iter().any(|c| *c < 246);
    let (width, height) = rgba.dimensions();
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    for (x, y, pixel) in rgba.enumerate_pixels() {
        if drawn(pixel) {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
    }
    if left > right || top > bottom {
        return png;
    }
    let left = left.saturating_sub(MARGIN);
    let top = top.saturating_sub(MARGIN);
    let right = (right + MARGIN).min(width - 1);
    let bottom = (bottom + MARGIN).min(height - 1);
    let (cropped_width, cropped_height) = (right - left + 1, bottom - top + 1);
    if u64::from(cropped_width) * u64::from(cropped_height) * 100
        >= u64::from(width) * u64::from(height) * 95
    {
        return png;
    }
    let cropped = image.crop_imm(left, top, cropped_width, cropped_height);
    let mut bytes = Vec::new();
    match cropped.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png) {
        Ok(()) => bytes,
        Err(_) => png,
    }
}

/// Metafile pictures converted in one document at most: each is a LibreOffice
/// process of its own.
const MAX_METAFILES: usize = 20;

/// Build the output asset filename for an encoded or relabeled image.
/// Generated PDF asset names (`pdf-image-<id>-<gen>.<ext>`,
/// `pdf-chart-<page>-<idx>.<ext>`) carry unique numeric IDs, so replace their
/// source extension instead of producing double extensions like `.jpg.jpg`.
fn prepared_asset_name(name: &str, suffix: &str) -> String {
    if (name.starts_with("pdf-image-") || name.starts_with("pdf-chart-"))
        && let Some((stem, ext)) = name.rsplit_once('.')
        && matches!(
            ext.to_ascii_lowercase().as_str(),
            "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff"
        )
    {
        return format!("{stem}.{suffix}");
    }
    format!("{name}.{suffix}")
}

#[cfg(test)]
pub(crate) fn prepare_assets(doc: &mut Document, cfg: &Value) {
    prepare_assets_with_mode(doc, cfg, true);
}

pub(crate) fn prepare_assets_with_mode(doc: &mut Document, cfg: &Value, retain_bytes: bool) {
    if doc.assets.is_empty() {
        return;
    }
    let mut prepared: Vec<Asset> =
        Vec::with_capacity(if retain_bytes { doc.assets.len() } else { 0 });
    // Map each fingerprint to `(bytes_source, target_path)` for exact
    // byte-slice equality deduplication without cryptographic SHA-256 or
    // unnecessary buffer clones. When an asset's bytes are moved into
    // `prepared`, `DedupSource::Prepared(slot)` references them in place.
    #[derive(Clone, Copy)]
    enum DedupSource {
        Original(usize),
        Prepared(usize),
    }
    let mut seen: HashMap<AssetFingerprint, DedupBucket<(DedupSource, String)>> = HashMap::new();
    let mut replacements = HashMap::with_capacity(doc.assets.len());
    let mut assets = std::mem::take(&mut doc.assets);
    let deduplicate = config::enabled(cfg, "/image/filter/deduplicate");
    let mut plans: Vec<_> = assets
        .iter()
        .map(|a| Embedded::inspect(a, deduplicate))
        .collect();
    if plans.len() > 1 {
        convert_ahead(&assets, &mut plans, cfg, retain_bytes);
    }
    let mut metafiles = 0;
    let mut libreoffice_available: Option<bool> = None;
    for (idx, (mut kind, mut fp)) in plans.into_iter().enumerate() {
        let from = format!(".markitai/assets/{}", assets[idx].name);
        // A Windows metafile (a Word chart) is drawn as a PNG by LibreOffice,
        // when it is installed, so that it can be analysed like any picture.
        // Without it the file is kept as it was, with no notice.
        if let Some(format) = metafile(&assets[idx].bytes)
            && metafiles < MAX_METAFILES
            && *libreoffice_available.get_or_insert_with(crate::office_render::available)
        {
            metafiles += 1;
            match crate::office_render::metafile_png(&assets[idx].bytes, format) {
                Ok(Some(png)) => {
                    let converted_asset = Asset {
                        name: format!("{}.png", assets[idx].name),
                        bytes: trim_page(png),
                    };
                    (kind, fp) = Embedded::inspect(&converted_asset, deduplicate);
                    assets[idx] = converted_asset;
                }
                Ok(None) => {}
                Err(_) => notice(
                    doc,
                    "A Windows metafile picture could not be converted to PNG by LibreOffice; it was kept as a file and not analysed.",
                ),
            }
        }
        if let Some(fp_val) = fp
            && let Some(bucket) = seen.get(&fp_val)
            && let Some((_, target)) = bucket.find(&assets[idx].bytes, |(src, _)| match *src {
                DedupSource::Original(prev) => &assets[prev].bytes,
                DedupSource::Prepared(slot) => &prepared[slot].bytes,
            })
        {
            replacements.entry(from).or_insert_with(|| target.clone());
            continue;
        }
        // Compression applies to page previews, never the TIFF document itself.
        if matches!(kind, Embedded::Tiff) {
            match tiff::multiple(&assets[idx].bytes) {
                Ok(false) => kind = Embedded::Raster,
                Ok(true) => {}
                Err(_) => notice(
                    doc,
                    "A TIFF asset could not be decoded; it was preserved unchanged and was not filtered or compressed.",
                ),
            }
        }
        let converted = match kind {
            Embedded::Decoded(value) => value,
            Embedded::Raster => convert(&assets[idx].bytes, cfg, retain_bytes),
            Embedded::Unchanged | Embedded::Tiff => {
                replacements.entry(from.clone()).or_insert(from.clone());
                let prepared_slot = prepared.len();
                let dedup_src = if retain_bytes {
                    prepared.push(Asset {
                        name: std::mem::take(&mut assets[idx].name),
                        bytes: std::mem::take(&mut assets[idx].bytes),
                    });
                    DedupSource::Prepared(prepared_slot)
                } else {
                    prepared.push(Asset {
                        name: std::mem::take(&mut assets[idx].name),
                        bytes: Vec::new(),
                    });
                    DedupSource::Original(idx)
                };
                if let Some(fp_val) = fp {
                    let key_bytes = match dedup_src {
                        DedupSource::Original(prev) => assets[prev].bytes.as_slice(),
                        DedupSource::Prepared(slot) => prepared[slot].bytes.as_slice(),
                    };
                    seen.entry(fp_val).or_default().insert(
                        key_bytes,
                        (dedup_src, from),
                        |(src, _)| match *src {
                            DedupSource::Original(prev) => &assets[prev].bytes,
                            DedupSource::Prepared(slot) => &prepared[slot].bytes,
                        },
                    );
                }
                continue;
            }
        };
        let Some(Converted { heif, outcome }) = converted else {
            notice(
                doc,
                "An embedded image could not be decoded within native limits; its original asset was retained without filtering or compression.",
            );
            replacements.entry(from.clone()).or_insert(from);
            // Failed decodes are never deduplicated, so move bytes without cloning.
            prepared.push(Asset {
                name: std::mem::take(&mut assets[idx].name),
                bytes: std::mem::take(&mut assets[idx].bytes),
            });
            continue;
        };
        if let Some(info) = heif {
            primary_notice(doc, info);
        }
        let (asset, moved_original) = match outcome {
            Outcome::Filtered => {
                replacements.entry(from).or_default();
                continue;
            }
            Outcome::Encoded(bytes, extension) => (
                Asset {
                    name: prepared_asset_name(&assets[idx].name, extension),
                    bytes,
                },
                false,
            ),
            Outcome::EncodeFailed => {
                notice(
                    doc,
                    "An embedded image could not be encoded; its original asset was retained.",
                );
                (
                    Asset {
                        name: std::mem::take(&mut assets[idx].name),
                        bytes: std::mem::take(&mut assets[idx].bytes),
                    },
                    true,
                )
            }
            // Correct mislabeled embedded payloads even when preserving their bytes.
            Outcome::Relabeled(suffix) => (
                Asset {
                    name: prepared_asset_name(&assets[idx].name, suffix),
                    bytes: if retain_bytes {
                        std::mem::take(&mut assets[idx].bytes)
                    } else {
                        Vec::new()
                    },
                },
                retain_bytes,
            ),
        };
        let target = format!(".markitai/assets/{}", asset.name);
        replacements.entry(from).or_insert_with(|| target.clone());
        let prepared_slot = prepared.len();
        prepared.push(asset);
        if let Some(fp_val) = fp {
            let dedup_src = if moved_original {
                DedupSource::Prepared(prepared_slot)
            } else {
                DedupSource::Original(idx)
            };
            let key_bytes = match dedup_src {
                DedupSource::Original(prev) => assets[prev].bytes.as_slice(),
                DedupSource::Prepared(slot) => prepared[slot].bytes.as_slice(),
            };
            seen.entry(fp_val)
                .or_default()
                .insert(key_bytes, (dedup_src, target), |(src, _)| match *src {
                    DedupSource::Original(prev) => &assets[prev].bytes,
                    DedupSource::Prepared(slot) => &prepared[slot].bytes,
                });
        }
    }
    // Every key refers to the original document. A prepared name may also be
    // another input name, so applying replacements one by one would cascade.
    // Ambiguous duplicate source names retain the first asset's decision, even
    // when it keeps its original name or is filtered out.
    if replacements.iter().any(|(before, after)| before != after) {
        doc.markdown = output_profiles::rewrite_asset_references(&doc.markdown, &replacements);
    }
    doc.assets = prepared;
}

/// Compute target dimensions fitting `(width, height)` inside `max_pixels` in
/// O(1) without iterative decrement loops, even for degenerate aspect ratios.
pub(crate) fn fit_dims_within_max_pixels(width: u32, height: u32, max_pixels: u64) -> (u32, u32) {
    let pixels = u64::from(width) * u64::from(height);
    if pixels <= max_pixels || width == 0 || height == 0 || max_pixels == 0 {
        return (width, height);
    }
    let scale = (max_pixels as f64 / pixels as f64).sqrt();
    let mut new_width = ((f64::from(width) * scale).floor() as u32).max(1);
    let mut new_height = ((f64::from(height) * scale).floor() as u32).max(1);
    if u64::from(new_width) * u64::from(new_height) > max_pixels {
        if new_width >= new_height {
            new_width = (max_pixels / u64::from(new_height)).clamp(1, u64::from(new_width)) as u32;
        } else {
            new_height = (max_pixels / u64::from(new_width)).clamp(1, u64::from(new_height)) as u32;
        }
    }
    (new_width, new_height)
}

/// Scale `rgb` down proportionally if it exceeds `MAX_PIXELS` (matching PDF
/// `fitting_dpi`), so inputs up to `MAX_INPUT_PIXELS` (e.g. 600-DPI A4 scans)
/// stay within the 32 MP OCR working budget without losing legibility.
pub(crate) fn fit_within_max_pixels(rgb: RgbImage) -> RgbImage {
    let (width, height) = rgb.dimensions();
    let (new_width, new_height) = fit_dims_within_max_pixels(width, height, MAX_PIXELS);
    if (new_width, new_height) == (width, height) {
        return rgb;
    }
    #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
    {
        resize::triangle_rgb(&rgb, new_width, new_height, shared_image_pool())
    }
    #[cfg(all(target_os = "macos", not(feature = "portable-ocr")))]
    {
        resize::triangle_rgb_with_threads(&rgb, new_width, new_height, resize::Workers::Scoped(4))
    }
}

#[cfg(test)]
pub(crate) fn extract(
    path: &Path,
    cfg: &Value,
    local_ocr: bool,
) -> Result<(Document, Vec<VisionImage>)> {
    extract_with_mode(path, cfg, local_ocr, true)
}

pub(crate) fn extract_with_mode(
    path: &Path,
    cfg: &Value,
    local_ocr: bool,
    retain_bytes: bool,
) -> Result<(Document, Vec<VisionImage>)> {
    // The shared input policy bounds ordinary files. A growing input cannot
    // bypass that ceiling while being read.
    let bytes = crate::platform::read_limited(std::fs::File::open(path)?, 500 * 1024 * 1024)?
        .ok_or_else(|| error("image input exceeds 500 MiB"))?;
    if tiff::signature(&bytes) && tiff::multiple(&bytes)? {
        return extract_tiff(path, bytes, cfg, local_ocr);
    }
    if heif::signature(&bytes) {
        return extract_heif(path, &bytes, cfg, local_ocr, retain_bytes);
    }
    let (mut doc, pixels, labels) = if vector(&bytes, path) {
        let mut doc = image_document(path, "image.svg", bytes);
        doc.metadata.insert("format".into(), "SVG".into());
        let source = &doc.assets[0].bytes;
        if !local_ocr {
            let image = svg_vision(source, cfg)?;
            return Ok((doc, vec![image]));
        }
        // The linked asset is the SVG itself. Render once at the OCR
        // scale, without encoding a separate, unused vision-model PNG.
        let (pixels, labels) = svg::render_for_ocr(source)?;
        (doc, pixels, labels)
    } else if local_ocr && !retain_bytes {
        // When assets will not be written or enriched, local OCR only needs
        // the decoded pixels and the resulting asset filename; skip dead
        // Lanczos3 resizing and JPEG/PNG re-encoding.
        let (pixels, format) = if tiff::signature(&bytes) {
            (
                tiff::Pages::new(&bytes)?.decode(0)?,
                DecodedFormat::Raster(ImageFormat::Tiff),
            )
        } else {
            decode(&bytes)?
        };
        if !tiff::signature(&bytes) {
            crate::ocr::check_input_size(&bytes)?;
        }
        let preserve = !config::enabled(cfg, "/image/compress");
        let ext = if preserve
            && matches!(
                format,
                DecodedFormat::Raster(
                    ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif
                )
            ) {
            match format {
                DecodedFormat::Raster(ImageFormat::Jpeg) => "jpg",
                DecodedFormat::Raster(ImageFormat::WebP) => "webp",
                DecodedFormat::Raster(ImageFormat::Gif) => "gif",
                _ => "png",
            }
        } else if let Some(ext) = fast_encodable_extension(
            pixels.width(),
            pixels.height(),
            pixels.color(),
            cfg,
            preserve,
        ) {
            ext
        } else {
            let (_, _, mime) = encode(&pixels, cfg, preserve)?;
            mime_extension(mime)
        };
        let name = format!("image.{ext}");
        (image_document(path, &name, Vec::new()), pixels, Vec::new())
    } else {
        let (image, pixels) = raster_vision(&bytes, cfg)?;
        let name = format!("image.{}", mime_extension(image.mime));
        if !local_ocr {
            return Ok((
                image_document(path, &name, image.bytes.clone()),
                vec![image],
            ));
        }
        // Ordinary raster OCR has a separate input limit. Use the
        // upright original, never the compressed asset.
        if !tiff::signature(&bytes) {
            crate::ocr::check_input_size(&bytes)?;
        }
        (image_document(path, &name, image.bytes), pixels, Vec::new())
    };
    let rgb = match pixels {
        DynamicImage::ImageRgb8(rgb) => rgb,
        other => rgb_on_white(&other),
    };
    let rgb = fit_within_max_pixels(rgb);
    let recognized = crate::ocr::recognize_labeled(rgb, cfg, &labels)?;
    if recognized.text.trim().is_empty() {
        // An image with text that could not be read has its own warning.
        if !recognized.unread {
            doc.warnings.push(no_text_warning(cfg));
        }
    } else {
        doc.markdown.push('\n');
        doc.markdown.push_str(&recognized.text);
        if !doc.markdown.ends_with('\n') {
            doc.markdown.push('\n');
        }
    }
    if recognized.unread {
        doc.warnings.push(crate::ocr::unread_warning("this image"));
    }
    if recognized.capped {
        doc.warnings.push(crate::ocr::capped_warning("this image"));
    }
    ocr_metadata(&mut doc, cfg);
    Ok((doc, Vec::new()))
}

/// Prepare every document page for one image-analysis request. Animated image
/// formats retain their existing first-frame policy when transcoding.
pub(crate) fn prepare_vision(bytes: &[u8], name: &str, cfg: &Value) -> Result<Vec<VisionImage>> {
    Ok(prepare_vision_unlimited(bytes, name, cfg)?
        .into_iter()
        .map(|image| within_vision_limit(image, name))
        .collect())
}

/// The largest picture sent to a model, as Python markitai limits it:
/// providers refuse one above about 5 MB once base64-encoded (Anthropic's
/// limit), and `image.compress: false` sends originals.
const VISION_MAX_BYTES: usize = 3_670_016;
const VISION_MAX_SIDE: u32 = 2048;
const VISION_MIN_SIDE: u32 = 512;

/// `image` itself when it is within [`VISION_MAX_BYTES`]; else a smaller
/// copy: at most 2,048 pixels on its longer side, as PNG when it has
/// transparency and JPEG otherwise, the JPEG quality lowered from 85 to 55
/// and then the size by a quarter at a time down to 512 pixels. The smallest
/// copy is sent with a warning when even that is too large.
fn within_vision_limit(image: VisionImage, name: &str) -> VisionImage {
    if image.bytes.len() <= VISION_MAX_BYTES {
        return image;
    }
    let Ok(decoded) = image::load_from_memory(&image.bytes) else {
        return image;
    };
    let alpha = decoded.color().has_alpha() && !opaque_rgba(&decoded.to_rgba8().into());
    let longest = decoded.width().max(decoded.height());
    let mut side = longest.min(VISION_MAX_SIDE);
    let mut quality = 85u8;
    loop {
        let scaled = if longest > side {
            decoded.resize(side, side, image::imageops::FilterType::Triangle)
        } else {
            decoded.clone()
        };
        let mut bytes = Vec::new();
        let encoded = if alpha {
            scaled
                .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
                .is_ok()
        } else {
            let rgb = scaled.to_rgb8();
            jpeg::encode_rgb(rgb.as_raw(), rgb.width(), rgb.height(), quality, &mut bytes).is_ok()
        };
        if !encoded {
            return image;
        }
        let mime = if alpha { "image/png" } else { "image/jpeg" };
        if bytes.len() <= VISION_MAX_BYTES {
            return VisionImage { mime, bytes };
        }
        if !alpha && quality > 55 {
            quality -= 15;
            continue;
        }
        if side <= VISION_MIN_SIDE {
            crate::llm::note_document_warning(format!(
                "Picture {name} could not be made smaller than {:.1} MB even at {side} pixels; it was sent at {:.1} MB",
                VISION_MAX_BYTES as f64 / 1_048_576.0,
                bytes.len() as f64 / 1_048_576.0
            ));
            return VisionImage { mime, bytes };
        }
        side = (side * 3 / 4).max(VISION_MIN_SIDE);
    }
}

fn prepare_vision_unlimited(bytes: &[u8], name: &str, cfg: &Value) -> Result<Vec<VisionImage>> {
    if tiff::signature(bytes) {
        let pages = tiff::Pages::new(bytes)?;
        pages.check_vision_limit(cfg)?;
        if pages.len() > 1 {
            let mut images = Vec::with_capacity(pages.len());
            let mut remaining = tiff::MAX_ENCODED;
            for index in 0..pages.len() {
                let image = pages.decode(index)?;
                let (bytes, _, mime) = encode_limited(
                    &image,
                    cfg,
                    !config::enabled(cfg, "/image/compress"),
                    remaining,
                )?;
                remaining -= bytes.len();
                images.push(VisionImage { mime, bytes });
            }
            return Ok(images);
        }
    }
    Ok(vec![if vector(bytes, Path::new(name)) {
        svg_vision(bytes, cfg)?
    } else {
        raster_vision(bytes, cfg)?.0
    }])
}

fn vector(bytes: &[u8], path: &Path) -> bool {
    image::guess_format(bytes).is_err()
        && !tiff::signature(bytes)
        && !heif::signature(bytes)
        && (path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("svg"))
            || svg::is_svg(bytes))
}

fn svg_vision(bytes: &[u8], cfg: &Value) -> Result<VisionImage> {
    let rendered = svg::render(bytes)?;
    let (bytes, _, mime) = encode(&rendered, cfg, true)?;
    Ok(VisionImage { mime, bytes })
}

/// Return the original pixels as well. Local OCR needs them at their
/// original resolution and orientation even when the asset is compressed.
fn raster_vision(bytes: &[u8], cfg: &Value) -> Result<(VisionImage, DynamicImage)> {
    let (image, format) = if tiff::signature(bytes) {
        (
            tiff::Pages::new(bytes)?.decode(0)?,
            DecodedFormat::Raster(ImageFormat::Tiff),
        )
    } else {
        decode(bytes)?
    };
    let preserve = !config::enabled(cfg, "/image/compress");
    let (bytes, mime) = if preserve
        && matches!(
            format,
            DecodedFormat::Raster(
                ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif
            )
        ) {
        (
            bytes.to_vec(),
            match format {
                DecodedFormat::Raster(ImageFormat::Jpeg) => "image/jpeg",
                DecodedFormat::Raster(ImageFormat::WebP) => "image/webp",
                DecodedFormat::Raster(ImageFormat::Gif) => "image/gif",
                _ => "image/png",
            },
        )
    } else {
        let (bytes, _, mime) = encode(&image, cfg, preserve)?;
        (bytes, mime)
    };
    Ok((VisionImage { mime, bytes }, image))
}

fn primary_notice(doc: &mut Document, info: heif::Info) {
    if info.images > 1 {
        notice(
            doc,
            &format!(
                "{} contains {} images; only primary image {} was converted, matching the primary-image policy.",
                info.format,
                info.images,
                info.primary + 1
            ),
        );
    }
}

fn extract_heif(
    path: &Path,
    bytes: &[u8],
    cfg: &Value,
    local_ocr: bool,
    retain_bytes: bool,
) -> Result<(Document, Vec<VisionImage>)> {
    let decoded = heif::decode(bytes)?;
    let preserve = !config::enabled(cfg, "/image/compress");
    let (encoded, extension, mime) = if local_ocr
        && !retain_bytes
        && let Some(ext) = fast_encodable_extension(
            decoded.image.width(),
            decoded.image.height(),
            decoded.image.color(),
            cfg,
            preserve,
        ) {
        (Vec::new(), ext, "")
    } else {
        encode(&decoded.image, cfg, preserve)?
    };
    let vision = if local_ocr {
        Vec::new()
    } else {
        vec![VisionImage {
            mime,
            bytes: encoded.clone(),
        }]
    };
    let mut doc = image_document(path, &format!("image.{extension}"), encoded);
    doc.metadata
        .insert("format".into(), decoded.info.format.into());
    doc.metadata
        .insert("image_count".into(), decoded.info.images.into());
    doc.metadata
        .insert("primary_image".into(), (decoded.info.primary + 1).into());
    primary_notice(&mut doc, decoded.info);
    if local_ocr {
        let recognized = crate::ocr::recognize_rgb(rgb_on_white(&decoded.image), cfg)?;
        if recognized.text.trim().is_empty() {
            // An image with text that could not be read has its own warning.
            if !recognized.unread {
                doc.warnings.push(no_text_warning(cfg));
            }
        } else {
            doc.markdown.push('\n');
            doc.markdown.push_str(&recognized.text);
            if !doc.markdown.ends_with('\n') {
                doc.markdown.push('\n');
            }
        }
        if recognized.unread {
            doc.warnings.push(crate::ocr::unread_warning("this image"));
        }
        if recognized.capped {
            doc.warnings.push(crate::ocr::capped_warning("this image"));
        }
        ocr_metadata(&mut doc, cfg);
        Ok((doc, Vec::new()))
    } else {
        Ok((doc, vision))
    }
}

fn mime_extension(mime: &str) -> &'static str {
    match mime {
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "png",
    }
}

fn ocr_metadata(doc: &mut Document, cfg: &Value) {
    doc.metadata.insert("ocr_used".into(), true.into());
    doc.metadata
        .insert("ocr_path".into(), crate::ocr::backend().into());
    if config::enabled(cfg, "/llm/enabled") {
        doc.warnings.push(
            "VLM OCR is disabled; only locally recognized text is sent for LLM enhancement.".into(),
        );
    }
}

fn extract_tiff(
    path: &Path,
    bytes: Vec<u8>,
    cfg: &Value,
    local_ocr: bool,
) -> Result<(Document, Vec<VisionImage>)> {
    let pages = tiff::Pages::new(&bytes)?;
    if !local_ocr {
        pages.check_vision_limit(cfg)?;
    }
    let mut doc = image_document(path, "original.tiff", Vec::new());
    let title = doc.metadata["title"].as_str().unwrap_or_default();
    doc.markdown = format!("# {title}\n\n[Original TIFF](.markitai/assets/original.tiff)\n");
    doc.assets.clear();
    doc.metadata.insert("format".into(), "TIFF".into());
    doc.metadata.insert("page_count".into(), pages.len().into());
    let mut vision = Vec::with_capacity(if local_ocr { 0 } else { pages.len() });
    let mut remaining = tiff::MAX_ENCODED - bytes.len();
    for index in 0..pages.len() {
        let image = pages.decode(index)?;
        let (encoded, extension, mime) = encode_limited(
            &image,
            cfg,
            !config::enabled(cfg, "/image/compress"),
            remaining / if local_ocr { 1 } else { 2 },
        )?;
        let name = format!("page{:04}.{extension}", index + 1);
        doc.markdown.push_str(&format!(
            "\n<!-- Page number: {} -->\n\n![Page {}](.markitai/assets/{name})\n",
            index + 1,
            index + 1
        ));
        if local_ocr {
            let recognized = crate::ocr::recognize_rgb(rgb_on_white(&image), cfg)?;
            if recognized.unread {
                doc.warnings.push(crate::ocr::unread_warning(&format!(
                    "TIFF page {}",
                    index + 1
                )));
            }
            if recognized.capped {
                doc.warnings.push(crate::ocr::capped_warning(&format!(
                    "TIFF page {}",
                    index + 1
                )));
            }
            if recognized.text.trim().is_empty() {
                if !recognized.unread {
                    doc.warnings.push(if config::enabled(cfg, "/output/text_only") {
                        format!("Local OCR found no readable text on TIFF page {}.", index + 1)
                    } else {
                        format!("Local OCR found no readable text on TIFF page {}; the output retains its image reference.", index + 1)
                    });
                }
            } else {
                if doc.markdown.len().saturating_add(recognized.text.len()) > 64 * 1024 * 1024 {
                    return Err(error("TIFF OCR text exceeds 64 MiB"));
                }
                doc.markdown.push('\n');
                doc.markdown.push_str(&recognized.text);
                if !doc.markdown.ends_with('\n') {
                    doc.markdown.push('\n');
                }
            }
        } else {
            remaining -= encoded.len();
            vision.push(VisionImage {
                mime,
                bytes: encoded.clone(),
            });
        }
        remaining -= encoded.len();
        doc.assets.push(Asset {
            name,
            bytes: encoded,
        });
    }
    // Move the original only after the borrowing decoder session has finished.
    doc.assets.insert(
        0,
        Asset {
            name: "original.tiff".into(),
            bytes,
        },
    );
    if local_ocr {
        ocr_metadata(&mut doc, cfg);
    }
    Ok((doc, vision))
}

/// An image local OCR found no text in: a text-only document is then empty,
/// any other keeps the picture.
fn no_text_warning(cfg: &Value) -> String {
    if config::enabled(cfg, "/output/text_only") {
        "Local OCR found no readable text in the image; the text-only document is empty.".into()
    } else {
        "Local OCR found no readable text; the output retains the image reference.".into()
    }
}

fn image_document(path: &Path, asset_name: &str, bytes: Vec<u8>) -> Document {
    let title = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .replace(['\r', '\n'], " ");
    let alt = title
        .replace('\\', "\\\\")
        .replace('[', "\\[")
        .replace(']', "\\]");
    let mut doc = Document {
        markdown: format!("# {title}\n\n![{alt}](.markitai/assets/{asset_name})\n"),
        assets: vec![Asset {
            name: asset_name.into(),
            bytes,
        }],
        ..Default::default()
    };
    doc.metadata.insert("title".into(), title.into());
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositing_on_white_preserves_every_channel_and_alpha_pair() {
        let image = image::RgbaImage::from_fn(256, 256, |x, y| {
            image::Rgba([x as u8, 255 - x as u8, 128, y as u8])
        });
        let rgb = rgb_on_white(&DynamicImage::ImageRgba8(image));
        for (x, y, pixel) in rgb.enumerate_pixels() {
            let expected = [x, 255 - x, 128].map(|c| ((c * y + 255 * (255 - y) + 127) / 255) as u8);
            assert_eq!(pixel.0, expected);
        }
    }

    #[test]
    fn a_picture_too_large_for_a_model_is_sent_smaller() {
        // Noise compresses badly: a 2,100-pixel square is far above 3.5 MiB.
        let mut state = 0x2545_f491_u32;
        let mut noise = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        let opaque = RgbImage::from_fn(2100, 2100, |_, _| Rgb([noise(), noise(), noise()]));
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(opaque)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        assert!(png.len() > VISION_MAX_BYTES);
        let mut cfg = config::defaults();
        cfg["image"]["compress"] = json!(false);
        let sent = prepare_vision(&png, "noise.png", &cfg).unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].mime, "image/jpeg");
        assert!(sent[0].bytes.len() <= VISION_MAX_BYTES);
        let decoded = image::load_from_memory(&sent[0].bytes).unwrap();
        assert!(decoded.width().max(decoded.height()) <= VISION_MAX_SIDE);
        // Transparency stays: PNG, made smaller by size alone.
        let clear = image::RgbaImage::from_fn(1500, 1500, |x, _| {
            image::Rgba([noise(), noise(), noise(), if x % 2 == 0 { 0 } else { 255 }])
        });
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(clear)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let sent = prepare_vision(&png, "clear.png", &cfg).unwrap();
        assert_eq!(sent[0].mime, "image/png");
        assert!(sent[0].bytes.len() <= VISION_MAX_BYTES);
    }
    use image::ImageEncoder;
    use serde_json::json;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        DynamicImage::new_rgba8(width, height)
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn transparent_jpeg_has_white_background_and_respects_dimensions() {
        let cfg = config::normalize(&json!({"image":{"max_width":20,"max_height":20}})).unwrap();
        let original = DynamicImage::new_rgba8(100, 50);
        let (bytes, extension, mime) = encode(&original, &cfg, false).unwrap();
        let (output, _) = decode(&bytes).unwrap();
        assert_eq!((output.width(), output.height()), (20, 10));
        assert_eq!((extension, mime), ("jpg", "image/jpeg"));
        assert!(output.to_rgb8().get_pixel(0, 0).0.iter().all(|v| *v >= 250));
    }

    fn encoded_png(image: DynamicImage) -> Vec<u8> {
        let mut bytes = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn webp_is_lossy_at_image_quality_and_keeps_transparency() {
        let gradient = |x: u32, y: u32| [(x * 2) as u8, (y * 2) as u8, 90];
        // An opaque photo, the same photo with an alpha channel opaque
        // everywhere (as Word stores many), and a picture with clear pixels.
        let photo = encoded_png(DynamicImage::ImageRgb8(RgbImage::from_fn(
            120,
            100,
            |x, y| Rgb(gradient(x, y)),
        )));
        let opaque = encoded_png(DynamicImage::ImageRgba8(image::RgbaImage::from_fn(
            110,
            100,
            |x, y| {
                let [r, g, b] = gradient(x, y);
                image::Rgba([r, g, b, 255])
            },
        )));
        let clear = encoded_png(DynamicImage::ImageRgba8(image::RgbaImage::from_fn(
            100,
            100,
            |x, y| {
                let [r, g, b] = gradient(x, y);
                image::Rgba([r, g, b, if x < 50 { 0 } else { 255 }])
            },
        )));
        let document = || {
            Document {
            markdown: "![p](.markitai/assets/p.png)\n![o](.markitai/assets/o.png)\n![c](.markitai/assets/c.png)\n".into(),
            assets: vec![
                Asset { name: "p.png".into(), bytes: photo.clone() },
                Asset { name: "o.png".into(), bytes: opaque.clone() },
                Asset { name: "c.png".into(), bytes: clear.clone() },
            ],
            ..Default::default()
        }
        };
        // `VP8 ` is lossy, `VP8L` lossless; `ALPH` holds the transparency.
        let kind = |bytes: &[u8]| {
            let chunk = |name: &[u8]| bytes.windows(4).any(|window| window == name);
            assert!(!chunk(b"VP8L"));
            (chunk(b"VP8 "), chunk(b"ALPH"))
        };
        let mut sizes = Vec::new();
        for quality in [20, 80, 100] {
            let cfg =
                config::normalize(&json!({"image":{"format":"webp","quality":quality}})).unwrap();
            let mut doc = document();
            prepare_assets(&mut doc, &cfg);
            // Every picture is lossy WebP, named .webp in its file and link,
            // as Python markitai 1.2 writes it, and without a notice.
            let names: Vec<_> = doc.assets.iter().map(|asset| asset.name.as_str()).collect();
            assert_eq!(names, ["p.png.webp", "o.png.webp", "c.png.webp"]);
            for asset in &doc.assets {
                assert_eq!(
                    image::guess_format(&asset.bytes).unwrap(),
                    ImageFormat::WebP
                );
                assert!(
                    doc.markdown
                        .contains(&format!("](.markitai/assets/{})", asset.name)),
                    "{}",
                    doc.markdown
                );
            }
            assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
            // Only the picture with clear pixels keeps an alpha channel,
            // exactly.
            let kinds: Vec<_> = doc.assets.iter().map(|asset| kind(&asset.bytes)).collect();
            assert_eq!(kinds, [(true, false), (true, false), (true, true)]);
            let decoded = image::load_from_memory(&doc.assets[2].bytes)
                .unwrap()
                .to_rgba8();
            let original = image::load_from_memory(&clear).unwrap().to_rgba8();
            assert!(
                decoded
                    .pixels()
                    .zip(original.pixels())
                    .all(|(a, b)| a.0[3] == b.0[3])
            );
            sizes.push(doc.assets[0].bytes.len());
        }
        // image.quality is honoured.
        assert!(sizes[0] < sizes[1] && sizes[1] < sizes[2], "{sizes:?}");

        // A standalone picture: its asset and vision payload agree.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("photo.png");
        std::fs::write(&path, &photo).unwrap();
        let cfg = config::normalize(&json!({"image":{"format":"webp","quality":80}})).unwrap();
        let (doc, vision) = extract(&path, &cfg, false).unwrap();
        assert_eq!(doc.assets[0].name, "image.webp");
        assert_eq!(kind(&doc.assets[0].bytes), (true, false));
        assert_eq!(vision[0].mime, "image/webp");
        assert_eq!(vision[0].bytes, doc.assets[0].bytes);
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    }

    #[test]
    fn exif_orientation_is_applied_before_dimension_checks_and_encoding() {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new(&mut bytes);
        // Little-endian TIFF header, one SHORT orientation entry (rotate 90 CW).
        encoder
            .set_exif_metadata(vec![
                73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
            ])
            .unwrap();
        encoder.encode_image(&RgbImage::new(60, 90)).unwrap();
        let (image, _) = decode(&bytes).unwrap();
        assert_eq!((image.width(), image.height()), (90, 60));
        let mut cfg = config::defaults();
        cfg["image"]["filter"]["min_width"] = json!(80);
        for retain in [true, false] {
            cfg["image"]["filter"]["min_height"] = json!(50);
            assert!(matches!(
                convert(&bytes, &cfg, retain).unwrap().outcome,
                Outcome::Encoded(_, "jpg")
            ));
            cfg["image"]["filter"]["min_height"] = json!(80);
            assert!(matches!(
                convert(&bytes, &cfg, retain).unwrap().outcome,
                Outcome::Filtered
            ));
        }
    }

    #[test]
    fn filtering_and_duplicates_preserve_literal_examples_and_shared_references() {
        let big = png(100, 100);
        let mut doc = Document {
            markdown: "![a](.markitai/assets/a.png)\n![b](.markitai/assets/b.png)\n![tiny](.markitai/assets/tiny.png)\n`![example](.markitai/assets/tiny.png)`\n".into(),
            assets: vec![Asset{name:"a.png".into(),bytes:big.clone()},Asset{name:"b.png".into(),bytes:big.clone()},Asset{name:"tiny.png".into(),bytes:png(2,2)}],
            ..Default::default()
        };
        let cfg = config::normalize(&json!({"image":{"compress":false}})).unwrap();
        prepare_assets(&mut doc, &cfg);
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(doc.assets[0].bytes, big);
        assert!(!doc.markdown.contains("![tiny]"));
        assert!(
            doc.markdown
                .contains("`![example](.markitai/assets/tiny.png)`")
        );
        assert_eq!(
            doc.markdown.matches(".markitai/assets/a.png.png").count(),
            2
        );
    }

    #[test]
    fn mail_originals_bypass_image_filters_and_deduplication() {
        let bytes = png(2, 2);
        let mut doc = Document {
            markdown: "[first](.markitai/assets/first.png)\n[second](.markitai/assets/second.png)\n`![literal](.markitai/assets/first.png)`\n".into(),
            assets: vec![
                Asset { name: "first.png".into(), bytes: bytes.clone() },
                Asset { name: "second.png".into(), bytes: bytes.clone() },
            ],
            ..Default::default()
        };
        let before = doc.markdown.clone();
        let originals = HashSet::from(["first.png".into(), "second.png".into()]);
        prepare_mail_assets(&mut doc, &config::defaults(), &originals);
        assert_eq!(doc.markdown, before);
        assert_eq!(doc.assets.len(), 2);
        assert_eq!(doc.assets[0].name, "first.png");
        assert_eq!(doc.assets[1].name, "second.png");
        assert!(doc.assets.iter().all(|asset| asset.bytes == bytes));
        assert!(doc.warnings.is_empty());
    }

    #[test]
    fn mail_preview_targets_decode_once_keep_case_and_cannot_collide_with_originals() {
        for compress in [false, true] {
            let lower = png(100, 100);
            let upper = png(120, 100);
            let reserved = b"original name reserves the whole preview suffix family".to_vec();
            let mut doc = Document {
                markdown: "[download](.markitai/assets/plot.png)\n[upper](.markitai/assets/Plot.png)\n[reserved](.markitai/assets/MAIL-PREVIEW-1.png.jpg)\n![lower](.markitai/assets/%70lot.png)\n![upper](.markitai/assets/Plot.png)\n![wrong-case](.markitai/assets/PLOT.png)\n![double-escaped](.markitai/assets/%2570lot.png)\n![inline](.markitai/assets/inline.png)\n".into(),
                assets: vec![
                    Asset { name: "plot.png".into(), bytes: lower.clone() },
                    Asset { name: "Plot.png".into(), bytes: upper.clone() },
                    Asset { name: "MAIL-PREVIEW-1.png.jpg".into(), bytes: reserved.clone() },
                    Asset { name: "inline.png".into(), bytes: lower.clone() },
                ],
                ..Default::default()
            };
            let originals = HashSet::from([
                "plot.png".into(),
                "Plot.png".into(),
                "MAIL-PREVIEW-1.png.jpg".into(),
            ]);
            let cfg =
                config::normalize(&serde_json::json!({"image":{"compress":compress}})).unwrap();
            prepare_mail_assets(&mut doc, &cfg, &originals);
            for (name, bytes) in [
                ("plot.png", &lower),
                ("Plot.png", &upper),
                ("MAIL-PREVIEW-1.png.jpg", &reserved),
            ] {
                assert_eq!(
                    doc.assets
                        .iter()
                        .find(|asset| asset.name == name)
                        .unwrap()
                        .bytes,
                    *bytes
                );
            }
            assert!(
                doc.markdown
                    .contains("[download](.markitai/assets/plot.png)")
            );
            assert!(doc.markdown.contains("[upper](.markitai/assets/Plot.png)"));
            assert!(
                doc.markdown
                    .contains("![wrong-case](.markitai/assets/PLOT.png)")
            );
            assert!(
                doc.markdown
                    .contains("![double-escaped](.markitai/assets/%2570lot.png)")
            );
            let images = output_profiles::image_references(&doc.markdown);
            let lower_target = &images[0];
            let upper_target = &images[1];
            assert_ne!(lower_target, upper_target);
            assert!(doc.markdown.contains(&format!("![lower]({lower_target})")));
            assert!(doc.markdown.contains(&format!("![inline]({lower_target})")));
            assert_eq!(images.len(), 4);
            assert!(lower_target.contains("mail-preview-2."), "{lower_target}");
            assert!(upper_target.contains("mail-preview-3."), "{upper_target}");
            let names: HashSet<_> = doc.assets.iter().map(|asset| &asset.name).collect();
            assert_eq!(names.len(), doc.assets.len());
            assert_eq!(doc.assets.len(), 5);
            for target in [lower_target, upper_target] {
                let name = crate::image_enrichment::asset_name(target).unwrap();
                let bytes = &doc
                    .assets
                    .iter()
                    .find(|asset| asset.name == name)
                    .unwrap()
                    .bytes;
                assert_eq!(
                    image::guess_format(bytes).unwrap(),
                    if compress {
                        ImageFormat::Jpeg
                    } else {
                        ImageFormat::Png
                    }
                );
            }
        }
    }

    #[test]
    fn vector_assets_are_kept_without_a_decoding_warning() {
        let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10"/></svg>"#.to_vec();
        let markdown = "![Vector](.markitai/assets/vector.svg)\n";
        let mut doc = Document {
            markdown: markdown.into(),
            assets: vec![Asset {
                name: "vector.svg".into(),
                bytes: svg.clone(),
            }],
            ..Default::default()
        };
        let cfg = config::normalize(&json!({})).unwrap();
        prepare_assets(&mut doc, &cfg);
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(doc.assets[0].name, "vector.svg");
        assert_eq!(doc.assets[0].bytes, svg);
        assert_eq!(doc.markdown, markdown);
    }

    #[test]
    fn mail_image_copies_keep_uri_suffixes_and_shared_download_definitions() {
        for compress in [false, true] {
            let original = png(100, 100);
            let inline = png(120, 100);
            let source = "[Download][shared]\n![Preview][shared]\n\n[shared]: .markitai/assets/%65mail-1-diagram.svg?variant=%2F#detail \"Original title\"\n\n![Other](.markitai/assets/%65mail-1-diagram.svg?variant=%25#other)\n![Inline](.markitai/assets/%69nline.png?raw=%25#frame)\n[inline-use](.markitai/assets/%69nline.png?raw=%25#frame)\n![wrong-case](.markitai/assets/INLINE.png)\n![double-escaped](.markitai/assets/%2569nline.png)\n`![literal](.markitai/assets/%69nline.png?raw=%25#frame)`\nPlain .markitai/assets/%69nline.png?raw=%25#frame\n";
            let mut doc = Document {
                markdown: source.into(),
                assets: vec![
                    Asset {
                        name: "email-1-diagram.svg".into(),
                        bytes: original.clone(),
                    },
                    Asset {
                        name: "inline.png".into(),
                        bytes: inline,
                    },
                ],
                ..Default::default()
            };
            let cfg =
                config::normalize(&serde_json::json!({"image":{"compress":compress}})).unwrap();
            prepare_mail_assets(
                &mut doc,
                &cfg,
                &HashSet::from(["email-1-diagram.svg".into()]),
            );
            assert!(doc.markdown.contains("[Download][shared]"));
            assert!(doc.markdown.contains("[shared]: .markitai/assets/%65mail-1-diagram.svg?variant=%2F#detail \"Original title\""));
            assert!(
                doc.markdown
                    .contains("![Preview](.markitai/assets/mail-preview-1")
            );
            assert!(doc.markdown.contains("#detail \"Original title\")"));
            assert!(
                doc.markdown
                    .contains("![wrong-case](.markitai/assets/INLINE.png)")
            );
            assert!(
                doc.markdown
                    .contains("![double-escaped](.markitai/assets/%2569nline.png)")
            );
            assert!(
                doc.markdown
                    .contains("`![literal](.markitai/assets/%69nline.png?raw=%25#frame)`")
            );
            assert!(
                doc.markdown
                    .contains("Plain .markitai/assets/%69nline.png?raw=%25#frame")
            );
            let targets = output_profiles::image_references(&doc.markdown);
            assert!(
                targets[0].ends_with("?variant=%2F#detail"),
                "{}",
                doc.markdown
            );
            assert!(
                targets[1].ends_with("?variant=%25#other"),
                "{}",
                doc.markdown
            );
            assert!(targets[2].ends_with("?raw=%25#frame"), "{}", doc.markdown);
            assert!(targets[2].contains("mail-preview-2."), "{}", doc.markdown);
            assert!(
                doc.markdown
                    .contains(&format!("[inline-use]({})", targets[2]))
            );
            assert_eq!(doc.assets.len(), 3);
            assert_eq!(doc.assets[0].name, "email-1-diagram.svg");
            assert_eq!(doc.assets[0].bytes, original);
            for target in &targets[..3] {
                let name = crate::image_enrichment::asset_name(target).unwrap();
                let preview = doc.assets.iter().find(|asset| asset.name == name).unwrap();
                assert_eq!(
                    image::guess_format(&preview.bytes).unwrap(),
                    if compress {
                        ImageFormat::Jpeg
                    } else {
                        ImageFormat::Png
                    }
                );
            }
        }
    }

    #[test]
    fn filtering_a_mail_preview_never_removes_its_original_download() {
        let bytes = png(2, 2);
        let mut doc = Document {
            markdown: "[tiny](.markitai/assets/tiny.png)\n![preview](.markitai/assets/tiny.png)\n"
                .into(),
            assets: vec![Asset {
                name: "tiny.png".into(),
                bytes: bytes.clone(),
            }],
            ..Default::default()
        };
        prepare_mail_assets(
            &mut doc,
            &config::defaults(),
            &HashSet::from(["tiny.png".into()]),
        );
        assert!(doc.markdown.contains("[tiny](.markitai/assets/tiny.png)"));
        assert!(!doc.markdown.contains("![preview]"));
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(doc.assets[0].name, "tiny.png");
        assert_eq!(doc.assets[0].bytes, bytes);
    }

    #[test]
    fn chained_asset_names_keep_distinct_images_and_duplicates_point_to_final_asset() {
        for compress in [false, true] {
            let first = png(100, 100);
            let second = png(120, 100);
            let mut doc = Document {
                markdown: "![first](.markitai/assets/a.png)\n![second](.markitai/assets/a.png.png)\n![duplicate](.markitai/assets/copy.png)\n`![literal](.markitai/assets/a.png)`\n".into(),
                assets: vec![
                    Asset { name: "a.png".into(), bytes: first.clone() },
                    Asset { name: "a.png.png".into(), bytes: second },
                    Asset { name: "copy.png".into(), bytes: first },
                ],
                ..Default::default()
            };
            let cfg =
                config::normalize(&json!({"image":{"compress":compress,"format":"png"}})).unwrap();
            prepare_assets(&mut doc, &cfg);
            assert_eq!(
                doc.markdown,
                "![first](.markitai/assets/a.png.png)\n![second](.markitai/assets/a.png.png.png)\n![duplicate](.markitai/assets/a.png.png)\n`![literal](.markitai/assets/a.png)`\n"
            );
            assert_eq!(doc.assets.len(), 2);
            assert_eq!(doc.assets[0].name, "a.png.png");
            assert_eq!(doc.assets[1].name, "a.png.png.png");
            assert_eq!(decode(&doc.assets[0].bytes).unwrap().0.width(), 100);
            assert_eq!(decode(&doc.assets[1].bytes).unwrap().0.width(), 120);
        }
    }

    #[test]
    fn filtering_an_original_name_does_not_remove_a_prepared_image_or_its_duplicate() {
        let big = png(100, 100);
        let mut doc = Document {
            markdown: "![kept](.markitai/assets/a.png)\n![duplicate](.markitai/assets/copy.png)\n![tiny](.markitai/assets/a.png.png)\n`![literal](.markitai/assets/a.png.png)`\n".into(),
            assets: vec![
                Asset { name: "a.png".into(), bytes: big.clone() },
                Asset { name: "copy.png".into(), bytes: big.clone() },
                Asset { name: "a.png.png".into(), bytes: png(2, 2) },
            ],
            ..Default::default()
        };
        let cfg = config::normalize(&json!({"image":{"compress":false}})).unwrap();
        prepare_assets(&mut doc, &cfg);
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(doc.assets[0].name, "a.png.png");
        assert_eq!(doc.assets[0].bytes, big);
        assert!(doc.markdown.contains("![kept](.markitai/assets/a.png.png)"));
        assert!(
            doc.markdown
                .contains("![duplicate](.markitai/assets/a.png.png)")
        );
        assert!(!doc.markdown.contains("![tiny]"));
        assert!(
            doc.markdown
                .contains("`![literal](.markitai/assets/a.png.png)`")
        );
        assert!(doc.warnings.is_empty());
    }

    #[test]
    fn metafiles_are_recognised_by_their_headers() {
        let mut emf = vec![0u8; 88];
        emf[0] = 1;
        emf[40..44].copy_from_slice(b" EMF");
        assert_eq!(metafile(&emf), Some("emf"));
        assert_eq!(metafile(&[0xD7, 0xCD, 0xC6, 0x9A, 0, 0]), Some("wmf"));
        let mut wmf = vec![1, 0, 9, 0, 0, 3];
        wmf.resize(18, 0);
        assert_eq!(metafile(&wmf), Some("wmf"));
        assert_eq!(metafile(&png(10, 10)), None);
        assert_eq!(metafile(b""), None);
    }

    #[test]
    fn a_page_drawn_with_a_small_picture_is_cropped_to_the_picture() {
        let mut image = image::RgbImage::from_pixel(400, 300, image::Rgb([255; 3]));
        for y in 100..140 {
            for x in 150..230 {
                image.put_pixel(x, y, image::Rgb([200, 30, 30]));
            }
        }
        let mut bytes = Vec::new();
        DynamicImage::ImageRgb8(image)
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        let cropped = image::load_from_memory(&trim_page(bytes)).unwrap();
        // the drawing and a 12-pixel margin on every side
        assert_eq!((cropped.width(), cropped.height()), (80 + 24, 40 + 24));
        // A blank page, and a picture that fills the page, stay as they are.
        let blank = png_of(&image::RgbImage::from_pixel(50, 50, image::Rgb([255; 3])));
        assert_eq!(trim_page(blank.clone()), blank);
        let full = png_of(&image::RgbImage::from_pixel(50, 50, image::Rgb([10; 3])));
        assert_eq!(trim_page(full.clone()), full);
        assert_eq!(trim_page(b"not a png".to_vec()), b"not a png");
    }

    fn png_of(image: &image::RgbImage) -> Vec<u8> {
        let mut bytes = Vec::new();
        DynamicImage::ImageRgb8(image.clone())
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn many_assets_are_prepared_on_several_threads_as_one_by_one() {
        let opaque = |width: u32, height: u32| {
            let mut bytes = Vec::new();
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(width, height, |x, y| {
                image::Rgba([(x * 3) as u8, (y * 5) as u8, (x * y) as u8, 255])
            }))
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
            bytes
        };
        // Some wide enough to be resized, a tiny one to be filtered, a
        // duplicate, a transparent one and a payload that is no image.
        let mut parts: Vec<(String, Vec<u8>)> = (0..9)
            .map(|n| (format!("p{n}.png"), opaque(60 + n * 40, 50 + n * 10)))
            .collect();
        for (name, bytes) in [
            ("tiny.png", png(2, 2)),
            ("again.png", parts[3].1.clone()),
            ("clear.png", png(400, 90)),
            ("broken.png", b"not an image".to_vec()),
        ] {
            parts.push((name.into(), bytes));
        }
        let assets = |parts: &[(String, Vec<u8>)]| -> Vec<Asset> {
            parts
                .iter()
                .map(|(name, bytes)| Asset {
                    name: name.clone(),
                    bytes: bytes.clone(),
                })
                .collect()
        };
        let cfg = config::normalize(&json!({"image":{"max_width":200}})).unwrap();
        let prepare = |assets: Vec<Asset>| {
            let mut doc = Document {
                markdown: "![x](.markitai/assets/p0.png)".into(),
                assets,
                ..Default::default()
            };
            prepare_assets(&mut doc, &cfg);
            doc
        };
        let together = prepare(assets(&parts));
        // Each alone (never on several threads) gives the same asset.
        let alone: Vec<Asset> = parts
            .iter()
            .filter(|(name, _)| name != "again.png")
            .flat_map(|part| prepare(assets(std::slice::from_ref(part))).assets)
            .collect();
        let names = |assets: &[Asset]| {
            assets
                .iter()
                .map(|asset| (asset.name.clone(), asset.bytes.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&together.assets), names(&alone));
        assert!(together.assets.iter().all(|a| !a.name.starts_with("tiny")));
        let widest = together
            .assets
            .iter()
            .find(|a| a.name.starts_with("p8"))
            .unwrap();
        assert_eq!(image::load_from_memory(&widest.bytes).unwrap().width(), 200);
    }

    #[test]
    fn duplicate_source_names_keep_the_first_filter_decision() {
        let big = png(100, 100);
        let tiny = png(2, 2);
        for keep_first in [true, false] {
            let input =
                "![same](.markitai/assets/same.png)\n`![literal](.markitai/assets/same.png)`\n";
            let bytes = if keep_first {
                [big.clone(), tiny.clone()]
            } else {
                [tiny.clone(), big.clone()]
            };
            let mut doc = Document {
                markdown: input.into(),
                assets: bytes
                    .into_iter()
                    .map(|bytes| Asset {
                        name: "same.png".into(),
                        bytes,
                    })
                    .collect(),
                ..Default::default()
            };
            let cfg = config::normalize(&json!({"image":{"compress":false}})).unwrap();
            prepare_assets(&mut doc, &cfg);
            assert_eq!(doc.assets.len(), 1);
            assert_eq!(doc.assets[0].bytes, big);
            assert_eq!(
                doc.markdown
                    .contains("![same](.markitai/assets/same.png.png)"),
                keep_first
            );
            assert!(
                doc.markdown
                    .contains("`![literal](.markitai/assets/same.png)`")
            );
            if !keep_first {
                assert!(!doc.markdown.contains("![same]"));
            }
        }
    }

    #[test]
    fn retained_first_asset_keeps_its_reference_when_a_later_namesake_is_an_image() {
        for name in ["same.png", "same.bin"] {
            let retained = vec![0, 1, 2];
            let input = format!("![same](.markitai/assets/{name})\n");
            let mut doc = Document {
                markdown: input.clone(),
                assets: vec![
                    Asset {
                        name: name.into(),
                        bytes: retained.clone(),
                    },
                    Asset {
                        name: name.into(),
                        bytes: png(100, 100),
                    },
                ],
                ..Default::default()
            };
            let cfg = config::normalize(&json!({"image":{"compress":false}})).unwrap();
            prepare_assets(&mut doc, &cfg);
            assert_eq!(doc.markdown, input);
            assert_eq!(doc.assets.len(), 2);
            assert_eq!(doc.assets[0].name, name);
            assert_eq!(doc.assets[0].bytes, retained);
            assert_eq!(doc.assets[1].name, format!("{name}.png"));
            assert_eq!(decode(&doc.assets[1].bytes).unwrap().0.width(), 100);
            assert_eq!(doc.warnings.len(), usize::from(name.ends_with(".png")));
        }
    }

    #[test]
    fn malformed_embedded_assets_are_retained_with_warning() {
        let mut doc = Document {
            assets: vec![Asset {
                name: "bad.png".into(),
                bytes: vec![0, 1, 2],
            }],
            ..Default::default()
        };
        prepare_assets(&mut doc, &config::defaults());
        assert_eq!(doc.assets.len(), 1);
        assert_eq!(doc.warnings.len(), 1);
        assert!(decode(&[0, 1, 2]).is_err());
    }

    #[test]
    fn actual_raster_content_takes_precedence_over_mislabeled_extensions() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = png(80, 80);
        let cfg = config::normalize(&json!({"image":{"compress":false}})).unwrap();
        for extension in ["tiff", "heic", "svg", "avif"] {
            let path = dir.path().join(format!("renamed.{extension}"));
            std::fs::write(&path, &bytes).unwrap();
            let (doc, vision) = extract(&path, &cfg, false).unwrap();
            assert_eq!(doc.assets[0].bytes, bytes);
            assert_eq!(vision[0].mime, "image/png");
        }
    }

    #[test]
    fn disabling_compression_preserves_vision_bytes_and_transcoded_dimensions() {
        let dir = tempfile::tempdir().unwrap();
        let cfg =
            config::normalize(&json!({"image":{"compress":false,"max_width":10,"max_height":10}}))
                .unwrap();
        for (extension, format) in [("jpg", ImageFormat::Jpeg), ("bmp", ImageFormat::Bmp)] {
            let path = dir.path().join(format!("wide.{extension}"));
            DynamicImage::new_rgb8(200, 100)
                .save_with_format(&path, format)
                .unwrap();
            let (_, vision) = extract(&path, &cfg, false).unwrap();
            let (image, _) = decode(&vision[0].bytes).unwrap();
            assert_eq!((image.width(), image.height()), (200, 100));
            if extension == "jpg" {
                assert_eq!(vision[0].bytes, std::fs::read(&path).unwrap());
            }
        }
    }

    #[test]
    fn oversized_header_is_rejected_before_pixel_allocation() {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, 100_000, 100_000);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_chunk(
                png::chunk::IDAT,
                &[120, 156, 99, 96, 96, 96, 0, 0, 0, 4, 0, 1],
            )
            .unwrap();
        writer.finish().unwrap();
        let message = decode(&bytes).unwrap_err().to_string();
        assert!(
            message.contains("32 million") || message.contains("limit"),
            "{message}"
        );
    }

    #[test]
    fn svg_conversion_sends_2048_pixel_png_and_publishes_original_vector_asset() {
        use base64::Engine;
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("vector.svg");
        let source = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50"><rect width="100" height="50" fill="red"/></svg>"#;
        std::fs::write(&input, source).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("SVG vision request not received: {error}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request_reader = bounded_fixture_io::Reader::new(
                &stream,
                std::time::Instant::now() + Duration::from_secs(5),
            );
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut bytes = Vec::new();
            let request = loop {
                let mut buffer = [0; 4096];
                let count = request_reader.read(&mut buffer).unwrap();
                assert_ne!(count, 0);
                bytes.extend_from_slice(&buffer[..count]);
                assert!(bytes.len() < 2 * 1024 * 1024);
                if let Some(end) = bytes.windows(4).position(|value| value == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&bytes[..end]);
                    assert!(headers.starts_with("POST /v1/chat/completions "));
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            let (key, value) = line.split_once(':')?;
                            key.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap();
                    if bytes.len() >= end + 4 + length {
                        break serde_json::from_slice::<Value>(&bytes[end + 4..end + 4 + length])
                            .unwrap();
                    }
                }
            };
            assert!(
                request["messages"][0]["content"]
                    .as_str()
                    .unwrap()
                    .contains("MARKITAI_VISION_JSON_V1")
            );
            let protected = request["messages"][1]["content"][0]["text"]
                .as_str()
                .unwrap();
            let response = json!({"choices":[{"message":{"content":json!({
                "cleaned_markdown":format!("{protected}\n\n# Read vector\n\nA red rectangle."),
                "frontmatter":{"description":"A red rectangle in SVG", "tags":["svg"]}
            }).to_string()}}]})
            .to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).unwrap();
            request
        });
        let converted = crate::convert(
            input.to_str().unwrap(),
            crate::ConvertOptions {
                output_dir: Some(directory.path().join("out")),
                config: Some(json!({
                    "cache":{"enabled":false},"history":{"record":false},
                    "prompts":{"dir":directory.path().join("prompts")},"log":{"dir":null},
                    "ocr":{"enabled":false},"screenshot":{"enabled":false},
                    "image":{"compress":false,"max_width":25,"alt_enabled":false,"desc_enabled":false},
                    "llm":{"enabled":true,"keep_base":true,"on_failure":"fail","router_settings":{"num_retries":0},
                        "model_list":[{"model_name":"local-svg-vision","litellm_params":{"model":"openai/test-svg","api_base":base,"api_key":"local-fixture-only"},"model_info":{"supports_vision":true}}]}
                })),
                ..Default::default()
            },
        );
        let request = server.join().unwrap();
        let output = converted.unwrap();
        let data_url = request["messages"][1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|block| block["image_url"]["url"].as_str())
            .unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data_url.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        let pixels = image::load_from_memory(&bytes).unwrap().to_rgba8();
        assert_eq!(pixels.dimensions(), (2048, 1024));
        assert_eq!(pixels.get_pixel(1024, 512).0, [255, 0, 0, 255]);
        assert_eq!(output.usage.requests, 1);
        assert_eq!(output.assets.len(), 1);
        assert_eq!(output.assets[0].extension().unwrap(), "svg");
        assert_eq!(std::fs::read(&output.assets[0]).unwrap(), source);
        assert_eq!(std::fs::read(&input).unwrap(), source);
        assert!(output.markdown.contains(".svg)"));
        assert!(output.llm_markdown.unwrap().contains("A red rectangle."));
        assert!(output.output_path.unwrap().is_file());
    }
    #[test]
    fn embedded_heif_and_avif_are_real_pngs_with_primary_notice_and_alpha() {
        let mut doc = Document {
            markdown:
                "![primary](.markitai/assets/primary.heic) ![circle](.markitai/assets/circle.avif)"
                    .into(),
            assets: vec![
                Asset {
                    name: "primary.heic".into(),
                    bytes: include_bytes!("images/fixtures/heif/primary-second.heic").to_vec(),
                },
                Asset {
                    name: "circle.avif".into(),
                    bytes: include_bytes!("images/fixtures/heif/circle_custom_properties.avif")
                        .to_vec(),
                },
            ],
            ..Default::default()
        };
        let cfg=config::normalize(&json!({"image":{"compress":false,"filter":{"min_width":0,"min_height":0,"min_area":0}}})).unwrap();
        prepare_assets(&mut doc, &cfg);
        assert_eq!(doc.assets.len(), 2);
        assert!(
            doc.markdown.contains("primary.heic.png") && doc.markdown.contains("circle.avif.png")
        );
        assert!(
            doc.warnings
                .iter()
                .any(|w| w.contains("only primary image 2"))
        );
        let primary = image::load_from_memory(&doc.assets[0].bytes)
            .unwrap()
            .to_rgba8();
        assert!(primary.get_pixel(30, 20)[1] > 240);
        let circle = image::load_from_memory(&doc.assets[1].bytes)
            .unwrap()
            .to_rgba8();
        assert_eq!(circle.get_pixel(0, 0)[3], 0);
        for asset in &doc.assets {
            assert_eq!(image::guess_format(&asset.bytes).unwrap(), ImageFormat::Png);
        }
        let vision = prepare_vision(
            include_bytes!("images/fixtures/heif/quadrants-orientation6.heic"),
            "misleading.svg",
            &cfg,
        )
        .unwrap();
        assert_eq!(vision[0].mime, "image/png");
        let decoded = image::load_from_memory(&vision[0].bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (80, 120));
    }

    /// Every step a decoder takes gives what a `Cursor` over the same bytes
    /// gives: data, positions and errors (kind and message).
    #[test]
    fn image_bytes_reads_and_seeks_as_a_cursor_does() {
        use std::io::BufRead;
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut ours = ImageBytes::new(&bytes);
        let mut cursor = Cursor::new(bytes.as_slice());
        let error = |e: std::io::Error| (e.kind(), e.to_string());
        for step in 0..14 {
            match step {
                0 | 6 | 11 => {
                    let (mut a, mut b) = ([0; 7], [0; 7]);
                    assert_eq!(ours.read(&mut a).unwrap(), cursor.read(&mut b).unwrap());
                    assert_eq!(a, b);
                }
                1 => assert_eq!(ours.fill_buf().unwrap(), cursor.fill_buf().unwrap()),
                2 => {
                    ours.consume(3);
                    cursor.consume(3);
                }
                3 => assert_eq!(
                    ours.seek(SeekFrom::Current(-5)).unwrap(),
                    cursor.seek(SeekFrom::Current(-5)).unwrap()
                ),
                4 => {
                    let (mut a, mut b) = (vec![9], vec![9]);
                    assert_eq!(
                        ours.read_to_end(&mut a).unwrap(),
                        cursor.read_to_end(&mut b).unwrap()
                    );
                    assert_eq!(a, b);
                    assert_eq!(a.len(), 1 + bytes.len() - 5);
                }
                5 => assert_eq!(
                    ours.seek(SeekFrom::End(-10)).unwrap(),
                    cursor.seek(SeekFrom::End(-10)).unwrap()
                ),
                7 => assert_eq!(
                    error(ours.seek(SeekFrom::Current(-2000)).unwrap_err()),
                    error(cursor.seek(SeekFrom::Current(-2000)).unwrap_err())
                ),
                8 => assert_eq!(
                    error(ours.seek(SeekFrom::End(-2000)).unwrap_err()),
                    error(cursor.seek(SeekFrom::End(-2000)).unwrap_err())
                ),
                9 => {
                    let (mut a, mut b) = ([0; 20], [0; 20]);
                    assert_eq!(
                        error(ours.read_exact(&mut a).unwrap_err()),
                        error(cursor.read_exact(&mut b).unwrap_err())
                    );
                }
                10 => assert_eq!(
                    ours.seek(SeekFrom::Start(5000)).unwrap(),
                    cursor.seek(SeekFrom::Start(5000)).unwrap()
                ),
                12 => assert_eq!(
                    ours.seek(SeekFrom::Start(2)).unwrap(),
                    cursor.seek(SeekFrom::Start(2)).unwrap()
                ),
                _ => {
                    let (mut a, mut b) = ([0; 64], [0; 64]);
                    ours.read_exact(&mut a).unwrap();
                    cursor.read_exact(&mut b).unwrap();
                    assert_eq!(a, b);
                }
            }
            assert_eq!(
                ours.stream_position().unwrap(),
                cursor.stream_position().unwrap(),
                "step {step}"
            );
        }
    }

    /// Every raster format decodes through `ImageBytes` to the pixels it
    /// decodes to from a `Cursor`.
    #[test]
    fn image_bytes_decode_every_format_as_a_cursor_does() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(37, 23, |x, y| {
            Rgb([(x * 7) as u8, (y * 11) as u8, ((x + y) * 5) as u8])
        }));
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::Gif,
            ImageFormat::Bmp,
            ImageFormat::Tiff,
            ImageFormat::WebP,
        ] {
            let mut encoded = Cursor::new(Vec::new());
            image.write_to(&mut encoded, format).unwrap();
            let encoded = encoded.into_inner();
            let through_cursor = ImageReader::new(Cursor::new(encoded.as_slice()))
                .with_guessed_format()
                .unwrap()
                .decode()
                .unwrap();
            let (decoded, found) = decode(&encoded).unwrap();
            assert!(
                matches!(found, DecodedFormat::Raster(f) if f == format),
                "{format:?}"
            );
            assert_eq!(decoded, through_cursor, "{format:?}");
            assert_eq!((decoded.width(), decoded.height()), (37, 23), "{format:?}");
        }
    }

    #[test]
    fn missing_jpeg_quantization_tables_are_not_accepted_in_memory() {
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut bytes)
            .encode_image(&RgbImage::new(100, 100))
            .unwrap();
        // Keep the SOF, scan and EOI intact, but remove the DQT segments.
        while let Some(at) = bytes.windows(2).position(|marker| marker == [0xff, 0xdb]) {
            let size = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]);
            bytes.drain(at..at + 2 + usize::from(size));
        }
        let cfg = config::defaults();
        assert!(convert(&bytes, &cfg, true).is_none());
        assert!(convert(&bytes, &cfg, false).is_none());
    }

    #[test]
    fn corrupt_pixels_with_intact_png_chunks_are_never_relabelled_or_filtered() {
        use base64::Engine;
        // 100 x 100 RGB. All chunk CRCs are correct, but the IDAT payload
        // is the literal string "invalid compressed bytes".
        let bytes = base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAGQAAABkCAIAAAD/gAIDAAAAGElEQVRpbnZhbGlkIGNvbXByZXNzZWQgYnl0ZXO7e6kUAAAAAElFTkSuQmCC")
            .unwrap();
        let cfg = config::defaults();
        for retain in [true, false] {
            let mut doc = Document {
                markdown: "![plot](.markitai/assets/plot.png)".into(),
                assets: vec![Asset {
                    name: "plot.png".into(),
                    bytes: bytes.clone(),
                }],
                ..Default::default()
            };
            prepare_assets_with_mode(&mut doc, &cfg, retain);
            assert_eq!(doc.markdown, "![plot](.markitai/assets/plot.png)");
            assert_eq!(doc.assets[0].bytes, bytes);
            assert!(
                doc.warnings
                    .iter()
                    .any(|w| w.contains("could not be decoded"))
            );
        }
    }

    #[test]
    fn non_retaining_asset_preparation_matches_retaining_markdown_and_warnings() {
        let cfg = config::defaults();
        let big = DynamicImage::ImageRgb8(RgbImage::from_fn(200, 150, |x, y| {
            Rgb([(x % 255) as u8, (y % 255) as u8, 42])
        }));
        let mut big_png = Cursor::new(Vec::new());
        big.write_to(&mut big_png, ImageFormat::Png).unwrap();
        let big_bytes = big_png.into_inner();

        let tiny = DynamicImage::ImageRgb8(RgbImage::from_fn(10, 10, |_, _| Rgb([1, 2, 3])));
        let mut tiny_png = Cursor::new(Vec::new());
        tiny.write_to(&mut tiny_png, ImageFormat::Png).unwrap();
        let tiny_bytes = tiny_png.into_inner();

        let truncated = big_bytes[..big_bytes.len() / 2].to_vec();
        let svg = b"<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'></svg>".to_vec();

        let make_doc = || {
            Document {
            markdown: "![](.markitai/assets/a.png)\n![](.markitai/assets/dup.png)\n![](.markitai/assets/tiny.png)\n![](.markitai/assets/bad.png)\n![](.markitai/assets/vec.svg)\n".into(),
            assets: vec![
                Asset { name: "a.png".into(), bytes: big_bytes.clone() },
                Asset { name: "dup.png".into(), bytes: big_bytes.clone() },
                Asset { name: "tiny.png".into(), bytes: tiny_bytes.clone() },
                Asset { name: "bad.png".into(), bytes: truncated.clone() },
                Asset { name: "vec.svg".into(), bytes: svg.clone() },
            ],
            ..Default::default()
        }
        };

        let mut retained = make_doc();
        prepare_assets_with_mode(&mut retained, &cfg, true);

        let mut fast = make_doc();
        prepare_assets_with_mode(&mut fast, &cfg, false);

        assert_eq!(fast.markdown, retained.markdown);
        assert_eq!(fast.warnings, retained.warnings);
    }

    #[test]
    fn fast_encodable_extension_rejects_zero_dims_and_float32_png() {
        let mut cfg = config::defaults();
        cfg["image"]["format"] = serde_json::json!("png");
        assert_eq!(
            fast_encodable_extension(0, 100, image::ColorType::Rgb8, &cfg, false),
            None
        );
        assert_eq!(
            fast_encodable_extension(100, 100, image::ColorType::Rgb32F, &cfg, false),
            None
        );
        assert_eq!(
            fast_encodable_extension(100, 100, image::ColorType::Rgba32F, &cfg, true),
            None
        );
        assert_eq!(
            fast_encodable_extension(100, 100, image::ColorType::Rgb8, &cfg, false),
            Some("png")
        );
    }

    #[test]
    fn standard_600dpi_a4_scan_decodes_and_fits_ocr_budget_while_over_64mp_is_rejected() {
        // 600-DPI A4 flatbed scan (4961 x 7016 = 34.81 MP) encoded as a tiny
        // 1-bit grayscale PNG (~10 KB) to exercise the exact >32 MP <=64 MP path.
        let (w, h) = (4961u32, 7016u32);
        let mut a4_png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut a4_png, w, h);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::One);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder.write_header().unwrap();
            let row_bytes = (w as usize).div_ceil(8);
            writer
                .write_image_data(&vec![0xFFu8; row_bytes * h as usize])
                .unwrap();
        }
        assert_eq!(preview_size(&a4_png).unwrap(), (w, h));
        let (decoded, _) = decode(&a4_png).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (w, h));
        let fitted = fit_within_max_pixels(decoded.into_rgb8());
        let fitted_pixels = u64::from(fitted.width()) * u64::from(fitted.height());
        assert!(fitted_pixels <= MAX_PIXELS && fitted_pixels > MAX_PIXELS * 95 / 100);
        // Over 64 MP is rejected before pixel allocation.
        let mut bomb = Vec::new();
        let mut encoder = png::Encoder::new(&mut bomb, 9_000, 8_000);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_chunk(
                png::chunk::IDAT,
                &[120, 156, 99, 96, 96, 96, 0, 0, 0, 4, 0, 1],
            )
            .unwrap();
        writer.finish().unwrap();
        let err = decode(&bomb).unwrap_err().to_string();
        assert!(err.contains("64 million") && err.contains("limit"), "{err}");
    }

    #[test]
    fn fit_dims_within_max_pixels_handles_extreme_aspect_ratios_in_o1() {
        for (w, h) in [
            (64_000_000, 1),
            (1, 64_000_000),
            (u32::MAX, 1),
            (1, u32::MAX),
            (4_961, 7_016),
            (8_000, 8_000),
            (65_535, 976),
        ] {
            let (nw, nh) = fit_dims_within_max_pixels(w, h, MAX_PIXELS);
            assert!(nw >= 1 && nh >= 1, "{w}x{h} => {nw}x{nh}");
            assert!(
                u64::from(nw) * u64::from(nh) <= MAX_PIXELS,
                "{w}x{h} => {nw}x{nh}"
            );
        }
        assert_eq!(
            fit_dims_within_max_pixels(64_000_000, 1, MAX_PIXELS),
            (MAX_PIXELS as u32, 1)
        );
        assert_eq!(
            fit_dims_within_max_pixels(1, 64_000_000, MAX_PIXELS),
            (1, MAX_PIXELS as u32)
        );
    }

    #[test]
    fn extreme_dimension_and_rgba16_decoded_memory_limits_reject_before_allocation() {
        let mut strip = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut strip, 64_000_000, 1);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_chunk(png::chunk::IDAT, &[120, 156, 3, 0, 0, 0, 0, 1])
                .unwrap();
            writer.finish().unwrap();
        }
        let dim_err = decode(&strip).unwrap_err().to_string();
        assert!(
            dim_err.contains("dimension limit") && dim_err.contains("65535"),
            "{dim_err}"
        );
        let size_err = preview_size(&strip).unwrap_err().to_string();
        assert!(
            size_err.contains("dimension limit") && size_err.contains("65535"),
            "{size_err}"
        );

        let mut rgba16 = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut rgba16, 8_000, 8_000);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Sixteen);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_chunk(png::chunk::IDAT, &[120, 156, 3, 0, 0, 0, 0, 1])
                .unwrap();
            writer.finish().unwrap();
        }
        let mem_err = decode(&rgba16).unwrap_err().to_string();
        assert!(
            mem_err.contains("256 MiB") && mem_err.contains("memory limit"),
            "{mem_err}"
        );
        let preview_mem_err = preview_size(&rgba16).unwrap_err().to_string();
        assert!(
            preview_mem_err.contains("256 MiB") && preview_mem_err.contains("memory limit"),
            "{preview_mem_err}"
        );
    }
}

#[cfg(test)]
mod bounded_fixture_io {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/support/bounded_read.rs"
    ));
}
