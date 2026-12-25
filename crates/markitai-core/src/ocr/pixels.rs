// Off macOS the portable engine decodes images here; the PNG hand-over and
// enlarged copies live in `markitai_vision::pixels`.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use super::Result;
use crate::images::ImageBytes;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Rgb, RgbImage};
pub(super) use markitai_vision::pixels::Prepared;

const MAX_INPUT: usize = 64 * 1024 * 1024;
#[cfg(test)]
pub(super) use crate::images::MAX_PIXELS;

/// An image that cannot be prepared as given: the file's failure, not that of reading
/// its text.
fn unreadable(message: &str) -> crate::Error {
    crate::Error::Conversion(format!("Local OCR: {message}"))
}

// Readers decode with `upright` and keep the pixels (`ocr::with_pixels`);
// only tests hand encoded bytes over in one step.
#[cfg(test)]
pub(super) fn prepare(bytes: &[u8]) -> Result<Prepared> {
    prepare_rgb(upright(bytes)?)
}

pub(crate) fn check_input_size(bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() || bytes.len() > MAX_INPUT {
        return Err(unreadable("image input is empty or exceeds 64 MiB"));
    }
    Ok(())
}

/// The pixels of an encoded image, within the input, pixel and decoder
/// allocation limits, with its EXIF orientation applied and alpha
/// composited over white.
pub(super) fn upright(bytes: &[u8]) -> Result<RgbImage> {
    check_input_size(bytes)?;
    let mut reader = ImageReader::new(ImageBytes::new(bytes))
        .with_guessed_format()
        .map_err(|_| unreadable("cannot identify image encoding"))?;
    if reader.format() == Some(ImageFormat::Tiff) {
        let tiff = tiff::decoder::Decoder::new(ImageBytes::new(bytes))
            .map_err(|_| unreadable("cannot decode TIFF image"))?;
        if tiff.more_images() {
            return Err(crate::Error::Unsupported(
                "Local OCR of multi-page TIFF images is not implemented".into(),
            ));
        }
    }
    let mut limits = crate::images::decode_limits();
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|err| {
        unreadable(crate::images::limit_error_message(&err).unwrap_or("cannot decode image"))
    })?;
    crate::images::validate_decoder_budget(&mut decoder, &mut limits).map_err(unreadable)?;
    let orientation = decoder
        .orientation()
        .map_err(|_| unreadable("cannot read image orientation"))?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(|err| {
        unreadable(crate::images::limit_error_message(&err).unwrap_or("cannot decode image pixels"))
    })?;
    image.apply_orientation(orientation);
    let rgb = if image.color().has_alpha() {
        let rgba = image.into_rgba8();
        RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let pixel = rgba.get_pixel(x, y).0;
            let alpha = u32::from(pixel[3]);
            Rgb([0, 1, 2].map(|channel| {
                ((u32::from(pixel[channel]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
            }))
        })
    } else {
        image.into_rgb8()
    };
    Ok(crate::images::fit_within_max_pixels(rgb))
}

/// Check pixels a renderer passes as `prepare_rgb` does.
#[cfg_attr(target_os = "macos", allow(dead_code))] // Only the portable engine checks alone.
pub(super) fn check_rgb(rgb: &RgbImage) -> Result<()> {
    markitai_vision::pixels::check_rgb(rgb).map_err(Into::into)
}

/// Accept upright RGB pixels already composited on white by the renderer.
pub(super) fn prepare_rgb(rgb: RgbImage) -> Result<Prepared> {
    markitai_vision::pixels::prepare_rgb(rgb).map_err(Into::into)
}

#[cfg(test)]
pub(super) fn encode_test_image(image: DynamicImage) -> Vec<u8> {
    let mut buffer = std::io::Cursor::new(Vec::new());
    image.write_to(&mut buffer, ImageFormat::Png).unwrap();
    buffer.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_preserves_resolution_and_composites_alpha_on_white() {
        let rgba = image::RgbaImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                image::Rgba([0, 0, 0, 0])
            } else {
                image::Rgba([200, 10, 20, 128])
            }
        });
        let result = prepare(&encode_test_image(DynamicImage::ImageRgba8(rgba))).unwrap();
        assert_eq!((result.width, result.height), (2, 1));
        let decoded = image::load_from_memory(&result.png).unwrap().into_rgb8();
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(decoded.get_pixel(1, 0).0, [227, 132, 137]);
        let text = prepare(include_bytes!("fixtures/english.png")).unwrap();
        assert_eq!((text.width, text.height), (819, 301));
    }

    #[test]
    fn malformed_and_oversized_images_fail_before_pixel_allocation() {
        assert!(prepare(&[]).is_err());
        // The file's failure, not one of reading its text.
        assert!(matches!(
            prepare(b"no image"),
            Err(crate::Error::Conversion(_))
        ));
        let mut header = vec![0u8; 54];
        header[..2].copy_from_slice(b"BM");
        header[10..14].copy_from_slice(&54u32.to_le_bytes());
        header[14..18].copy_from_slice(&40u32.to_le_bytes());
        header[18..22].copy_from_slice(&100_000i32.to_le_bytes());
        header[22..26].copy_from_slice(&100_000i32.to_le_bytes());
        header[26..28].copy_from_slice(&1u16.to_le_bytes());
        header[28..30].copy_from_slice(&24u16.to_le_bytes());
        assert!(prepare(&header).is_err());
    }

    #[test]
    fn rendered_rgb_and_encoded_fixture_deliver_identical_normalized_pixels() {
        let fixture = include_bytes!("fixtures/english.png");
        let rgb = image::load_from_memory(fixture).unwrap().into_rgb8();
        let expected = rgb.clone();
        let encoded = prepare(fixture).unwrap();
        let rendered = prepare_rgb(rgb).unwrap();
        assert_eq!((rendered.width, rendered.height), (819, 301));
        assert_eq!(rendered.png, encoded.png);
        assert_eq!(
            image::load_from_memory(&rendered.png).unwrap().into_rgb8(),
            expected
        );
    }

    #[test]
    fn upright_accepts_600dpi_a4_scan_and_fits_within_32mp_while_rejecting_over_64mp() {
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
        let rgb = upright(&a4_png).unwrap();
        let pixels = u64::from(rgb.width()) * u64::from(rgb.height());
        assert!(pixels <= MAX_PIXELS, "{pixels}");
        assert!(check_rgb(&rgb).is_ok());

        // 72 MP BMP header bomb is rejected before allocation.
        let mut bmp = vec![0u8; 54];
        bmp[..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&9_000i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&8_000i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        let err = upright(&bmp).unwrap_err().to_string();
        assert!(
            err.contains("64 million") && err.contains("pixel limit"),
            "{err}"
        );

        // 64_000_000 x 1 extreme dimension strip is rejected by dimension cap before allocation.
        let mut strip_png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut strip_png, 64_000_000, 1);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_chunk(png::chunk::IDAT, &[120, 156, 3, 0, 0, 0, 0, 1])
                .unwrap();
            writer.finish().unwrap();
        }
        let dim_err = upright(&strip_png).unwrap_err().to_string();
        assert!(
            dim_err.contains("dimension limit") && dim_err.contains("65535"),
            "{dim_err}"
        );

        // 8000 x 8000 16-bit RGBA (512,000,000 bytes ~ 488.28 MiB > 256 MiB) is rejected
        // by the decoded-memory cap before allocating pixels.
        let mut rgba16_png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut rgba16_png, 8_000, 8_000);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Sixteen);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_chunk(png::chunk::IDAT, &[120, 156, 3, 0, 0, 0, 0, 1])
                .unwrap();
            writer.finish().unwrap();
        }
        let mem_err = upright(&rgba16_png).unwrap_err().to_string();
        assert!(
            mem_err.contains("256 MiB") && mem_err.contains("memory limit"),
            "{mem_err}"
        );
    }
}
