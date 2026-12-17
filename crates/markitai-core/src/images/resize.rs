//! Lanczos3 and triangle resampling of 8-bit RGB that gives the bytes `image`'s
//! `DynamicImage::resize` does, with the same arithmetic, on several threads
//! and one row at a time. `image` resizes pixel by pixel through generic
//! accessors and keeps a full-size `f32` RGBA intermediate (70 MB for a
//! 2458 x 1766 picture); the tests below hold this to its output exactly.

use image::RgbImage;
use std::f32::consts::PI;

/// Most threads one resize uses.
#[cfg(test)]
const THREADS: usize = 4;

fn sinc(t: f32) -> f32 {
    let a = t * PI;
    if t == 0.0 { 1.0 } else { a.sin() / a }
}

fn lanczos3(x: f32) -> f32 {
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// The source pixels `left..left + weights.len()` that output pixel `n`
/// along one axis is the weighted sum of.
struct Taps {
    left: usize,
    weights: Vec<f32>,
}

fn taps(length: u32, new_length: u32, radius: f32, kernel: impl Fn(f32) -> f32) -> Vec<Taps> {
    let ratio = length as f32 / new_length as f32;
    let sratio = if ratio < 1.0 { 1.0 } else { ratio };
    let support = radius * sratio;
    (0..new_length)
        .map(|n| {
            let input = (n as f32 + 0.5) * ratio;
            let left = ((input - support).floor() as i64).clamp(0, i64::from(length) - 1);
            let right = ((input + support).ceil() as i64).clamp(left + 1, i64::from(length));
            let input = input - 0.5;
            let mut weights: Vec<f32> = (left..right)
                .map(|i| kernel((i as f32 - input) / sratio))
                .collect();
            let mut sum = 0.0;
            for weight in &weights {
                sum += weight;
            }
            for weight in &mut weights {
                *weight /= sum;
            }
            // Triangle support often reaches a zero tap on either side.
            // All source samples are finite. Discarding those terms leaves
            // the order of the nonzero additions unchanged.
            let mut left = left as usize;
            if weights.first() == Some(&0.) {
                left += 1;
                weights.remove(0);
            }
            if weights.last() == Some(&0.) {
                weights.pop();
            }
            Taps { left, weights }
        })
        .collect()
}

/// The size `DynamicImage::resize` gives an image fitted inside
/// `width` x `height` (aspect ratio kept, never a zero side).
pub(super) fn fit(from: (u32, u32), width: u32, height: u32) -> (u32, u32) {
    let ratio = f64::min(
        f64::from(width) / f64::from(from.0),
        f64::from(height) / f64::from(from.1),
    );
    let side =
        |n: u32| ((f64::from(n) * ratio).round() as u64).clamp(1, u64::from(u32::MAX)) as u32;
    (side(from.0), side(from.1))
}

/// `pixels` (`width` x `height`, `channels` bytes per pixel, the first three
/// of them red, green and blue) resized to `new_width` x `new_height`.
#[cfg(test)]
pub(crate) fn lanczos3_rgb(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    new_width: u32,
    new_height: u32,
) -> RgbImage {
    lanczos3_rgb_with_threads(
        pixels, width, height, channels, new_width, new_height, THREADS,
    )
}

/// Same as [`lanczos3_rgb`] with an explicit cap on worker threads (callers
/// already running one image per thread pass `1` to avoid nested thread-pool
/// oversubscription).
pub(crate) fn lanczos3_rgb_with_threads(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    new_width: u32,
    new_height: u32,
    max_threads: usize,
) -> RgbImage {
    resample(
        pixels,
        width,
        channels,
        &taps(height, new_height, 3.0, lanczos3),
        &taps(width, new_width, 3.0, lanczos3),
        Workers::Scoped(max_threads),
    )
}

enum Workers {
    Scoped(usize),
    #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
    Pool(std::sync::Arc<rayon::ThreadPool>),
}

/// Use the OCR models' triangle kernel with the same row buffers. The
/// dimensions and input pixel count have already been checked by OCR.
#[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
pub(crate) fn triangle_rgb(
    image: &RgbImage,
    width: u32,
    height: u32,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> RgbImage {
    let triangle = |x: f32| (1.0 - x.abs()).max(0.0);
    resample(
        image.as_raw(),
        image.width(),
        3,
        &taps(image.height(), height, 1.0, triangle),
        &taps(image.width(), width, 1.0, triangle),
        pool.map_or(Workers::Scoped(1), Workers::Pool),
    )
}

fn resample(
    pixels: &[u8],
    width: u32,
    channels: usize,
    vertical: &[Taps],
    horizontal: &[Taps],
    workers: Workers,
) -> RgbImage {
    let new_width = horizontal.len() as u32;
    let new_height = vertical.len() as u32;
    let stride = width as usize * channels;
    let row_bytes = new_width as usize * 3;
    let mut out = vec![0u8; row_bytes * new_height as usize];
    let render_band = |band_start: usize, rows: &mut [u8]| {
        let mut column = vec![0f32; width as usize * 3];
        for (n, row) in rows.chunks_mut(row_bytes).enumerate() {
            column.fill(0.0);
            let tap = &vertical[band_start + n];
            for (i, &weight) in tap.weights.iter().enumerate() {
                let source = &pixels[(tap.left + i) * stride..][..stride];
                if channels == 3 {
                    // Packed RGB: the whole scan line is one contiguous sum.
                    for (sum, &byte) in column.iter_mut().zip(source) {
                        *sum += f32::from(byte) * weight;
                    }
                    continue;
                }
                for (sum, pixel) in column
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(source.chunks_exact(channels))
                {
                    sum[0] += f32::from(pixel[0]) * weight;
                    sum[1] += f32::from(pixel[1]) * weight;
                    sum[2] += f32::from(pixel[2]) * weight;
                }
            }
            let pixels = column.as_chunks::<3>().0;
            for (out, tap) in row.as_chunks_mut::<3>().0.iter_mut().zip(horizontal) {
                let mut t = [0f32; 3];
                let src = &pixels[tap.left..tap.left + tap.weights.len()];
                for (&[r, g, b], &weight) in src.iter().zip(&tap.weights) {
                    t[0] += r * weight;
                    t[1] += g * weight;
                    t[2] += b * weight;
                }
                for (byte, value) in out.iter_mut().zip(t) {
                    *byte = value.clamp(0.0, 255.0).round() as u8;
                }
            }
        }
    };
    let threads = match &workers {
        Workers::Scoped(limit) if *limit <= 1 => 1,
        Workers::Scoped(limit) => crate::available_parallelism().min(*limit),
        #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
        Workers::Pool(pool) => pool.current_num_threads(),
    }
    .min(new_height as usize / 16 + 1);
    let rows_each = (new_height as usize).div_ceil(threads);
    match workers {
        _ if threads == 1 => render_band(0, &mut out),
        Workers::Scoped(_) => std::thread::scope(|scope| {
            for (band, rows) in out.chunks_mut(rows_each * row_bytes).enumerate() {
                let band_start = band * rows_each;
                let render_band = &render_band;
                scope.spawn(move || render_band(band_start, rows));
            }
        }),
        #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
        Workers::Pool(pool) => {
            use rayon::prelude::*;
            pool.install(|| {
                out.par_chunks_mut(rows_each * row_bytes)
                    .enumerate()
                    .for_each(|(band, rows)| render_band(band * rows_each, rows))
            });
        }
    }
    RgbImage::from_raw(new_width, new_height, out).expect("rows fill the buffer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;
    use image::imageops::FilterType;

    /// A busy picture: smooth ramps with hard edges and noise.
    fn picture(width: u32, height: u32, channels: usize) -> Vec<u8> {
        let mut state = 0x2545_f491_u32;
        let mut bytes = Vec::new();
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let edge = if (x / 7 + y / 5) % 3 == 0 { 255 } else { 0 };
                let mut pixel = [
                    (x * 255 / width) as u8,
                    ((y * 255 / height) as u8).wrapping_add((state >> 28) as u8),
                    edge,
                    255,
                ];
                pixel[2] = pixel[2].wrapping_add((state >> 24) as u8 & 3);
                bytes.extend_from_slice(&pixel[..channels]);
            }
        }
        bytes
    }

    #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
    #[test]
    fn triangle_matches_image_for_up_down_and_single_axis_scaling() {
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        for (w, h, nw, nh) in [
            (1, 1, 9, 11),
            (1, 32, 19, 48),
            (32, 1, 9, 12),
            (17, 8, 17, 8),
            (200, 96, 100, 48),
            (302, 203, 127, 131),
            (361, 57, 1, 1),
            (93, 19, 88, 48),
            (1003, 11, 511, 11),
            (2048, 233, 1600, 192),
            (117, 47, 220, 48),
            (70, 56, 70, 31),
        ] {
            let image = RgbImage::from_raw(w, h, picture(w, h, 3)).unwrap();
            let expected = image::imageops::resize(&image, nw, nh, FilterType::Triangle);
            for workers in [None, Some(pool.clone())] {
                let out = triangle_rgb(&image, nw, nh, workers);
                assert!(out == expected, "{w}x{h} => {nw}x{nh}");
            }
        }
    }

    #[test]
    fn resizing_gives_the_bytes_of_the_image_crates_lanczos3() {
        for (width, height, bound_w, bound_h) in [
            (301, 203, 128, 99_999),
            (97, 131, 50, 40),
            (1000, 30, 640, 99_999),
            (64, 900, 99_999, 128),
            (500, 400, 499, 399),
            (33, 33, 1, 1),
            (20, 600, 7, 99_999),
        ] {
            for channels in [3, 4] {
                let bytes = picture(width, height, channels);
                let expected = if channels == 3 {
                    DynamicImage::ImageRgb8(
                        RgbImage::from_raw(width, height, bytes.clone()).unwrap(),
                    )
                } else {
                    DynamicImage::ImageRgba8(
                        image::RgbaImage::from_raw(width, height, bytes.clone()).unwrap(),
                    )
                }
                .resize(bound_w, bound_h, FilterType::Lanczos3)
                .to_rgb8();
                let (new_width, new_height) = fit((width, height), bound_w, bound_h);
                assert_eq!(
                    (new_width, new_height),
                    expected.dimensions(),
                    "{width}x{height} in {bound_w}x{bound_h}"
                );
                let ours = lanczos3_rgb(&bytes, width, height, channels, new_width, new_height);
                assert!(
                    ours.as_raw() == expected.as_raw(),
                    "{width}x{height} in {bound_w}x{bound_h}, {channels} channels"
                );
            }
        }
    }
}
