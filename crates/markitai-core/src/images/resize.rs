//! Lanczos3 and triangle resampling of 8-bit images that gives the bytes `image`'s
//! `DynamicImage::resize` does, with the same arithmetic, on several threads
//! and one row at a time. `image` resizes pixel by pixel through generic
//! accessors and keeps a full-size `f32` RGBA intermediate (70 MB for a
//! 2458 x 1766 picture); the tests below hold this to its output exactly.

use image::{ImageBuffer, Pixel, RgbImage};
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

/// Resize one image within the caller's worker budget.
pub(crate) fn lanczos3_rgb_with_threads(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    new_width: u32,
    new_height: u32,
    workers: impl Into<Workers>,
) -> RgbImage {
    resample(
        pixels,
        width,
        channels,
        &taps(height, new_height, 3.0, lanczos3),
        &taps(width, new_width, 3.0, lanczos3),
        workers.into(),
    )
}

/// Resize each channel independently and retain the input color space.
/// As in DynamicImage::resize, compositing happens *after* rounding.
pub(super) fn lanczos3_packed<const N: usize, P: Pixel<Subpixel = u8>>(
    input: &ImageBuffer<P, Vec<u8>>,
    width: u32,
    height: u32,
    workers: Workers,
) -> ImageBuffer<P, Vec<u8>> {
    assert_eq!(N, usize::from(P::CHANNEL_COUNT));
    let bytes = resample_bytes::<N>(
        input.as_raw(),
        input.width(),
        N,
        &taps(input.height(), height, 3.0, lanczos3),
        &taps(input.width(), width, 3.0, lanczos3),
        workers,
    );
    let mut out = ImageBuffer::from_raw(width, height, bytes).expect("rows fill the buffer");
    out.set_color_space(input.color_space())
        .expect("same pixel type");
    out
}

#[derive(Clone)]
pub(crate) enum Workers {
    Scoped(usize),
    #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
    Pool(std::sync::Arc<rayon::ThreadPool>),
}

impl From<usize> for Workers {
    fn from(limit: usize) -> Self {
        Self::Scoped(limit)
    }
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
    let bytes = resample_bytes::<3>(pixels, width, channels, vertical, horizontal, workers);
    RgbImage::from_raw(new_width, new_height, bytes).expect("rows fill the buffer")
}

fn resample_bytes<const N: usize>(
    pixels: &[u8],
    width: u32,
    channels: usize,
    vertical: &[Taps],
    horizontal: &[Taps],
    workers: Workers,
) -> Vec<u8> {
    let new_height = vertical.len();
    let stride = width as usize * channels;
    let row_bytes = horizontal.len() * N;
    let mut out = vec![0u8; row_bytes * new_height];
    let render_band = |band_start: usize, rows: &mut [u8]| {
        let mut column = vec![0f32; width as usize * N];
        for (n, row) in rows.chunks_mut(row_bytes).enumerate() {
            let tap = &vertical[band_start + n];
            let src = &pixels[tap.left * stride..];
            if channels == N {
                // Seed the sum from two rows without clearing the buffer first.
                // Accumulate the remaining rows in the original order.
                let column = &mut column[..stride];
                let first = &src[..stride];
                if let [a, b, rest @ ..] = tap.weights.as_slice() {
                    let second = &src[stride..2 * stride];
                    for j in 0..stride {
                        column[j] = f32::from(first[j]) * a + f32::from(second[j]) * b;
                    }
                    for (&weight, source) in rest.iter().zip(src[2 * stride..].chunks_exact(stride))
                    {
                        for j in 0..stride {
                            column[j] += f32::from(source[j]) * weight;
                        }
                    }
                } else {
                    for j in 0..stride {
                        column[j] = f32::from(first[j]) * tap.weights[0];
                    }
                }
            } else {
                // Opaque RGBA is the only case with a dropped channel.
                debug_assert!(N == 3 && channels == 4);
                column.fill(0.0);
                for (&weight, source) in tap.weights.iter().zip(src.chunks_exact(stride)) {
                    for (sum, pixel) in column
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(source.as_chunks::<4>().0)
                    {
                        for c in 0..3 {
                            sum[c] += f32::from(pixel[c]) * weight;
                        }
                    }
                }
            }
            let pixels = column.as_chunks::<N>().0;
            for (out, tap) in row.as_chunks_mut::<N>().0.iter_mut().zip(horizontal) {
                let weights = &tap.weights;
                let src = &pixels[tap.left..tap.left + weights.len()];
                let dot = |len: usize| {
                    let mut t = [0f32; N];
                    for i in 0..len {
                        for c in 0..N {
                            t[c] += src[i][c] * weights[i];
                        }
                    }
                    t
                };
                // Give the compiler fixed bounds for common triangle and
                // Lanczos3 footprints without changing the addition order.
                let t = match weights.len() {
                    2 => dot(2),
                    3 => dot(3),
                    6 => dot(6),
                    7 => dot(7),
                    8 => dot(8),
                    n => dot(n),
                };
                // Rust float-to-integer casts saturate at the u8 limits.
                for c in 0..N {
                    out[c] = t[c].round() as u8;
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
    .min(new_height / 16 + 1);
    let rows_each = new_height.div_ceil(threads);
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::imageops::FilterType;
    use image::{DynamicImage, RgbaImage};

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
    fn gray_and_alpha_resampling_preserves_bytes_and_transfer_function() {
        for (w, h, nw, nh) in [(1, 85, 1, 51), (111, 3, 33, 1), (321, 219, 163, 103)] {
            let mut gray = image::GrayImage::from_raw(w, h, picture(w, h, 1)).unwrap();
            gray.set_transfer_function(image::metadata::CicpTransferCharacteristics::Linear);
            let alpha = image::GrayAlphaImage::from_raw(w, h, picture(w, h, 2)).unwrap();
            let luma = image::imageops::resize(&gray, nw, nh, FilterType::Lanczos3);
            let both = image::imageops::resize(&alpha, nw, nh, FilterType::Lanczos3);
            for workers in [Workers::Scoped(1), Workers::Scoped(4)] {
                let a = lanczos3_packed::<1, _>(&gray, nw, nh, workers.clone());
                let b = lanczos3_packed::<2, _>(&alpha, nw, nh, workers);
                assert_eq!(a.color_space(), luma.color_space());
                assert_eq!(a.as_raw(), luma.as_raw());
                assert_eq!(b.as_raw(), both.as_raw());
            }
        }
    }

    #[test]
    fn transparent_lanczos_matches_image_before_compositing() {
        for (w, h, nw, nh) in [
            (1, 100, 1, 37),
            (121, 1, 47, 1),
            (55, 61, 47, 53),
            (18, 14, 1, 1),
            (253, 151, 129, 73),
            (999, 14, 257, 14),
        ] {
            let mut rgba = RgbaImage::from_raw(w, h, picture(w, h, 4)).unwrap();
            for (i, pixel) in rgba.pixels_mut().enumerate() {
                pixel[3] = (i * 113) as u8;
            }
            rgba.set_transfer_function(image::metadata::CicpTransferCharacteristics::Linear);
            let expected = image::imageops::resize(&rgba, nw, nh, FilterType::Lanczos3);
            for threads in [1, 4] {
                let actual = lanczos3_packed::<4, _>(&rgba, nw, nh, Workers::Scoped(threads));
                assert_eq!(actual.color_space(), expected.color_space());
                assert!(actual.as_raw() == expected.as_raw(), "{w}x{h} => {nw}x{nh}");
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
