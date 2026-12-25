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

/// Bounded per-worker scratch limits so degenerate ultra-wide or ultra-tall
/// inputs never allocate gigabyte-scale tap tables or `f32` column buffers.
const MAX_COLUMN_PIXELS: usize = 16_384;
const HORIZ_TILE_OUT: usize = 8_192;
const MAX_TAP_WEIGHTS: usize = 16_384;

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

fn triangle(x: f32) -> f32 {
    (1.0 - x.abs()).max(0.0)
}

#[derive(Clone, Copy)]
struct AxisSpec {
    length: u32,
    new_length: u32,
    radius: f32,
    kernel: fn(f32) -> f32,
}

#[derive(Clone, Copy)]
struct TapSpan {
    left: usize,
    start: usize,
    len: usize,
}

/// Flat arena storing a bounded chunk of resampling taps without a separate
/// heap allocation per output pixel.
#[derive(Default)]
struct TapTable {
    spans: Vec<TapSpan>,
    weights: Vec<f32>,
}

impl TapTable {
    fn clear(&mut self) {
        self.spans.clear();
        self.weights.clear();
    }
}

impl AxisSpec {
    #[inline]
    fn raw_range(self, n: u32) -> (i64, i64, f32, f32) {
        let ratio = self.length as f32 / self.new_length as f32;
        let sratio = if ratio < 1.0 { 1.0 } else { ratio };
        let support = self.radius * sratio;
        let input = (n as f32 + 0.5) * ratio;
        let left = ((input - support).floor() as i64).clamp(0, i64::from(self.length) - 1);
        let right = ((input + support).ceil() as i64).clamp(left + 1, i64::from(self.length));
        (left, right, input - 0.5, sratio)
    }

    /// Populate `weights` with normalized, zero-trimmed tap weights for output
    /// index `n` and return `left`. Caller ensures `right - left <= MAX_TAP_WEIGHTS`.
    fn fill_tap(self, n: u32, weights: &mut Vec<f32>) -> usize {
        weights.clear();
        let (left, right, input, sratio) = self.raw_range(n);
        let kernel = self.kernel;
        let mut sum = 0.0f32;
        for i in left..right {
            let weight = kernel((i as f32 - input) / sratio);
            sum += weight;
            weights.push(weight);
        }
        for weight in weights.iter_mut() {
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
        left
    }

    /// Append the normalized, zero-trimmed tap for output index `n` into `table`.
    fn push_tap(self, n: u32, table: &mut TapTable) {
        let (left, right, input, sratio) = self.raw_range(n);
        let kernel = self.kernel;
        let start = table.weights.len();
        let mut sum = 0.0f32;
        for i in left..right {
            let weight = kernel((i as f32 - input) / sratio);
            sum += weight;
            table.weights.push(weight);
        }
        for weight in &mut table.weights[start..] {
            *weight /= sum;
        }
        let mut left = left as usize;
        let mut w_start = start;
        let mut w_end = table.weights.len();
        if w_start < w_end && table.weights[w_start] == 0.0 {
            left += 1;
            w_start += 1;
        }
        if w_start < w_end && table.weights[w_end - 1] == 0.0 {
            w_end -= 1;
        }
        table.spans.push(TapSpan {
            left,
            start: w_start,
            len: w_end - w_start,
        });
    }

    fn fill_table(self, start: u32, end: u32, table: &mut TapTable) {
        table.clear();
        for n in start..end {
            self.push_tap(n, table);
        }
    }

    /// Sum of unnormalized weights for streaming taps whose support exceeds
    /// `MAX_TAP_WEIGHTS`.
    fn weight_sum(self, left: i64, right: i64, input: f32, sratio: f32) -> f32 {
        let kernel = self.kernel;
        let mut sum = 0.0f32;
        for i in left..right {
            sum += kernel((i as f32 - input) / sratio);
        }
        sum
    }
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
        AxisSpec {
            length: height,
            new_length: new_height,
            radius: 3.0,
            kernel: lanczos3,
        },
        AxisSpec {
            length: width,
            new_length: new_width,
            radius: 3.0,
            kernel: lanczos3,
        },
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
        AxisSpec {
            length: input.height(),
            new_length: height,
            radius: 3.0,
            kernel: lanczos3,
        },
        AxisSpec {
            length: input.width(),
            new_length: width,
            radius: 3.0,
            kernel: lanczos3,
        },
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

/// Triangle resampling of an 8-bit RGB image with bounded scratch buffers
/// across all platforms.
pub(crate) fn triangle_rgb_with_threads(
    image: &RgbImage,
    width: u32,
    height: u32,
    workers: impl Into<Workers>,
) -> RgbImage {
    resample(
        image.as_raw(),
        image.width(),
        3,
        AxisSpec {
            length: image.height(),
            new_length: height,
            radius: 1.0,
            kernel: triangle,
        },
        AxisSpec {
            length: image.width(),
            new_length: width,
            radius: 1.0,
            kernel: triangle,
        },
        workers.into(),
    )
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
    triangle_rgb_with_threads(
        image,
        width,
        height,
        pool.map_or(Workers::Scoped(1), Workers::Pool),
    )
}

fn resample(
    pixels: &[u8],
    width: u32,
    channels: usize,
    vertical: AxisSpec,
    horizontal: AxisSpec,
    workers: Workers,
) -> RgbImage {
    let bytes = resample_bytes::<3>(pixels, width, channels, vertical, horizontal, workers);
    RgbImage::from_raw(horizontal.new_length, vertical.new_length, bytes)
        .expect("rows fill the buffer")
}

#[derive(Clone, Copy)]
struct SourcePlane<'a> {
    pixels: &'a [u8],
    stride: usize,
    channels: usize,
}

/// Blend vertically into `column[..col_w * N]` for source columns
/// `src_x0..src_x0 + col_w` at output row `y_out`.
fn blend_vertical_range<const N: usize>(
    source: SourcePlane<'_>,
    vertical: AxisSpec,
    y_out: u32,
    src_x0: usize,
    col_w: usize,
    v_weights: &mut Vec<f32>,
    column: &mut [f32],
) {
    let SourcePlane {
        pixels,
        stride,
        channels,
    } = source;
    let (v_left_i64, v_right_i64, v_input, v_sratio) = vertical.raw_range(y_out);
    let col_len = col_w * N;
    let column = &mut column[..col_len];
    let x_byte_off = src_x0 * channels;
    let src_row_bytes = col_w * channels;

    if (v_right_i64 - v_left_i64) as usize <= MAX_TAP_WEIGHTS {
        let v_left = vertical.fill_tap(y_out, v_weights);
        let src_base = &pixels[v_left * stride..];
        if channels == N {
            let first = &src_base[x_byte_off..x_byte_off + col_len];
            if let [a, b, rest @ ..] = v_weights.as_slice() {
                let second = &src_base[stride + x_byte_off..stride + x_byte_off + col_len];
                for j in 0..col_len {
                    column[j] = f32::from(first[j]) * a + f32::from(second[j]) * b;
                }
                for (k, &weight) in rest.iter().enumerate() {
                    let row_off = (k + 2) * stride + x_byte_off;
                    let source = &src_base[row_off..row_off + col_len];
                    for j in 0..col_len {
                        column[j] += f32::from(source[j]) * weight;
                    }
                }
            } else {
                let a = v_weights[0];
                for j in 0..col_len {
                    column[j] = f32::from(first[j]) * a;
                }
            }
        } else {
            // Opaque RGBA is the only case with a dropped channel.
            debug_assert!(N == 3 && channels == 4);
            column.fill(0.0);
            for (k, &weight) in v_weights.iter().enumerate() {
                let row_off = k * stride + x_byte_off;
                let source = &src_base[row_off..row_off + src_row_bytes];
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
        return;
    }

    // Streaming fallback for extreme vertical downscale (support > MAX_TAP_WEIGHTS):
    // uses O(1) tap scratch while preserving left-to-right f32 accumulation order.
    let sum = vertical.weight_sum(v_left_i64, v_right_i64, v_input, v_sratio);
    let kernel = vertical.kernel;
    let mut seeded = false;
    if channels != N {
        column.fill(0.0);
    }
    for i in v_left_i64..v_right_i64 {
        let weight = kernel((i as f32 - v_input) / v_sratio) / sum;
        if weight == 0.0 && (i == v_left_i64 || i == v_right_i64 - 1) {
            continue;
        }
        let row_off = i as usize * stride + x_byte_off;
        if channels == N {
            let source = &pixels[row_off..row_off + col_len];
            if !seeded {
                for j in 0..col_len {
                    column[j] = f32::from(source[j]) * weight;
                }
                seeded = true;
            } else {
                for j in 0..col_len {
                    column[j] += f32::from(source[j]) * weight;
                }
            }
        } else {
            debug_assert!(N == 3 && channels == 4);
            let source = &pixels[row_off..row_off + src_row_bytes];
            for (sum_px, pixel) in column
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(source.as_chunks::<4>().0)
            {
                for c in 0..3 {
                    sum_px[c] += f32::from(pixel[c]) * weight;
                }
            }
        }
    }
}

#[inline]
fn horizontal_dot<const N: usize>(src: &[[f32; N]], weights: &[f32]) -> [f32; N] {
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
    match weights.len() {
        2 => dot(2),
        3 => dot(3),
        6 => dot(6),
        7 => dot(7),
        8 => dot(8),
        n => dot(n),
    }
}

fn resample_bytes<const N: usize>(
    pixels: &[u8],
    width: u32,
    channels: usize,
    vertical: AxisSpec,
    horizontal: AxisSpec,
    workers: Workers,
) -> Vec<u8> {
    let new_width = horizontal.new_length as usize;
    let new_height = vertical.new_length as usize;
    let source = SourcePlane {
        pixels,
        stride: width as usize * channels,
        channels,
    };
    let row_bytes = new_width * N;
    let mut out = vec![0u8; row_bytes * new_height];

    // Precompute one flat shared horizontal TapTable when the whole row fits
    // inside the bounded scratch ceiling; otherwise tile horizontally per band.
    let shared_horiz = if width as usize <= MAX_COLUMN_PIXELS && new_width <= HORIZ_TILE_OUT {
        let mut table = TapTable::default();
        horizontal.fill_table(0, horizontal.new_length, &mut table);
        Some(table)
    } else {
        None
    };

    let render_band = |band_start: usize, rows: &mut [u8]| {
        let mut v_weights = Vec::new();
        if let Some(h_table) = shared_horiz.as_ref() {
            let mut column = vec![0f32; width as usize * N];
            for (n, row) in rows.chunks_mut(row_bytes).enumerate() {
                blend_vertical_range::<N>(
                    source,
                    vertical,
                    (band_start + n) as u32,
                    0,
                    width as usize,
                    &mut v_weights,
                    &mut column,
                );
                let col_pixels = column.as_chunks::<N>().0;
                for (out_px, span) in row.as_chunks_mut::<N>().0.iter_mut().zip(&h_table.spans) {
                    let weights = &h_table.weights[span.start..span.start + span.len];
                    let src = &col_pixels[span.left..span.left + span.len];
                    let t = horizontal_dot(src, weights);
                    // Rust float-to-integer casts saturate at the u8 limits.
                    for c in 0..N {
                        out_px[c] = t[c].round() as u8;
                    }
                }
            }
            return;
        }

        // Tiled horizontal resampling for ultra-wide inputs or outputs:
        // bounds both `column` (<= MAX_COLUMN_PIXELS * N f32s) and `h_table`
        // (<= HORIZ_TILE_OUT spans) per worker thread.
        let mut column = Vec::<f32>::new();
        let mut h_table = TapTable::default();
        let mut ox0 = 0usize;
        while ox0 < new_width {
            let (first_l, first_r, first_in, first_sr) = horizontal.raw_range(ox0 as u32);
            let first_span = (first_r - first_l) as usize;
            if first_span > MAX_COLUMN_PIXELS {
                // Extreme horizontal downscale: stream this single output pixel
                // across bounded source stripes while keeping exact left-to-right order.
                let sum = horizontal.weight_sum(first_l, first_r, first_in, first_sr);
                let h_kernel = horizontal.kernel;
                let stripe_cap = MAX_COLUMN_PIXELS;
                if column.len() < stripe_cap * N {
                    column.resize(stripe_cap * N, 0.0);
                }
                for (n, row) in rows.chunks_mut(row_bytes).enumerate() {
                    let y_out = (band_start + n) as u32;
                    let mut acc = [0f32; N];
                    let mut sx = first_l;
                    while sx < first_r {
                        let sx_end = (sx + stripe_cap as i64).min(first_r);
                        let col_w = (sx_end - sx) as usize;
                        blend_vertical_range::<N>(
                            source,
                            vertical,
                            y_out,
                            sx as usize,
                            col_w,
                            &mut v_weights,
                            &mut column,
                        );
                        let col_pixels = column[..col_w * N].as_chunks::<N>().0;
                        for (idx, px) in col_pixels.iter().enumerate() {
                            let i = sx + idx as i64;
                            let w = h_kernel((i as f32 - first_in) / first_sr) / sum;
                            if w == 0.0 && (i == first_l || i == first_r - 1) {
                                continue;
                            }
                            for c in 0..N {
                                acc[c] += px[c] * w;
                            }
                        }
                        sx = sx_end;
                    }
                    let dst = &mut row[ox0 * N..(ox0 + 1) * N];
                    for c in 0..N {
                        dst[c] = acc[c].round() as u8;
                    }
                }
                ox0 += 1;
                continue;
            }

            // Pick the largest tile `ox0..ox1` (up to `HORIZ_TILE_OUT`) whose
            // covered source columns fit in `MAX_COLUMN_PIXELS`.
            let max_ox1 = (ox0 + HORIZ_TILE_OUT).min(new_width);
            let mut lo = ox0 + 1;
            let mut hi = max_ox1;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                let (_, right, _, _) = horizontal.raw_range((mid - 1) as u32);
                if (right - first_l) as usize <= MAX_COLUMN_PIXELS {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let ox1 = lo;
            horizontal.fill_table(ox0 as u32, ox1 as u32, &mut h_table);
            let src_l = h_table.spans.first().map_or(0, |s| s.left);
            let src_r = h_table
                .spans
                .iter()
                .map(|s| s.left + s.len)
                .max()
                .unwrap_or(src_l);
            let col_w = src_r - src_l;
            if column.len() < col_w * N {
                column.resize(col_w * N, 0.0);
            }
            for (n, row) in rows.chunks_mut(row_bytes).enumerate() {
                blend_vertical_range::<N>(
                    source,
                    vertical,
                    (band_start + n) as u32,
                    src_l,
                    col_w,
                    &mut v_weights,
                    &mut column,
                );
                let col_pixels = column[..col_w * N].as_chunks::<N>().0;
                let dst_slice = &mut row[ox0 * N..ox1 * N];
                for (out_px, span) in dst_slice
                    .as_chunks_mut::<N>()
                    .0
                    .iter_mut()
                    .zip(&h_table.spans)
                {
                    let weights = &h_table.weights[span.start..span.start + span.len];
                    let rel_left = span.left - src_l;
                    let src = &col_pixels[rel_left..rel_left + span.len];
                    let t = horizontal_dot(src, weights);
                    for c in 0..N {
                        out_px[c] = t[c].round() as u8;
                    }
                }
            }
            ox0 = ox1;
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

    #[test]
    fn tiled_and_extreme_aspect_resampling_matches_image_crate_exactly() {
        // Exercises the horizontal tiled path (width > MAX_COLUMN_PIXELS and/or
        // new_width > HORIZ_TILE_OUT), the single-pixel striped horizontal
        // downscale path, and the streaming vertical downscale path.
        for (w, h, nw, nh) in [
            (20_000, 2, 10_000, 2),
            (20_000, 2, 1, 1),
            (2, 20_000, 2, 10_000),
            (2, 20_000, 2, 1),
            (20_000, 3, 9_001, 2),
        ] {
            let rgb = RgbImage::from_raw(w, h, picture(w, h, 3)).unwrap();
            let expected_tri = image::imageops::resize(&rgb, nw, nh, FilterType::Triangle);
            let actual_tri = triangle_rgb_with_threads(&rgb, nw, nh, Workers::Scoped(2));
            assert!(
                actual_tri.as_raw() == expected_tri.as_raw(),
                "triangle {w}x{h} => {nw}x{nh}"
            );
            let expected_lanc = image::imageops::resize(&rgb, nw, nh, FilterType::Lanczos3);
            let actual_lanc =
                lanczos3_rgb_with_threads(rgb.as_raw(), w, h, 3, nw, nh, Workers::Scoped(2));
            assert!(
                actual_lanc.as_raw() == expected_lanc.as_raw(),
                "lanczos3 {w}x{h} => {nw}x{nh}"
            );
        }
    }
}
