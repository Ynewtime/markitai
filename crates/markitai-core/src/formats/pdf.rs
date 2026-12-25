use crate::{Asset, Document, Error, Result};
use lopdf::{Dictionary, Object, ObjectId, Stream, content::Content};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

#[path = "pdf/annotations.rs"]
mod annotations;
#[cfg(test)]
#[path = "pdf/cell_wrap_tests.rs"]
mod cell_wrap_tests;
#[cfg(test)]
#[path = "pdf/cjk_layout_tests.rs"]
mod cjk_layout_tests;
#[path = "pdf/continued.rs"]
mod continued;
#[path = "pdf/figures.rs"]
mod figures;
#[path = "pdf/geometry.rs"]
mod geometry;
#[path = "pdf/glyph_check.rs"]
pub(crate) mod glyph_check;
#[path = "pdf/layout.rs"]
mod layout;
#[path = "pdf/navigation.rs"]
mod navigation;
#[path = "pdf/ocr_layer.rs"]
mod ocr_layer;
#[cfg(test)]
#[path = "pdf/ocr_layer_tests.rs"]
mod ocr_layer_tests;
#[cfg(test)]
#[path = "pdf/page_tests.rs"]
mod page_tests;
#[cfg(test)]
#[path = "pdf/pipe_table_tests.rs"]
mod pipe_table_tests;
#[path = "pdf/placement.rs"]
mod placement;
#[cfg(test)]
#[path = "pdf/policy_tests.rs"]
mod policy_tests;
#[path = "pdf/radicals.rs"]
mod radicals;
#[cfg(test)]
#[path = "pdf/raised_marks_tests.rs"]
mod raised_marks_tests;
#[cfg(test)]
#[path = "pdf/reportlab_lists_tests.rs"]
mod reportlab_lists_tests;
#[path = "pdf/running.rs"]
mod running;
#[path = "pdf/sanitize.rs"]
mod sanitize;
#[cfg(test)]
#[path = "pdf/sanitize_tests.rs"]
mod sanitize_tests;
#[cfg(test)]
#[path = "pdf/spaced_dashes_tests.rs"]
mod spaced_dashes_tests;
#[path = "pdf/text_trust.rs"]
pub(crate) mod text_trust;
#[cfg(test)]
#[path = "pdf/text_trust_tests.rs"]
mod text_trust_tests;
#[cfg(test)]
#[path = "pdf/title_tests.rs"]
mod title_tests;
#[cfg(test)]
#[path = "pdf/two_column_tests.rs"]
mod two_column_tests;

const MAX_STREAM_BYTES: usize = 64 * 1024 * 1024;
/// Operators one decoded content stream may hold before inspection or
/// operator filtering gives up on it.
const MAX_CONTENT_OPERATIONS: usize = 1_000_000;
const MAX_ASSET_BYTES: usize = 128 * 1024 * 1024;
// PDF images keep their own 32 Mi limit: one between it and `images::MAX_PIXELS`
// is still extracted, and asset preparation keeps it unchanged with a notice.
const MAX_IMAGE_PIXELS: usize = 32 * 1024 * 1024;
/// The visibility signal of text in render mode 3 or 7.
const INVISIBLE_RENDERING: &str = "invisible text rendering mode";

fn conversion(message: impl std::fmt::Display) -> Error {
    Error::Conversion(format!("Native PDF conversion failed: {message}"))
}

fn password_required() -> Error {
    conversion(
        "the PDF is encrypted and needs a password to open; remove the password first, as Markitai has no password option",
    )
}

#[cfg(test)]
use crate::titles::placeholder_title;

/// Charge failed or over-limit decompression attempts against lopdf's shared
/// thread-local decompression budget using bounded 64 KiB slices so hostile
/// streams cannot bypass the document-wide cap by repeatedly failing just past
/// a per-consumer limit.
fn charge_decompress_budget(bytes: usize) {
    let Some(budget) = lopdf::current_decompress_budget() else {
        return;
    };
    let mut to_charge = bytes.min(budget.remaining());
    if to_charge == 0 {
        return;
    }
    const CHUNK: usize = 64 * 1024;
    let chunk_len = to_charge.min(CHUNK);
    let chunk_stream = Stream::new(Dictionary::new(), vec![0u8; chunk_len]);
    while to_charge > 0 {
        let remaining = budget.remaining();
        if remaining == 0 {
            break;
        }
        let step = to_charge.min(remaining);
        if step >= chunk_len {
            if chunk_stream
                .decompressed_content_with_limit(chunk_len)
                .is_err()
            {
                break;
            }
            to_charge -= chunk_len;
        } else {
            let tail = Stream::new(Dictionary::new(), vec![0u8; step]);
            let _ = tail.decompressed_content_with_limit(step);
            break;
        }
    }
}

fn decoded_with_limit(stream: &Stream, max_bytes: usize) -> std::result::Result<Vec<u8>, String> {
    let limit = max_bytes.min(MAX_STREAM_BYTES);
    if !stream.dict.has(b"Filter") {
        if stream.content.len() > limit {
            return Err("stream exceeds the size limit".into());
        }
        return Ok(stream.content.clone());
    }
    let remaining_before = lopdf::current_decompress_budget().map(|b| b.remaining());
    match stream.decompressed_content_with_limit(limit) {
        Ok(bytes) => Ok(bytes),
        Err(err) => {
            if !matches!(err, lopdf::Error::Unimplemented(_)) {
                let spent = remaining_before.map_or(limit, |rem| limit.min(rem));
                charge_decompress_budget(spent);
            }
            Err(err.to_string())
        }
    }
}

fn decoded(stream: &Stream) -> std::result::Result<Vec<u8>, String> {
    decoded_with_limit(stream, MAX_STREAM_BYTES)
}

/// Colour spaces encoded without colour conversion. ICC-based and calibrated
/// spaces use their component count, as their alternate device space would;
/// the profile itself is not embedded.
#[derive(Debug, PartialEq)]
enum Space {
    Gray,
    Rgb,
    /// RGB palette of `hival + 1` entries.
    Indexed(Vec<u8>),
}

fn resolved<'a>(
    pdf: &'a lopdf::Document,
    value: &'a Object,
) -> std::result::Result<&'a Object, String> {
    pdf.dereference(value)
        .map(|(_, value)| value)
        .map_err(|e| e.to_string())
}

fn color_space(
    pdf: &lopdf::Document,
    value: &Object,
    indexed: bool,
) -> std::result::Result<Space, String> {
    let value = resolved(pdf, value)?;
    if let Ok(name) = value.as_name() {
        return match name {
            b"DeviceRGB" => Ok(Space::Rgb),
            b"DeviceGray" => Ok(Space::Gray),
            _ => Err("image color space requires color conversion".into()),
        };
    }
    let items = value
        .as_array()
        .map_err(|_| "image color space is malformed")?;
    let family = items
        .first()
        .and_then(|family| family.as_name().ok())
        .ok_or("image color space is malformed")?;
    match (family, items.len()) {
        (b"ICCBased", 2) => {
            let profile = resolved(pdf, &items[1])?
                .as_stream()
                .map_err(|_| "ICC profile is not a stream")?;
            match profile.dict.get(b"N").and_then(Object::as_i64) {
                Ok(1) => Ok(Space::Gray),
                Ok(3) => Ok(Space::Rgb),
                _ => Err("image color space requires color conversion".into()),
            }
        }
        (b"CalGray", 2) => Ok(Space::Gray),
        (b"CalRGB", 2) => Ok(Space::Rgb),
        (b"Indexed", 4) if !indexed => {
            let base = color_space(pdf, &items[1], true)?;
            let hival = resolved(pdf, &items[2])?
                .as_i64()
                .ok()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n <= 255)
                .ok_or("indexed color space has an invalid maximum index")?;
            let lookup = match resolved(pdf, &items[3])? {
                Object::String(bytes, _) => bytes.clone(),
                Object::Stream(stream) => decoded_with_limit(stream, 64 * 1024)?,
                _ => return Err("indexed color space lookup is malformed".into()),
            };
            let channels = if base == Space::Gray { 1 } else { 3 };
            let entries = lookup
                .get(..(hival + 1) * channels)
                .ok_or("indexed color space lookup is shorter than its entries")?;
            Ok(Space::Indexed(if channels == 1 {
                entries.iter().flat_map(|&v| [v, v, v]).collect()
            } else {
                entries.to_vec()
            }))
        }
        _ => Err("image color space requires color conversion".into()),
    }
}

fn image_bytes(
    pdf: &lopdf::Document,
    stream: &Stream,
) -> std::result::Result<(&'static str, Vec<u8>), String> {
    let dict = &stream.dict;
    if dict.has(b"SMask")
        || dict.has(b"Mask")
        || dict
            .get(b"ImageMask")
            .and_then(Object::as_bool)
            .unwrap_or(false)
    {
        return Err("image transparency or stencil masks require compositing".into());
    }
    if dict.has(b"Decode") {
        return Err("image sample remapping is not implemented".into());
    }
    let filters = if dict.has(b"Filter") {
        stream.filters().map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    if filters.as_slice() == [b"DCTDecode".as_slice()] {
        if stream.content.len() > MAX_STREAM_BYTES {
            return Err("JPEG stream exceeds the size limit".into());
        }
        return Ok(("jpg", stream.content.clone()));
    }
    if filters.iter().any(|f| {
        !matches!(
            *f,
            b"FlateDecode"
                | b"ASCII85Decode"
                | b"ASCIIHexDecode"
                | b"LZWDecode"
                | b"RunLengthDecode"
        )
    }) {
        return Err(format!(
            "unsupported image filters: {}",
            filters
                .iter()
                .map(|name| String::from_utf8_lossy(name))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let width = dict
        .get(b"Width")
        .and_then(Object::as_i64)
        .map_err(|e| e.to_string())?;
    let height = dict
        .get(b"Height")
        .and_then(Object::as_i64)
        .map_err(|e| e.to_string())?;
    let width = u32::try_from(width)
        .ok()
        .filter(|n| *n > 0)
        .ok_or("invalid image width")?;
    let height = u32::try_from(height)
        .ok()
        .filter(|n| *n > 0)
        .ok_or("invalid image height")?;
    (width as usize)
        .checked_mul(height as usize)
        .filter(|n| *n <= MAX_IMAGE_PIXELS)
        .ok_or("image dimensions exceed the pixel limit")?;
    let bits = dict
        .get(b"BitsPerComponent")
        .and_then(Object::as_i64)
        .unwrap_or(0);
    let space = color_space(
        pdf,
        dict.get(b"ColorSpace")
            .map_err(|_| "image color space is missing")?,
        false,
    )?;
    let (color, channels, depth) = match (&space, bits) {
        (Space::Rgb, 8) => (png::ColorType::Rgb, 3, png::BitDepth::Eight),
        (Space::Gray, 8) => (png::ColorType::Grayscale, 1, png::BitDepth::Eight),
        (Space::Indexed(_), 1) => (png::ColorType::Indexed, 1, png::BitDepth::One),
        (Space::Indexed(_), 2) => (png::ColorType::Indexed, 1, png::BitDepth::Two),
        (Space::Indexed(_), 4) => (png::ColorType::Indexed, 1, png::BitDepth::Four),
        (Space::Indexed(_), 8) => (png::ColorType::Indexed, 1, png::BitDepth::Eight),
        _ => {
            return Err(
                "only 8-bit direct and 1/2/4/8-bit indexed image samples are currently encoded"
                    .into(),
            );
        }
    };
    let samples = decoded(stream)?;
    // PDF and PNG rows both start on a byte boundary.
    let row = (width as usize)
        .checked_mul(channels * bits as usize)
        .map(|bits| bits.div_ceil(8))
        .ok_or("image sample count overflow")?;
    let expected = row
        .checked_mul(height as usize)
        .ok_or("image sample count overflow")?;
    if samples.len() != expected {
        return Err(format!(
            "image sample length {} does not match expected {expected}",
            samples.len()
        ));
    }
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(color);
        encoder.set_depth(depth);
        encoder.set_compression(png::Compression::Fast);
        if let Space::Indexed(palette) = &space {
            // Indices above the maximum take its colour, as PDF clamps them;
            // entries the sample depth cannot address are not written.
            let mut palette = palette.clone();
            let last = palette[palette.len() - 3..].to_vec();
            while palette.len() < 3 << bits {
                palette.extend_from_slice(&last);
            }
            palette.truncate(3 << bits);
            encoder.set_palette(palette);
        }
        let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
        writer
            .write_image_data(&samples)
            .map_err(|e| e.to_string())?;
    }
    Ok(("png", bytes))
}

#[derive(Clone)]
struct GraphicsState {
    render_mode: i64,
    font_size: f32,
    /// Per-axis Type 3 font em-scale derived from `/FontMatrix` and `/FontBBox`
    /// (`1.0` for standard fonts whose implicit glyph space is 1/1000 em).
    font_scale_x: f32,
    font_scale_y: f32,
    /// Horizontal text scaling (`Tz`, percent; PDF default 100.0).
    horiz_scale: f32,
    /// Area scale (square root of the determinant) of the transformation
    /// in force and of the text matrix: a producer that sets `1 Tf` and
    /// scales with `Tm` (Quartz) or `cm` still prints at the product.
    ctm_scale: f32,
    text_scale: f32,
    matrix: [f32; 6],
    text_matrix: [f32; 6],
    fill: Option<[u8; 3]>,
    white_fill: bool,
    white_stroke: bool,
    fill_alpha: f32,
    stroke_alpha: f32,
    fill_space: sanitize::ColorSpace,
    stroke_space: sanitize::ColorSpace,
    fill_paint_unknown: bool,
    stroke_paint_unknown: bool,
    unknown_compositing: bool,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            render_mode: 0,
            font_size: 12.0,
            font_scale_x: 1.0,
            font_scale_y: 1.0,
            horiz_scale: 100.0,
            ctm_scale: 1.0,
            text_scale: 1.0,
            matrix: sanitize::contrast::IDENTITY,
            text_matrix: sanitize::contrast::IDENTITY,
            fill: Some([0; 3]),
            white_fill: false,
            white_stroke: false,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            fill_space: sanitize::ColorSpace::Gray,
            stroke_space: sanitize::ColorSpace::Gray,
            fill_paint_unknown: false,
            stroke_paint_unknown: false,
            unknown_compositing: false,
        }
    }
}

impl GraphicsState {
    fn effective_min_axis_size(&self) -> f32 {
        let combined = geometry::concat_matrix(self.matrix, self.text_matrix);
        if combined.iter().take(4).all(|v| v.is_finite()) {
            let x_axis = combined[0].hypot(combined[1]);
            let y_axis = combined[2].hypot(combined[3]);
            let x_size =
                (self.font_size * self.font_scale_x * x_axis * (self.horiz_scale / 100.0)).abs();
            let y_size = (self.font_size * self.font_scale_y * y_axis).abs();
            x_size.min(y_size)
        } else {
            let font_scale = self.font_scale_x.min(self.font_scale_y);
            (self.font_size
                * font_scale
                * self.ctm_scale
                * self.text_scale
                * (self.horiz_scale / 100.0))
                .abs()
        }
    }

    fn suspicious(&self) -> Option<&'static str> {
        let font_scale = self.font_scale_x.min(self.font_scale_y);
        if matches!(self.render_mode, 3 | 7) {
            Some(INVISIBLE_RENDERING)
        } else if (matches!(self.render_mode, 0 | 4) && self.fill_alpha <= 0.01)
            || (matches!(self.render_mode, 1 | 5) && self.stroke_alpha <= 0.01)
            || (matches!(self.render_mode, 2 | 6)
                && self.fill_alpha <= 0.01
                && self.stroke_alpha <= 0.01)
        {
            Some("transparent text graphics state")
        } else if (self.font_size * font_scale * self.ctm_scale * self.text_scale).abs() <= 1.0
            || self.effective_min_axis_size() <= 1.0
        {
            Some("text at one point or smaller")
        } else if (matches!(self.render_mode, 0 | 4) && self.white_fill)
            || (matches!(self.render_mode, 1 | 5) && self.white_stroke)
            || (matches!(self.render_mode, 2 | 6) && self.white_fill && self.white_stroke)
        {
            Some("white text")
        } else {
            None
        }
    }
}

/// Whether text a reader cannot see hides an item, as Python markitai's
/// hidden-text rules decide (`converter/pdf.py` `_is_hidden_span`): smaller
/// than 2 pt, outside the visible page, or near-white on what the page shows
/// under it near-white too (a white title on a dark banner is visible). The
/// page is rendered once, at 36 dpi, only when a near-white item asks.
struct Background<'a> {
    bytes: &'a [u8],
    session: Option<Option<crate::pdf_raster::PdfRasterSession>>,
    ink_enabled: bool,
    ink_pages: BTreeSet<u32>,
    pages: BTreeMap<u32, Option<image::RgbImage>>,
}

/// Rec. 601 luminance of an sRGB colour, in [0, 1].
fn luminance([r, g, b]: [u8; 3]) -> f32 {
    (0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)) / 255.
}

impl<'a> Background<'a> {
    const DPI: f64 = 36.;
    const MAX_PREVIEW_BYTES: usize = 4 * 1024 * 1024;
    /// Luminance above which text is near-white, and so is a page under it.
    const WHITE: f32 = 0.95;

    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            ink_enabled: false,
            ink_pages: BTreeSet::new(),
            session: None,
            pages: BTreeMap::new(),
        }
    }

    // Keep only small, successful previews after checking the title.
    // Release the raster session before processing any further assets.
    fn finish_title(&mut self) {
        self.session = None;
        let mut remaining = Self::MAX_PREVIEW_BYTES;
        self.pages.retain(|_, image| {
            let Some(image) = image else { return false };
            if image.as_raw().len() > remaining {
                return false;
            }
            remaining -= image.as_raw().len();
            true
        });
    }

    fn hides(&mut self, item: &pdf_inspector::TextItem, frame: &geometry::Frame) -> bool {
        if item.font_size < 2.
            || item.x + item.width < 0.
            || item.x > frame.width
            || item.y + item.height < 0.
            || item.y > frame.height
        {
            return true;
        }
        if !item
            .fill_color
            .is_some_and(|color| luminance(color) > Self::WHITE)
        {
            return false;
        }
        // Unknown: a white page, as Python assumes.
        self.under(item, frame)
            .is_none_or(|under| under > Self::WHITE)
    }

    /// The mean luminance of what the page shows under the item's box.
    fn under(&mut self, item: &pdf_inspector::TextItem, frame: &geometry::Frame) -> Option<f32> {
        self.under_rotated(item, frame, 0)
    }

    /// Text coordinates in a rotation-normalized probe are in
    /// the unrotated frame. Undo the display rotation exactly once.
    fn under_rotated(
        &mut self,
        item: &pdf_inspector::TextItem,
        frame: &geometry::Frame,
        angle: i64,
    ) -> Option<f32> {
        let bytes = self.bytes;
        let image = self
            .pages
            .entry(item.page)
            .or_insert_with(|| {
                let session = self
                    .session
                    .get_or_insert_with(|| crate::pdf_raster::PdfRasterSession::open(bytes).ok())
                    .as_ref()?;
                // Item boxes are in the unrotated visible page box.
                let (width, height) = session.page_size(item.page as usize).ok()?;
                let (w, h) = if matches!(angle, 90 | 270) {
                    (height, width)
                } else {
                    (width, height)
                };
                if (w as f32 - frame.width).abs() >= 1. || (h as f32 - frame.height).abs() >= 1. {
                    return None;
                }
                let rgb = session.render(item.page as usize, Self::DPI).ok()?;
                Some(match angle {
                    90 => image::imageops::rotate270(&rgb),
                    180 => image::imageops::rotate180(&rgb),
                    270 => image::imageops::rotate90(&rgb),
                    0 => rgb,
                    _ => return None,
                })
            })
            .as_ref()?;
        let scale = (Self::DPI / 72.) as f32;
        let x0 = (item.x * scale).floor().max(0.) as u32;
        let x1 = (((item.x + item.width) * scale).ceil() as u32).min(image.width());
        let y0 = ((frame.height - item.y - item.height) * scale)
            .floor()
            .max(0.) as u32;
        let y1 = (((frame.height - item.y) * scale).ceil() as u32).min(image.height());
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let mut total = 0.;
        for y in y0..y1 {
            for x in x0..x1 {
                total += luminance(image.get_pixel(x, y).0);
            }
        }
        Some(total / ((x1 - x0) * (y1 - y0)) as f32)
    }
}

#[derive(Clone, Default)]
struct PageInspection {
    images: Vec<ObjectId>,
    panels: sanitize::contrast::Panels,
    signals: BTreeSet<&'static str>,
    visibility_unknown: BTreeSet<&'static str>,
    warnings: Vec<String>,
    /// Some of the page's content went unread or could not be parsed: its
    /// signals may be incomplete.
    incomplete: bool,
    inspected_bytes: usize,
    inspected_streams: usize,
}

impl PageInspection {
    /// Notes a warning once: a content stream may repeat the operator that
    /// raised it any number of times.
    fn warn(&mut self, warning: String) {
        if !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }
}

fn named_resource<'a>(
    pdf: &'a lopdf::Document,
    resources: &[&'a Dictionary],
    kind: &[u8],
    name: &[u8],
) -> Option<&'a Object> {
    resources
        .iter()
        .find_map(|resources| pdf.get_dict_in_dict(resources, kind).ok()?.get(name).ok())
}

#[derive(Default)]
struct InspectCaches {
    color_spaces: sanitize::ColorSpaceCache,
    forms: HashMap<ObjectId, std::result::Result<(usize, Arc<Content>), String>>,
    form_bytes: usize,
}

fn inspect_content(
    pdf: &lopdf::Document,
    bytes: &[u8],
    resources: &[&Dictionary],
    state: GraphicsState,
    seen_forms: &mut BTreeSet<ObjectId>,
    depth: usize,
    out: &mut PageInspection,
) -> Option<Content> {
    let mut caches = InspectCaches::default();
    inspect_content_cached(
        pdf,
        bytes,
        resources,
        state,
        seen_forms,
        depth,
        out,
        &mut caches,
    )
}

#[allow(clippy::too_many_arguments)]
fn inspect_content_cached(
    pdf: &lopdf::Document,
    bytes: &[u8],
    resources: &[&Dictionary],
    state: GraphicsState,
    seen_forms: &mut BTreeSet<ObjectId>,
    depth: usize,
    out: &mut PageInspection,
    caches: &mut InspectCaches,
) -> Option<Content> {
    if out.inspected_streams >= 256
        || bytes.len() > MAX_STREAM_BYTES.saturating_sub(out.inspected_bytes)
    {
        out.warn("Expanded page/Form content exceeds the inspection budget.".into());
        out.incomplete = true;
        return None;
    }
    out.inspected_bytes += bytes.len();
    out.inspected_streams += 1;
    if depth > 32 {
        out.warn("Form nesting exceeds the inspection limit.".into());
        out.incomplete = true;
        return None;
    }
    let content = match Content::decode(bytes) {
        Ok(content) => content,
        Err(error) => {
            out.warn(format!("Content stream inspection failed: {error}"));
            out.incomplete = true;
            return None;
        }
    };
    if content.operations.len() > MAX_CONTENT_OPERATIONS {
        out.warn("Content stream has more operators than the inspection limit.".into());
        out.incomplete = true;
        return None;
    }
    inspect_operations(
        pdf, &content, resources, state, seen_forms, depth, out, caches,
    );
    Some(content)
}

#[allow(clippy::too_many_arguments)]
fn inspect_operations(
    pdf: &lopdf::Document,
    content: &Content,
    resources: &[&Dictionary],
    mut state: GraphicsState,
    seen_forms: &mut BTreeSet<ObjectId>,
    depth: usize,
    out: &mut PageInspection,
    caches: &mut InspectCaches,
) {
    let mut path = sanitize::contrast::Path::default();
    let mut states = Vec::new();
    for operation in &content.operations {
        let last = operation.operands.last();
        let name = last.and_then(|obj| obj.as_name().ok());
        match operation.operator.as_str() {
            "q" => {
                if states.len() >= 1024 {
                    out.warn("Graphics-state nesting exceeds the inspection limit.".into());
                    out.incomplete = true;
                    return;
                }
                states.push(state.clone());
            }
            "Q" => {
                if let Some(saved) = states.pop() {
                    state = saved;
                }
            }
            "re" | "m" | "l" | "c" | "v" | "y" | "n" | "s" | "S" | "f" | "F" | "f*" | "B"
            | "B*" | "b" | "b*" => {
                path.visit(operation, &state, &mut out.panels);
            }
            "scn" | "SCN" if name.is_some() => {
                state.apply_paint(pdf, resources, operation, &mut caches.color_spaces);
                out.warn(
                    "Pattern paint may contain raster content; pattern streams are not inspected."
                        .into(),
                );
            }
            "Tj" | "TJ" | "'" | "\"" => {
                if let Some(reason) = state.suspicious() {
                    out.signals.insert(reason);
                }
                if let Some(reason) = state.unknown() {
                    out.visibility_unknown.insert(reason);
                }
            }
            // lopdf reads a whole inline image, `BI` to `EI`, as one `BI`.
            "BI" => {
                out.warn("Inline PDF images are not extracted.".into());
            }
            "Do" => {
                let Some(obj) =
                    name.and_then(|name| named_resource(pdf, resources, b"XObject", name))
                else {
                    out.incomplete = true;
                    out.warn("An invoked XObject resource could not be resolved.".into());
                    continue;
                };
                let Ok(id) = obj.as_reference() else {
                    out.incomplete = true;
                    out.warn("A direct XObject cannot be extracted.".into());
                    continue;
                };
                let Ok(stream) = pdf.get_object(id).and_then(Object::as_stream) else {
                    out.incomplete = true;
                    out.warn("An invoked XObject stream could not be resolved.".into());
                    continue;
                };
                match stream.dict.get(b"Subtype").and_then(Object::as_name).ok() {
                    Some(b"Image") => {
                        if !out.images.contains(&id) {
                            out.images.push(id);
                        }
                    }
                    Some(b"Form") if seen_forms.insert(id) => {
                        let form_resources = if stream.dict.has(b"Resources") {
                            match pdf.get_dict_in_dict(&stream.dict, b"Resources") {
                                Ok(local) => vec![local],
                                Err(_) => {
                                    out.incomplete = true;
                                    out.warn("Form resource inspection failed: Resources is not a dictionary.".into());
                                    seen_forms.remove(&id);
                                    continue;
                                }
                            }
                        } else {
                            resources.to_vec()
                        };
                        let mut form_state = state.clone();
                        if let Some(scale) = stream
                            .dict
                            .get(b"Matrix")
                            .and_then(Object::as_array)
                            .ok()
                            .and_then(|matrix| matrix_scale(matrix))
                        {
                            if let Ok(values) =
                                stream.dict.get(b"Matrix").and_then(Object::as_array)
                            {
                                form_state.matrix =
                                    sanitize::contrast::matrix(form_state.matrix, values);
                            }
                            form_state.ctm_scale *= scale;
                        }
                        if out.inspected_streams >= 256 {
                            out.warn(
                                "Expanded page/Form content exceeds the inspection budget.".into(),
                            );
                            out.incomplete = true;
                            seen_forms.remove(&id);
                            continue;
                        }
                        let remaining = MAX_STREAM_BYTES.saturating_sub(out.inspected_bytes);
                        let cached = if let Some(entry) = caches.forms.get(&id) {
                            entry.clone()
                        } else {
                            let entry = match decoded_with_limit(stream, remaining) {
                                Ok(bytes) => {
                                    let len = bytes.len();
                                    match Content::decode(&bytes) {
                                        Ok(parsed) => Ok((len, Arc::new(parsed))),
                                        Err(error) => Err(format!(
                                            "Content stream inspection failed: {error}"
                                        )),
                                    }
                                }
                                Err(error) => {
                                    Err(format!("Form stream inspection failed: {error}"))
                                }
                            };
                            if caches.forms.len() < 256 {
                                match &entry {
                                    Ok((len, _))
                                        if caches.form_bytes.saturating_add(*len)
                                            <= MAX_STREAM_BYTES =>
                                    {
                                        caches.form_bytes += *len;
                                        caches.forms.insert(id, entry.clone());
                                    }
                                    Err(_) => {
                                        caches.forms.insert(id, entry.clone());
                                    }
                                    _ => {}
                                }
                            }
                            entry
                        };
                        match cached {
                            Ok((len, form_content)) => {
                                if out.inspected_streams >= 256
                                    || len > MAX_STREAM_BYTES.saturating_sub(out.inspected_bytes)
                                {
                                    out.warn(
                                        "Expanded page/Form content exceeds the inspection budget."
                                            .into(),
                                    );
                                    out.incomplete = true;
                                } else {
                                    out.inspected_bytes += len;
                                    out.inspected_streams += 1;
                                    if depth + 1 > 32 {
                                        out.warn(
                                            "Form nesting exceeds the inspection limit.".into(),
                                        );
                                        out.incomplete = true;
                                    } else if form_content.operations.len() > MAX_CONTENT_OPERATIONS
                                    {
                                        out.warn(
                                            "Content stream has more operators than the inspection limit."
                                                .into(),
                                        );
                                        out.incomplete = true;
                                    } else {
                                        inspect_operations(
                                            pdf,
                                            &form_content,
                                            &form_resources,
                                            form_state,
                                            seen_forms,
                                            depth + 1,
                                            out,
                                            caches,
                                        );
                                    }
                                }
                            }
                            Err(warning) => {
                                out.warn(warning);
                                out.incomplete = true;
                            }
                        }
                        seen_forms.remove(&id);
                    }
                    Some(b"Form") => {
                        out.incomplete = true;
                        out.warn("Recursive Form invocation exceeds complete inspection.".into());
                    }
                    _ => {}
                }
            }
            _ => {
                state.apply_paint(pdf, resources, operation, &mut caches.color_spaces);
            }
        }
    }
}

/// The area scale of a six-number matrix: the square root of its 2×2
/// determinant's magnitude.
fn matrix_scale(operands: &[Object]) -> Option<f32> {
    let [a, b, c, d, ..] = operands else {
        return None;
    };
    let [a, b, c, d] = [a, b, c, d].map(|n| n.as_float().ok());
    let determinant = a? * d? - b? * c?;
    determinant.is_finite().then(|| determinant.abs().sqrt())
}

/// A page's content as inspection read it: the expanded streams and their
/// parsed operations.
struct PageContent {
    streams: pdf_inspector::PageContent,
    operations: Content,
}

fn inspect_page(pdf: &lopdf::Document, id: ObjectId) -> (PageInspection, Option<PageContent>) {
    let mut out = PageInspection::default();
    let resource = match sanitize::page_resources(pdf, id) {
        Ok(resources) => resources,
        Err(error) => {
            out.warn(format!("Page resource inspection failed: {error}"));
            out.incomplete = true;
            return (out, None);
        }
    };
    let resources = resource.into_iter().collect::<Vec<_>>();
    // Read as `get_page_content_with_limit` reads it, keeping where each
    // stream lies for the page reader's OCR signals.
    let content = match pdf_inspector::PageContent::read(pdf, id, MAX_STREAM_BYTES) {
        Ok(streams) => inspect_content(
            pdf,
            streams.bytes(),
            &resources,
            GraphicsState::default(),
            &mut BTreeSet::new(),
            0,
            &mut out,
        )
        .map(|operations| PageContent {
            streams,
            operations,
        }),
        Err(error) => {
            out.warn(format!("Page content inspection failed: {error}"));
            out.incomplete = true;
            None
        }
    };
    (out, content)
}

/// A page's native body and reliability verdict, before generated output wrappers.
#[derive(Debug)]
pub(crate) struct PdfPage {
    pub number: usize,
    pub markdown: String,
    pub needs_ocr: bool,
    pub ocr_reason: Option<String>,
    pub asset_names: Vec<String>,
    /// Where each asset goes in the page's text, for those placed by
    /// position; the others follow the text.
    image_places: BTreeMap<String, placement::Placement>,
    pub asset_ocr: BTreeMap<String, String>,
    pub screenshot_name: Option<String>,
    pub visibility_suspect: bool,
    pub ocr_completed: bool,
    /// Text the page reader left out of a page whose reading stands, or
    /// could only partly decode: runs in a font no reading decodes, the
    /// characters shown as U+FFFD, a font whose glyphs have no identity.
    pub omitted_text: Option<pdf_inspector::PageOmittedText>,
    // Deferred missing-text diagnostics retain their original position among
    // inspection/image warnings. Callers may append warnings before finishing.
    warning_index: usize,
    /// The native body starts with a table that layout geometry found to
    /// continue the table ending the previous page's body.
    continues_table: bool,
    /// The body is the invisible OCR text layer laid over the page image,
    /// and how it was checked against the image.
    pub ocr_layer: Option<ocr_layer::LayerCheck>,
    /// Why the text layer failed the checks of [`text_trust`], when it did.
    pub layer_failure: Option<text_trust::Failure>,
    /// A failed text layer kept, as OCR with the configured language does
    /// not read its script.
    pub layer_kept: Option<KeptLayer>,
    /// Why OCR read the page, noted before recognition replaces the
    /// reader's verdict: the page's source reason (see [`PdfPage::source`]).
    pub ocr_note: Option<String>,
    /// A vision model reads the page's image beside its text layer.
    pub vision_read: bool,
}

/// A failed text layer kept as extracted: what the warning advises, and
/// what its page source adds with `--ocr` on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeptLayer {
    pub advice: String,
    pub note: Option<String>,
}

/// The page source reason when `--ocr` reads every page.
pub(crate) const OCR_FORCED: &str = "OCR forced by --ocr (ocr.per_page_routing is off)";
/// The page source reason when a vision model reads every page's image.
pub(crate) const VLM_READ: &str =
    "OCR forced by --ocr: the vision model reads the page image beside its text layer";

impl PdfPage {
    /// Why the page's text layer was used or not, by what the readers and
    /// the checks found: `text layer trusted`, `no text layer`,
    /// `text layer failed the script check: …`.
    pub(crate) fn layer_reason(&self) -> String {
        if let Some(failure) = &self.layer_failure {
            let mut reason = format!("{}{}", text_trust::FAILED, failure.detail);
            if let Some(note) = self
                .layer_kept
                .as_ref()
                .and_then(|kept| kept.note.as_deref())
            {
                reason.push_str("; ");
                reason.push_str(note);
            }
            return reason;
        }
        if self.needs_ocr {
            return match self.ocr_reason.as_deref() {
                None
                | Some(
                    pdf_inspector::OCR_REASON_SCANNED
                    | pdf_inspector::OCR_REASON_NO_TEXT
                    | "image-only",
                ) => text_trust::NO_TEXT_LAYER.into(),
                Some(pdf_inspector::OCR_REASON_INVISIBLE_TEXT_LAYER) => {
                    "no text layer (its invisible OCR layer was not used)".into()
                }
                Some(pdf_inspector::OCR_REASON_VECTOR_TEXT) => {
                    "no text layer (its text is drawn as outlines)".into()
                }
                Some(pdf_inspector::OCR_REASON_SUSPECTED_GARBLED_TEXT) => {
                    format!("{}garbled or enciphered text", text_trust::FAILED)
                }
                Some(other) => format!("text layer not read ({other})"),
            };
        }
        if self.markdown.trim().is_empty() {
            text_trust::NO_TEXT_LAYER.into()
        } else if self.ocr_layer.is_some() {
            format!(
                "{}: the invisible OCR layer over the page image",
                text_trust::TRUSTED
            )
        } else if self.visibility_suspect {
            "text layer with hidden-text signals".into()
        } else if self.omitted_text.is_some() {
            format!(
                "{}, but some of its text could not be decoded",
                text_trust::TRUSTED
            )
        } else {
            text_trust::TRUSTED.into()
        }
    }

    /// Where the page's text came from (`text`, `ocr` or `mixed`: the text
    /// layer with its pictures OCR'd, or a vision model reading the page
    /// image beside it), and why.
    fn source(&self) -> (&'static str, String) {
        if self.ocr_completed {
            let mut reason = self.ocr_note.clone().unwrap_or_else(|| self.layer_reason());
            if self.markdown.trim().is_empty() {
                reason.push_str("; OCR found no text");
            }
            ("ocr", reason)
        } else if self.vision_read {
            ("mixed", VLM_READ.into())
        } else if self.asset_ocr.values().any(|text| !text.trim().is_empty()) {
            (
                "mixed",
                format!("{}; text in its pictures OCR'd", self.layer_reason()),
            )
        } else {
            ("text", self.layer_reason())
        }
    }
}

#[derive(Debug)]
pub(crate) struct PdfPages {
    pub pages: Vec<PdfPage>,
    pub document: Document,
    /// Moving rows into a table on an earlier page would mislabel them
    /// when the caller asks for page provenance.
    keep_table_pages: bool,
    /// Each page's "Comments" section, by page number (see
    /// `annotations`): it follows the page, whatever reads the page.
    comments: BTreeMap<usize, String>,
    /// The document's producer, as the warning for pages read from their
    /// OCR layer names it.
    ocr_layer_producer: Option<String>,
    /// Interior leaves with no content stream or annotations, between
    /// readable pages. They keep their page markers.
    separators: BTreeSet<usize>,
    /// Pages whose visibility inspection went unread or encountered unknown paint.
    /// Links may cross the boundary between a filtered page and an
    /// unchanged one. Delay anchor placement until both bodies are final.
    anchors: BTreeMap<u32, Vec<layout::links::DestAnchor>>,
    unverified_visibility: BTreeSet<u32>,
}

impl PdfPages {
    /// Assemble the default reader output and reject a document with no content.
    pub(crate) fn finish(self) -> Result<Document> {
        self.assemble(false)
    }

    /// The caller has rendered pages or completed OCR, including blank results.
    pub(crate) fn finish_with_media(self) -> Result<Document> {
        self.assemble(true)
    }

    fn assemble(self, allow_empty: bool) -> Result<Document> {
        let Self {
            mut pages,
            mut document,
            keep_table_pages,
            mut comments,
            separators,
            ocr_layer_producer,
            ..
        } = self;
        // A scan, an empty *extraction*, and an absent content stream
        // have different meanings. Never hide a real recognition outcome.
        let separator = |page: &PdfPage| !allow_empty && separators.contains(&page.number);
        let readable: Vec<bool> = pages
            .iter()
            .map(|page| !page.needs_ocr && !page.markdown.trim().is_empty())
            .collect();
        // Where each page's text came from, and why, before a table
        // continued from one page to the next joins the earlier page.
        let sources: Vec<serde_json::Value> = pages
            .iter()
            .map(|page| {
                let (source, reason) = if separator(page) {
                    ("text", "blank separator page (no content stream)".into())
                } else {
                    page.source()
                };
                serde_json::json!({"page": page.number, "source": source, "reason": reason})
            })
            .collect();
        continued::assemble_tables(&mut pages, keep_table_pages);
        dehyphenate_pages(&mut pages);
        let mut sections = Vec::with_capacity(pages.len());
        let mut readable_pages = 0;
        let mut deferred = Vec::new();
        // The pages whose text is their OCR layer: one warning for those
        // checked alike, where the first of them stands.
        let mut layer_groups: Vec<(ocr_layer::LayerCheck, Vec<usize>, usize)> = Vec::new();
        for page in &pages {
            let Some(check) = page
                .ocr_layer
                .filter(|_| !page.ocr_completed && !page.needs_ocr)
            else {
                continue;
            };
            match layer_groups.iter_mut().find(|(group, ..)| *group == check) {
                Some((_, numbers, _)) => numbers.push(page.number),
                None => layer_groups.push((check, vec![page.number], page.warning_index)),
            }
        }
        let mut layer_pages = Vec::new();
        for (check, numbers, index) in layer_groups {
            deferred.push((
                index,
                ocr_layer::warning(&numbers, check, ocr_layer_producer.as_deref()),
            ));
            layer_pages.extend(numbers);
        }
        if !layer_pages.is_empty() {
            layer_pages.sort_unstable();
            document
                .metadata
                .insert("ocr_layer_pages".into(), layer_pages.into());
        }
        let total = pages.len();
        // The pages that keep a text layer which failed the checks, as OCR
        // does not read their script: one warning for those failing alike,
        // where the first of them stands.
        let mut kept_groups: Vec<(&'static str, &str, Vec<usize>, usize)> = Vec::new();
        for page in &pages {
            let (Some(failure), Some(kept)) = (&page.layer_failure, &page.layer_kept) else {
                continue;
            };
            if page.ocr_completed {
                continue;
            }
            match kept_groups
                .iter_mut()
                .find(|(kind, advice, ..)| *kind == failure.kind && *advice == kept.advice)
            {
                Some((.., numbers, _)) => numbers.push(page.number),
                None => kept_groups.push((
                    failure.kind,
                    &kept.advice,
                    vec![page.number],
                    page.warning_index,
                )),
            }
        }
        for (kind, advice, numbers, index) in kept_groups {
            let label = if numbers.len() == 1 { "page" } else { "pages" };
            deferred.push((
                index,
                format!(
                    "PDF {label} {} ({} of {total}): the text layer reads wrong ({kind}); {advice}.",
                    crate::formats::page_ranges(&numbers),
                    numbers.len(),
                ),
            ));
        }
        document
            .metadata
            .insert(PAGE_SOURCES.into(), sources.into());
        let mut appended_images = false;
        // A scanned page's pictures dropped for its screenshot, and the
        // pictures other pages still show.
        let (mut dropped, mut shown) = (BTreeSet::new(), BTreeSet::new());
        // The pages whose native text was not recovered, with their reason,
        // and where the warning for the first of them stands.
        let mut unrecovered: Vec<(usize, String)> = Vec::new();
        let mut unrecovered_index = None;
        for (mut page, readable) in pages.into_iter().zip(readable) {
            readable_pages += usize::from(readable);
            // A scanned page: OCR read it, no reader recovered its text, or
            // its text is the OCR layer over its scan. Its pictures are the
            // page itself, not pictures placed among its text.
            let scan = page.ocr_completed || page.ocr_layer.is_some() || !readable;
            // With its screenshot written, the scan would show the page
            // twice; once OCR read its text (and cut out its pictures), the
            // text stands for the scan.
            let drop_scan = scan
                && (page.screenshot_name.is_some()
                    || (page.ocr_completed && !page.markdown.trim().is_empty()));
            let mut warning = Vec::new();
            // A page whose text all continued the previous page's table
            // keeps only its marker.
            let mut section = if readable && page.markdown.trim().is_empty() {
                warning.extend(omitted_text_warning(&page));
                format!("<!-- Page number: {} -->", page.number)
            } else {
                if !separator(&page)
                    && let Some(reason) = unrecovered_reason(&page)
                {
                    unrecovered.push((page.number, reason.to_owned()));
                    unrecovered_index.get_or_insert(page.warning_index);
                }
                page_markdown(&page, &mut warning)
            };
            for warning in warning {
                deferred.push((page.warning_index, warning));
            }
            // Images placed by position go before the text or after their
            // paragraph; the others follow the text, in drawing order.
            let mut leading = String::new();
            let mut inserts: Vec<(usize, String)> = Vec::new();
            let text_end = section.len();
            for name in page.asset_names {
                if drop_scan {
                    dropped.insert(name);
                    continue;
                }
                shown.insert(name.clone());
                let mut image =
                    format!("![Image on page {}](.markitai/assets/{name})", page.number);
                let placement = page.image_places.remove(&name).unwrap_or_default();
                if !scan && let Some(href) = placement.link {
                    image = format!("[{image}]({href})");
                }
                if let Some(text) = page
                    .asset_ocr
                    .get(&name)
                    .filter(|text| !text.trim().is_empty())
                {
                    image.push_str("\n\n");
                    image.push_str(text.trim());
                }
                let at = match placement.at {
                    Some(placement::Place::Start) if section.len() > marker_len(&section) => {
                        leading.push_str(&image);
                        leading.push_str("\n\n");
                        continue;
                    }
                    Some(placement::Place::After(line)) => {
                        placement::after_paragraph(&section[..text_end], &line)
                    }
                    Some(placement::Place::End) => Some(text_end),
                    _ => None,
                };
                appended_images |= at.is_none() && !scan;
                inserts.push((at.unwrap_or(text_end), image));
            }
            // Later offsets first, so earlier ones stay valid; images at one
            // offset keep their drawing order.
            inserts.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
            let mut index = 0;
            while index < inserts.len() {
                let at = inserts[index].0;
                let group: Vec<_> = inserts[index..]
                    .iter()
                    .take_while(|(offset, _)| *offset == at)
                    .map(|(_, image)| image.as_str())
                    .collect();
                index += group.len();
                // Between two list items the pictures are a block of their
                // own.
                let gap = if section[at..].starts_with('\n') && !section[at..].starts_with("\n\n") {
                    "\n"
                } else {
                    ""
                };
                section.insert_str(at, &format!("\n\n{}{gap}", group.join("\n\n")));
            }
            if !leading.is_empty() {
                let marker = marker_len(&section);
                let gap = if marker == 0 { "" } else { "\n\n" };
                let body = section[marker..].trim_start_matches('\n').to_owned();
                section.truncate(marker);
                section.push_str(gap);
                section.push_str(&leading);
                section.push_str(&body);
            }
            // The page's screenshot opens the page, right after its marker.
            if let Some(name) = page.screenshot_name {
                let marker = marker_len(&section);
                let body = section[marker..].trim_start_matches('\n').to_owned();
                section.truncate(marker);
                if marker > 0 {
                    section.push_str("\n\n");
                }
                section.push_str(&screenshot_reference(page.number, &name));
                if !body.is_empty() {
                    section.push_str("\n\n");
                    section.push_str(&body);
                }
            }
            if let Some(comments) = comments.remove(&page.number) {
                section.push_str("\n\n");
                section.push_str(&comments);
            }
            sections.push(section);
        }
        let unrecovered: Vec<(usize, &str)> = unrecovered
            .iter()
            .map(|(number, reason)| (*number, reason.as_str()))
            .collect();
        if !unrecovered.is_empty() {
            document.metadata.insert(
                UNREAD_PAGES.into(),
                unrecovered
                    .iter()
                    .map(|(number, _)| *number)
                    .collect::<Vec<_>>()
                    .into(),
            );
        }
        for warning in unrecovered_warnings(&unrecovered, total) {
            deferred.push((unrecovered_index.unwrap_or_default(), warning));
        }
        // Stable ordering also handles multiple page diagnostics sharing an
        // offset. The merge moves strings once instead of repeated Vec inserts.
        deferred.sort_by_key(|(index, _)| *index);
        let mut deferred = deferred.into_iter().peekable();
        let mut warnings = Vec::with_capacity(document.warnings.len() + deferred.len());
        for (index, warning) in document.warnings.into_iter().enumerate() {
            while deferred.peek().is_some_and(|(offset, _)| *offset <= index) {
                warnings.push(deferred.next().expect("peeked diagnostic").1);
            }
            warnings.push(warning);
        }
        warnings.extend(deferred.map(|(_, warning)| warning));
        document.warnings = warnings;
        if !allow_empty && readable_pages == 0 && document.assets.is_empty() {
            return Err(conversion(format!(
                "no reliable native text or extractable images; {}",
                document.warnings.join(" ")
            )));
        }
        // A text layer that names radicals for ideographs (Chrome's PDFs:
        // 使⽤, 右下⻆) reads as the ideographs, in the Markdown and the
        // title the output and the LLM read.
        document.markdown = sections.join("\n\n");
        radicals::fold_in_place(&mut document.markdown);
        navigation::portable_links(&mut document.markdown);
        if let Some(serde_json::Value::String(title)) = document.metadata.get_mut("title") {
            radicals::fold_in_place(title);
        }
        document
            .assets
            .retain(|asset| !dropped.contains(&asset.name) || shown.contains(&asset.name));
        // Chart crops already occupy their original text band.
        if appended_images {
            document
                .warnings
                .push(crate::pdf_media::IMAGE_PLACEMENT.into());
        }
        Ok(document)
    }
}

/// Document-wide vocabulary-backed dehyphenation across all extracted PDF
/// pages: joins `<prefix>- <suffix>` line-wrap breaks that survived single-page
/// extraction (including `pdf-inspector` fallback pages) when the full
/// document's vocabulary attests either the unhyphenated word (`ab`) or the
/// hyphenated compound (`a-b`). Code blocks, inline code, URLs, suspended
/// hyphens (`short- and`), spaced dashes (`Monday - Friday`) and unattested
/// breaks (`conver- sion`) are left untouched.
fn dehyphenate_pages(pages: &mut [PdfPage]) {
    // Without a word-ending hyphen the dictionary and all its inflected
    // stems cannot affect a single page. In particular, skip list markers.
    if !pages.iter().any(|page| {
        let s = &page.markdown;
        s.match_indices(['-', '\u{2010}']).any(|(i, mark)| {
            s[i + mark.len()..].starts_with([' ', '\n']) && s[..i].ends_with(char::is_alphabetic)
        })
    }) {
        return;
    }
    let mut words = HashSet::<String>::new();
    let mut hyphenated = HashSet::<String>::new();
    for page in pages.iter() {
        if page.markdown.trim().is_empty() {
            continue;
        }
        collect_page_vocab(&page.markdown, &mut words, &mut hyphenated);
    }
    if words.is_empty() && hyphenated.is_empty() {
        return;
    }
    let stems = collect_doc_stems(&words);
    for page in pages.iter_mut() {
        let has_inline = page.markdown.contains("- ")
            || page.markdown.contains("\u{2010} ")
            || page.markdown.contains("-\n")
            || page.markdown.contains("\u{2010}\n");
        let has_para = page.markdown.contains("-\n\n") || page.markdown.contains("\u{2010}\n\n");
        if has_inline {
            page.markdown = dehyphenate_markdown(&page.markdown, &words, &stems, &hyphenated);
        }
        if has_para {
            page.markdown =
                rejoin_hyphenated_paragraphs(&page.markdown, &words, &stems, &hyphenated);
        }
    }
}

/// Rejoin adjacent prose blocks within a page when block A ends with
/// `<prefix>-` and block B starts with lowercase `<suffix>` (common across
/// two-column breaks or hanging-indent wraps) AND the full document's
/// vocabulary strictly attests either `<prefix><suffix>` or `<prefix>-<suffix>`.
fn rejoin_hyphenated_paragraphs(
    md: &str,
    words: &HashSet<String>,
    stems: &HashSet<String>,
    hyphenated: &HashSet<String>,
) -> String {
    let raw_blocks: Vec<&str> = md.split("\n\n").collect();
    if raw_blocks.len() < 2 {
        return md.to_owned();
    }
    let mut fence: Option<(char, usize)> = None;
    let mut in_fence_flags = Vec::with_capacity(raw_blocks.len());
    for block in &raw_blocks {
        let started_in_fence = fence.is_some();
        for line in block.lines() {
            if let Some((fch, flen)) = fence {
                if let Some((ch, len)) = fence_delimiter(line)
                    && ch == fch
                    && len >= flen
                    && line.trim().chars().all(|c| c == fch)
                {
                    fence = None;
                }
            } else if let Some(delim) = fence_delimiter(line) {
                fence = Some(delim);
            }
        }
        in_fence_flags.push(started_in_fence || fence.is_some());
    }
    let structural = |line: &str| {
        let t = line.trim_start();
        t.is_empty()
            || t.starts_with('#')
            || t.starts_with('|')
            || t.starts_with("<!--")
            || t.starts_with("![")
            || t.starts_with("```")
            || t.starts_with("~~~")
            || t.starts_with("- ")
            || t.starts_with("* ")
            || t.starts_with("> ")
    };
    let mut merged: Vec<String> = Vec::with_capacity(raw_blocks.len());
    let mut merged_in_fence: Vec<bool> = Vec::with_capacity(raw_blocks.len());
    for (idx, &block) in raw_blocks.iter().enumerate() {
        let fenced = in_fence_flags[idx];
        let joined = if !fenced
            && let (Some(prev), Some(&prev_fenced)) = (merged.last_mut(), merged_in_fence.last())
            && !prev_fenced
        {
            let prev_trimmed = prev.trim_end();
            let next_trimmed = block.trim_start();
            let prev_last_line = prev_trimmed.lines().last().unwrap_or("");
            let next_first_line = next_trimmed.lines().next().unwrap_or("");
            if !structural(prev_last_line)
                && !structural(next_first_line)
                && let Some(hyphen) = prev_trimmed
                    .chars()
                    .last()
                    .filter(|&c| matches!(c, '-' | '\u{2010}'))
            {
                let before = &prev_trimmed[..prev_trimmed.len() - hyphen.len_utf8()];
                let prefix: &str = before
                    .rsplit(|c: char| !c.is_alphabetic())
                    .next()
                    .unwrap_or("");
                let suffix: &str = next_trimmed
                    .split(|c: char| !c.is_alphabetic())
                    .next()
                    .unwrap_or("");
                let p_len = prefix.chars().count();
                let s_len = suffix.chars().count();
                if p_len >= 2
                    && s_len >= 2
                    && p_len + s_len <= 40
                    && suffix.starts_with(char::is_lowercase)
                {
                    let prefix_lc = prefix.to_lowercase();
                    let suffix_lc = suffix.to_lowercase();
                    let suspended = matches!(
                        suffix_lc.as_str(),
                        "and"
                            | "or"
                            | "to"
                            | "nor"
                            | "und"
                            | "oder"
                            | "et"
                            | "ou"
                            | "y"
                            | "o"
                            | "e"
                    );
                    let joined_word = format!("{prefix_lc}{suffix_lc}");
                    let compound = format!("{prefix_lc}-{suffix_lc}");
                    let bound_join = is_bound_dehyphen_pair(&prefix_lc, &suffix_lc);
                    let stem_join =
                        is_stem_attested_dehyphen(&prefix_lc, &suffix_lc, &joined_word, stems);
                    if !suspended
                        && !hyphenated.contains(&compound)
                        && (words.contains(&joined_word) || bound_join || stem_join)
                    {
                        let keep_len = before.len();
                        prev.truncate(keep_len);
                        prev.push_str(next_trimmed);
                        true
                    } else if !suspended && hyphenated.contains(&compound) {
                        let keep_len = prev_trimmed.len();
                        prev.truncate(keep_len);
                        prev.push_str(next_trimmed);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !joined {
            merged.push(block.to_owned());
            merged_in_fence.push(fenced);
        }
    }
    merged.join("\n\n")
}

fn fence_delimiter(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let ch = trimmed.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    (count >= 3).then_some((ch, count))
}

fn collect_page_vocab(md: &str, words: &mut HashSet<String>, hyphenated: &mut HashSet<String>) {
    let mut fence: Option<(char, usize)> = None;
    for line in md.lines() {
        if let Some((fch, flen)) = fence {
            if let Some((ch, len)) = fence_delimiter(line)
                && ch == fch
                && len >= flen
                && line.trim().chars().all(|c| c == fch)
            {
                fence = None;
            }
            continue;
        }
        if let Some(delim) = fence_delimiter(line) {
            fence = Some(delim);
            continue;
        }
        observe_words(line, true, words, hyphenated, None);
    }
}

/// The layout pass sees raw text runs. The second pass sees Markdown
/// lines, where code, link targets and either half of an already broken
/// word cannot supply evidence to join that word. Borrow the source
/// slices until we actually need a dictionary entry.
fn observe_words(
    text: &str,
    markdown: bool,
    words: &mut HashSet<String>,
    hyphenated: &mut HashSet<String>,
    mut capitals: Option<&mut HashSet<String>>,
) {
    let mut chars = text.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if markdown && ch == '`' {
            chars.by_ref().find(|&(_, c)| c == '`');
            continue;
        }
        if markdown && text[start..].starts_with("](") {
            let mut depth = 0;
            for (_, c) in chars.by_ref() {
                match c {
                    '(' => depth += 1,
                    ')' if depth == 1 => break,
                    ')' => depth -= 1,
                    _ => {}
                }
            }
            continue;
        }
        if !ch.is_alphabetic() {
            continue;
        }
        let mut len = 1;
        while chars.next_if(|&(_, c)| c.is_alphabetic()).is_some() {
            len += 1;
        }
        let end = chars.peek().map_or(text.len(), |&(i, _)| i);
        let rest = &text[end..];
        if markdown && rest.starts_with("://") {
            chars.by_ref().find(|&(_, c)| c.is_whitespace());
            continue;
        }
        let word = &text[start..end];
        let after = rest.strip_prefix(['-', '\u{2010}']);
        let prefix = after.is_some_and(|s| {
            if markdown {
                s.is_empty() || s.starts_with(' ')
            } else {
                s.trim_start().is_empty()
            }
        });
        let suffix = markdown
            && text[..start]
                .strip_suffix(' ')
                .and_then(|s| s.strip_suffix(['-', '\u{2010}']))
                .is_some_and(|s| s.ends_with(char::is_alphabetic));
        if let Some(capitals) = capitals.as_deref_mut()
            && (4..=16).contains(&len)
            && !prefix
            && !suffix
            && ch.is_ascii_uppercase()
            && word.bytes().all(|b| b.is_ascii_uppercase())
            && !capitals.contains(word)
        {
            capitals.insert(word.to_owned());
        }
        if (3..=40).contains(&len) && !prefix && !suffix && !words.contains(word) {
            // Preserve the original per-character mapping (including Greek sigma).
            words.insert(if word.is_ascii() {
                word.to_ascii_lowercase()
            } else {
                word.chars().flat_map(char::to_lowercase).collect()
            });
        }
        if let Some(tail) = after
            && (2..=38).contains(&len)
        {
            let second = tail
                .chars()
                .take_while(|c| c.is_alphabetic())
                .take(41 - len);
            let other_len = second.clone().count();
            if other_len >= 2 && len + other_len <= 40 {
                let compound = word
                    .chars()
                    .chain(['-'])
                    .chain(second)
                    .flat_map(char::to_lowercase);
                hyphenated.insert(compound.collect());
            }
        }
    }
}

fn dehyphenate_markdown(
    md: &str,
    words: &HashSet<String>,
    stems: &HashSet<String>,
    hyphenated: &HashSet<String>,
) -> String {
    let lines: Vec<&str> = md.split('\n').collect();
    let mut out = String::with_capacity(md.len());
    let mut fence: Option<(char, usize)> = None;
    let mut first_line = true;
    let prev_structural = |line: &str| {
        let t = line.trim_start();
        t.is_empty()
            || t.starts_with('#')
            || t.starts_with('|')
            || t.starts_with("<!--")
            || t.starts_with("![")
            || t.starts_with("```")
            || t.starts_with("~~~")
    };
    let next_structural = |line: &str| {
        let t = line.trim_start();
        t.is_empty()
            || t.starts_with('#')
            || t.starts_with('|')
            || t.starts_with("<!--")
            || t.starts_with("![")
            || t.starts_with("```")
            || t.starts_with("~~~")
            || t.starts_with("- ")
            || t.starts_with("* ")
            || t.starts_with("> ")
    };
    let mut idx = 0;
    while idx < lines.len() {
        let line = lines[idx];
        if !first_line {
            out.push('\n');
        }
        first_line = false;
        if let Some((fch, flen)) = fence {
            out.push_str(line);
            if let Some((ch, len)) = fence_delimiter(line)
                && ch == fch
                && len >= flen
                && line.trim().chars().all(|c| c == fch)
            {
                fence = None;
            }
            idx += 1;
            continue;
        }
        if let Some(delim) = fence_delimiter(line) {
            fence = Some(delim);
            out.push_str(line);
            idx += 1;
            continue;
        }
        // Rejoin single-newline hyphen wraps (`evalu-\n ated`, `bet-\n ter`)
        // without touching blank-line paragraph breaks (`\n\n`).
        let mut cur = line.to_owned();
        while idx + 1 < lines.len() {
            let next = lines[idx + 1];
            if prev_structural(&cur) || next_structural(next) {
                break;
            }
            let cur_trimmed = cur.trim_end();
            let Some(hyphen) = cur_trimmed
                .chars()
                .last()
                .filter(|&c| matches!(c, '-' | '\u{2010}'))
            else {
                break;
            };
            let before = &cur_trimmed[..cur_trimmed.len() - hyphen.len_utf8()];
            let prefix: &str = before
                .rsplit(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            let next_trimmed = next.trim_start();
            let suffix: &str = next_trimmed
                .split(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            let p_len = prefix.chars().count();
            let s_len = suffix.chars().count();
            if !(p_len >= 2
                && s_len >= 2
                && p_len + s_len <= 40
                && suffix.starts_with(char::is_lowercase))
            {
                break;
            }
            let prefix_lc = prefix.to_lowercase();
            let suffix_lc = suffix.to_lowercase();
            let suspended = matches!(
                suffix_lc.as_str(),
                "and" | "or" | "to" | "nor" | "und" | "oder" | "et" | "ou" | "y" | "o" | "e"
            );
            if suspended {
                break;
            }
            let joined_word = format!("{prefix_lc}{suffix_lc}");
            let compound = format!("{prefix_lc}-{suffix_lc}");
            if !hyphenated.contains(&compound)
                && (words.contains(&joined_word)
                    || is_bound_dehyphen_pair(&prefix_lc, &suffix_lc)
                    || is_stem_attested_dehyphen(&prefix_lc, &suffix_lc, &joined_word, stems))
            {
                let keep_len = before.len();
                cur.truncate(keep_len);
                cur.push_str(next_trimmed);
                idx += 1;
            } else if hyphenated.contains(&compound) {
                let keep_len = cur_trimmed.len();
                cur.truncate(keep_len);
                cur.push_str(next_trimmed);
                idx += 1;
            } else {
                break;
            }
        }
        if !cur.contains("- ") && !cur.contains("\u{2010} ") {
            out.push_str(&cur);
        } else {
            out.push_str(&dehyphenate_line(&cur, words, stems, hyphenated));
        }
        idx += 1;
    }
    out
}

fn dehyphenate_line(
    line: &str,
    words: &HashSet<String>,
    stems: &HashSet<String>,
    hyphenated: &HashSet<String>,
) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    let mut in_code = false;
    while i < chars.len() {
        if chars[i] == '`' {
            in_code = !in_code;
            out.push(chars[i]);
            i += 1;
            continue;
        }
        if in_code {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Preserve Markdown link/image destinations verbatim.
        if chars[i] == ']' && i + 1 < chars.len() && chars[i + 1] == '(' {
            out.push(']');
            out.push('(');
            i += 2;
            let mut depth = 1usize;
            while i < chars.len() && depth > 0 {
                match chars[i] {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                out.push(chars[i]);
                i += 1;
            }
            continue;
        }
        if !chars[i].is_alphabetic() {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let p_start = i;
        while i < chars.len() && chars[i].is_alphabetic() {
            i += 1;
        }
        let p_end = i;
        let p_len = p_end - p_start;
        if p_len >= 2 && p_end < chars.len() && matches!(chars[p_end], '-' | '\u{2010}') {
            let mut sp = p_end + 1;
            while sp < chars.len() && chars[sp] == ' ' {
                sp += 1;
            }
            if sp > p_end + 1 && sp < chars.len() && chars[sp].is_alphabetic() {
                let s_start = sp;
                let mut s_end = sp;
                while s_end < chars.len() && chars[s_end].is_alphabetic() {
                    s_end += 1;
                }
                let s_len = s_end - s_start;
                if s_len >= 2 && p_len + s_len <= 40 {
                    let prefix_lc: String = chars[p_start..p_end]
                        .iter()
                        .flat_map(|c| c.to_lowercase())
                        .collect();
                    let suffix_lc: String = chars[s_start..s_end]
                        .iter()
                        .flat_map(|c| c.to_lowercase())
                        .collect();
                    let suspended = matches!(
                        suffix_lc.as_str(),
                        "and"
                            | "or"
                            | "to"
                            | "nor"
                            | "und"
                            | "oder"
                            | "et"
                            | "ou"
                            | "y"
                            | "o"
                            | "e"
                    );
                    if !suspended {
                        let joined = format!("{prefix_lc}{suffix_lc}");
                        let compound = format!("{prefix_lc}-{suffix_lc}");
                        let suffix_lower = chars[s_start].is_lowercase();
                        let bound_join = is_bound_dehyphen_pair(&prefix_lc, &suffix_lc);
                        let stem_join =
                            is_stem_attested_dehyphen(&prefix_lc, &suffix_lc, &joined, stems);
                        if suffix_lower
                            && !hyphenated.contains(&compound)
                            && (words.contains(&joined) || bound_join || stem_join)
                        {
                            for &c in &chars[p_start..p_end] {
                                out.push(c);
                            }
                            for &c in &chars[s_start..s_end] {
                                out.push(c);
                            }
                            i = s_end;
                            continue;
                        }
                        if hyphenated.contains(&compound)
                            || !suffix_lower
                            || (s_len >= 4
                                && words.contains(&prefix_lc)
                                && words.contains(&suffix_lc))
                        {
                            for &c in &chars[p_start..p_end] {
                                out.push(c);
                            }
                            out.push(chars[p_end]);
                            for &c in &chars[s_start..s_end] {
                                out.push(c);
                            }
                            i = s_end;
                            continue;
                        }
                    }
                }
            }
        }
        for &c in &chars[p_start..p_end] {
            out.push(c);
        }
    }
    out
}

fn is_compound_prefix(prefix_lc: &str) -> bool {
    matches!(
        prefix_lc,
        "anti"
            | "auto"
            | "cross"
            | "extra"
            | "inter"
            | "intra"
            | "macro"
            | "meta"
            | "micro"
            | "mid"
            | "mini"
            | "multi"
            | "neo"
            | "non"
            | "over"
            | "post"
            | "pre"
            | "proto"
            | "pseudo"
            | "self"
            | "semi"
            | "sub"
            | "super"
            | "trans"
            | "ultra"
            | "under"
            | "well"
            | "high"
            | "low"
            | "fine"
            | "zero"
            | "few"
            | "long"
            | "short"
            | "real"
            | "open"
            | "end"
            | "top"
            | "left"
            | "right"
            | "gold"
            | "stack"
            | "deeply"
            | "similarly"
            | "randomly"
            | "attention"
    )
}

/// Conservative inflectional stem variants for an ASCII lowercase word (`>= 4` chars),
/// used to let inflected forms in the same document attest each other across a
/// line-wrap hyphen (e.g. `results` attests `re- sult`, `detail` attests `de- tailed`).
fn inflectional_stems(word: &str) -> Vec<String> {
    if word.len() < 4 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    out.push(word.to_owned());
    let mut push_if_long = |s: String| {
        if s.len() >= 4 && !out.contains(&s) {
            out.push(s);
        }
    };
    if let Some(stem) = word.strip_suffix("ies")
        && word.len() >= 5
    {
        push_if_long(format!("{stem}y"));
    } else if word.len() >= 6
        && (word.ends_with("ses")
            || word.ends_with("xes")
            || word.ends_with("zes")
            || word.ends_with("ches")
            || word.ends_with("shes"))
    {
        push_if_long(word[..word.len() - 2].to_owned());
    } else if let Some(stem) = word.strip_suffix('s')
        && !word.ends_with("ss")
        && word.len() >= 5
    {
        push_if_long(stem.to_owned());
    }

    if let Some(stem) = word.strip_suffix("ied")
        && word.len() >= 5
    {
        push_if_long(format!("{stem}y"));
    } else if let Some(base) = word.strip_suffix("ed")
        && word.len() >= 6
    {
        push_if_long(base.to_owned());
        push_if_long(format!("{base}e"));
        let b = base.as_bytes();
        if b.len() >= 4
            && b[b.len() - 1] == b[b.len() - 2]
            && !matches!(b[b.len() - 1], b'a' | b'e' | b'i' | b'o' | b'u')
        {
            push_if_long(base[..base.len() - 1].to_owned());
        }
    }

    if let Some(base) = word.strip_suffix("ing")
        && word.len() >= 7
    {
        push_if_long(base.to_owned());
        push_if_long(format!("{base}e"));
        let b = base.as_bytes();
        if b.len() >= 4
            && b[b.len() - 1] == b[b.len() - 2]
            && !matches!(b[b.len() - 1], b'a' | b'e' | b'i' | b'o' | b'u')
        {
            push_if_long(base[..base.len() - 1].to_owned());
        }
    }

    if let Some(stem) = word.strip_suffix("ily")
        && word.len() >= 6
    {
        push_if_long(format!("{stem}y"));
    } else if let Some(stem) = word.strip_suffix("ly")
        && word.len() >= 6
    {
        push_if_long(stem.to_owned());
    }

    if let Some(stem) = word.strip_suffix("ments")
        && word.len() >= 9
    {
        push_if_long(stem.to_owned());
    } else if let Some(stem) = word.strip_suffix("ment")
        && word.len() >= 8
    {
        push_if_long(stem.to_owned());
    }

    if let Some(base) = word.strip_suffix("ers")
        && word.len() >= 7
    {
        push_if_long(base.to_owned());
        push_if_long(format!("{base}e"));
    } else if let Some(base) = word.strip_suffix("er")
        && word.len() >= 6
    {
        push_if_long(base.to_owned());
        push_if_long(format!("{base}e"));
    }

    out
}

pub(super) fn collect_doc_stems(words: &HashSet<String>) -> HashSet<String> {
    let mut stems = HashSet::with_capacity(words.len());
    for word in words {
        for stem in inflectional_stems(word) {
            stems.insert(stem);
        }
    }
    stems
}

pub(super) fn is_stem_attested_dehyphen(
    prefix_lc: &str,
    suffix_lc: &str,
    joined: &str,
    stems: &HashSet<String>,
) -> bool {
    if stems.is_empty()
        || joined.len() < 5
        || prefix_lc.len() < 2
        || suffix_lc.len() < 2
        || is_compound_prefix(prefix_lc)
    {
        return false;
    }
    inflectional_stems(joined)
        .iter()
        .any(|stem| stems.contains(stem))
}

/// Whether `prefix_lc` + `suffix_lc` is an unambiguous English word split at
/// a bound derivational or inflectional suffix (e.g. `computa- tional`,
/// `segmenta- tion`, `autoencod- ing`, `reason- able`) even when the joined
/// word occurs only once in the document.
///
/// Requires `prefix_lc` to have at least 3 ASCII letters (preventing 2-letter
/// column-collision fragments like `ad- tion`), excludes productive compound
/// prefixes (`non-`, `multi-`, `co-`, `self-`, …), and matches only pure bound
/// suffixes that do not stand alone as independent prose words after a hyphen.
pub(super) fn is_bound_dehyphen_pair(prefix_lc: &str, suffix_lc: &str) -> bool {
    if prefix_lc.len() < 3
        || !prefix_lc.bytes().all(|b| b.is_ascii_lowercase())
        || !suffix_lc.bytes().all(|b| b.is_ascii_lowercase())
        || is_compound_prefix(prefix_lc)
    {
        return false;
    }
    matches!(
        suffix_lc,
        "tion"
            | "tions"
            | "sion"
            | "sions"
            | "ation"
            | "ations"
            | "ition"
            | "itions"
            | "ution"
            | "utions"
            | "tional"
            | "tionally"
            | "sional"
            | "ment"
            | "ments"
            | "mental"
            | "ness"
            | "nesses"
            | "ity"
            | "ities"
            | "sity"
            | "sities"
            | "ality"
            | "alities"
            | "ility"
            | "ilities"
            | "ability"
            | "abilities"
            | "ibility"
            | "ibilities"
            | "bility"
            | "bilities"
            | "ivity"
            | "ivities"
            | "cation"
            | "cations"
            | "cated"
            | "cating"
            | "tial"
            | "tially"
            | "cial"
            | "cially"
            | "rized"
            | "rizing"
            | "rizes"
            | "rization"
            | "rizations"
            | "turer"
            | "turers"
            | "tured"
            | "eterization"
            | "eterizations"
            | "erization"
            | "erizations"
            | "pretation"
            | "pretations"
            | "prehension"
            | "onstrate"
            | "onstrated"
            | "onstrates"
            | "onstrating"
            | "onstration"
            | "guish"
            | "guished"
            | "guishing"
            | "guishes"
            | "tributor"
            | "tributors"
            | "tributing"
            | "tributed"
            | "tribution"
            | "tributions"
            | "ency"
            | "encies"
            | "ancy"
            | "ancies"
            | "ence"
            | "ences"
            | "ance"
            | "ances"
            | "ical"
            | "ically"
            | "cally"
            | "sically"
            | "tically"
            | "ally"
            | "nally"
            | "mally"
            | "rally"
            | "ingly"
            | "edly"
            | "ively"
            | "sively"
            | "tively"
            | "ously"
            | "iously"
            | "eously"
            | "uously"
            | "ably"
            | "ibly"
            | "sibly"
            | "fully"
            | "lessly"
            | "ative"
            | "itive"
            | "tive"
            | "sive"
            | "nize"
            | "nise"
            | "nizes"
            | "nises"
            | "nizing"
            | "nising"
            | "nized"
            | "nised"
            | "nization"
            | "nisation"
            | "nizations"
            | "nisations"
            | "izing"
            | "ising"
            | "ized"
            | "ised"
            | "izes"
            | "ises"
            | "ization"
            | "isation"
            | "izations"
            | "isations"
            | "izer"
            | "izers"
            | "iser"
            | "isers"
            | "ifying"
            | "ified"
            | "ifies"
            | "ating"
            | "ated"
            | "ates"
            | "eous"
            | "ious"
            | "uous"
            | "tious"
            | "cious"
            | "able"
            | "ible"
            | "sible"
            | "ular"
            | "ularly"
            | "uary"
            | "ory"
            | "logy"
            | "logical"
            | "nology"
            | "nologies"
            | "nomics"
            | "graphy"
            | "graphic"
            | "metry"
            | "metric"
            | "ture"
            | "tures"
            | "tural"
            | "tude"
            | "tudes"
            | "istic"
            | "istics"
            | "istical"
            | "ists"
            | "isms"
            | "lity"
            | "lities"
            | "fier"
            | "fiers"
            | "ship"
            | "ships"
            | "hood"
            | "ward"
            | "wards"
            | "wise"
            | "sponding"
            | "tiveness"
            | "fective"
            | "fectiveness"
            | "ing"
            | "ings"
            | "ered"
            | "ering"
    )
}

pub(crate) fn screenshot_reference(page: usize, name: &str) -> String {
    format!(
        "<!-- ![Page {page}](.markitai/screenshots/{}) -->",
        screenshot_destination(name)
    )
}

// Screenshot names are filesystem basenames, not pre-escaped URLs. Encode the
// raw UTF-8 bytes once, including URI delimiters and HTML comment terminators.
fn screenshot_destination(name: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut output = String::with_capacity(name.len());
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            output.push(byte as char);
        } else {
            output.push('%');
            output.push(HEX[(byte >> 4) as usize] as char);
            output.push(HEX[(byte & 15) as usize] as char);
        }
    }
    output
}

/// One bold span across a line wrap: the page reader closes and reopens bold
/// at each physical line (`**wrapped** **text**`). Bold-italic markers,
/// whitespace-adjacent markers and fenced code are left alone.
fn join_bold_runs(markdown: &str) -> std::borrow::Cow<'_, str> {
    if !markdown.contains("** **") {
        return std::borrow::Cow::Borrowed(markdown);
    }
    let mut output = String::with_capacity(markdown.len());
    let mut fenced = false;
    for (index, line) in markdown.split('\n').enumerate() {
        if index > 0 {
            output.push('\n');
        }
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
        }
        if fenced || !line.contains("** **") {
            output.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(at) = rest.find("** **") {
            let before = rest[..at].chars().next_back();
            let after = rest[at + 5..].chars().next();
            let joinable = |ch: Option<char>| ch.is_some_and(|ch| !ch.is_whitespace() && ch != '*');
            output.push_str(&rest[..at]);
            output.push_str(if joinable(before) && joinable(after) {
                " "
            } else {
                "** **"
            });
            rest = &rest[at + 5..];
        }
        output.push_str(rest);
    }
    std::borrow::Cow::Owned(output)
}

/// An isolated, numbered figure caption. A reference in running text
/// ("see Fig. 2") or a label with a qualifier is not a caption.
fn figure_caption(s: &str) -> bool {
    if s.len() > 640 || s.contains(['[', ']', '<', '>', '`', '\\']) {
        return false;
    }
    let Some((label, rest)) = s.split_once([':', '：']) else {
        return false;
    };
    let Some(number) = ["圖", "图", "Figure ", "Fig. "]
        .into_iter()
        .find_map(|prefix| label.strip_prefix(prefix))
    else {
        return false;
    };
    let number = number.trim();
    !rest.trim().is_empty()
        && !number.is_empty()
        && number.len() <= 18
        && number
            .chars()
            .all(|c| c.is_ascii_digit() || "一二三四五六七八九十百〇零".contains(c))
}

/// A text representation of a diagram cannot reconstruct every edge.
/// Let readers open the actual figure on its original page. Only reuse a
/// simple input URL, never a redirect destination, query or credentials.
pub(crate) fn link_figure_captions(md: &mut String, source: &str) {
    if !md.contains("<!-- Page number: ") || source.len() > 2048 {
        return;
    }
    let Ok(mut url) = reqwest::Url::parse(source) else {
        return;
    };
    if !matches!(url.scheme(), "http" | "https")
        || crate::fetch::credential_material(&url)
        || url.query().is_some()
    {
        return;
    }
    url.set_fragment(None);
    let mut output = String::new();
    let mut cursor = 0;
    let mut page = None;
    let mut fence = None;
    let mut offset = 0;
    let mut budget = 128;
    for raw in md.split_inclusive('\n') {
        let s = raw.trim_end_matches('\n');
        let start = offset;
        offset += raw.len();
        if let Some((ch, n)) = fence_delimiter(s) {
            match fence {
                None => fence = Some((ch, n)),
                Some((prev, len)) if ch == prev && n >= len => fence = None,
                _ => {}
            }
            continue;
        }
        if fence.is_some() {
            continue;
        }
        if let Some(n) = s
            .strip_prefix("<!-- Page number: ")
            .and_then(|s| s.strip_suffix(" -->"))
        {
            page = n.parse::<u32>().ok().filter(|n| *n != 0);
            continue;
        }
        let Some(n) = page else { continue };
        if !s.starts_with(['圖', '图', 'F'])
            || !figure_caption(s)
            || !md[..start].ends_with("\n\n")
            || !(offset == md.len() || md[offset..].starts_with('\n'))
        {
            continue;
        }
        let target = crate::formats::link_destination(url.as_str());
        output.push_str(&md[cursor..start]);
        output.push_str(&format!("[{s}]({target}#page={n})"));
        cursor = start + s.len();
        budget -= 1;
        if budget == 0 {
            break;
        }
    }
    if cursor != 0 {
        output.push_str(&md[cursor..]);
        *md = output;
    }
}

/// The length of the page-number marker that opens a page's section.
fn marker_len(section: &str) -> usize {
    if section.starts_with("<!-- Page number: ") {
        section.find(" -->").map_or(0, |end| end + " -->".len())
    } else {
        0
    }
}

/// Why a page's native text was not recovered, when OCR has not read it:
/// its section is then only its marker (see [`unrecovered_warnings`]).
fn unrecovered_reason(page: &PdfPage) -> Option<&str> {
    if page.ocr_completed && page.markdown.trim().is_empty() {
        return None;
    }
    (page.needs_ocr || page.markdown.trim().is_empty()).then(|| {
        page.ocr_reason
            .as_deref()
            .unwrap_or("empty native text extraction")
    })
}

/// Metadata key listing the pages whose text no reader recovered.
pub(crate) const UNREAD_PAGES: &str = "unread_pages";

/// Metadata key of where the vector charts kept as pictures are on their
/// pages: `{"version": 1, "pages": [{"page", "images": [{"bbox"}]}]}`, boxes
/// `[x0, y0, x1, y1]` in points from the page's top-left corner, in the
/// order the page's Markdown places them. The output moves it out of the
/// metadata ([`crate::ConversionOutput::pdf_figures`]).
pub(crate) const FIGURES: &str = "pdf_figures";

/// A chart's box ([`geometry::Chart`], from the frame's bottom-left corner)
/// from the page's top-left corner, to a hundredth of a point.
fn figure_box(chart: geometry::Chart, frame: geometry::Frame) -> [f64; 4] {
    let round = |value: f32| (f64::from(value) * 100.).round() / 100.;
    [
        round(chart.x0),
        round(frame.height - chart.y1),
        round(chart.x1),
        round(frame.height - chart.y0),
    ]
}

/// Metadata key of where each page's text came from (see
/// [`PdfPage::source`]): `{"page", "source", "reason"}` in page order. The
/// output moves it out of the metadata into the result's `page_sources`.
pub(crate) const PAGE_SOURCES: &str = "page_sources";

/// Whether `warning` is one of [`unrecovered_warnings`]: it tells the user to
/// run OCR, which a model that read the page images has made unnecessary.
pub(crate) fn is_unrecovered_warning(warning: &str) -> bool {
    warning.starts_with("PDF is scanned: ")
        || (warning.starts_with("PDF page")
            && warning.contains("): native text was not recovered ("))
}

/// The warnings for the pages whose native text was not recovered, as
/// `(page, reason)` of a document of `total` pages: one for each reason,
/// its pages as ranges, or, when they are nine pages in ten or more, one
/// that says the document is scanned.
fn unrecovered_warnings(pages: &[(usize, &str)], total: usize) -> Vec<String> {
    if pages.is_empty() {
        return Vec::new();
    }
    let total = total.max(pages.len());
    let numbers = |reason: Option<&str>| {
        pages
            .iter()
            .filter(|(_, own)| reason.is_none_or(|reason| reason == *own))
            .map(|(number, _)| *number)
            .collect::<Vec<_>>()
    };
    if pages.len() * 10 >= total * 9 {
        let all = numbers(None);
        let (has, them) = if all.len() == 1 {
            ("page has", "it")
        } else {
            ("pages have", "them")
        };
        let label = if all.len() == 1 { "page" } else { "pages" };
        return vec![format!(
            "PDF is scanned: {} of {total} {has} no readable text ({label} {}); run again with --ocr to read {them}.",
            all.len(),
            crate::formats::page_ranges(&all)
        )];
    }
    let mut reasons: Vec<&str> = Vec::new();
    for (_, reason) in pages {
        if !reasons.contains(reason) {
            reasons.push(reason);
        }
    }
    reasons
        .into_iter()
        .map(|reason| {
            let own = numbers(Some(reason));
            let (label, these) = if own.len() == 1 {
                ("page", "it")
            } else {
                ("pages", "them")
            };
            format!(
                "PDF {label} {} ({} of {total}): native text was not recovered ({reason}); OCR is required to read {these}. Run again with --ocr.",
                crate::formats::page_ranges(&own),
                own.len()
            )
        })
        .collect()
}

fn page_markdown(page: &PdfPage, warnings: &mut Vec<String>) -> String {
    let number = page.number;
    let marker = format!("<!-- Page number: {number} -->");
    if page.ocr_completed && page.markdown.trim().is_empty() {
        return marker;
    }
    if unrecovered_reason(page).is_some() {
        marker
    } else {
        warnings.extend(omitted_text_warning(page));
        format!("{marker}\n\n{}", join_bold_runs(page.markdown.trim()))
    }
}

/// The warning for the text the page reader left out of a native page, or
/// could only partly decode; none once OCR read the page.
fn omitted_text_warning(page: &PdfPage) -> Option<String> {
    let omitted = page.omitted_text.filter(|_| !page.ocr_completed)?;
    let plural = |count: u32, one: &str, many: &str| {
        format!("{count} {}", if count == 1 { one } else { many })
    };
    let mut parts = Vec::new();
    if omitted.runs > 0 {
        parts.push(format!(
            "{} ({}) could not be decoded and {} omitted",
            plural(omitted.runs, "text run", "text runs"),
            plural(omitted.chars, "character", "characters"),
            if omitted.runs == 1 { "was" } else { "were" }
        ));
    }
    if omitted.replacement_chars > 0 {
        parts.push(format!(
            "{} could not be decoded and {} as U+FFFD",
            plural(omitted.replacement_chars, "character", "characters"),
            if omitted.replacement_chars == 1 {
                "shows"
            } else {
                "show"
            }
        ));
    }
    if omitted.unidentified_glyphs {
        parts.push(
            "a font on the page names its glyphs by index only, and any text in it could not be read"
                .to_string(),
        );
    }
    if parts.is_empty() {
        return None;
    }
    let object = if omitted.runs + omitted.replacement_chars > 1 {
        "them"
    } else {
        "it"
    };
    Some(format!(
        "PDF page {}: {}; run again with --ocr to recover {object}.",
        page.number,
        parts.join("; ")
    ))
}

fn readable_fallback(text: &str) -> bool {
    if text.len() > 1024 * 1024
        || text.chars().any(|ch| {
            ch == '\u{fffd}'
                || (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
                || matches!(ch as u32, 0xe000..=0xf8ff | 0xf0000..=0xffffd | 0x100000..=0x10fffd)
        })
    {
        return false;
    }
    let (cleaned, _) = text_trust::strip_dot_leaders(text);
    let visible = cleaned.chars().filter(|ch| !ch.is_whitespace()).count();
    let alphanumeric = cleaned.chars().filter(|ch| ch.is_alphanumeric()).count();
    alphanumeric >= 20 && alphanumeric * 100 >= visible * 55
}

/// Sort positioned text items into visual lines (top-to-bottom, left-to-right
/// within each baseline cluster) using strict total orders only — zero
/// non-transitive tolerance comparators in `sort_by`.
fn sort_items_by_visual_lines(items: &mut [&pdf_inspector::TextItem]) {
    items.sort_by(|a, b| b.y.total_cmp(&a.y).then_with(|| a.x.total_cmp(&b.x)));
    let mut start = 0;
    while start < items.len() {
        let anchor_y = items[start].y;
        let mut max_fs = items[start].font_size.max(1.0);
        let mut end = start + 1;
        while end < items.len() {
            let tol = max_fs.max(items[end].font_size).max(1.0) * 0.35;
            if (anchor_y - items[end].y).abs() <= tol {
                max_fs = max_fs.max(items[end].font_size);
                end += 1;
            } else {
                break;
            }
        }
        items[start..end].sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| b.y.total_cmp(&a.y)));
        start = end;
    }
}

/// Rescue clean Table-of-Contents / index pages whose repeated dot-leaders
/// (including spaced `. . . .` leaders) tripped the page reader's
/// non-alphanumeric garbage heuristic.
/// Returns `true` when rescued via raw `lopdf` text (meaning positioned
/// `pdf_inspector` items were dropped and `layout.rs` must not overwrite it).
fn recover_dot_leader_page(
    pdf: &lopdf::Document,
    loaded: Option<&pdf_inspector::LoadedPdf>,
    number: u32,
    page: &mut pdf_inspector::PageMarkdown,
    inspection: &PageInspection,
) -> bool {
    if !page.needs_ocr
        || page.ocr_reason.as_deref() != Some(pdf_inspector::OCR_REASON_SUSPECTED_GARBLED_TEXT)
        || !inspection.signals.is_empty()
        || !inspection.warnings.is_empty()
        || !inspection.images.is_empty()
    {
        return false;
    }
    let alnum_after_leaders = |s: &str| {
        let (cleaned, _) = text_trust::strip_dot_leaders(s);
        cleaned.chars().filter(|ch| ch.is_alphanumeric()).count()
    };
    let mut joined_opt: Option<String> = None;
    let mut top_heading: Option<String> = None;
    if let Some(loaded_pdf) = loaded
        && let Ok((items, _)) = loaded_pdf.text_with_positions_and_rotations(
            Some(&HashSet::from([number])),
            pdf_inspector::PositionOptions::new(),
        )
    {
        let mut text_items: Vec<&pdf_inspector::TextItem> = items
            .iter()
            .filter(|i| {
                matches!(i.item_type, pdf_inspector::types::ItemType::Text)
                    && !i.text.trim().is_empty()
            })
            .collect();
        if !text_items.is_empty() {
            sort_items_by_visual_lines(&mut text_items);
            let mut sizes: Vec<f32> = text_items.iter().map(|i| i.font_size).collect();
            sizes.sort_by(f32::total_cmp);
            let median_fs = sizes[sizes.len() / 2];
            if text_items[0].font_size >= median_fs * 1.2 {
                let first_y = text_items[0].y;
                let first_fs = text_items[0].font_size.max(1.0);
                let heading_line: String = text_items
                    .iter()
                    .take_while(|i| (first_y - i.y).abs() <= first_fs.max(i.font_size) * 0.35)
                    .map(|i| i.text.trim())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !heading_line.is_empty() && heading_line.len() <= 80 {
                    top_heading = Some(heading_line);
                }
            }
            let mut joined = String::new();
            let mut line_anchor_y: Option<f32> = None;
            let mut line_max_fs = 10.0f32;
            for item in text_items {
                if let Some(anchor_y) = line_anchor_y {
                    if (anchor_y - item.y).abs() > line_max_fs.max(item.font_size).max(1.0) * 0.35 {
                        joined.push('\n');
                        line_anchor_y = Some(item.y);
                        line_max_fs = item.font_size.max(1.0);
                    } else {
                        line_max_fs = line_max_fs.max(item.font_size);
                        if !joined.ends_with(' ') && !item.text.starts_with(' ') {
                            joined.push(' ');
                        }
                    }
                } else {
                    line_anchor_y = Some(item.y);
                    line_max_fs = item.font_size.max(1.0);
                }
                joined.push_str(&item.text);
            }
            joined_opt = Some(joined);
        }
    }
    let raw_opt = pdf
        .extract_text_with_limit(&[number], MAX_STREAM_BYTES)
        .ok()
        .filter(|text| text_trust::is_clean_dot_leader_page(text));
    let joined_alnum = joined_opt.as_deref().map_or(0, alnum_after_leaders);
    let raw_alnum = raw_opt.as_deref().map_or(0, alnum_after_leaders);
    // Prefer positioned extraction only when `drop_undecodable_runs` did not
    // strip a substantial share of the page's spaced-dot TOC entries.
    if let Some(joined) = joined_opt
        && text_trust::is_clean_dot_leader_page(&joined)
        && raw_alnum <= joined_alnum.saturating_add(20)
    {
        page.markdown = joined;
        page.needs_ocr = false;
        page.ocr_reason = None;
        return false;
    }
    if let Some(raw) = raw_opt {
        let mut lines_out = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let escaped = super::escape(trimmed);
            if idx == 0
                && top_heading
                    .as_deref()
                    .is_some_and(|h| h.eq_ignore_ascii_case(trimmed))
            {
                lines_out.push(format!("# {escaped}\n"));
            } else {
                lines_out.push(escaped);
            }
        }
        page.markdown = lines_out.join("\n");
        page.needs_ocr = false;
        page.ocr_reason = None;
        return true;
    }
    false
}

fn recover_plain_text(
    pdf: &lopdf::Document,
    number: u32,
    page_id: ObjectId,
    page: &mut pdf_inspector::PageMarkdown,
    inspection: &PageInspection,
    warnings: &mut Vec<String>,
) {
    // The layout API also rejects pages for unnamed formatting/GID heuristics.
    // An unused image resource can also cause a false scan verdict. Only recover
    // when executed content has no raster, hidden text or uninspected streams.
    if !page.needs_ocr
        || page
            .ocr_reason
            .as_deref()
            .is_some_and(|reason| reason != "scanned")
        || !inspection.signals.is_empty()
        || !inspection.warnings.is_empty()
        || !inspection.images.is_empty()
    {
        return;
    }
    let Ok(fonts) = pdf.get_page_fonts(page_id) else {
        return;
    };
    if fonts.values().any(|font| {
        font.get(b"Subtype")
            .and_then(Object::as_name)
            .is_ok_and(|name| name == b"Type3")
    }) {
        return;
    }
    let Ok(text) = pdf.extract_text_with_limit(&[number], MAX_STREAM_BYTES) else {
        return;
    };
    if !readable_fallback(&text) {
        return;
    }
    page.markdown = super::escape(text.trim());
    page.needs_ocr = false;
    // A scan verdict here comes from image resources the page declares but
    // never draws; the other verdicts are unnamed layout/GID heuristics.
    let reason = if page.ocr_reason.as_deref() == Some("scanned") {
        "it looked like a scan but draws no image"
    } else {
        "its layout could not be reconstructed"
    };
    warnings.push(format!("PDF page {number}: read as plain text because {reason}. Reading order, paragraph breaks and text styling may differ."));
}

/// A page's bullet-sized marks as the page reader is given them, in the
/// page's own coordinates (the reader's text is not moved to the page box).
/// A mark inside a ruled table is a status dot or an icon in a cell, not a
/// list bullet.
fn reader_marks(
    frame: geometry::Frame,
    grids: &[geometry::Grid],
    marks: &[geometry::Mark],
) -> Vec<geometry::Mark> {
    let in_table = |mark: &geometry::Mark| {
        grids.iter().any(|grid| {
            mark.x0 >= grid.xs[0]
                && mark.x1 <= grid.xs[grid.xs.len() - 1]
                && mark.y0 >= grid.ys[0]
                && mark.y1 <= grid.ys[grid.ys.len() - 1]
        })
    };
    marks
        .iter()
        .filter(|mark| !in_table(mark))
        .map(|mark| geometry::Mark {
            x0: mark.x0 + frame.x,
            y0: mark.y0 + frame.y,
            x1: mark.x1 + frame.x,
            y1: mark.y1 + frame.y,
            ..*mark
        })
        .collect()
}

/// Pages holding cells of a table in the structure tree: the page reader reads
/// those tables from the tags, which layout geometry does not override.
fn tagged_table_pages(pdf: &lopdf::Document, pages: &BTreeMap<u32, ObjectId>) -> HashSet<u32> {
    pdf_inspector::structure_tree::StructTree::from_doc(pdf)
        .map(|tree| tree.extract_tables(pages))
        .unwrap_or_default()
        .iter()
        .flat_map(|table| &table.rows)
        .flat_map(|row| &row.cells)
        .flat_map(|cell| cell.mcids.iter().map(|&(_, page)| page))
        .collect()
}

pub(super) fn extract(bytes: &[u8]) -> Result<Document> {
    extract_pages(bytes)?.finish()
}

pub(crate) fn extract_pages(bytes: &[u8]) -> Result<PdfPages> {
    extract_pages_policy(bytes, None, sanitize::Mode::Warn, &Trust::default())
}

pub(crate) fn extract_with_config(bytes: &[u8], cfg: &serde_json::Value) -> Result<Document> {
    configured_pages(bytes, None, cfg)?.finish()
}

pub(crate) fn extract_pages_bounded_with_config(
    bytes: &[u8],
    max_pages: usize,
    cfg: &serde_json::Value,
) -> Result<PdfPages> {
    configured_pages(bytes, Some(max_pages), cfg)
}

fn configured_pages(
    bytes: &[u8],
    max_pages: Option<usize>,
    cfg: &serde_json::Value,
) -> Result<PdfPages> {
    let mut pages = extract_pages_policy(
        bytes,
        max_pages,
        sanitize::Mode::from_config(cfg)?,
        &Trust::from_config(cfg),
    )?;
    pages.keep_table_pages = crate::config::keeps_page_markers(cfg);
    Ok(pages)
}

/// What the text-layer check ([`text_trust`]) needs of the configuration:
/// which writing systems OCR reads, and whether it runs.
pub(crate) struct Trust {
    /// `ocr.lang` as configured, for the advice.
    lang: String,
    readable: &'static [&'static str],
    ocr: bool,
}

impl Default for Trust {
    fn default() -> Self {
        Self::from_config(&serde_json::Value::Null)
    }
}

impl Trust {
    pub(crate) fn from_config(cfg: &serde_json::Value) -> Self {
        let lang = cfg
            .pointer("/ocr/lang")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|lang| !lang.is_empty())
            .unwrap_or("en");
        let spelling = lang.to_ascii_lowercase().replace('_', "-");
        Self {
            lang: lang.to_owned(),
            readable: text_trust::readable_scripts(&spelling),
            ocr: crate::config::enabled(cfg, "/ocr/enabled"),
        }
    }

    /// Judge a page's text, as the reader gives it: a page whose layer
    /// fails is sent to OCR, unless OCR does not read its script; then it
    /// keeps its layer, with advice.
    fn judge(
        &self,
        page: &mut pdf_inspector::PageMarkdown,
    ) -> Option<(text_trust::Failure, Option<KeptLayer>)> {
        if page.needs_ocr || page.markdown.trim().chars().count() < text_trust::MIN_CHARS {
            return None;
        }
        let failure = text_trust::judge(&page.markdown)?;
        if failure
            .script
            .is_none_or(|script| self.readable.contains(&script))
        {
            page.needs_ocr = true;
            page.ocr_reason = Some(failure.reason());
            return Some((failure, None));
        }
        let script = failure.script.unwrap_or("this script");
        let kept = KeptLayer {
            advice: text_trust::unread_script_advice(failure.script, &self.lang, self.ocr),
            note: self.ocr.then(|| {
                format!(
                    "kept, since OCR with ocr.lang {} does not read {script}",
                    self.lang
                )
            }),
        };
        Some((failure, Some(kept)))
    }
}

/// Compare the trusted pages' text layer with what their glyphs draw,
/// reading crops with `read` (local OCR with per-page routing): a page that
/// fails goes to OCR. See [`glyph_check`].
pub(crate) fn check_glyphs(
    bytes: &[u8],
    pages: &mut PdfPages,
    cfg: &serde_json::Value,
    read: &glyph_check::ReadLines<'_>,
) -> glyph_check::GlyphReport {
    glyph_check::check(bytes, pages, Trust::from_config(cfg).readable, read)
}

fn extract_pages_policy(
    bytes: &[u8],
    max_pages: Option<usize>,
    mode: sanitize::Mode,
    trust: &Trust,
) -> Result<PdfPages> {
    crate::pdf_budget::within(bytes, || {
        // Charts are cropped only on pages with no hidden-text signal and
        // nothing unknown, which no policy filters, so `remove` keeps them:
        // a page with nothing to leave out reads as under `warn`.
        let mut background = Background::new(bytes);
        background.ink_enabled = mode != sanitize::Mode::Off;
        let (mut pages, source) =
            extract_pages_inner(bytes, max_pages, Some(&mut background), None, trust, None)?;
        sanitize::apply(background, max_pages, mode, &mut pages, trust, source)?;
        if !pages.anchors.is_empty() {
            let mut page_refs: Vec<(u32, &mut String)> = pages
                .pages
                .iter_mut()
                .map(|p| (p.number as u32, &mut p.markdown))
                .collect();
            layout::links::inject_anchors_and_clean(&mut page_refs, &pages.anchors);
        }
        for page in &mut pages.pages {
            layout::links::citation_brackets(&mut page.markdown);
        }
        pages.anchors.clear();
        Ok(pages)
    })
}

/// Bound page processing before invoking the native text/layout reader.
#[cfg(test)]
pub(crate) fn extract_pages_bounded(bytes: &[u8], max_pages: usize) -> Result<PdfPages> {
    extract_pages_policy(
        bytes,
        Some(max_pages),
        sanitize::Mode::Warn,
        &Trust::default(),
    )
}

/// [`extract_pages`] with the configuration's text-layer check settings.
#[cfg(test)]
pub(crate) fn extract_pages_with_config(bytes: &[u8], cfg: &serde_json::Value) -> Result<PdfPages> {
    configured_pages(bytes, None, cfg)
}

/// Each worker owns its font cache and shares the caller's decompression
/// budget. Results are installed in physical page order, so thread timing
/// cannot decide which pages fit in the reader's cache. Allow at most
/// twelve jobs across active workers and channel slots. Use a zero
/// length queue for expanded operations. Dropping the receivers on
/// error cancels pending pages and joins every worker before returning.
fn prepare_in_order<T: Send, W: FnMut(u32, ObjectId) -> T + Send>(
    pages: &BTreeMap<u32, ObjectId>,
    workers: usize,
    buffer: usize,
    setup: impl Fn() -> W,
    mut accept: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    debug_assert!(workers.saturating_mul(buffer + 1) <= 12);
    if workers <= 1 {
        let mut work = setup();
        for (&n, &id) in pages {
            accept(work(n, id))?;
        }
        return Ok(());
    }
    let entries: Vec<_> = pages.iter().map(|(&n, &id)| (n, id)).collect();
    let budget = lopdf::current_decompress_budget();
    std::thread::scope(|scope| {
        let mut receivers = Vec::with_capacity(workers);
        for worker in 0..workers {
            let (tx, rx) = std::sync::mpsc::sync_channel(buffer);
            receivers.push(rx);
            let budget = budget.clone();
            let entries = &entries;
            let mut work = setup();
            scope.spawn(move || {
                lopdf::with_current_decompress_budget(budget, || {
                    for &(n, id) in entries.iter().skip(worker).step_by(workers) {
                        if tx.send(work(n, id)).is_err() {
                            break;
                        }
                    }
                })
            });
        }
        for index in 0..entries.len() {
            accept(
                receivers[index % workers]
                    .recv()
                    .expect("page inspection worker"),
            )?;
        }
        Ok(())
    })
}

struct PreRunningPage {
    markdown: String,
    needs_ocr: bool,
    ocr_reason: Option<String>,
    layout_eligible: bool,
}

pub(super) struct Pass1ReuseData {
    inspections: BTreeMap<u32, PageInspection>,
    shapes: BTreeMap<u32, geometry::PageGeometry>,
    layer_checks: BTreeMap<u32, ocr_layer::LayerCheck>,
    pre_running_pages: BTreeMap<u32, PreRunningPage>,
    carry_after: BTreeMap<u32, layout::Carry>,
}

pub(super) struct Pass1Reuse {
    pub(super) parts: pdf_inspector::RewriteParts,
    pub(super) data: Pass1ReuseData,
}

pub(super) struct Pass2Preloaded {
    pub(super) loaded: pdf_inspector::LoadedPdf,
    pub(super) reuse: Pass1ReuseData,
}

pub(super) enum Pass1Source {
    Reuse(Box<Pass1Reuse>),
    Document(Box<lopdf::Document>),
}

/// The first read checks the title against the original page. The second
/// read of filtered pages uses neither its background nor its assets.
/// Keep the whole book as context for titles, folios and table carry.
fn extract_pages_inner(
    bytes: &[u8],
    max_pages: Option<usize>,
    mut title_background: Option<&mut Background<'_>>,
    filtered: Option<&BTreeSet<u32>>,
    trust: &Trust,
    preloaded: Option<Pass2Preloaded>,
) -> Result<(PdfPages, Option<Pass1Source>)> {
    // One parse of the file serves the page reader, the layout reader and,
    // when the reader's document is what lopdf alone makes of the bytes,
    // this module's own inspection; otherwise that inspection loads the
    // bytes itself, unrepaired, as it always has.
    let first_read = filtered.is_none();
    let mut normalized_input = false;
    let mut normalization_warning = None;
    let (loaded, mut pre_reuse) = match preloaded {
        Some(Pass2Preloaded { loaded, reuse }) => (Ok(loaded), Some(reuse)),
        None => {
            let mut loaded = pdf_inspector::LoadedPdf::load_mem(bytes);
            // lopdf's resource helper misses direct Resources dictionaries on Pages.
            // Normalize only that valid inherited case, into the page's nearest entry.
            // Ordinary documents reuse their first parse and every original asset byte.
            if let Ok(original) = &loaded {
                match sanitize::normalize_inherited_resources(original.document(), bytes.len()) {
                    Ok(Some(normalized)) => match pdf_inspector::LoadedPdf::load_mem(&normalized) {
                        Ok(normalized) => {
                            normalized_input = true;
                            loaded = Ok(normalized);
                        }
                        Err(_) => {
                            normalization_warning = Some(
                                "Inherited direct PDF resources could not be normalized for the native reader; the original reading is retained.",
                            )
                        }
                    },
                    Ok(None) => {}
                    Err(_) => {
                        normalization_warning = Some(
                            "Inherited direct PDF resources exceeded their in-memory normalization bound; the original reading is retained.",
                        )
                    }
                }
            }
            (loaded, None)
        }
    };
    let mut unrepaired = None;
    // The reader whose document this module inspects: it is then given each
    // page's content as inspection decoded it, and does not decode it again.
    let shared = loaded
        .as_ref()
        .ok()
        .filter(|loaded| loaded.as_loaded_by_lopdf().is_some());
    let pdf = match shared {
        Some(loaded) => loaded.document(),
        None => unrepaired.insert(lopdf::Document::load_mem(bytes).map_err(conversion)?),
    };
    // The reader opens a PDF that is only owner-password protected, trying the
    // empty user password, and drops its `/Encrypt` entry once decrypted. One
    // that asks for a password stays encrypted, and its pages cannot be found
    // or read: say so instead of reporting an empty or garbled document.
    if pdf.trailer.get(b"Encrypt").is_ok() {
        return Err(password_required());
    }
    let page_ids = pdf.get_pages();
    if page_ids.is_empty() {
        return Err(conversion("document contains no pages"));
    }
    if let Some(limit) = max_pages.filter(|&limit| page_ids.len() > limit) {
        return Err(Error::InvalidInput(format!(
            "PDF page count exceeds the {limit}-page limit"
        )));
    }
    let mut document = Document::default();
    if let Some(warning) = normalization_warning {
        document.warnings.push(warning.into());
    }
    // Each page's content is inspected first: the shapes of a page whose
    // inspection is clean (its rule grids and bullet-sized marks) serve the
    // layout reader, and its painted list bullets the page reader too.
    let mut inspections = BTreeMap::new();
    let mut shapes = BTreeMap::new();
    let mut chart_candidates = BTreeMap::new();
    struct InspectedPage {
        number: u32,
        id: ObjectId,
        inspection: PageInspection,
        content: Option<PageContent>,
        shapes: Option<geometry::PageGeometry>,
        charts: Vec<figures::Candidate>,
    }
    let inspect_one = |number: u32, id: ObjectId| {
        let (inspection, content) = inspect_page(pdf, id);
        let mut page_shapes = None;
        let mut page_charts = Vec::new();
        let filtered = !first_read
            && inspection.signals.len() == 1
            && inspection.signals.contains(INVISIBLE_RENDERING)
            && !inspection.incomplete
            && inspection.visibility_unknown.is_empty();
        if (inspection.signals.is_empty() || filtered)
            && inspection.warnings.is_empty()
            && let Some(frame) = geometry::frame(pdf, id)
            && let Some(content) = content.as_ref()
        {
            let resources = geometry::rule_resources(pdf, id);
            let (mut grids, mut bands, mut marks, charts) =
                geometry::page_shapes_and_bands(&content.operations, frame, &resources);
            if !inspection.incomplete && inspection.visibility_unknown.is_empty() {
                let mut forms = geometry::PageForms::new(pdf, id, &content.operations, frame);
                let mut chart_rects = charts;
                if first_read {
                    let mut combined: Vec<figures::Candidate> = chart_rects
                        .iter()
                        .copied()
                        .map(figures::Candidate::from_chart)
                        .collect();
                    for form_fig in forms.figures() {
                        let overlaps = combined.iter().any(|existing| {
                            form_fig.chart.x0 < existing.chart.x1
                                && form_fig.chart.x1 > existing.chart.x0
                                && form_fig.chart.y0 < existing.chart.y1
                                && form_fig.chart.y1 > existing.chart.y0
                        });
                        if !overlaps {
                            chart_rects.push(form_fig.chart);
                            combined.push(figures::Candidate {
                                chart: form_fig.chart,
                                masked_images: form_fig.masked_images,
                                clipped_text: form_fig.clipped_text,
                            });
                        }
                    }
                    page_charts = combined;
                }
                let (form_grids, form_bands) = forms.tables(&chart_rects, &mut marks);
                grids.extend(form_grids);
                bands.extend(form_bands);
            }
            page_shapes = Some((frame, grids, bands, marks));
        }
        InspectedPage {
            number,
            id,
            inspection,
            content,
            shapes: page_shapes,
            charts: page_charts,
        }
    };
    let parallel_workers =
        if page_ids.len() >= 16 || (page_ids.len() >= 4 && bytes.len() >= 64 * 1024) {
            crate::available_parallelism()
                .min(if page_ids.len() >= 24 && bytes.len() <= 12 * 1024 * 1024 {
                    8
                } else {
                    4
                })
                .min(page_ids.len().div_ceil(2))
        } else {
            1
        };
    let mut needed_pages: Option<BTreeSet<u32>> = None;
    let mut re_inspect_ids: Option<BTreeMap<u32, ObjectId>> = None;
    if let (Some(reuse), Some(changed)) = (pre_reuse.as_mut(), filtered) {
        // Re-inspect only rewritten pages plus any untouched page whose sole
        // Pass-1 signal was invisible rendering (now eligible for layout).
        let mut to_re_inspect = BTreeMap::new();
        for (&number, &id) in &page_ids {
            let needs_re_inspect = changed.contains(&number)
                || (!reuse.shapes.contains_key(&number)
                    && reuse.inspections.get(&number).is_some_and(|insp| {
                        insp.signals.len() == 1
                            && insp.signals.contains(INVISIBLE_RENDERING)
                            && !insp.incomplete
                            && insp.visibility_unknown.is_empty()
                            && insp.warnings.is_empty()
                    }));
            if needs_re_inspect {
                to_re_inspect.insert(number, id);
            } else {
                if let Some(insp) = reuse.inspections.remove(&number) {
                    inspections.insert(number, insp);
                }
                if let Some(page_shapes) = reuse.shapes.remove(&number) {
                    shapes.insert(number, page_shapes);
                }
            }
        }
        // Only render rewritten/re-inspected pages plus any untouched pages
        // bridging a continuing table between two rewritten pages.
        let mut needed: BTreeSet<u32> = to_re_inspect.keys().copied().collect();
        for &c in changed {
            let mut chain = Vec::new();
            let mut k = c.saturating_sub(1);
            while k >= 1 {
                if changed.contains(&k) || needed.contains(&k) {
                    needed.extend(chain.drain(..));
                    break;
                }
                if !reuse
                    .carry_after
                    .get(&k)
                    .is_some_and(layout::Carry::has_table)
                {
                    break;
                }
                chain.push(k);
                k -= 1;
            }
        }
        needed_pages = Some(needed);
        re_inspect_ids = Some(to_re_inspect);
    }
    let mut consume = |page: InspectedPage| {
        if let (Some(loaded), Some(content)) = (shared, page.content.as_ref()) {
            loaded.keep_page_runs(page.number, page.id, &content.streams, &content.operations);
        }
        if !page.charts.is_empty() {
            chart_candidates.insert(page.number, page.charts);
        }
        if let Some(page_shapes) = page.shapes {
            shapes.insert(page.number, page_shapes);
        }
        // Retain only bounded table coordinates across pages, never their
        // expanded streams or parsed operation trees.
        inspections.insert(page.number, page.inspection);
    };
    if let Some(re_inspect_ids) = re_inspect_ids {
        // Re-inspect rewritten pages serially in physical page order so shared
        // lopdf decompression-budget charges stay deterministic near exhaustion.
        for (&number, &id) in &re_inspect_ids {
            consume(inspect_one(number, id));
        }
    } else if parallel_workers > 1 {
        let buffer = if parallel_workers > 6 {
            0
        } else {
            2.min(12 / parallel_workers - 1)
        };
        prepare_in_order(
            &page_ids,
            parallel_workers,
            buffer,
            || {
                let mut reader = shared.map(pdf_inspector::LoadedPdf::page_run_reader);
                let inspect = &inspect_one;
                move |number, id| {
                    let mut page = inspect(number, id);
                    // Only send runs, never the page's stream or operation tree.
                    let runs = page.content.take().and_then(|content| {
                        reader
                            .as_mut()?
                            .read(number, id, &content.streams, &content.operations)
                    });
                    (page, runs)
                }
            },
            |(page, runs)| {
                if let (Some(loaded), Some(runs)) = (shared, runs) {
                    loaded.keep_prepared_runs(runs);
                }
                consume(page);
                Ok(())
            },
        )?;
    } else {
        for (&number, &id) in &page_ids {
            consume(inspect_one(number, id));
        }
    }
    let painted = |page: u32| {
        shapes
            .get(&page)
            .map(|(frame, grids, _, marks)| reader_marks(*frame, grids, &marks.bullets))
            .unwrap_or_default()
    };
    // A file the reader cannot load fails each reading with the load's error.
    let whole = match (&loaded, &needed_pages) {
        (Ok(loaded), Some(needed)) => {
            let selected_0idx: Vec<u32> = needed.iter().map(|&n| n - 1).collect();
            loaded
                .read_selected_pages_with_marks(&selected_0idx, &painted)
                .map_err(|error| error.to_string())
        }
        (Ok(loaded), None) => loaded
            .read_pages_with_marks(&painted)
            .map_err(|error| error.to_string()),
        (Err(error), _) => Err(error.to_string()),
    };
    // What each page's reading left out, by page number.
    let mut omitted = BTreeMap::new();
    // The pages the reader read from their OCR text layer, by page number.
    let mut layers = BTreeMap::new();
    // How many text items each page drew outside its visible area.
    let mut off_page = BTreeMap::new();
    let extracted = match whole {
        Ok(result) => {
            omitted.extend(
                result
                    .omitted_text_by_page
                    .into_iter()
                    .map(|text| (text.page, text)),
            );
            layers.extend(
                result
                    .ocr_layer_by_page
                    .into_iter()
                    .map(|layer| (layer.page, layer)),
            );
            off_page.extend(result.off_page_text_by_page);
            result.pages
        }
        Err(error) => {
            document.warnings.push(format!(
                "Whole-document extraction failed ({error}); pages were retried independently."
            ));
            let retry_pages: Vec<u32> = match &needed_pages {
                Some(needed) => needed.iter().copied().collect(),
                None => page_ids.keys().copied().collect(),
            };
            retry_pages
                .into_iter()
                .map(|page| {
                    loaded
                        .as_ref()
                        .ok()
                        .and_then(|loaded| {
                            loaded
                                .pages_markdown_with_marks(Some(&[page - 1]), &painted)
                                .ok()
                        })
                        .and_then(|mut result| {
                            omitted.extend(
                                result
                                    .omitted_text_by_page
                                    .into_iter()
                                    .map(|text| (text.page, text)),
                            );
                            layers.extend(
                                result
                                    .ocr_layer_by_page
                                    .into_iter()
                                    .map(|layer| (layer.page, layer)),
                            );
                            off_page.extend(result.off_page_text_by_page);
                            result.pages.pop()
                        })
                        .unwrap_or(pdf_inspector::PageMarkdown {
                            page: page - 1,
                            markdown: String::new(),
                            needs_ocr: true,
                            ocr_reason: Some("page extraction failed".into()),
                        })
                })
                .collect()
        }
    };
    let mut pages = extracted
        .into_iter()
        .map(|page| (page.page + 1, page))
        .collect::<BTreeMap<_, _>>();
    let mut layout_pages = HashSet::new();
    let mut page_geometry = BTreeMap::new();
    // How each page read from its OCR layer was checked against its image,
    // in the reader's own document, whose objects the layer names.
    let mut layer_checks = BTreeMap::new();
    // The pages whose text layer failed the text-layer check.
    let mut layer_verdicts = BTreeMap::new();
    let layer_document = loaded
        .as_ref()
        .map(pdf_inspector::LoadedPdf::document)
        .unwrap_or(pdf);
    for (&number, &id) in &page_ids {
        if let Some(page) = pages.get_mut(&number) {
            let inspection = inspections
                .get_mut(&number)
                .expect("every page was inspected");
            if let Some(layer) = layers.remove(&number) {
                // The layer stands for the page when this module's own
                // inspection agrees that it is all the page's text and, if
                // the image can be read, it lies on the image's text.
                // Otherwise the page is what the reader makes of it without
                // the layer: a scan whose hidden text is left out.
                let alignment = (ocr_layer::inspection_agrees(inspection) && !page.needs_ocr)
                    .then(|| ocr_layer::check(layer_document, &layer));
                let check = match alignment {
                    Some(ocr_layer::Alignment::Aligned) => Some(ocr_layer::LayerCheck::Aligned),
                    Some(ocr_layer::Alignment::Unverified(why)) => {
                        Some(ocr_layer::LayerCheck::Unverified(why))
                    }
                    Some(ocr_layer::Alignment::Misaligned {
                        text_on_ink,
                        ink_under_text,
                    }) => {
                        document.warnings.push(ocr_layer::misaligned(
                            number,
                            text_on_ink,
                            ink_under_text,
                        ));
                        None
                    }
                    None => None,
                };
                match check {
                    Some(check) => {
                        // The invisible rendering is the layer itself.
                        inspection.signals.remove(INVISIBLE_RENDERING);
                        layer_checks.insert(number, check);
                    }
                    None => {
                        page.markdown.clear();
                        page.needs_ocr = true;
                        page.ocr_reason =
                            Some(pdf_inspector::OCR_REASON_INVISIBLE_TEXT_LAYER.into());
                    }
                }
            }
            let inspection = &inspections[&number];
            let raw_dot_leader_rescue =
                recover_dot_leader_page(pdf, loaded.as_ref().ok(), number, page, inspection);
            recover_plain_text(pdf, number, id, page, inspection, &mut document.warnings);
            // A text layer that is there but wrong goes to OCR like a scan,
            // before layout reads it.
            if let Some(verdict) = trust.judge(page) {
                layer_verdicts.insert(number, verdict);
            }
            if !raw_dot_leader_rescue
                && !page.needs_ocr
                && !page.markdown.trim().is_empty()
                && let Some(geometry) = shapes.remove(&number)
            {
                layout_pages.insert(number);
                page_geometry.insert(number, geometry);
            }
        } else if let Some(reuse) = pre_reuse.as_mut() {
            if let Some(check) = reuse.layer_checks.remove(&number) {
                layer_checks.insert(number, check);
            }
            if reuse
                .pre_running_pages
                .get(&number)
                .is_some_and(|p| p.layout_eligible)
                && let Some(geometry) = shapes.remove(&number)
            {
                layout_pages.insert(number);
                page_geometry.insert(number, geometry);
            }
        }
    }
    // The document's Info title, checked early so we skip prominent-title
    // extraction (and any background rasterization it might trigger) when
    // Info already names the document.
    let info_title = pdf
        .trailer
        .get(b"Info")
        .and_then(Object::as_reference)
        .and_then(|id| pdf.get_dictionary(id))
        .ok()
        .and_then(|info| info.get(b"Title").and_then(lopdf::decode_text_string).ok())
        .and_then(|title| crate::titles::usable_title(&title, true));
    // Where each image of a page read from its text goes in that text.
    let image_pages: HashSet<u32> = inspections
        .iter()
        .filter(|(number, inspection)| {
            !inspection.images.is_empty()
                && pages
                    .get(number)
                    .is_some_and(|page| !page.needs_ocr && !page.markdown.trim().is_empty())
                && !layer_checks.contains_key(number)
        })
        .map(|(&number, _)| number)
        .collect();
    let title_frames: BTreeMap<u32, geometry::Frame> = if info_title.is_none() {
        page_ids
            .iter()
            .take(layout::TITLE_PAGES)
            .filter_map(|(&number, &id)| Some((number, geometry::frame(pdf, id)?)))
            .collect()
    } else {
        BTreeMap::new()
    };
    let title_pages: HashSet<u32> = title_frames.keys().copied().collect();
    // Share ONE positioned-text extraction across layout, image placement,
    // prominent title, running headers/footers and annotations.
    let mut positioned_pages = layout_pages.clone();
    positioned_pages.extend(&image_pages);
    positioned_pages.extend(&title_pages);
    let mut ink_only = HashSet::new();
    if title_background.as_ref().is_some_and(|b| b.ink_enabled) {
        for (&n, p) in &inspections {
            if p.panels.present() && positioned_pages.insert(n) {
                ink_only.insert(n);
            }
        }
    }
    // A page kept on the baseline reader (for example because it has
    // complex paint) can still have ordinary visible link annotations.
    let mut annotation_only = HashSet::new();
    let mut remaining = 16_384;
    for (&n, &id) in &page_ids {
        if !positioned_pages.contains(&n)
            && layout::links::external::has_web_link(pdf, id, &mut remaining)
            && geometry::frame(pdf, id).is_some()
            && pages
                .get(&n)
                .is_some_and(|p| !p.needs_ocr && !p.markdown.is_empty())
            && !layer_checks.contains_key(&n)
        {
            annotation_only.insert(n);
            positioned_pages.insert(n);
        }
    }
    let mut positioned = match &loaded {
        Ok(loaded) if !positioned_pages.is_empty() => loaded
            .text_with_positions_and_rotations(
                Some(&positioned_pages),
                pdf_inspector::PositionOptions::new().bold_from_weight(true),
            )
            .ok(),
        _ => None,
    };
    let mut cached_rotations: HashSet<u32> = HashSet::new();
    let mut image_places = BTreeMap::new();
    let mut prominent_title = None;
    let mut layout = None;
    let mut internal_anchors = BTreeMap::new();
    let mut imprint_candidates = BTreeMap::new();
    if let Some((items, rotations)) = positioned.as_mut() {
        // The reader emits page runs contiguously. If that ever
        // changes, refrain from matching a partial page.
        let mut unrefined = BTreeMap::new();
        for part in items.chunk_by(|a, b| a.page == b.page) {
            let n = part[0].page;
            if n > 1
                && page_ids.len() >= 3
                && !rotations.contains_key(&n)
                && let Some(label) = layout::book::outer_label(n, part)
            {
                imprint_candidates.insert(n, label);
            }
            if !layout_pages.contains(&n)
                && !rotations.contains_key(&n)
                && !layer_checks.contains_key(&n)
            {
                unrefined
                    .entry(n)
                    .and_modify(|v| *v = None)
                    .or_insert(Some(part));
            }
        }
        for (n, annotations) in unrefined {
            if let Some(items) = annotations
                && let Some(page) = pages.get_mut(&n)
                && !page.needs_ocr
            {
                layout::links::external::restore(&mut page.markdown, items);
            }
        }
        if !annotation_only.is_empty() {
            positioned_pages.retain(|n| !annotation_only.contains(n));
            rotations.retain(|n, _| !annotation_only.contains(n));
            items.retain(|t| !annotation_only.contains(&t.page));
        }
    }
    if let Some(background) = title_background.as_deref_mut()
        && background.ink_enabled
        && let Some((items, rotations)) = positioned.as_mut()
    {
        background.ink_pages =
            sanitize::contrast::select(background, pdf, &page_ids, &inspections, items);
        // Adding verification-only pages must not affect links, running
        // headers or the ordinary layout pass on any other page.
        if !ink_only.is_empty() {
            positioned_pages.retain(|n| !ink_only.contains(n));
            rotations.retain(|n, _| !ink_only.contains(n));
            items.retain(|t| !ink_only.contains(&t.page));
        }
    }
    if let Some((mut all_items, rotations)) = positioned {
        if !first_read {
            all_items.retain(|i| !matches!(i.render_mode, Some(3 | 7)));
        }
        cached_rotations.extend(rotations.keys().copied());
        let page_frames: BTreeMap<u32, geometry::Frame> = page_geometry
            .iter()
            .map(|(&num, (frame, _, _, _))| (num, *frame))
            .collect();
        let internal =
            layout::links::extract_internal_links(pdf, &page_ids, &page_frames, &all_items);
        internal_anchors = internal.anchors;
        if first_read && !image_pages.is_empty() {
            let image_items: Vec<pdf_inspector::TextItem> = all_items
                .iter()
                .filter(|item| image_pages.contains(&item.page))
                .cloned()
                .collect();
            image_places = placement::places(pdf, &page_ids, &image_items);
        }
        if let Some(background) = title_background.as_deref_mut() {
            if !title_pages.is_empty() {
                let title_items: Vec<pdf_inspector::TextItem> = all_items
                    .iter()
                    .filter(|item| {
                        title_pages.contains(&item.page) && !rotations.contains_key(&item.page)
                    })
                    .cloned()
                    .collect();
                prominent_title = layout::title(title_items, &mut |item| {
                    title_frames
                        .get(&item.page)
                        .is_some_and(|frame| !background.hides(item, frame))
                });
            }
            background.finish_title();
        }
        if !layout_pages.is_empty() {
            let mut targets = BTreeMap::<u32, Vec<pdf_inspector::TextItem>>::new();
            let mut layout_items = if layout_pages.len() == positioned_pages.len() {
                all_items
            } else {
                all_items
                    .into_iter()
                    .filter_map(|item| {
                        if layout_pages.contains(&item.page) {
                            return Some(item);
                        }
                        if internal_anchors.contains_key(&item.page)
                            && !rotations.contains_key(&item.page)
                        {
                            targets.entry(item.page).or_default().push(item);
                        }
                        None
                    })
                    .collect()
            };
            layout_items.extend(
                internal
                    .link_items
                    .into_iter()
                    .chain(internal.untargeted_link_items)
                    .filter(|item| layout_pages.contains(&item.page)),
            );
            match layout::Layout::from_items(layout_items, &rotations, &page_geometry) {
                Ok(mut built) => {
                    built.set_outline(
                        internal.outline,
                        prominent_title.as_deref().or(info_title.as_deref()),
                        page_geometry.get(&1).map(|entry| entry.0),
                    );
                    // A graphic can preclude full layout. On a linked
                    // destination limit the change to the level of an
                    // existing, uniquely printed numbered section.
                    for (n, runs) in targets {
                        if let Some(page) = pages.get_mut(&n)
                            && !page.needs_ocr
                        {
                            built.numbered_targets(&runs, &mut page.markdown);
                        }
                    }
                    layout = Some(built);
                }
                Err(reason) => {
                    document.warnings.push(format!(
                        "PDF layout refinement was skipped ({reason}); the original page reader's output is retained."
                    ));
                }
            }
        }
    } else if !layout_pages.is_empty() {
        document.warnings.push(
            "PDF layout refinement was skipped (positioned text could not be decoded); the original page reader's output is retained.".into(),
        );
    }
    // Read only when a page shows a table drawn without rules.
    let tagged_tables = std::cell::OnceCell::new();
    let unverified_visibility: BTreeSet<u32> = inspections
        .iter()
        .filter_map(|(&number, inspection)| {
            (inspection.incomplete || !inspection.visibility_unknown.is_empty()).then_some(number)
        })
        .collect();
    let save_reuse = first_read
        && !normalized_input
        && shared.is_some()
        && title_background.is_some()
        && (!unverified_visibility.is_empty()
            || title_background
                .as_ref()
                .is_some_and(|b| !b.ink_pages.is_empty())
            || inspections
                .iter()
                .any(|(n, i)| !i.signals.is_empty() && !layer_checks.contains_key(n)));
    let mut saved_inspections = BTreeMap::new();
    let mut saved_shapes = BTreeMap::new();
    let mut saved_layer_checks = BTreeMap::new();
    let mut saved_carry_after = BTreeMap::new();
    if save_reuse {
        saved_inspections = inspections.clone();
        saved_shapes = shapes.clone();
        for (&number, geometry) in &page_geometry {
            saved_shapes.insert(number, geometry.clone());
        }
        saved_layer_checks = layer_checks.clone();
    }
    let mut image_names = BTreeMap::<ObjectId, Option<String>>::new();
    let mut total_asset_bytes: usize = 0;
    let mut chart_raster = figures::Raster::default();
    let mut pre_chart_meta: BTreeMap<u32, (Vec<figures::Candidate>, bool)> = BTreeMap::new();
    let mut pre_rendered_charts = figures::PreRenderedCharts::new();
    if first_read
        && chart_candidates.len() >= 2
        && let Some(layout_ref) = layout.as_ref()
    {
        let mut batch: Vec<(u32, geometry::Frame, Vec<figures::Candidate>)> = Vec::new();
        for &number in page_ids.keys() {
            let Some((frame, _, _, _)) = page_geometry.get(&number) else {
                continue;
            };
            let Some(candidates) = chart_candidates.remove(&number) else {
                continue;
            };
            let regions = layout_ref.chart_regions(number, &candidates);
            let all_covered = candidates.iter().all(|c| {
                regions.iter().any(|r| {
                    c.chart.x0 >= r.chart.x0 - 1.5
                        && c.chart.x1 <= r.chart.x1 + 1.5
                        && c.chart.y0 >= r.chart.y0 - 1.5
                        && c.chart.y1 <= r.chart.y1 + 1.5
                })
            });
            if !regions.is_empty() {
                batch.push((number, *frame, regions.clone()));
            }
            pre_chart_meta.insert(number, (regions, all_covered));
        }
        if !batch.is_empty() {
            pre_rendered_charts = chart_raster.render_many(bytes, &batch);
        }
    }
    // Where each placed chart is on its page ([`FIGURES`]).
    let mut chart_pages: Vec<serde_json::Value> = Vec::new();
    let mut extracted_pages = Vec::with_capacity(page_ids.len());
    let mut last_ran_layout = true;
    for &number in page_ids.keys() {
        if let Some(reuse) = pre_reuse.as_mut()
            && needed_pages
                .as_ref()
                .is_some_and(|needed| !needed.contains(&number))
        {
            inspections.remove(&number);
            page_geometry.remove(&number);
            let pre = reuse
                .pre_running_pages
                .remove(&number)
                .unwrap_or(PreRunningPage {
                    markdown: String::new(),
                    needs_ocr: true,
                    ocr_reason: Some("page absent from extraction result".into()),
                    layout_eligible: false,
                });
            extracted_pages.push(PdfPage {
                number: number as usize,
                markdown: pre.markdown,
                needs_ocr: pre.needs_ocr,
                ocr_reason: pre.ocr_reason,
                asset_names: Vec::new(),
                image_places: BTreeMap::new(),
                asset_ocr: BTreeMap::new(),
                screenshot_name: None,
                visibility_suspect: false,
                ocr_completed: false,
                omitted_text: None,
                warning_index: document.warnings.len(),
                continues_table: false,
                ocr_layer: layer_checks.remove(&number),
                layer_failure: None,
                layer_kept: None,
                ocr_note: None,
                vision_read: false,
            });
            last_ran_layout = false;
            continue;
        }
        let mut page = pages
            .remove(&number)
            .unwrap_or(pdf_inspector::PageMarkdown {
                page: number - 1,
                markdown: String::new(),
                needs_ocr: true,
                ocr_reason: Some("page absent from extraction result".into()),
            });
        let inspection = inspections
            .remove(&number)
            .expect("every page was inspected");
        let tagged = || {
            tagged_tables
                .get_or_init(|| tagged_table_pages(pdf, &page_ids))
                .contains(&number)
        };
        let mut continues_table = false;
        let mut covered_masked_images: HashSet<ObjectId> = HashSet::new();
        if let Some((frame, grids, bands, marks)) = page_geometry.remove(&number)
            && let Some(layout) = layout.as_mut()
        {
            if let Some(reuse) = pre_reuse.as_ref()
                && !last_ran_layout
            {
                let restored = reuse
                    .carry_after
                    .range(..number)
                    .next_back()
                    .map(|(_, carry)| carry.clone())
                    .unwrap_or_default();
                layout.set_carry(restored);
            }
            let mut chart_assets = Vec::new();
            let mut chart_boxes = Vec::new();
            let mut pending_covered: Vec<ObjectId> = Vec::new();
            let chart_step = if let Some((regions, all_covered)) = pre_chart_meta.remove(&number) {
                Some((regions, all_covered, pre_rendered_charts.remove(&number)))
            } else if let Some(candidates) = chart_candidates.remove(&number) {
                let regions = layout.chart_regions(number, &candidates);
                let all_covered = candidates.iter().all(|c| {
                    regions.iter().any(|r| {
                        c.chart.x0 >= r.chart.x0 - 1.5
                            && c.chart.x1 <= r.chart.x1 + 1.5
                            && c.chart.y0 >= r.chart.y0 - 1.5
                            && c.chart.y1 <= r.chart.y1 + 1.5
                    })
                });
                Some((regions, all_covered, None))
            } else {
                None
            };
            if let Some((regions, all_covered, pre_rendered)) = chart_step {
                if !all_covered {
                    document.warnings.push(format!("PDF page {number}: some vector charts could not be isolated safely; those labels are retained without a chart image."));
                }
                if !regions.is_empty() {
                    let rendered = pre_rendered
                        .unwrap_or_else(|| chart_raster.render(bytes, number, frame, &regions));
                    match rendered {
                        Ok(rendered) if rendered.iter().map(|(_, a)| a.bytes.len()).sum::<usize>()
                            <= MAX_ASSET_BYTES.saturating_sub(total_asset_bytes) => {
                            let (figures, assets): (Vec<_>, Vec<_>) = rendered.into_iter().unzip();
                            chart_boxes = figures.iter().map(|figure| figure_box(figure.bounds, frame)).collect();
                            pending_covered = regions
                                .iter()
                                .flat_map(|r| r.masked_images.iter().copied())
                                .collect();
                            layout.set_figures(figures);
                            chart_assets = assets;
                        }
                        Ok(_) => document.warnings.push(format!("PDF page {number}: chart images exceed the asset budget; original chart labels are retained.")),
                        Err(reason) => document.warnings.push(format!("PDF page {number}: {reason}; original chart labels are retained.")),
                    }
                }
            }
            if let Some((refined, continues)) =
                layout.page(number, frame, grids, bands, &marks, &page.markdown, &tagged)
            {
                if save_reuse {
                    saved_carry_after.insert(number, layout.carry());
                }
                last_ran_layout = true;
                page.markdown = refined;
                continues_table = continues;
                covered_masked_images.extend(pending_covered);
                total_asset_bytes += chart_assets.iter().map(|a| a.bytes.len()).sum::<usize>();
                if !chart_assets.is_empty() {
                    let images: Vec<serde_json::Value> = chart_boxes
                        .iter()
                        .map(|bbox| serde_json::json!({ "bbox": bbox }))
                        .collect();
                    chart_pages.push(serde_json::json!({ "page": number, "images": images }));
                }
                document.assets.extend(chart_assets);
            } else {
                if save_reuse {
                    saved_carry_after.insert(number, layout.carry());
                }
                last_ran_layout = true;
                if !chart_assets.is_empty() {
                    document.warnings.push(format!("PDF page {number}: chart placement could not be verified; original text is retained."));
                }
                if let Some(items) = layout.page_items(number) {
                    page.markdown = layout::strip_vertical_margin_stamps_from_markdown(
                        &page.markdown,
                        items,
                        frame,
                    );
                }
                layout.reconcile_fallback_page(number, &mut page.markdown);
                if page.markdown.as_bytes().contains(&0xef)
                    && page
                        .markdown
                        .chars()
                        .any(|c| matches!(c, '\u{f900}'..='\u{faff}'))
                {
                    let mut normalized = String::with_capacity(page.markdown.len());
                    for c in page.markdown.chars() {
                        if matches!(c, '\u{f900}'..='\u{faff}') {
                            unicode_normalization::char::decompose_canonical(c, |u| {
                                normalized.push(u)
                            });
                        } else {
                            normalized.push(c);
                        }
                    }
                    page.markdown = normalized;
                }
            }
        }
        let warning_index = document.warnings.len();
        let visibility_suspect = !inspection.signals.is_empty();
        let mut asset_names = Vec::new();
        let mut page_places = image_places.remove(&number).unwrap_or_default();
        let mut places = BTreeMap::new();
        for warning in inspection.warnings {
            document
                .warnings
                .push(format!("PDF page {number}: {warning}"));
        }
        if let Some(items) = off_page.remove(&number) {
            document.warnings.push(format!("PDF page {number}: {items} text item(s) drawn outside the visible page area (CropBox) were left out; a viewer does not show them."));
        }
        if !inspection.signals.is_empty() {
            document.warnings.push(format!("PDF page {number}: contains {}; the native reader applies its own visibility heuristics, and complete hidden-text filtering is not established.", inspection.signals.into_iter().collect::<Vec<_>>().join(", ")));
        }
        if !inspection.visibility_unknown.is_empty() {
            document.warnings.push(sanitize::unknown_warning(
                number,
                &inspection.visibility_unknown,
            ));
        }
        for image_id in inspection.images.into_iter().filter(|_| first_read) {
            if covered_masked_images.contains(&image_id) {
                continue;
            }
            let name = image_names.entry(image_id).or_insert_with(|| {
                let extracted = pdf
                    .get_object(image_id)
                    .and_then(Object::as_stream)
                    .map_err(|e| e.to_string())
                    .and_then(|stream| image_bytes(pdf, stream));
                match extracted {
                    Ok((extension, bytes))
                        if total_asset_bytes + bytes.len() <= MAX_ASSET_BYTES =>
                    {
                        total_asset_bytes += bytes.len();
                        let name = format!("pdf-image-{}-{}.{}", image_id.0, image_id.1, extension);
                        document.assets.push(Asset {
                            name: name.clone(),
                            bytes,
                        });
                        Some(name)
                    }
                    Ok(_) => {
                        document.warnings.push(format!(
                            "PDF page {number}: image {} exceeds the total asset size limit.",
                            image_id.0
                        ));
                        None
                    }
                    Err(error) => {
                        document.warnings.push(format!(
                            "PDF page {number}: image {} was not extracted ({error}).",
                            image_id.0
                        ));
                        None
                    }
                }
            });
            if let Some(name) = name {
                if let Some(place) = page_places.remove(&image_id) {
                    places.insert(name.clone(), place);
                }
                asset_names.push(name.clone());
            }
        }
        // Compare only assets that can actually be emitted. A mask or
        // an unsupported shadow behind a logo has no independent link.
        let mut unique = HashSet::new();
        let mut ambiguous = HashSet::new();
        for link in places.values().filter_map(|place| place.link.as_ref()) {
            if !unique.insert(link.clone()) {
                ambiguous.insert(link.clone());
            }
        }
        for place in places.values_mut() {
            if place.link.as_ref().is_some_and(|l| ambiguous.contains(l)) {
                place.link = None;
            }
        }
        let (layer_failure, layer_kept) = layer_verdicts
            .remove(&number)
            .map_or((None, None), |(failure, kept)| (Some(failure), kept));
        extracted_pages.push(PdfPage {
            number: number as usize,
            markdown: page.markdown,
            needs_ocr: page.needs_ocr,
            ocr_reason: page.ocr_reason,
            asset_names,
            image_places: places,
            asset_ocr: BTreeMap::new(),
            screenshot_name: None,
            visibility_suspect,
            ocr_completed: false,
            omitted_text: omitted.remove(&number).filter(|_| !page.needs_ocr),
            warning_index,
            continues_table,
            ocr_layer: layer_checks.remove(&number),
            layer_failure,
            layer_kept,
            ocr_note: None,
            vision_read: false,
        });
    }
    // Running page headers and footers go like the page numbers the reader
    // removes. A page read from its OCR layer has no positioned text to
    // confirm one. Reuse the positioned items already extracted for layout
    // whenever possible; only uncached pages query `loaded` (whose page runs
    // are still warm).
    let fetch_positioned = |pages: &HashSet<u32>| -> (Vec<pdf_inspector::TextItem>, HashSet<u32>) {
        let mut items = Vec::new();
        let mut rotated = HashSet::new();
        let mut missing = HashSet::new();
        for &page in pages {
            if layout.is_some() && layout_pages.contains(&page) {
                if cached_rotations.contains(&page) {
                    rotated.insert(page);
                } else if let Some(cached) = layout.as_ref().and_then(|l| l.page_items(page)) {
                    items.extend_from_slice(cached);
                }
            } else {
                missing.insert(page);
            }
        }
        if !missing.is_empty()
            && let Ok(loaded) = &loaded
            && let Ok((extra, extra_rot)) = loaded.text_with_positions_and_rotations(
                Some(&missing),
                pdf_inspector::PositionOptions::new(),
            )
        {
            rotated.extend(extra_rot.into_keys());
            items.extend(extra);
        }
        (items, rotated)
    };
    let position = |pages: &HashSet<u32>| {
        let (items, rotations) = fetch_positioned(pages);
        if rotations.is_empty() {
            items
        } else {
            items
                .into_iter()
                .filter(|item| !rotations.contains(&item.page))
                .collect()
        }
    };
    let saved_pre_running: BTreeMap<u32, PreRunningPage> = if save_reuse {
        extracted_pages
            .iter()
            .map(|page| {
                let n = page.number as u32;
                (
                    n,
                    PreRunningPage {
                        markdown: page.markdown.clone(),
                        needs_ocr: page.needs_ocr,
                        ocr_reason: page.ocr_reason.clone(),
                        layout_eligible: layout_pages.contains(&n),
                    },
                )
            })
            .collect()
    } else {
        BTreeMap::new()
    };
    for edge in [running::Edge::Top, running::Edge::Bottom] {
        let text_pages: Vec<(u32, &str)> = extracted_pages
            .iter()
            .filter(|page| {
                !page.needs_ocr && !page.markdown.trim().is_empty() && page.ocr_layer.is_none()
            })
            .map(|page| (page.number as u32, page.markdown.as_str()))
            .collect();
        let numbers: Vec<u32> = text_pages.iter().map(|(number, _)| *number).collect();
        let marked = running::marked(
            edge,
            &text_pages,
            &running::frames(pdf, &page_ids, &numbers),
            &position,
        );
        for page in &mut extracted_pages {
            if marked.contains(&(page.number as u32)) {
                running::strip(edge, &mut page.markdown);
            }
        }
    }
    if let Some(page) = extracted_pages.first_mut()
        && page.number == 1
        && !page.needs_ocr
        && page.ocr_layer.is_none()
        && let Some(items) = layout.as_ref().and_then(|l| l.page_items(1))
    {
        layout::fields::restore(&mut page.markdown, items);
    }
    if let Some(layout) = layout.as_ref() {
        for page in &mut extracted_pages {
            // Folios above need all pages, but this final pass only
            // touches a single page. Discarded pages need no rewriting.
            if !page.needs_ocr
                && page.ocr_layer.is_none()
                && filtered.is_none_or(|ids| ids.contains(&(page.number as u32)))
            {
                let n = page.number as u32;
                layout.publication(
                    n,
                    &mut page.markdown,
                    imprint_candidates.get(&n).map(String::as_str),
                    || {
                        let frame = geometry::frame(pdf, *page_ids.get(&n)?)?;
                        let items = match layout.page_items(n) {
                            Some(cached) => std::borrow::Cow::Borrowed(cached),
                            None => std::borrow::Cow::Owned(position(&HashSet::from([n]))),
                        };
                        Some((frame, items))
                    },
                );
                if let Some(items) = layout.page_items(n) {
                    layout::paired_tables::decimal_rows(&mut page.markdown, items);
                    layout::links::external::restore(&mut page.markdown, items);
                }
            }
        }
    }
    // Reviewers' comments follow their pages.
    let comments = if first_read {
        annotations::sections(pdf, &page_ids, &fetch_positioned)
    } else {
        BTreeMap::new()
    };
    // All positioned-text readers are finished; release cached decoded runs
    // unless transferring them to the sanitize pass.
    if !save_reuse && let Ok(loaded) = &loaded {
        loaded.forget_page_runs();
    }
    document
        .metadata
        .insert("converter".into(), "pdf-inspector".into());
    if let Some(title) = info_title.or(prominent_title) {
        document.metadata.insert("title".into(), title.into());
    }
    if !chart_pages.is_empty() {
        document.metadata.insert(
            FIGURES.into(),
            serde_json::json!({ "version": 1, "pages": chart_pages }),
        );
    }
    let ocr_layer_producer = extracted_pages
        .iter()
        .any(|page| page.ocr_layer.is_some())
        .then(|| ocr_layer::producer(pdf))
        .flatten();
    // Only classify a missing stream on an intact, otherwise readable
    // interior leaf. A missing last page can also indicate a truncated file.
    let separators = extracted_pages
        .windows(3)
        .filter_map(|chunk| {
            let [left, page, right] = chunk else {
                return None;
            };
            if !first_read
                || !page.markdown.is_empty()
                || !page.asset_names.is_empty()
                || page.omitted_text.is_some()
                || page.visibility_suspect
                || [left, right]
                    .iter()
                    .any(|p| p.needs_ocr || p.markdown.trim().is_empty())
            {
                return None;
            }
            let obj = page_ids.get(&(page.number as u32))?;
            let dict = pdf.get_dictionary(*obj).ok()?;
            (!dict.has(b"Contents") && !dict.has(b"Annots")).then_some(page.number)
        })
        .collect();
    // The operator filter must see the original document. Never hand
    // over a normalization, a repair, or a decrypted object graph.
    let source = if save_reuse {
        loaded
            .ok()
            .and_then(pdf_inspector::LoadedPdf::into_rewrite_parts)
            .map(|parts| {
                Pass1Source::Reuse(Box::new(Pass1Reuse {
                    parts,
                    data: Pass1ReuseData {
                        inspections: saved_inspections,
                        shapes: saved_shapes,
                        layer_checks: saved_layer_checks,
                        pre_running_pages: saved_pre_running,
                        carry_after: saved_carry_after,
                    },
                }))
            })
    } else {
        unrepaired
            .or_else(|| {
                if first_read && !normalized_input {
                    loaded.ok()?.into_lopdf_document()
                } else {
                    None
                }
            })
            .map(|doc| Pass1Source::Document(Box::new(doc)))
    };
    let pages = PdfPages {
        anchors: internal_anchors,
        pages: extracted_pages,
        keep_table_pages: false,
        separators,
        document,
        comments,
        ocr_layer_producer,
        unverified_visibility,
    };
    Ok((pages, source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::{content::Operation, dictionary};

    #[test]
    fn compressed_page_streams_share_state_and_keep_complete_grid_geometry() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let chunks: &[&[u8]] = &[
            b"q 1 0 0 1 10 20 cm 0 g 0 G 20 50 m 220 50 l S 20 100 m 220 100 l S",
            b"20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 m 100 150 l S 220 50 m 220 150 l S Q",
        ];
        let mut expanded_bytes = 0;
        let contents = chunks
            .iter()
            .map(|chunk| {
                let mut bytes = b"% repeated padding makes compression worthwhile\n".repeat(16);
                bytes.extend_from_slice(chunk);
                expanded_bytes += bytes.len() + 1;
                let mut stream = Stream::new(Dictionary::new(), bytes);
                stream.compress().unwrap();
                assert_eq!(
                    stream.dict.get(b"Filter").unwrap().as_name().unwrap(),
                    b"FlateDecode"
                );
                Object::Reference(pdf.add_object(stream))
            })
            .collect::<Vec<_>>();
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Contents" => contents,
            "Resources" => dictionary! {},
            "MediaBox" => vec![10.into(), 20.into(), 310.into(), 420.into()]
        });
        let (inspection, content) = inspect_page(&pdf, page);
        assert!(inspection.warnings.is_empty());
        assert!(inspection.signals.is_empty());
        assert_eq!(inspection.inspected_bytes, expanded_bytes);
        assert_eq!(inspection.inspected_streams, 1);
        let grids = geometry::grids(
            &content.unwrap().operations,
            geometry::frame(&pdf, page).unwrap(),
            &geometry::rule_resources(&pdf, page),
        );
        assert_eq!(grids.len(), 1);
        assert_eq!(grids[0].xs, [20., 100., 220.]);
        assert_eq!(grids[0].ys, [50., 100., 150.]);
    }

    #[test]
    fn inspection_budget_accepts_the_boundary_and_rejects_further_content() {
        let pdf = lopdf::Document::with_version("1.7");
        let bytes = b"3 Tr (hidden) Tj";
        let mut exact = PageInspection {
            inspected_bytes: MAX_STREAM_BYTES - bytes.len(),
            inspected_streams: 255,
            ..Default::default()
        };
        assert!(
            inspect_content(
                &pdf,
                bytes,
                &[],
                GraphicsState::default(),
                &mut BTreeSet::new(),
                0,
                &mut exact
            )
            .is_some()
        );
        assert_eq!(exact.inspected_bytes, MAX_STREAM_BYTES);
        assert_eq!(exact.inspected_streams, 256);
        assert!(exact.signals.contains("invisible text rendering mode"));
        assert!(exact.warnings.is_empty());
        assert!(
            inspect_content(
                &pdf,
                b"q Q",
                &[],
                GraphicsState::default(),
                &mut BTreeSet::new(),
                0,
                &mut exact
            )
            .is_none()
        );
        assert_eq!(exact.inspected_bytes, MAX_STREAM_BYTES);
        assert_eq!(exact.inspected_streams, 256);
        assert_eq!(
            exact.warnings,
            ["Expanded page/Form content exceeds the inspection budget."]
        );

        for (inspected_bytes, inspected_streams) in
            [(MAX_STREAM_BYTES - bytes.len() + 1, 0), (0, 256)]
        {
            let mut limited = PageInspection {
                inspected_bytes,
                inspected_streams,
                ..Default::default()
            };
            assert!(
                inspect_content(
                    &pdf,
                    bytes,
                    &[],
                    GraphicsState::default(),
                    &mut BTreeSet::new(),
                    0,
                    &mut limited
                )
                .is_none()
            );
            assert!(limited.signals.is_empty());
            assert_eq!(limited.inspected_bytes, inspected_bytes);
            assert_eq!(limited.inspected_streams, inspected_streams);
            assert_eq!(
                limited.warnings,
                ["Expanded page/Form content exceeds the inspection budget."]
            );
        }
    }

    #[test]
    fn forms_at_depth_limit_are_inspected_and_deeper_forms_warn_without_geometry() {
        for count in [32, 33] {
            let mut pdf = lopdf::Document::with_version("1.7");
            let mut form = pdf.add_object(Stream::new(
                dictionary! { "Subtype" => "Form" },
                b"3 Tr (hidden) Tj".to_vec(),
            ));
            for _ in 1..count {
                form = pdf.add_object(Stream::new(dictionary! {
                    "Subtype" => "Form", "Resources" => dictionary! { "XObject" => dictionary! { "Fm" => form } }
                }, b"/Fm Do".to_vec()));
            }
            let content = pdf.add_object(Stream::new(Dictionary::new(), b"/Fm Do".to_vec()));
            let page = pdf.add_object(dictionary! {
                "Type" => "Page", "Contents" => content,
                "Resources" => dictionary! { "XObject" => dictionary! { "Fm" => form } },
                "MediaBox" => vec![0.into(), 0.into(), 300.into(), 400.into()]
            });
            let (inspection, content) = inspect_page(&pdf, page);
            assert_eq!(inspection.inspected_streams, count + 1);
            assert_eq!(
                inspection.signals.contains("invisible text rendering mode"),
                count == 32
            );
            if count == 32 {
                assert!(inspection.warnings.is_empty());
            } else {
                assert_eq!(
                    inspection.warnings,
                    ["Form nesting exceeds the inspection limit."]
                );
            }
            // Root geometry never treats a Form's partial graphics as a table.
            assert!(
                geometry::grids(
                    &content.unwrap().operations,
                    geometry::frame(&pdf, page).unwrap(),
                    &geometry::rule_resources(&pdf, page),
                )
                .is_empty()
            );
        }
    }

    #[test]
    fn repeated_problem_operators_warn_once_each() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages = pdf.new_object_id();
        let operators = "/P0 scn BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI /Missing Do ";
        let contents = pdf.add_object(Stream::new(
            Dictionary::new(),
            operators.repeat(10_000).into_bytes(),
        ));
        let id = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => contents,
            "Resources" => dictionary! {}
        });
        pdf.objects.insert(pages, dictionary! { "Type" => "Pages", "Kids" => vec![id.into()], "Count" => 1, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()] }.into());
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        pdf.trailer.set("Root", catalog);
        let (inspection, _) = inspect_page(&pdf, id);
        assert!(inspection.incomplete);
        assert_eq!(
            inspection.warnings,
            [
                "Pattern paint may contain raster content; pattern streams are not inspected.",
                "Inline PDF images are not extracted.",
                "An invoked XObject resource could not be resolved.",
            ]
        );
    }

    #[test]
    fn content_past_the_operator_limit_is_not_inspected() {
        let pdf = lopdf::Document::with_version("1.7");
        let inspect = |bytes: &[u8]| {
            let mut out = PageInspection::default();
            let content = inspect_content(
                &pdf,
                bytes,
                &[],
                GraphicsState::default(),
                &mut BTreeSet::new(),
                0,
                &mut out,
            );
            (out, content.is_some())
        };
        let (exact, read) = inspect("n ".repeat(MAX_CONTENT_OPERATIONS).as_bytes());
        assert!(read && !exact.incomplete && exact.warnings.is_empty());
        let (over, read) = inspect("n ".repeat(MAX_CONTENT_OPERATIONS + 1).as_bytes());
        assert!(!read && over.incomplete);
        assert_eq!(
            over.warnings,
            ["Content stream has more operators than the inspection limit."]
        );
        // A stray `ID` is not an inline image: lopdf reads real ones as `BI`.
        let (stray, read) = inspect(b"ID");
        assert!(read && !stray.incomplete && stray.warnings.is_empty());
    }

    #[test]
    fn unreadable_form_preserves_warning_and_prevents_text_recovery() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages = pdf.new_object_id();
        let font = pdf.add_object(
            dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" },
        );
        let form = pdf.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "Filter" => "UnsupportedFilter"
            },
            b"3 Tr (hidden) Tj".to_vec(),
        ));
        let contents = pdf.add_object(Stream::new(Dictionary::new(), b"BT /F1 12 Tf 40 700 Td (Readable native words alone must not bypass an uninspected form.) Tj ET /Fm Do".to_vec()));
        let id = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => contents,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font }, "XObject" => dictionary! { "Fm" => form } }
        });
        pdf.objects.insert(pages, dictionary! { "Type" => "Pages", "Kids" => vec![id.into()], "Count" => 1, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()] }.into());
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        pdf.trailer.set("Root", catalog);
        let (inspection, content) = inspect_page(&pdf, id);
        assert!(content.is_some());
        assert_eq!(inspection.warnings.len(), 1);
        assert!(inspection.warnings[0].starts_with("Form stream inspection failed:"));
        let mut page = pdf_inspector::PageMarkdown {
            page: 0,
            markdown: "Retain the dependency verdict without speculative recovery.".into(),
            needs_ocr: true,
            ocr_reason: Some("scanned".into()),
        };
        let before = page.markdown.clone();
        let mut warnings = Vec::new();
        recover_plain_text(&pdf, 1, id, &mut page, &inspection, &mut warnings);
        assert!(page.needs_ocr);
        assert_eq!(page.markdown, before);
        assert!(warnings.is_empty());
        // The words are recoverable: it is specifically the incomplete Form
        // inspection that must keep this page on its warned OCR path.
        recover_plain_text(
            &pdf,
            1,
            id,
            &mut page,
            &PageInspection::default(),
            &mut warnings,
        );
        assert!(!page.needs_ocr);
        assert!(page.markdown.contains("Readable native words"));
        assert_eq!(
            warnings,
            [
                "PDF page 1: read as plain text because it looked like a scan but draws no image. Reading order, paragraph breaks and text styling may differ."
            ]
        );
    }

    #[test]
    fn text_size_is_judged_after_the_text_matrix_and_transformation() {
        // Quartz writes `1 Tf` and scales with the text matrix: 12pt text.
        // A 12pt font under a 0.05 transformation prints at 0.6pt.
        let signals = |operations: Vec<Operation>| {
            let mut pdf = lopdf::Document::with_version("1.7");
            let pages_id = pdf.new_object_id();
            let font = pdf.add_object(
                dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" },
            );
            let resources = pdf.add_object(dictionary! { "Font" => dictionary! { "F1" => font } });
            let content = Content { operations }.encode().unwrap();
            let text_id = pdf.add_object(Stream::new(Dictionary::new(), content));
            let page = pdf.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => text_id, "Resources" => resources });
            pdf.objects.insert(pages_id, dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1, "MediaBox" => vec![0.into(),0.into(),612.into(),792.into()] }.into());
            inspect_page(&pdf, page).0.signals
        };
        let text = |size: Object, matrix: Vec<Object>| {
            vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec![Object::Name(b"F1".to_vec()), size]),
                Operation::new("Tm", matrix),
                Operation::new("Tj", vec![Object::string_literal("Visible words")]),
                Operation::new("ET", vec![]),
            ]
        };
        let quartz = text(
            1.into(),
            vec![
                12.into(),
                0.into(),
                0.into(),
                Object::Real(-12.0),
                72.into(),
                700.into(),
            ],
        );
        assert!(signals(quartz).is_empty());
        let mut shrunk = vec![Operation::new(
            "cm",
            vec![
                Object::Real(0.05),
                0.into(),
                0.into(),
                Object::Real(0.05),
                0.into(),
                0.into(),
            ],
        )];
        shrunk.extend(text(
            12.into(),
            vec![
                1.into(),
                0.into(),
                0.into(),
                1.into(),
                72.into(),
                700.into(),
            ],
        ));
        assert!(signals(shrunk).contains("text at one point or smaller"));
        let tiny = text(
            Object::Real(0.5),
            vec![
                1.into(),
                0.into(),
                0.into(),
                1.into(),
                72.into(),
                700.into(),
            ],
        );
        assert!(signals(tiny).contains("text at one point or smaller"));
    }

    #[test]
    fn real_pdf_reads_text_despite_unused_image_and_keeps_blank_page_warning() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let pages_id = pdf.new_object_id();
        let font = pdf.add_object(
            dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" },
        );
        let unused_image = pdf.add_object(Stream::new(dictionary! { "Type" => "XObject", "Subtype" => "Image", "Width" => 2000, "Height" => 2000, "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "Filter" => "DCTDecode" }, vec![0xff, 0xd8, 0xff, 0xd9]));
        let resources = pdf.add_object(dictionary! { "Font" => dictionary! { "F1" => font }, "XObject" => dictionary! { "Unused" => unused_image } });
        let content = Content { operations: vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec![Object::Name(b"F1".to_vec()), 12.into()]),
            Operation::new("Td", vec![40.into(), 700.into()]),
            Operation::new("Tj", vec![Object::string_literal("This page has readable native text which must survive a blank second page.")]),
            Operation::new("ET", vec![]),
        ] }.encode().unwrap();
        let text_id = pdf.add_object(Stream::new(Dictionary::new(), content));
        let first = pdf.add_object(
            dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => text_id, "Resources" => resources },
        );
        let second = pdf.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id });
        pdf.objects.insert(pages_id, dictionary! { "Type" => "Pages", "Kids" => vec![first.into(), second.into()], "Count" => 2, "Resources" => resources, "MediaBox" => vec![0.into(),0.into(),612.into(),792.into()] }.into());
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        // The reader no longer takes the bound, undrawn image for a scan, so
        // the page needs no plain-text recovery and gets no warning for it.
        let initial = pdf_inspector::extract_pages_markdown_mem(&bytes, Some(&[0])).unwrap();
        assert!(!initial.pages[0].needs_ocr);
        assert_eq!(initial.pages[0].ocr_reason, None);
        let result = extract(&bytes).unwrap();
        assert!(result.markdown.contains("readable native text"));
        assert!(result.assets.is_empty());
        assert!(
            !result
                .warnings
                .iter()
                .any(|warning| warning.contains("read as plain text")),
            "{:?}",
            result.warnings
        );
        assert!(result.markdown.contains("<!-- Page number: 2 -->"));
        assert!(
            result.warnings.iter().any(|warning| warning
                == "PDF page 2 (1 of 2): native text was not recovered (empty native text extraction); OCR is required to read it. Run again with --ocr."),
            "{:?}",
            result.warnings
        );
    }
    #[test]
    fn a_leaf_without_contents_between_text_pages_does_not_request_ocr() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let parent = pdf.new_object_id();
        let font =
            pdf.add_object(dictionary! {"Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica"});
        let resources = pdf.add_object(dictionary! {"Font"=>dictionary!{"F"=>font}});
        let text = pdf.add_object(Stream::new(
            Dictionary::new(),
            b"BT /F 12 Tf 20 450 Td (A readable passage on the printed page of a document.) Tj ET"
                .to_vec(),
        ));
        let mut kids = Vec::<Object>::new();
        for n in 1..=3 {
            let mut page = dictionary! {"Type"=>"Page","Parent"=>parent,"Resources"=>resources};
            if n != 2 {
                page.set("Contents", text);
            }
            kids.push(pdf.add_object(page).into());
        }
        pdf.objects.insert(parent,dictionary!{"Type"=>"Pages","Count"=>3,"Kids"=>kids,"MediaBox"=>vec![0.into(),0.into(),612.into(),792.into()]}.into());
        let doc = pdf.add_object(dictionary! {"Type"=>"Catalog","Pages"=>parent});
        pdf.trailer.set("Root", doc);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let result = extract(&bytes).unwrap();
        assert!(result.markdown.contains("<!-- Page number: 2 -->"));
        assert!(result.metadata.get(UNREAD_PAGES).is_none());
        assert!(
            result.metadata[PAGE_SOURCES][1]["reason"]
                .as_str()
                .unwrap()
                .contains("blank separator")
        );
    }

    #[test]
    fn captions_refer_to_the_original_page_without_exposing_url_parameters() {
        let input = "<!-- Page number: 7 -->\n\n圖二：學習歷程\n\n```\n\nFigure 3: example\n\n```\n\nSee Figure 4: explanatory text";
        let mut md = input.to_owned();
        for source in [
            "https://example.org/paper?temporary",
            "https://example.org/password=example/book",
            "https://example.org/verify/123456",
            "https://example.org/token%3Dexample/secret",
            "https://someone@example.org/menu",
        ] {
            link_figure_captions(&mut md, source);
            assert_eq!(md, input);
        }
        link_figure_captions(&mut md, "https://example.org/book(2)#page=1");
        assert_eq!(
            md,
            input.replacen(
                "圖二：學習歷程",
                "[圖二：學習歷程](https://example.org/book%282%29#page=7)",
                1
            )
        );
    }

    #[test]
    fn partial_text_keeps_page_markers_and_precise_ocr_warning() {
        let mut warnings = Vec::new();
        let good = page_markdown(
            &PdfPage {
                number: 1,
                markdown: "Readable text".into(),
                needs_ocr: false,
                ocr_reason: None,
                asset_names: Vec::new(),
                image_places: BTreeMap::new(),
                asset_ocr: BTreeMap::new(),
                screenshot_name: None,
                visibility_suspect: false,
                ocr_completed: false,
                omitted_text: None,
                warning_index: 0,
                continues_table: false,
                ocr_layer: None,
                layer_failure: None,
                layer_kept: None,
                ocr_note: None,
                vision_read: false,
            },
            &mut warnings,
        );
        let missing = page_markdown(
            &PdfPage {
                number: 3,
                markdown: "unreliable".into(),
                needs_ocr: true,
                ocr_reason: Some("image-only".into()),
                asset_names: Vec::new(),
                image_places: BTreeMap::new(),
                asset_ocr: BTreeMap::new(),
                screenshot_name: None,
                visibility_suspect: false,
                ocr_completed: false,
                omitted_text: None,
                warning_index: 0,
                continues_table: false,
                ocr_layer: None,
                layer_failure: None,
                layer_kept: None,
                ocr_note: None,
                vision_read: false,
            },
            &mut warnings,
        );
        assert_eq!(good, "<!-- Page number: 1 -->\n\nReadable text");
        assert_eq!(missing, "<!-- Page number: 3 -->");
        // The assembly says which pages were not recovered, once per reason.
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn unrecovered_pages_are_one_warning_per_reason_as_ranges_or_a_scan() {
        let pages = |numbers: &[(usize, &'static str)]| numbers.to_vec();
        assert_eq!(
            unrecovered_warnings(
                &pages(&[
                    (3, "scanned"),
                    (4, "scanned"),
                    (5, "scanned"),
                    (9, "scanned"),
                    (12, "image-only")
                ]),
                120
            ),
            [
                "PDF pages 3\u{2013}5, 9 (4 of 120): native text was not recovered (scanned); OCR is required to read them. Run again with --ocr.",
                "PDF page 12 (1 of 120): native text was not recovered (image-only); OCR is required to read it. Run again with --ocr."
            ]
        );
        // Nine pages in ten or more, whatever their reasons: the document is
        // a scan.
        let mut scan: Vec<(usize, &str)> = (1..=12)
            .chain(15..=15)
            .chain(20..=31)
            .map(|n| (n, "scanned"))
            .collect();
        scan.push((40, "suspected_garbled_text"));
        assert_eq!(
            unrecovered_warnings(&scan, 28),
            [
                "PDF is scanned: 26 of 28 pages have no readable text (pages 1\u{2013}12, 15, 20\u{2013}31, 40); run again with --ocr to read them."
            ]
        );
        assert_eq!(
            unrecovered_warnings(&pages(&[(1, "scanned")]), 1),
            [
                "PDF is scanned: 1 of 1 page has no readable text (page 1); run again with --ocr to read it."
            ]
        );
        // Below nine in ten the reasons stay apart.
        let most: Vec<(usize, &str)> = (1..=8).map(|n| (n, "scanned")).collect();
        assert_eq!(
            unrecovered_warnings(&most, 10),
            [
                "PDF pages 1\u{2013}8 (8 of 10): native text was not recovered (scanned); OCR is required to read them. Run again with --ocr."
            ]
        );
        assert!(unrecovered_warnings(&[], 10).is_empty());
    }

    #[test]
    fn the_page_reader_gets_marks_outside_ruled_tables_in_page_coordinates() {
        let frame = geometry::Frame {
            x: 100.,
            y: 50.,
            width: 400.,
            height: 600.,
        };
        let grid = geometry::Grid {
            group_xs: Vec::new(),
            xs: vec![10., 60., 200.],
            ys: vec![300., 320., 340.],
        };
        let mark = |x0: f32, y0: f32| geometry::Mark {
            x0,
            y0,
            x1: x0 + 4.,
            y1: y0 + 4.,
            color: [0; 3],
        };
        // A dot in a cell stays out; a bullet beside the table moves into
        // the page's coordinates.
        assert_eq!(
            reader_marks(frame, &[grid], &[mark(14., 304.), mark(14., 360.)]),
            [mark(114., 410.)]
        );
    }

    #[test]
    fn decoded_fallback_rejects_empty_control_and_unmapped_glyphs() {
        assert!(readable_fallback(
            "Visible text with enough letters to recover a rejected page."
        ));
        assert!(readable_fallback(
            "这是具有足够原生文本的页面，恢复文本内容需要保留全部字符和清晰警告。"
        ));
        assert!(!readable_fallback(""));
        assert!(!readable_fallback("Short"));
        assert!(!readable_fallback(
            "A long but damaged text with \u{fffd} replacement glyph"
        ));
        assert!(!readable_fallback(
            "A long but damaged text with \u{e042} private glyph"
        ));
        assert!(!readable_fallback(
            "A long but damaged text with \u{1} control glyph"
        ));
    }
    #[test]
    fn rgb_image_preserves_pixels_and_masks_are_explicit() {
        let mut stream = Stream::new(
            dictionary! { "Width" => 2, "Height" => 1, "BitsPerComponent" => 8, "ColorSpace" => "DeviceRGB" },
            vec![255, 0, 0, 0, 0, 255],
        );
        let (extension, bytes) = image_bytes(&lopdf::Document::new(), &stream).unwrap();
        assert_eq!(extension, "png");
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, stream.content);
        stream.dict.set("SMask", Object::Reference((99, 0)));
        assert!(
            image_bytes(&lopdf::Document::new(), &stream)
                .unwrap_err()
                .contains("compositing")
        );
    }
    fn decode_png(bytes: Vec<u8>) -> (png::ColorType, Vec<u8>) {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded).unwrap();
        decoded.truncate(info.buffer_size());
        (reader.info().color_type, decoded)
    }

    #[test]
    fn word_evidence_distinguishes_raw_runs_from_markdown() {
        let mut words = HashSet::new();
        let mut compounds = HashSet::new();
        collect_page_vocab(
            "high‐level ΣΟΣ [text](file(inside)) `code` https://example.test split- ting\n\n~~~\nverbatim\n~~~",
            &mut words,
            &mut compounds,
        );
        assert_eq!(
            words,
            ["high", "level", "σοσ", "text"].map(String::from).into()
        );
        assert_eq!(compounds, ["high-level".to_owned()].into());
        words.clear();
        observe_words(
            "split- ting café‐  ",
            false,
            &mut words,
            &mut compounds,
            None,
        );
        assert_eq!(words, ["split", "ting"].map(String::from).into());
    }

    #[test]
    fn bold_spans_split_at_line_wraps_are_rejoined() {
        assert_eq!(
            join_bold_runs("Text **Vivamus ipsum cursus** **convallis. Maecenas.** More"),
            "Text **Vivamus ipsum cursus convallis. Maecenas.** More"
        );
        for kept in [
            "***bold italic*** ***next***",
            "**a** ** b**",
            "```\n**code** **stays**\n```",
            "plain text",
        ] {
            assert_eq!(join_bold_runs(kept), kept);
        }
    }

    #[test]
    fn icc_calibrated_and_indexed_images_keep_their_samples_without_conversion() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let rgb_profile = pdf.add_object(Stream::new(dictionary! { "N" => 3 }, vec![0; 4]));
        let gray_profile = pdf.add_object(Stream::new(dictionary! { "N" => 1 }, vec![0; 4]));
        let cmyk_profile = pdf.add_object(Stream::new(dictionary! { "N" => 4 }, vec![0; 4]));
        let icc = |profile| Object::Array(vec!["ICCBased".into(), Object::Reference(profile)]);
        let image = |space: Object, bits: i64, width: i64, samples: Vec<u8>| {
            Stream::new(
                dictionary! { "Width" => width, "Height" => 1, "BitsPerComponent" => bits, "ColorSpace" => space },
                samples,
            )
        };
        // Indirect ICC profiles use their component count.
        let (kind, bytes) = image_bytes(
            &pdf,
            &image(icc(rgb_profile), 8, 2, vec![200, 60, 40, 1, 2, 3]),
        )
        .unwrap();
        assert_eq!(kind, "png");
        assert_eq!(
            decode_png(bytes),
            (png::ColorType::Rgb, vec![200, 60, 40, 1, 2, 3])
        );
        let (_, bytes) = image_bytes(&pdf, &image(icc(gray_profile), 8, 2, vec![7, 9])).unwrap();
        assert_eq!(decode_png(bytes), (png::ColorType::Grayscale, vec![7, 9]));
        let calibrated = Object::Array(vec!["CalRGB".into(), Object::Dictionary(dictionary! {})]);
        let (_, bytes) = image_bytes(&pdf, &image(calibrated, 8, 1, vec![4, 5, 6])).unwrap();
        assert_eq!(decode_png(bytes), (png::ColorType::Rgb, vec![4, 5, 6]));
        // A two-bit RGB palette of two colours: index 3 exceeds the maximum
        // index and is clamped to it; rows are byte-aligned.
        let palette = Object::Array(vec![
            "Indexed".into(),
            "DeviceRGB".into(),
            1.into(),
            Object::string_literal(vec![10, 20, 30, 40, 50, 60]),
        ]);
        let (_, bytes) = image_bytes(&pdf, &image(palette, 2, 3, vec![0b0001_1100])).unwrap();
        assert_eq!(
            decode_png(bytes).1,
            vec![10, 20, 30, 40, 50, 60, 40, 50, 60]
        );
        // A gray base expands to RGB entries; the lookup may be a stream.
        let lookup = pdf.add_object(Stream::new(dictionary! {}, vec![0, 255]));
        let gray_palette = Object::Array(vec![
            "Indexed".into(),
            icc(gray_profile),
            1.into(),
            Object::Reference(lookup),
        ]);
        let (_, bytes) = image_bytes(&pdf, &image(gray_palette, 8, 2, vec![1, 0])).unwrap();
        assert_eq!(decode_png(bytes).1, vec![255, 255, 255, 0, 0, 0]);
        // A palette longer than the sample depth can address keeps only the
        // addressable entries.
        let long = Object::Array(vec![
            "Indexed".into(),
            "DeviceRGB".into(),
            3.into(),
            Object::string_literal((0..12).collect::<Vec<u8>>()),
        ]);
        let (_, bytes) = image_bytes(&pdf, &image(long, 1, 2, vec![0b0100_0000])).unwrap();
        let reader = png::Decoder::new(std::io::Cursor::new(bytes.clone()))
            .read_info()
            .unwrap();
        assert_eq!(
            reader.info().palette.as_deref(),
            Some(&[0, 1, 2, 3, 4, 5][..])
        );
        assert_eq!(decode_png(bytes).1, vec![0, 1, 2, 3, 4, 5]);
        // Colour conversion and malformed palettes remain explicit errors.
        for (space, bits, samples) in [
            (icc(cmyk_profile), 8, vec![0; 8]),
            ("DeviceCMYK".into(), 8, vec![0; 8]),
            (icc(rgb_profile), 4, vec![0; 3]),
            (
                Object::Array(vec![
                    "Indexed".into(),
                    "DeviceRGB".into(),
                    2.into(),
                    Object::string_literal(vec![0; 6]),
                ]),
                8,
                vec![0, 1],
            ),
            (
                Object::Array(vec![
                    "Indexed".into(),
                    Object::Array(vec![
                        "Indexed".into(),
                        "DeviceRGB".into(),
                        0.into(),
                        Object::string_literal(vec![0; 3]),
                    ]),
                    0.into(),
                    Object::string_literal(vec![0]),
                ]),
                8,
                vec![0, 0],
            ),
        ] {
            assert!(image_bytes(&pdf, &image(space, bits, 2, samples)).is_err());
        }
    }

    /// One page written by hand with a cross-reference stream, its Info
    /// dictionary packed with 9 MB of unreferenced filler into one object
    /// stream: past the page reader's 8 MB load bound, within lopdf's own.
    fn info_in_a_large_object_stream() -> Vec<u8> {
        fn object(body: &mut Vec<u8>, offsets: &mut Vec<u32>, number: u32, data: &[u8]) {
            offsets.push(body.len() as u32);
            body.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
            body.extend_from_slice(data);
            body.extend_from_slice(b"\nendobj\n");
        }
        let (mut body, mut offsets) = (b"%PDF-1.5\n".to_vec(), Vec::new());
        let content =
            b"BT /F1 12 Tf 72 720 Td (The page reader loads every object of this page.) Tj ET";
        object(
            &mut body,
            &mut offsets,
            1,
            b"<< /Type /Catalog /Pages 2 0 R >>",
        );
        object(
            &mut body,
            &mut offsets,
            2,
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        );
        object(&mut body, &mut offsets, 3, b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>");
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(content);
        stream.extend_from_slice(b"\nendstream");
        object(&mut body, &mut offsets, 4, &stream);
        let mut header = String::new();
        let mut members = b"<< /Title (Kept by lopdf) >> ".to_vec();
        header.push_str("6 0 ");
        for index in 0..9 {
            header.push_str(&format!("{} {} ", 7 + index, members.len()));
            members.extend_from_slice(b"<< /Filler (");
            members.extend(std::iter::repeat_n(b'y', 1024 * 1024));
            members.extend_from_slice(b") >> ");
        }
        let mut packed = header.clone().into_bytes();
        packed.extend_from_slice(&members);
        let mut packed = Stream::new(Dictionary::new(), packed);
        packed.compress().unwrap();
        let mut data = format!(
            "<< /Type /ObjStm /N 10 /First {} /Filter /FlateDecode /Length {} >>\nstream\n",
            header.len(),
            packed.content.len()
        )
        .into_bytes();
        data.extend_from_slice(&packed.content);
        data.extend_from_slice(b"\nendstream");
        object(&mut body, &mut offsets, 5, &data);
        let mut rows = vec![(0u8, 0u32, 65535u16)];
        rows.extend(offsets.iter().map(|&offset| (1, offset, 0)));
        rows.extend((0..10).map(|index| (2, 5, index)));
        let xref = rows.len();
        rows.push((1, body.len() as u32, 0));
        let table: Vec<u8> = rows
            .iter()
            .flat_map(|&(kind, field, index)| {
                std::iter::once(kind)
                    .chain(field.to_be_bytes())
                    .chain(index.to_be_bytes())
            })
            .collect();
        let start = body.len();
        body.extend_from_slice(format!("{xref} 0 obj\n<< /Type /XRef /Size {} /W [1 4 2] /Root 1 0 R /Info 6 0 R /Length {} >>\nstream\n", xref + 1, table.len()).as_bytes());
        body.extend_from_slice(&table);
        body.extend_from_slice(
            format!("\nendstream\nendobj\nstartxref\n{start}\n%%EOF\n").as_bytes(),
        );
        body
    }

    /// Three pages: text in two content streams, one compressed; text after
    /// a comment, which the page reader strips before it decodes; and a
    /// ruled two-by-two table.
    fn streams_comment_and_table() -> Vec<u8> {
        let mut pdf = lopdf::Document::with_version("1.7");
        let tree = pdf.new_object_id();
        let font = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
        });
        let pages: [&[&[u8]]; 3] = [
            &[
                b"BT /F1 12 Tf 72 700 Td (The first stream sets the opening words.) Tj ET",
                b"BT /F1 12 Tf 72 680 Td (The second stream continues the page.) Tj ET",
            ],
            &[b"% a producer's note\nBT /F1 12 Tf 72 700 Td (Words after a comment line.) Tj ET"],
            &[
                b"0 G 1 w 72 500 m 372 500 l S 72 540 m 372 540 l S 72 580 m 372 580 l S \
                72 500 m 72 580 l S 222 500 m 222 580 l S 372 500 m 372 580 l S \
                BT /F1 10 Tf 80 560 Td (Name) Tj 150 0 Td (Value) Tj ET \
                BT /F1 10 Tf 80 520 Td (Alpha) Tj 150 0 Td (Seven) Tj ET",
            ],
        ];
        let mut kids = Vec::new();
        for (index, streams) in pages.into_iter().enumerate() {
            let contents = streams
                .iter()
                .map(|bytes| {
                    let mut stream = Stream::new(Dictionary::new(), bytes.to_vec());
                    if index == 0 && bytes.starts_with(b"BT /F1 12 Tf 72 680") {
                        stream.compress().unwrap();
                    }
                    Object::Reference(pdf.add_object(stream))
                })
                .collect::<Vec<_>>();
            kids.push(Object::Reference(pdf.add_object(dictionary! {
                "Type" => "Page", "Parent" => tree, "Contents" => contents,
                "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } }
            })));
        }
        pdf.objects.insert(
            tree,
            dictionary! {
                "Type" => "Pages", "Count" => 3, "Kids" => kids,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]
            }
            .into(),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    }

    /// Inspection gives the page reader each page's content as it read and
    /// decoded it; the documents are those of a file whose reader this
    /// module does not share and inspects on its own load (bytes before
    /// the header keep the page reader's document from being shared).
    #[test]
    fn the_shared_reading_of_page_content_equals_the_unshared_one() {
        let inputs: [&[u8]; 5] = [
            &streams_comment_and_table(),
            include_bytes!("pdf/fixtures/borderless-table.pdf"),
            include_bytes!("pdf/fixtures/default-table.pdf"),
            include_bytes!("pdf/fixtures/table-beside-prose.pdf"),
            include_bytes!("pdf/fixtures/wrapped-table.pdf"),
        ];
        for bytes in inputs {
            let loaded = pdf_inspector::LoadedPdf::load_mem(bytes).unwrap();
            assert!(loaded.as_loaded_by_lopdf().is_some());
            let mut leading = b"%%leading bytes before the header\n".to_vec();
            leading.extend_from_slice(bytes);
            let loaded = pdf_inspector::LoadedPdf::load_mem(&leading).unwrap();
            assert!(loaded.as_loaded_by_lopdf().is_none());
            assert_eq!(
                format!("{:?}", extract(bytes).unwrap()),
                format!("{:?}", extract(&leading).unwrap())
            );
        }
        let document = extract(&streams_comment_and_table()).unwrap();
        for words in [
            "The first stream sets the opening words.",
            "The second stream continues the page.",
            "Words after a comment line.",
            "|Name|Value|",
            "|Alpha|Seven|",
        ] {
            assert!(document.markdown.contains(words), "{}", document.markdown);
        }
    }

    #[test]
    fn a_file_the_page_reader_loads_differently_is_inspected_as_lopdf_loads_it() {
        let bytes = info_in_a_large_object_stream();
        let loaded = pdf_inspector::LoadedPdf::load_mem(&bytes).unwrap();
        assert!(loaded.as_loaded_by_lopdf().is_none());
        assert!(loaded.document().trailer.get(b"Info").is_ok());
        assert!(loaded.document().get_object((6, 0)).is_err());
        // The page reader's text and this module's own load's metadata.
        let result = extract(&bytes).unwrap();
        assert!(
            result
                .markdown
                .contains("The page reader loads every object of this page."),
            "{}",
            result.markdown
        );
        assert_eq!(
            result
                .metadata
                .get("title")
                .and_then(|title| title.as_str()),
            Some("Kept by lopdf")
        );
        // The object stream (about 9 MiB) is decoded on lopdf's workers while
        // the file loads; they draw from the document's budget, so a smaller
        // one loses the title and the default keeps it.
        let title = |document: &lopdf::Document| document.get_object((6, 0)).is_ok();
        let bounded =
            lopdf::with_decompress_budget(4 << 20, || lopdf::Document::load_mem(&bytes).unwrap());
        assert!(!title(&bounded));
        let generous =
            crate::pdf_budget::within(&bytes, || lopdf::Document::load_mem(&bytes).unwrap());
        assert!(title(&generous));
    }

    #[test]
    fn invisible_text_and_used_images_are_inspected_inside_forms() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let image = pdf.add_object(Stream::new(dictionary! { "Subtype" => "Image" }, vec![1]));
        let content = Content {
            operations: vec![
                Operation::new("Tr", vec![3.into()]),
                Operation::new("Tj", vec![Object::string_literal("hidden")]),
                Operation::new("Do", vec![Object::Name(b"Im".to_vec())]),
            ],
        }
        .encode()
        .unwrap();
        let form = pdf.add_object(Stream::new(dictionary! { "Subtype" => "Form", "Resources" => dictionary! { "XObject" => dictionary! { "Im" => image } } }, content));
        let resources =
            dictionary! { "XObject" => dictionary! { "Fm" => form, "Unused" => image } };
        let content = Content {
            operations: vec![Operation::new("Do", vec![Object::Name(b"Fm".to_vec())])],
        }
        .encode()
        .unwrap();
        let mut output = PageInspection::default();
        let _ = inspect_content(
            &pdf,
            &content,
            &[&resources],
            GraphicsState::default(),
            &mut BTreeSet::new(),
            0,
            &mut output,
        );
        assert_eq!(output.images, [image]);
        assert!(output.signals.contains("invisible text rendering mode"));
        assert!(output.warnings.is_empty());
    }

    const PROTECTED_TEXT: &str = "Words behind the lock stay readable.";

    /// One page of text, encrypted with the given passwords by `version`
    /// (1: RC4 40-bit, 2: RC4 128-bit, 4: AES 128-bit, 5: AES 256-bit), its
    /// encryption dictionary an object the trailer refers to, as lopdf
    /// writes it, or held in the trailer itself, as MuPDF writes it.
    fn protected(version: u8, owner: &str, user: &str, in_trailer: bool) -> Vec<u8> {
        let mut pdf = lopdf::Document::with_version("1.7");
        let tree = pdf.new_object_id();
        let font = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"
        });
        let content = pdf.add_object(Stream::new(
            Dictionary::new(),
            format!("BT /F1 12 Tf 72 700 Td ({PROTECTED_TEXT}) Tj ET").into_bytes(),
        ));
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Contents" => content,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } }
        });
        pdf.objects.insert(
            tree,
            dictionary! {
                "Type" => "Pages", "Count" => 1, "Kids" => vec![Object::Reference(page)],
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()]
            }
            .into(),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let info =
            pdf.add_object(dictionary! { "Title" => Object::string_literal("Locked report") });
        pdf.trailer.set("Info", info);
        let id = Object::string_literal("protected-pdf-test-id");
        pdf.trailer.set("ID", vec![id.clone(), id]);
        let aes = |filter: std::sync::Arc<dyn lopdf::encryption::crypt_filters::CryptFilter>| {
            BTreeMap::from([(b"StdCF".to_vec(), filter)])
        };
        let key = [7u8; 32];
        let version = match version {
            1 => lopdf::EncryptionVersion::V1 {
                document: &pdf,
                owner_password: owner,
                user_password: user,
                permissions: lopdf::Permissions::all(),
            },
            2 => lopdf::EncryptionVersion::V2 {
                document: &pdf,
                owner_password: owner,
                user_password: user,
                key_length: 128,
                permissions: lopdf::Permissions::all(),
            },
            4 => lopdf::EncryptionVersion::V4 {
                document: &pdf,
                encrypt_metadata: true,
                crypt_filters: aes(std::sync::Arc::new(
                    lopdf::encryption::crypt_filters::Aes128CryptFilter,
                )),
                stream_filter: b"StdCF".to_vec(),
                string_filter: b"StdCF".to_vec(),
                owner_password: owner,
                user_password: user,
                permissions: lopdf::Permissions::all(),
            },
            _ => lopdf::EncryptionVersion::V5 {
                encrypt_metadata: true,
                crypt_filters: aes(std::sync::Arc::new(
                    lopdf::encryption::crypt_filters::Aes256CryptFilter,
                )),
                file_encryption_key: &key,
                stream_filter: b"StdCF".to_vec(),
                string_filter: b"StdCF".to_vec(),
                owner_password: owner,
                user_password: user,
                permissions: lopdf::Permissions::all(),
            },
        };
        let state = lopdf::EncryptionState::try_from(version).unwrap();
        pdf.encrypt(&state).unwrap();
        if in_trailer {
            let id = pdf.trailer.get(b"Encrypt").unwrap().as_reference().unwrap();
            let dictionary = pdf.objects.remove(&id).unwrap();
            pdf.trailer.set("Encrypt", dictionary);
        }
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn a_pdf_that_asks_for_a_password_is_reported_as_encrypted() {
        for (version, in_trailer) in [1, 2, 4, 5]
            .into_iter()
            .flat_map(|v| [(v, false), (v, true)])
        {
            let bytes = protected(version, "owner-secret", "user-secret", in_trailer);
            for result in [
                extract(&bytes).map(|_| ()),
                extract_pages(&bytes).map(|_| ()),
                extract_pages_bounded(&bytes, 10).map(|_| ()),
            ] {
                let message = result.unwrap_err().to_string();
                let case = format!("version {version}, in trailer {in_trailer}: {message}");
                assert!(message.contains("encrypted and needs a password"), "{case}");
                assert!(!message.contains("no pages"), "{case}");
            }
        }
    }

    /// A PDF whose user password is empty opens as every reader opens it,
    /// whichever way its encryption dictionary is written: MuPDF (and so
    /// PyMuPDF) writes it in the trailer itself.
    #[test]
    fn a_pdf_with_only_an_owner_password_still_converts() {
        for (version, in_trailer) in [1, 2, 4, 5]
            .into_iter()
            .flat_map(|v| [(v, false), (v, true)])
        {
            let bytes = protected(version, "owner-secret", "", in_trailer);
            let document = extract(&bytes).unwrap();
            assert!(
                document.markdown.contains(PROTECTED_TEXT),
                "version {version}, in trailer {in_trailer}: {}",
                document.markdown
            );
            // The Info strings are decrypted too.
            assert_eq!(
                document
                    .metadata
                    .get("title")
                    .and_then(|title| title.as_str()),
                Some("Locked report"),
                "version {version}, in trailer {in_trailer}"
            );
        }
    }

    #[test]
    fn an_unprotected_pdf_without_pages_keeps_its_own_message() {
        let mut pdf = lopdf::Document::with_version("1.7");
        let tree = pdf.add_object(dictionary! {
            "Type" => "Pages", "Count" => 0, "Kids" => Vec::<Object>::new()
        });
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let message = extract(&bytes).unwrap_err().to_string();
        assert!(message.contains("document contains no pages"), "{message}");
        assert!(!message.contains("encrypted"), "{message}");
    }

    /// A page of Helvetica lines and of strings in a Type0 font without a
    /// program or a ToUnicode CMap: `encoding` over Adobe `ordering` CIDs.
    fn cjk_pdf(encoding: &str, ordering: &str, runs: &[(bool, Vec<u8>)]) -> Vec<u8> {
        let mut pdf = lopdf::Document::with_version("1.4");
        let descendant = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "CIDFontType2", "BaseFont" => "SimSun",
            "CIDSystemInfo" => dictionary! {
                "Registry" => Object::string_literal("Adobe"),
                "Ordering" => Object::string_literal(ordering),
                "Supplement" => 2,
            },
            "DW" => 1000,
        });
        let cjk = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type0", "BaseFont" => "SimSun",
            "Encoding" => encoding,
            "DescendantFonts" => vec![Object::Reference(descendant)],
        });
        let latin = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
            "Encoding" => "WinAnsiEncoding",
        });
        let mut content = String::new();
        for (index, (in_cjk, bytes)) in runs.iter().enumerate() {
            let hex: String = bytes.iter().map(|byte| format!("{byte:02X}")).collect();
            let font = if *in_cjk { "F1" } else { "F2" };
            let y = 740 - 24 * index;
            content.push_str(&format!("BT /{font} 14 Tf 72 {y} Td <{hex}> Tj ET\n"));
        }
        let contents = pdf.add_object(lopdf::Stream::new(dictionary! {}, content.into_bytes()));
        let tree = pdf.new_object_id();
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Contents" => contents,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => cjk, "F2" => latin } },
        });
        pdf.objects.insert(
            tree,
            dictionary! { "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()] }.into(),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    }

    fn utf16(text: &str) -> Vec<u8> {
        text.encode_utf16().flat_map(u16::to_be_bytes).collect()
    }

    const CHINESE: &str = "这是一个简体中文测试。文档转换质量检查。";

    #[test]
    fn a_predefined_cmap_page_reads_its_cjk_and_latin_lines() {
        let bytes = cjk_pdf(
            "UniGB-UCS2-H",
            "GB1",
            &[
                (false, b"English line before".to_vec()),
                (true, utf16(CHINESE)),
                (false, b"English line after".to_vec()),
            ],
        );
        let document = extract(&bytes).unwrap();
        for line in ["English line before", CHINESE, "English line after"] {
            assert!(document.markdown.contains(line), "{}", document.markdown);
        }
        assert!(
            !document
                .warnings
                .iter()
                .any(|warning| warning.contains("could not be decoded")),
            "{:?}",
            document.warnings
        );
    }

    #[test]
    fn an_undecodable_run_is_left_out_with_a_warning() {
        // Identity-H over GB1 CIDs that are in fact UTF-16 code units: no
        // reading of the font decodes them.
        let bytes = cjk_pdf(
            "Identity-H",
            "GB1",
            &[
                (false, b"English line before".to_vec()),
                (true, utf16(CHINESE)),
                (false, b"English line after".to_vec()),
            ],
        );
        let pages = extract_pages(&bytes).unwrap();
        assert!(!pages.pages[0].needs_ocr);
        assert_eq!(
            pages.pages[0].omitted_text,
            Some(pdf_inspector::PageOmittedText {
                page: 1,
                runs: 1,
                chars: 20,
                replacement_chars: 0,
                unidentified_glyphs: false,
            })
        );
        let document = pages.finish().unwrap();
        // The layout reader sees the page without the run too, and reads
        // the two lines as the paragraphs they are.
        assert_eq!(
            document.markdown,
            "<!-- Page number: 1 -->\n\nEnglish line before\n\nEnglish line after"
        );
        assert!(
            document.warnings.iter().any(|warning| warning
                == "PDF page 1: 1 text run (20 characters) could not be decoded and was omitted; run again with --ocr to recover it."),
            "{:?}",
            document.warnings
        );
    }

    #[test]
    fn a_page_mostly_undecodable_still_needs_ocr() {
        let mut runs = vec![(false, b"A single readable line of English text".to_vec())];
        runs.extend((0..4).map(|_| (true, utf16(CHINESE))));
        let message = extract(&cjk_pdf("Identity-H", "GB1", &runs))
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("PDF is scanned: 1 of 1 page has no readable text (page 1)"),
            "{message}"
        );
        let pages = extract_pages(&cjk_pdf("Identity-H", "GB1", &runs)).unwrap();
        assert_eq!(
            pages.pages[0].ocr_reason.as_deref(),
            Some("suspected_garbled_text")
        );
    }

    /// A page of `lines` in an Identity-H Type0 font whose ToUnicode CMap
    /// names each glyph's character, as Chrome's "Save as PDF" writes them,
    /// with `title` as its Info title.
    fn to_unicode_pdf(lines: &[&str], title: &str) -> Vec<u8> {
        let mut glyphs: Vec<char> = lines.iter().flat_map(|line| line.chars()).collect();
        glyphs.sort_unstable();
        glyphs.dedup();
        let cid = |c: char| glyphs.binary_search(&c).unwrap() + 1;
        let mut cmap = String::from(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
             /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
             /CMapName /Adobe-Identity-UCS def /CMapType 2 def\n\
             1 begincodespacerange <0000> <FFFF> endcodespacerange\n",
        );
        cmap.push_str(&format!("{} beginbfchar\n", glyphs.len()));
        for &c in &glyphs {
            let unit: String = c
                .encode_utf16(&mut [0; 2])
                .iter()
                .map(|unit| format!("{unit:04X}"))
                .collect();
            cmap.push_str(&format!("<{:04X}> <{unit}>\n", cid(c)));
        }
        cmap.push_str("endbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end\n");
        let mut pdf = lopdf::Document::with_version("1.4");
        let to_unicode = pdf.add_object(lopdf::Stream::new(dictionary! {}, cmap.into_bytes()));
        let descendant = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "CIDFontType2", "BaseFont" => "NotoSansSC",
            "CIDSystemInfo" => dictionary! {
                "Registry" => Object::string_literal("Adobe"),
                "Ordering" => Object::string_literal("Identity"),
                "Supplement" => 0,
            },
            "DW" => 1000,
        });
        let font = pdf.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type0", "BaseFont" => "NotoSansSC",
            "Encoding" => "Identity-H",
            "DescendantFonts" => vec![Object::Reference(descendant)],
            "ToUnicode" => to_unicode,
        });
        let mut content = String::new();
        for (index, line) in lines.iter().enumerate() {
            let hex: String = line.chars().map(|c| format!("{:04X}", cid(c))).collect();
            let y = 740 - 24 * index;
            content.push_str(&format!("BT /F1 14 Tf 72 {y} Td <{hex}> Tj ET\n"));
        }
        let contents = pdf.add_object(lopdf::Stream::new(dictionary! {}, content.into_bytes()));
        let tree = pdf.new_object_id();
        let page = pdf.add_object(dictionary! {
            "Type" => "Page", "Parent" => tree, "Contents" => contents,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
        });
        pdf.objects.insert(
            tree,
            dictionary! { "Type" => "Pages", "Count" => 1, "Kids" => vec![page.into()] }.into(),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let info = pdf.add_object(dictionary! {
            "Title" => Object::String(utf16_title(title), lopdf::StringFormat::Hexadecimal),
        });
        pdf.trailer.set("Info", info);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    }

    /// A PDF text string in UTF-16BE with its byte order mark.
    fn utf16_title(text: &str) -> Vec<u8> {
        let mut bytes = vec![0xFE, 0xFF];
        bytes.extend(utf16(text));
        bytes
    }

    #[test]
    fn radical_code_points_in_a_text_layer_read_as_their_ideographs() {
        // Chrome names 用 and 角 by U+2F64 (Kangxi) and U+2EC6 (supplement);
        // the shape ⺁ (U+2E81) stands for no character and stays.
        let lines = [
            "选择你要使\u{2F64}的服务器",
            "在控制台右下\u{2EC6}点击启动按钮",
            "偏旁\u{2E81}不变",
        ];
        let document = extract(&to_unicode_pdf(&lines, "使\u{2F64}指南")).unwrap();
        for line in [
            "选择你要使用的服务器",
            "在控制台右下角点击启动按钮",
            "偏旁\u{2E81}不变",
        ] {
            assert!(document.markdown.contains(line), "{}", document.markdown);
        }
        assert!(
            !document.markdown.contains(['\u{2F64}', '\u{2EC6}']),
            "{}",
            document.markdown
        );
        assert_eq!(document.metadata["title"], "使用指南");
    }

    #[test]
    fn omitted_text_warnings_name_what_was_lost_until_ocr_reads_the_page() {
        let page = |omitted: pdf_inspector::PageOmittedText, ocr_completed: bool| PdfPage {
            number: 2,
            markdown: "Readable text".into(),
            needs_ocr: false,
            ocr_reason: None,
            asset_names: Vec::new(),
            image_places: BTreeMap::new(),
            asset_ocr: BTreeMap::new(),
            screenshot_name: None,
            visibility_suspect: false,
            ocr_completed,
            omitted_text: Some(omitted),
            warning_index: 0,
            continues_table: false,
            ocr_layer: None,
            layer_failure: None,
            layer_kept: None,
            ocr_note: None,
            vision_read: false,
        };
        let omitted = pdf_inspector::PageOmittedText {
            page: 2,
            runs: 3,
            chars: 41,
            replacement_chars: 0,
            unidentified_glyphs: false,
        };
        assert_eq!(
            omitted_text_warning(&page(omitted, false)).as_deref(),
            Some(
                "PDF page 2: 3 text runs (41 characters) could not be decoded and were omitted; run again with --ocr to recover them."
            )
        );
        let partial = pdf_inspector::PageOmittedText {
            runs: 0,
            chars: 0,
            replacement_chars: 1,
            unidentified_glyphs: true,
            ..omitted
        };
        assert_eq!(
            omitted_text_warning(&page(partial, false)).as_deref(),
            Some(
                "PDF page 2: 1 character could not be decoded and shows as U+FFFD; a font on the page names its glyphs by index only, and any text in it could not be read; run again with --ocr to recover it."
            )
        );
        assert_eq!(omitted_text_warning(&page(omitted, true)), None);
        let mut warnings = Vec::new();
        page_markdown(&page(omitted, false), &mut warnings);
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn parallel_inspection_streams_pages_in_deterministic_order() {
        let mut pdf = lopdf::Document::with_version("1.4");
        let font = pdf.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let tree = pdf.new_object_id();
        let mut kids = Vec::new();
        for number in 1..=32u32 {
            let stream = format!("BT /F1 12 Tf 72 720 Td (Parallel page marker {number:02}) Tj ET");
            let contents = pdf.add_object(lopdf::Stream::new(dictionary! {}, stream.into_bytes()));
            let page = pdf.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => tree,
                "Contents" => contents,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            });
            kids.push(page.into());
        }
        pdf.objects.insert(
            tree,
            dictionary! { "Type" => "Pages", "Count" => 32, "Kids" => kids }.into(),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();

        let pages = extract_pages(&bytes).unwrap();
        assert_eq!(pages.pages.len(), 32);
        for (index, page) in pages.pages.iter().enumerate() {
            let expected_number = index + 1;
            assert_eq!(page.number, expected_number);
            assert!(
                page.markdown
                    .contains(&format!("Parallel page marker {expected_number:02}")),
                "page {expected_number}: {}",
                page.markdown
            );
        }
    }
}
