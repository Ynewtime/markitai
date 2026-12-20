//! A painted rectangle can make even ordinary, opaque black text invisible.
//! Geometry is a cheap admission test only. Compare an operator-preserving
//! mute and a high-contrast positive control before omitting any text.
//! Uncertain paint, exhausted budgets and rendering errors retain the text.

use super::super::{
    PageInspection,
    geometry::{self, Frame},
};
use super::{
    Document, Edit, GraphicsState, Object, ObjectId, Operation, Pass, ProbeRuns, ProbedPage,
    Report, Rewriter, probe_bytes,
};
use pdf_inspector::TextItem;
use std::collections::{BTreeMap, BTreeSet};
type Rgb = [u8; 3];
pub(super) const INK: &str = "text on a matching solid fill";
pub(in super::super) const IDENTITY: [f32; 6] = [1., 0., 0., 1., 0., 0.];

pub(in super::super) fn matrix(m: [f32; 6], values: &[Object]) -> [f32; 6] {
    let mut next = IDENTITY;
    if values.len() != 6 {
        return [f32::NAN; 6];
    }
    for (a, o) in next.iter_mut().zip(values) {
        let Ok(v) = o.as_float() else {
            return [f32::NAN; 6];
        };
        *a = v;
    }
    geometry::concat_matrix(m, next)
}

/// Don't try to rasterize ordinary black-on-paper text or table rules.
#[derive(Clone, Default)]
pub(in super::super) struct Panels(Vec<([f32; 4], Rgb)>);

#[derive(Default)]
pub(in super::super) struct Path {
    bounds: Option<[f32; 4]>,
}

impl Path {
    fn point(&mut self, m: [f32; 6], x: f32, y: f32) {
        let Some([x, y]) = geometry::transform_point(m, x, y) else {
            return;
        };
        let b = self.bounds.get_or_insert([x, y, x, y]);
        b[0] = b[0].min(x);
        b[1] = b[1].min(y);
        b[2] = b[2].max(x);
        b[3] = b[3].max(y);
    }
    pub(in super::super) fn visit(
        &mut self,
        op: &Operation,
        state: &GraphicsState,
        panels: &mut Panels,
    ) {
        if panels.0.len() >= 128 {
            return;
        }
        let m = state.matrix;
        match op.operator.as_str() {
            "re" => {
                let [x, y, w, h] = op.operands.as_slice() else {
                    return;
                };
                if let (Ok(x), Ok(y), Ok(w), Ok(h)) =
                    (x.as_float(), y.as_float(), w.as_float(), h.as_float())
                {
                    self.point(m, x, y);
                    self.point(m, x + w, y);
                    self.point(m, x + w, y + h);
                    self.point(m, x, y + h);
                }
            }
            "c" | "v" | "y" => {
                for point in op.operands.as_chunks::<2>().0 {
                    if let (Ok(x), Ok(y)) = (point[0].as_float(), point[1].as_float()) {
                        self.point(m, x, y)
                    }
                }
            }
            "m" | "l" => {
                let [x, y] = op.operands.as_slice() else {
                    return;
                };
                if let (Ok(x), Ok(y)) = (x.as_float(), y.as_float()) {
                    self.point(m, x, y);
                }
            }
            "n" | "s" | "S" => self.bounds = None,
            "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" => {
                if let Some(b) = self.bounds.take()
                    && b[2] - b[0] >= 6.
                    && b[3] - b[1] >= 3.
                    && let Some(c) = state.fill
                    && (!state.white_fill || !panels.0.is_empty())
                    && state.fill_alpha > 0.01
                    && !state.unknown_compositing
                {
                    panels.0.push((b, c));
                }
            }
            _ => {}
        }
    }
}

impl Panels {
    pub(in super::super) fn present(&self) -> bool {
        !self.0.is_empty()
    }
    fn covers(&self, run: &TextItem, frame: Frame, color: Rgb) -> bool {
        if color.iter().all(|&v| v >= 250)
            || run.width <= 0.
            || run.font_size < 2.
            || run.rotation.abs() > 1.
            || run.text.trim().is_empty()
        {
            return false;
        }
        let x = run.x + frame.x + run.width * 0.5;
        let y = run.y + frame.y + run.font_size * 0.4;
        // Many black shapes are the rims of panels with a light
        // inner surface. Check the top paint across the middle of
        // the glyphs rather than triggering on that rim.
        self.0
            .iter()
            .rev()
            .find(|&&([l, b, r, t], _)| {
                x >= l && x <= r && y >= b && y <= t && r - l >= run.width * 0.55
            })
            .is_some_and(|&(_, fill)| color == fill)
    }
}

/// Drawing two complex vector pages can dominate the contrast check.
/// Only overlap small previews: at 36 dpi even two 1440 pt squares
/// occupy less than the 4 MiB preview budget. The extra renderer is
/// confined to its own thread and never shares a document handle.
fn preview_pair<'a>(
    background: &mut super::super::Background<'_>,
    candidates: impl Iterator<Item = (&'a TextItem, Frame)>,
) {
    let mut small = candidates.filter(|(item, f)| {
        f.width <= 1440. && f.height <= 1440. && !background.pages.contains_key(&item.page)
    });
    let Some((first, a)) = small.next() else {
        return;
    };
    let Some((second, b)) = small.find(|(item, _)| item.page != first.page) else {
        return;
    };
    let bytes = background.bytes;
    let budget = lopdf::current_decompress_budget();
    std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            lopdf::with_current_decompress_budget(budget, || {
                let mut view = super::super::Background::new(bytes);
                view.under(second, &b);
                view.pages.remove(&second.page).flatten()
            })
        });
        background.under(first, &a);
        if let Ok(Some(image)) = other.join() {
            background.pages.insert(second.page, Some(image));
        }
    });
}

/// Reuse the ordinary positioned reader. A small path elsewhere on a
/// page is no reason to render that page. Rotated pages are verified in
/// their unrotated space on private copies only.
pub(in super::super) fn select(
    background: &mut super::super::Background<'_>,
    pdf: &Document,
    ids: &BTreeMap<u32, ObjectId>,
    inspections: &BTreeMap<u32, PageInspection>,
    items: &[TextItem],
) -> BTreeSet<u32> {
    let mut selected = BTreeSet::new();
    let mut last = None;
    let mut remaining = super::super::Background::MAX_PREVIEW_BYTES;
    let mut frames = BTreeMap::new();
    for (&n, inspection) in inspections {
        if inspection.panels.0.is_empty() || inspection.incomplete {
            continue;
        }
        if let Some(frame) = geometry::frame(pdf, ids[&n]) {
            frames.insert(n, (frame, &inspection.panels));
        } else if geometry::unrotated_frame(pdf, ids[&n]).is_some() {
            selected.insert(n);
        }
    }
    if !frames.is_empty() {
        let candidates = items.iter().filter_map(|item| {
            let &(frame, panels) = frames.get(&item.page)?;
            if matches!(item.item_type, pdf_inspector::types::ItemType::Text)
                && panels.covers(item, frame, item.fill_color.unwrap_or([0; 3]))
            {
                Some((item, frame))
            } else {
                None
            }
        });
        if frames.len() > 1
            && background.bytes.len() <= 8 * 1024 * 1024
            && crate::available_parallelism() > 1
        {
            preview_pair(background, candidates.clone());
        }
        for (item, frame) in candidates {
            if selected.contains(&item.page) {
                continue;
            }
            // A bounding box alone can mistake the border of
            // a diagram for a filled panel. Reuse the preview
            // for a cheap rejection, never for a removal.
            if let Some(n) = last.replace(item.page)
                && n != item.page
            {
                // A white text check can need this same unrotated
                // preview. Keep only complete images within the existing
                // title-preview budget, once per page in reading order.
                let keep = n < item.page
                    && !inspections[&n].signals.is_empty()
                    && background
                        .pages
                        .get(&n)
                        .and_then(Option::as_ref)
                        .is_some_and(|image| {
                            let len = image.as_raw().len();
                            if len > remaining {
                                return false;
                            }
                            remaining -= len;
                            true
                        });
                if !keep {
                    background.pages.remove(&n);
                }
            }
            let color = item.fill_color.unwrap_or([0; 3]);
            let mean = background.under(item, &frame);
            if mean.is_none_or(|v| (v - super::super::luminance(color)).abs() < 0.30) {
                selected.insert(item.page);
            }
        }
    }
    selected
}

// A contrast change must make the glyphs visible in their own box.
// Ignore antialiasing around its edges and very small quantisation noise.
fn witnessed(
    original: &image::RgbImage,
    dark: &image::RgbImage,
    control: &image::RgbImage,
    frame: Frame,
    item: &TextItem,
    color: Rgb,
) -> bool {
    let sx = original.width() as f32 / frame.width;
    let sy = original.height() as f32 / frame.height;
    let left = (item.x * sx).floor() as u32;
    let right = (((item.x + item.width) * sx).ceil() as u32).min(original.width());
    let top = ((frame.height - item.y - item.font_size) * sy).floor() as u32;
    let bottom = (((frame.height - item.y + item.font_size * 0.2) * sy).ceil() as u32)
        .min(original.height());
    let mut pixels = 0;
    if (right.saturating_sub(left) as u64) * (bottom.saturating_sub(top) as u64) > 2_000_000 {
        return false;
    }
    for y in top..bottom {
        for x in left..right {
            let ink = original.get_pixel(x, y).0;
            let bright = control.get_pixel(x, y).0;
            // Device CMYK converts through the renderer profile, so
            // RGB estimates may differ. The equality check above
            // remains byte-exact, never a colour-distance threshold.
            if ink.iter().zip(color).all(|(&a, b)| a.abs_diff(b) <= 40)
                && dark
                    .get_pixel(x, y)
                    .0
                    .iter()
                    .zip(bright)
                    .any(|(&a, b)| a.abs_diff(b) > 48)
            {
                pixels += 1;
                if pixels >= 4 {
                    return true;
                }
            }
        }
    }
    false
}

// Source copies and total rendered pixels limit work across a document.
// All four leaves share the source and one page's images are freed before
// looking at the next. Bound peak memory separately from cumulative work.
struct Budget {
    copies: usize,
    pixels: usize,
}

struct Comparison<'a> {
    source: &'a Document,
    input_bytes: usize,
    id: ObjectId,
    page: &'a ProbedPage,
    frame: Frame,
    remaining: &'a mut Budget,
    found: BTreeSet<usize>,
}
type Candidate<'a> = (usize, &'a TextItem, Rgb);
impl Comparison<'_> {
    // Build four private page leaves sharing a single font and image
    // resource graph. Filter by show-operator index, not by text, so the
    // same Form may be visible in one placement but hidden in another.
    fn compare(&mut self, items: &[Candidate<'_>], depth: u8) -> Option<()> {
        if items.is_empty() || depth > 3 {
            return None;
        }
        // Aim for at least 14 pixels per em, with extra detail on
        // small print. Full-page equality is still required.
        let size = items
            .iter()
            .map(|(_, t, _)| t.font_size)
            .fold(f32::INFINITY, f32::min);
        let dpi = (14. * 72. / f64::from(size)).clamp(72., 144.);
        let pixels = ((f64::from(self.frame.width) * dpi / 72.).ceil() as usize)
            .saturating_mul((f64::from(self.frame.height) * dpi / 72.).ceil() as usize);
        let cost = self
            .input_bytes
            .saturating_mul(2)
            .saturating_add(self.page.streams.bytes().len().saturating_mul(3));
        if cost.saturating_add(pixels.saturating_mul(12)) > super::MAX_REWRITE_BYTES {
            return None;
        }
        self.remaining.copies = self.remaining.copies.checked_sub(cost)?;
        self.remaining.pixels = self
            .remaining
            .pixels
            .checked_sub(pixels.saturating_mul(4))?;
        let mut draft = self.source.clone();
        let mut ids = BTreeMap::new();
        let mut rewritten = 0;
        for n in 1..=4 {
            let mut leaf = self.source.get_dictionary(self.id).ok()?.clone();
            leaf.set("Rotate", 0i64);
            if n != 1 {
                let mut resources = self.page.resources.clone();
                let mut report = Report::default();
                let edits = items
                    .iter()
                    .map(|&(i, _, _)| {
                        (
                            i,
                            if n == 2 {
                                Edit::Hide
                            } else {
                                Edit::Contrast(n == 4)
                            },
                        )
                    })
                    .collect::<BTreeMap<_, _>>();
                let (content, changed) = Rewriter::new(
                    self.source,
                    &mut draft,
                    &mut rewritten,
                    &mut report,
                    Pass::Filter(&edits),
                )
                .with_ink(true)
                .isolate_glyphs(n >= 3)
                .content(
                    self.page.streams.bytes(),
                    None,
                    &mut resources,
                    GraphicsState::default(),
                    &mut BTreeSet::new(),
                    0,
                )
                .ok()?;
                if !changed || !report.notes.is_empty() || report.filtered != edits.len() {
                    return None;
                }
                let stream = draft
                    .try_add_object(lopdf::Stream::new(
                        lopdf::Dictionary::new(),
                        content.encode().ok()?,
                    ))
                    .ok()?;
                leaf.set("Contents", stream);
                leaf.set("Resources", resources);
            }
            ids.insert(n, draft.try_add_object(leaf).ok()?);
        }
        let bytes = probe_bytes(draft, self.input_bytes, &ids)?;
        let raster = crate::pdf_raster::PdfRasterSession::open(&bytes).ok()?;
        let original = raster.render(1, dpi).ok()?;
        // Compare the whole page, not just the measured box. This also
        // protects neighbouring ink, soft hyphens, and wide TJ arrays.
        if original != raster.render(2, dpi).ok()? {
            if items.len() > 1 {
                drop(original);
                drop(raster);
                drop(bytes);
                let (left, right) = items.split_at(items.len() / 2);
                let a = self.compare(left, depth + 1);
                let b = self.compare(right, depth + 1);
                return a.and(b);
            }
            return Some(());
        }
        // Paint just the candidate glyphs dark and light in two
        // otherwise identical views without filled paths. This also
        // checks glyphs that were covered by a later opaque rectangle.
        let dark = raster.render(3, dpi).ok()?;
        let control = raster.render(4, dpi).ok()?;
        if original.dimensions() != control.dimensions()
            || dark.dimensions() != control.dimensions()
        {
            return None;
        }
        for &(i, item, c) in items {
            if witnessed(&original, &dark, &control, self.frame, item, c) {
                self.found.insert(i);
            }
        }
        Some(())
    }
}

pub(super) fn verify(
    source: &Document,
    input_bytes: usize,
    probed: &BTreeMap<u32, ProbedPage>,
    ids: &BTreeMap<u32, ObjectId>,
    runs: &ProbeRuns,
    reports: &mut BTreeMap<u32, Report>,
) -> BTreeMap<u32, BTreeSet<usize>> {
    let mut confirmed = BTreeMap::new();
    let mut remaining = Budget {
        copies: super::MAX_REWRITE_BYTES,
        pixels: 128 * 1024 * 1024,
    };
    for (&number, page) in probed {
        if page.inks.is_empty() {
            continue;
        }
        let id = ids[&number];
        let Some(frame) = geometry::unrotated_frame(source, id) else {
            continue;
        };
        let Some(positions) = runs.get(&number) else {
            continue;
        };
        let mut candidates = page
            .inks
            .iter()
            .filter_map(|&(i, c)| {
                let item = positions.get(&i)?;
                page.panels.covers(item, frame, c).then_some((i, item, c))
            })
            .take(257)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            continue;
        }
        let mut comparison = Comparison {
            source,
            input_bytes,
            id,
            page,
            frame,
            remaining: &mut remaining,
            found: BTreeSet::new(),
        };
        let excessive = candidates.len() > 256;
        candidates.truncate(256);
        if comparison.compare(&candidates, 0).is_none() || excessive {
            reports.entry(number).or_default().notes.insert("some matching paint could not be verified within the rendering budget; uncertain text was retained");
        }
        if !comparison.found.is_empty() {
            confirmed.insert(number, comparison.found);
        }
    }
    confirmed
}
