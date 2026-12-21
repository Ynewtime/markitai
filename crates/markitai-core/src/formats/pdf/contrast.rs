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
    if frames.is_empty() {
        return selected;
    }
    // Group candidate runs by page (preserving original order).
    let mut by_page: BTreeMap<u32, (Frame, Vec<&TextItem>)> = BTreeMap::new();
    for item in items {
        let Some(&(frame, panels)) = frames.get(&item.page) else {
            continue;
        };
        if matches!(item.item_type, pdf_inspector::types::ItemType::Text)
            && panels.covers(item, frame, item.fill_color.unwrap_or([0; 3]))
        {
            by_page
                .entry(item.page)
                .or_insert_with(|| (frame, Vec::new()))
                .1
                .push(item);
        }
    }
    if by_page.is_empty() {
        return selected;
    }
    let uncached_count = by_page
        .keys()
        .filter(|n| !background.pages.contains_key(n))
        .count();
    let parallel_workers = super::parallel_raster_workers(background.bytes.len(), uncached_count);
    if parallel_workers >= 2 {
        // Reserve the 4 MiB preview cache budget in ascending page order BEFORE
        // spawning workers, so workers immediately drop any preview that cannot
        // fit rather than buffering unbounded gigabytes of RGB images in RAM.
        let mut remaining = super::super::Background::MAX_PREVIEW_BYTES;
        let scale = super::super::Background::DPI / 72.0;
        let mut jobs: Vec<(u32, Frame, Vec<&TextItem>, bool)> = Vec::with_capacity(uncached_count);
        for (&n, (frame, page_items)) in &by_page {
            if background.pages.contains_key(&n) {
                for &item in page_items {
                    let color = item.fill_color.unwrap_or([0; 3]);
                    let mean = background.under(item, frame);
                    if mean.is_none_or(|v| (v - super::super::luminance(color)).abs() < 0.30) {
                        selected.insert(n);
                        break;
                    }
                }
            } else {
                let est_w = (f64::from(frame.width) * scale).ceil().max(1.0) as usize;
                let est_h = (f64::from(frame.height) * scale).ceil().max(1.0) as usize;
                let est_bytes = est_w.saturating_mul(est_h).saturating_mul(3);
                let keep_for_signals =
                    !inspections[&n].signals.is_empty() && est_bytes <= remaining;
                if keep_for_signals {
                    remaining -= est_bytes;
                }
                jobs.push((n, *frame, page_items.clone(), keep_for_signals));
            }
        }
        let workers = parallel_workers.min(jobs.len());
        let bytes = background.bytes;
        let budget = lopdf::current_decompress_budget();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worker_results: Vec<Vec<(u32, bool, Option<image::RgbImage>)>> =
            std::thread::scope(|scope| {
                let jobs_ref = &jobs;
                let next_ref = &next;
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        let budget = budget.clone();
                        scope.spawn(move || {
                            lopdf::with_current_decompress_budget(budget, || {
                                let mut view = super::super::Background::new(bytes);
                                let mut local = Vec::new();
                                loop {
                                    let idx =
                                        next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some((n, frame, page_items, keep_for_signals)) =
                                        jobs_ref.get(idx)
                                    else {
                                        break;
                                    };
                                    let mut page_selected = false;
                                    for &item in page_items {
                                        let color = item.fill_color.unwrap_or([0; 3]);
                                        let mean = view.under(item, frame);
                                        if mean.is_none_or(|v| {
                                            (v - super::super::luminance(color)).abs() < 0.30
                                        }) {
                                            page_selected = true;
                                            break;
                                        }
                                    }
                                    // Drop immediately if this page was not admitted to the
                                    // pre-reserved 4 MiB preview cache or exceeded its bound.
                                    let image = view.pages.remove(n).flatten().filter(|img| {
                                        *keep_for_signals
                                            && img.as_raw().len()
                                                <= super::super::Background::MAX_PREVIEW_BYTES
                                    });
                                    local.push((*n, page_selected, image));
                                }
                                local
                            })
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
        let mut ordered: BTreeMap<u32, (bool, Option<image::RgbImage>)> = BTreeMap::new();
        for batch in worker_results {
            for (n, is_selected, img) in batch {
                ordered.insert(n, (is_selected, img));
            }
        }
        let mut cache_remaining = super::super::Background::MAX_PREVIEW_BYTES;
        for (n, (is_selected, img)) in ordered {
            if is_selected {
                selected.insert(n);
            }
            if let Some(image) = img {
                let len = image.as_raw().len();
                if len <= cache_remaining {
                    cache_remaining -= len;
                    background.pages.insert(n, Some(image));
                }
            }
        }
        return selected;
    }

    let mut last = None;
    let mut remaining = super::super::Background::MAX_PREVIEW_BYTES;
    for (n, (frame, page_items)) in by_page {
        if let Some(prev) = last.replace(n)
            && prev != n
        {
            let keep = prev < n
                && !inspections[&prev].signals.is_empty()
                && background
                    .pages
                    .get(&prev)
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
                background.pages.remove(&prev);
            }
        }
        for item in page_items {
            let color = item.fill_color.unwrap_or([0; 3]);
            let mean = background.under(item, &frame);
            if mean.is_none_or(|v| (v - super::super::luminance(color)).abs() < 0.30) {
                selected.insert(n);
                break;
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
