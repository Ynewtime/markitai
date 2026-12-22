//! A policy for extracted page text, never a rewrite of the input PDF.
//!
//! Filtering operates on show operators before the layout reader, retaining
//! text advances and graphics state. Only suspect documents incur a second
//! reading; the original assets, comments and scan-layer verdict remain owned
//! by the first reading.

use super::{
    GraphicsState, MAX_CONTENT_OPERATIONS, MAX_STREAM_BYTES, PdfPages, decoded, matrix_scale,
    named_resource,
};
use crate::{Error, Result};
use lopdf::{
    Dictionary, Document, Object, ObjectId, Stream,
    content::{Content, Operation},
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

#[path = "contrast.rs"]
pub(super) mod contrast;

const MAX_REWRITE_BYTES: usize = 128 * 1024 * 1024;
const UNKNOWN: &str = "hidden-text inspection could not determine";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Warn,
    Remove,
}

impl Mode {
    pub(super) fn from_config(cfg: &serde_json::Value) -> Result<Self> {
        match cfg.pointer("/security/pdf_sanitize") {
            None => Ok(Self::Warn),
            Some(serde_json::Value::String(mode)) => match mode.as_str() {
                "off" => Ok(Self::Off),
                "warn" => Ok(Self::Warn),
                "remove" => Ok(Self::Remove),
                _ => Err(Error::Config(
                    "security.pdf_sanitize must be off, warn or remove".into(),
                )),
            },
            _ => Err(Error::Config(
                "security.pdf_sanitize must be off, warn or remove".into(),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColorSpace {
    Gray,
    Rgb,
    Cmyk,
    Unknown,
}

impl ColorSpace {
    pub(super) fn named(pdf: &Document, resources: &[&Dictionary], name: &[u8]) -> Self {
        match name {
            b"DeviceGray" => return Self::Gray,
            b"DeviceRGB" => return Self::Rgb,
            b"DeviceCMYK" => return Self::Cmyk,
            _ => {}
        }
        let Some(value) = named_resource(pdf, resources, b"ColorSpace", name)
            .and_then(|v| super::resolved(pdf, v).ok())
        else {
            return Self::Unknown;
        };
        if let Ok(resolved) = value.as_name() {
            return match resolved {
                b"DeviceGray" => Self::Gray,
                b"DeviceRGB" => Self::Rgb,
                b"DeviceCMYK" => Self::Cmyk,
                _ => Self::Unknown,
            };
        }
        let Ok(items) = value.as_array() else {
            return Self::Unknown;
        };
        let Some(family) = items.first().and_then(|v| v.as_name().ok()) else {
            return Self::Unknown;
        };
        match (family, items.len()) {
            (b"CalGray", 2) => Self::Gray,
            (b"CalRGB", 2) => Self::Rgb,
            (b"ICCBased", 2) => {
                let Ok(profile) = super::resolved(pdf, &items[1])
                    .and_then(|v| v.as_stream().map_err(|e| e.to_string()))
                else {
                    return Self::Unknown;
                };
                match profile.dict.get(b"N").and_then(Object::as_i64) {
                    Ok(1) => Self::Gray,
                    Ok(3) => Self::Rgb,
                    Ok(4) => Self::Cmyk,
                    _ => Self::Unknown,
                }
            }
            _ => Self::Unknown,
        }
    }

    pub(super) fn white(self, operands: &[Object]) -> bool {
        self.paint(operands).0
    }

    fn paint(self, operands: &[Object]) -> (bool, Option<[u8; 3]>) {
        let mut array = [0.; 4];
        let Some(values) = array.get_mut(..operands.len()) else {
            return (false, None);
        };
        for (v, obj) in values.iter_mut().zip(operands) {
            let Ok(n) = obj.as_float() else {
                return (false, None);
            };
            if !n.is_finite() {
                return (false, None);
            }
            *v = n;
        }
        let white = match self {
            Self::Gray if values.len() == 1 => values[0] >= 0.98,
            Self::Rgb if values.len() == 3 => values.iter().all(|&v| v >= 0.98),
            Self::Cmyk if values.len() == 4 => values.iter().all(|&v| v <= 0.02),
            _ => return (false, None),
        };
        (white, super::geometry::srgb(values))
    }
}

impl GraphicsState {
    /// State used by both inspection and filtering. Missing ExtGState entries
    /// inherit their values; fill and stroke have separate alpha channels.
    pub(super) fn apply_paint(
        &mut self,
        pdf: &Document,
        resources: &[&Dictionary],
        op: &Operation,
    ) {
        let last = op.operands.last();
        let number = || {
            last.and_then(|v| v.as_float().ok())
                .filter(|v| v.is_finite())
        };
        match op.operator.as_str() {
            "Tr" => {
                if let Some(mode) = last
                    .and_then(|v| v.as_i64().ok())
                    .filter(|v| (0..=7).contains(v))
                {
                    self.render_mode = mode;
                }
            }
            "Tf" => {
                if let Some(size) = number() {
                    self.font_size = size;
                }
            }
            "Tz" => {
                if let Some(scale) = number() {
                    self.horiz_scale = scale;
                }
            }
            "cm" => {
                if let Some(scale) = matrix_scale(&op.operands) {
                    self.matrix = contrast::matrix(self.matrix, &op.operands);
                    self.ctm_scale *= scale;
                }
            }
            "BT" => {
                self.text_scale = 1.0;
                self.text_matrix = contrast::IDENTITY;
            }
            "Tm" => {
                if let Some(scale) = matrix_scale(&op.operands) {
                    self.text_scale = scale;
                    self.text_matrix = contrast::matrix(contrast::IDENTITY, &op.operands);
                }
            }
            "g" | "rg" | "k" => {
                self.fill_space = match op.operator.as_str() {
                    "g" => ColorSpace::Gray,
                    "rg" => ColorSpace::Rgb,
                    _ => ColorSpace::Cmyk,
                };
                (self.white_fill, self.fill) = self.fill_space.paint(&op.operands);
            }
            "G" | "RG" | "K" => {
                self.stroke_space = match op.operator.as_str() {
                    "G" => ColorSpace::Gray,
                    "RG" => ColorSpace::Rgb,
                    _ => ColorSpace::Cmyk,
                };
                self.white_stroke = self.stroke_space.paint(&op.operands).0;
            }
            "cs" | "CS" => {
                let space = last
                    .and_then(|v| v.as_name().ok())
                    .map(|name| ColorSpace::named(pdf, resources, name))
                    .unwrap_or(ColorSpace::Unknown);
                if op.operator == "cs" {
                    self.fill = match space {
                        ColorSpace::Gray | ColorSpace::Rgb | ColorSpace::Cmyk => Some([0; 3]),
                        ColorSpace::Unknown => None,
                    };
                    self.fill_space = space;
                    self.white_fill = false;
                } else {
                    self.stroke_space = space;
                    self.white_stroke = false;
                }
            }
            "sc" | "scn" => (self.white_fill, self.fill) = self.fill_space.paint(&op.operands),
            "SC" | "SCN" => self.white_stroke = self.stroke_space.paint(&op.operands).0,
            "gs" => {
                let state = last
                    .and_then(|v| v.as_name().ok())
                    .and_then(|name| named_resource(pdf, resources, b"ExtGState", name))
                    .and_then(|v| super::resolved(pdf, v).ok())
                    .and_then(|v| v.as_dict().ok());
                let Some(state) = state else {
                    self.unknown_compositing = true;
                    return;
                };
                for (key, alpha) in [
                    (b"ca".as_slice(), &mut self.fill_alpha),
                    (b"CA".as_slice(), &mut self.stroke_alpha),
                ] {
                    if let Ok(value) = state.get(key) {
                        match value
                            .as_float()
                            .ok()
                            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        {
                            Some(value) => *alpha = value,
                            None => self.unknown_compositing = true,
                        }
                    }
                }
                if state
                    .get(b"SMask")
                    .is_ok_and(|v| v.as_name().ok() != Some(b"None"))
                    || state
                        .get(b"BM")
                        .is_ok_and(|v| !matches!(v.as_name().ok(), Some(b"Normal" | b"Compatible")))
                {
                    self.unknown_compositing = true;
                }
                if let Ok(raw_font) = state.get(b"Font") {
                    let size = super::resolved(pdf, raw_font)
                        .ok()
                        .and_then(|v| v.as_array().ok())
                        .and_then(|font| font.get(1))
                        .and_then(|v| super::resolved(pdf, v).ok())
                        .and_then(|v| v.as_float().ok())
                        .filter(|v| v.is_finite());
                    match size {
                        Some(size) => self.font_size = size,
                        None => self.unknown_compositing = true,
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn unknown(self) -> Option<&'static str> {
        if matches!(self.render_mode, 3 | 7)
            || self.suspicious() == Some("transparent text graphics state")
        {
            None
        } else if self.unknown_compositing {
            Some("soft masks, blending or an unresolved graphics state")
        } else if (matches!(self.render_mode, 0 | 2 | 4 | 6)
            && self.fill_space == ColorSpace::Unknown)
            || (matches!(self.render_mode, 1 | 2 | 5 | 6)
                && self.stroke_space == ColorSpace::Unknown)
        {
            Some("text paint in an unsupported color space")
        } else {
            None
        }
    }
}

pub(super) fn unknown_warning(page: u32, reasons: &BTreeSet<&'static str>) -> String {
    format!(
        "PDF page {page}: {UNKNOWN} visibility for {}; some hidden text may remain. This bounded inspection does not establish PDF security sanitization.",
        reasons.iter().copied().collect::<Vec<_>>().join(", ")
    )
}

fn visibility_warning(text: &str) -> bool {
    text.contains("complete hidden-text filtering is not established") || text.contains(UNKNOWN)
}

/// Leave hidden text out of the extracted body. `warn` (the default) and
/// `remove` both leave out text a reader cannot see: transparent text, text
/// at one point or smaller, and white text over a white or near-white
/// background (what the page shows under each white run is sampled from a
/// render, so white text on a dark panel stays). They differ where the
/// answer is not known: `remove` also leaves out white text whose background
/// could not be checked and looks at pages whose visibility could not be
/// determined, `warn` keeps that text and says so. One notice quotes the
/// text left out. The original PDF and its image payloads are never changed;
/// a page read from its OCR layer is not touched.
pub(super) fn apply(
    mut background: super::Background<'_>,
    max_pages: Option<usize>,
    mode: Mode,
    pages: &mut PdfPages,
    trust: &super::Trust,
    source: Option<super::Pass1Source>,
) -> Result<()> {
    if mode == Mode::Off {
        remove_warnings(pages, visibility_warning);
        return Ok(());
    }
    let selected: BTreeSet<_> = pages
        .pages
        .iter()
        .filter(|page| {
            (page.visibility_suspect
                || background.ink_pages.contains(&(page.number as u32))
                || (mode == Mode::Remove
                    && pages.unverified_visibility.contains(&(page.number as u32))))
                && page.ocr_layer.is_none()
        })
        .map(|page| page.number as u32)
        .collect();
    if selected.is_empty() {
        return Ok(());
    }
    let name = match mode {
        Mode::Remove => "remove",
        _ => "warn",
    };
    // Only a transferred object graph has the same page mapping and
    // geometry as the title pass. A reloaded document must start fresh.
    let has_source = source.is_some();
    background
        .pages
        .retain(|page, _| has_source && selected.contains(page));
    let bytes = background.bytes;
    let (mut reuse_parts, reuse_data, fallback_doc) = match source {
        Some(super::Pass1Source::Reuse(reuse)) => (Some(reuse.parts), Some(reuse.data), None),
        Some(super::Pass1Source::Document(doc)) => (None, None, Some(*doc)),
        None => match lopdf::Document::load_mem(bytes) {
            Ok(doc) => (None, None, Some(doc)),
            Err(_) => {
                pages.document.warnings.push(format!("PDF hidden-text removal (pdf_sanitize={name}) was not completed: the document could not be loaded for bounded operator filtering; the original reader output is retained."));
                return Ok(());
            }
        },
    };
    let mut global_bytes = 0usize;
    let mut reports = BTreeMap::new();
    // First pass: every show operator painted in a colour that names it, so
    // the positioned reader says where each suspicious run is and what it
    // reads. Stage new streams separately so we never clone every image and
    // font of the document for the probe pass.
    let mut probed = BTreeMap::new();
    let mut ids = BTreeMap::new();
    let mut probe_additions = Document::new();
    let mut probe_replacements: Vec<(ObjectId, ObjectId, Dictionary, bool)> = Vec::new();
    {
        let source = reuse_parts
            .as_ref()
            .map(|p| &p.doc)
            .unwrap_or_else(|| fallback_doc.as_ref().expect("source document"));
        probe_additions.max_id = source.max_id;
        let selected_pages: BTreeMap<_, _> = source
            .get_pages()
            .into_iter()
            .filter(|(number, _)| selected.contains(number))
            .collect();
        // Decode independently. Install probes sequentially so that resource
        // allocation and document-wide limits remain in physical page order.
        // Pass expanded pages directly to the consumer, without buffering.
        let workers = if selected_pages.len() >= 4 {
            crate::available_parallelism().min(3)
        } else {
            1
        };
        super::prepare_in_order(
            &selected_pages,
            workers,
            0,
            || move |number, id| (number, id, super::inspect_page(source, id)),
            |(number, id, (inspection, inspected))| {
                let mut report = Report::default();
                if inspection.incomplete {
                    report.notes.insert(
                        "content inspection is incomplete; this page's original body is retained",
                    );
                    reports.insert(number, report);
                    return Ok(());
                }
                let resources = match page_resources(source, id) {
                    Ok(Some(resources)) => resources.clone(),
                    Ok(None) => Dictionary::new(),
                    Err(_) => {
                        report.notes.insert("page resources could not be resolved");
                        reports.insert(number, report);
                        return Ok(());
                    }
                };
                // Inspection decoded the same bounded streams and parsed their
                // operators. Move the operators into the probe, retaining only the
                // original bytes for the independent filtering pass.
                let Some(content) = inspected else {
                    report.notes.insert("page content could not be decoded");
                    reports.insert(number, report);
                    return Ok(());
                };
                // Check for paint while the original, bounded operations are still
                // available. The probe inserts colour operators of its own.
                let painted = inspection
                    .signals
                    .contains("white text")
                    .then(|| has_background(source, &resources, &content));
                let check_ink = background.ink_pages.contains(&number);
                let mut probe_resources = resources.clone();
                let mut rewriter = Rewriter::new(
                    source,
                    &mut probe_additions,
                    &mut global_bytes,
                    &mut report,
                    Pass::Probe,
                )
                .with_ink(check_ink);
                let outcome = rewriter.content(
                    content.streams.bytes(),
                    Some(content.operations),
                    &mut probe_resources,
                    GraphicsState::default(),
                    &mut BTreeSet::new(),
                    0,
                );
                let probe_bytes = rewriter.bytes;
                let form_labels = std::mem::take(&mut rewriter.form_labels);
                let inks = std::mem::take(&mut rewriter.inks);
                let kinds = std::mem::take(&mut rewriter.kinds);
                match outcome {
                    Ok((probe, _)) => {
                        let probe = probe.encode().map_err(super::conversion)?;
                        let stream = probe_additions
                            .try_add_object(Stream::new(Dictionary::new(), probe))
                            .map_err(super::conversion)?;
                        let clear_rotate = super::geometry::rotation(source, id).is_some();
                        probe_replacements.push((id, stream, probe_resources, clear_rotate));
                        // If the probe found white text that inspection did not,
                        // use the original bounded walk rather than assuming white paper.
                        let painted = painted.unwrap_or_else(|| {
                            kinds.contains(&"white text")
                                && Background {
                                    pdf: source,
                                    bytes: 0,
                                    streams: 0,
                                }
                                .content(
                                    content.streams.bytes(),
                                    &[&resources],
                                    &mut BTreeSet::new(),
                                    0,
                                )
                        });
                        probed.insert(
                            number,
                            ProbedPage {
                                panels: inspection.panels,
                                inks,
                                check_ink,
                                streams: content.streams,
                                resources,
                                kinds,
                                painted,
                                probe_bytes,
                                form_labels,
                                captions: BTreeSet::new(),
                            },
                        );
                        ids.insert(number, id);
                    }
                    Err(why) => {
                        report.notes.insert(why);
                    }
                }
                reports.insert(number, report);
                Ok(())
            },
        )?;
    }
    let callouts: BTreeMap<_, _> = pages
        .pages
        .iter()
        .filter_map(|page| {
            let number = page.number as u32;
            if page.needs_ocr || probed.get(&number)?.form_labels.is_empty() {
                return None;
            }
            let count = page
                .markdown
                .lines()
                .filter(|l| l.starts_with(CALLOUT))
                .take(33)
                .count();
            (1..=32).contains(&count).then_some((number, count))
        })
        .collect();
    let runs = if let Some(mut parts) = reuse_parts.take() {
        let outcome = if probed.is_empty() {
            None
        } else {
            let old_max_id = parts.doc.max_id;
            let added_ids: Vec<ObjectId> = probe_additions.objects.keys().copied().collect();
            parts.doc.max_id = probe_additions.max_id;
            parts.doc.objects.extend(probe_additions.objects);
            let mut saved_pages: BTreeMap<ObjectId, Dictionary> = BTreeMap::new();
            for (id, stream, probe_resources, clear_rotate) in probe_replacements {
                if let Ok(page) = parts.doc.get_dictionary_mut(id) {
                    saved_pages.entry(id).or_insert_with(|| page.clone());
                    page.set("Contents", stream);
                    if clear_rotate {
                        page.set("Rotate", 0i64);
                    }
                    page.set("Resources", probe_resources);
                }
            }
            let saved_runs = parts.take_runs();
            let probe_loaded = pdf_inspector::LoadedPdf::from_rewrite_parts(parts);
            let outcome = probe_runs_loaded(&probe_loaded, &mut probed, &ids, &callouts);
            parts = probe_loaded
                .into_rewrite_parts()
                .expect("rewrite parts loaded by lopdf");
            parts.restore_runs(saved_runs);
            for (id, orig) in saved_pages {
                parts.doc.objects.insert(id, Object::Dictionary(orig));
            }
            for added_id in added_ids {
                parts.doc.objects.remove(&added_id);
            }
            parts.doc.max_id = old_max_id;
            outcome
        };
        reuse_parts = Some(parts);
        outcome
    } else if !probed.is_empty() {
        let mut probe_document = fallback_doc.as_ref().expect("source document").clone();
        probe_document.max_id = probe_additions.max_id;
        probe_document.objects.extend(probe_additions.objects);
        for (id, stream, probe_resources, clear_rotate) in probe_replacements {
            if let Ok(page) = probe_document.get_dictionary_mut(id) {
                page.set("Contents", stream);
                if clear_rotate {
                    page.set("Rotate", 0i64);
                }
                page.set("Resources", probe_resources);
            }
        }
        probe_runs(probe_document, bytes.len(), &mut probed, &ids, &callouts)
    } else {
        None
    };
    let mut additions = Document::new();
    let mut replacements = Vec::new();
    let mut changed = BTreeSet::new();
    // Pages read to the end with nothing left unknown: filtered, or with
    // nothing to filter (white text that is visible where it is drawn). A
    // page whose only suspicious runs are invisible ones keeps its signal.
    let mut checked = BTreeSet::new();
    let mut captions_by_page = BTreeMap::<u32, Vec<&str>>::new();
    let mut quoted: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    {
        let source = reuse_parts
            .as_ref()
            .map(|p| &p.doc)
            .unwrap_or_else(|| fallback_doc.as_ref().expect("source document"));
        let confirmed = runs
            .as_ref()
            .map(|r| contrast::verify(source, bytes.len(), &probed, &ids, r, &mut reports))
            .unwrap_or_default();
        let muted = runs
            .as_ref()
            .and_then(|runs| muted_form_labels(source, bytes.len(), &probed, &ids, runs))
            .unwrap_or_default();
        // Second pass: the runs judged hidden become invisible (`Tr` 3 or 7, as
        // the reader leaves out), keeping every advance.
        // Form and content streams are always new objects. Stage these
        // separately, then patch the original graph once all readers are
        // finished. Do not clone every image and font for the second pass.
        additions.max_id = source.max_id;
        // A page that goes to OCR is not read from its text layer: its
        // invisible text (a rejected scan layer) is not quoted.
        let to_ocr: BTreeSet<u32> = pages
            .pages
            .iter()
            .filter(|page| page.needs_ocr)
            .map(|page| page.number as u32)
            .collect();
        // Precompute white-text background luminance in parallel across pages
        // not already cached in `background.pages`. Each worker opens its own
        // raster session and drops each 36 dpi page immediately after sampling.
        let mut precomputed_white: BTreeMap<(u32, usize), Option<f32>> = BTreeMap::new();
        if let Some(runs_map) = runs.as_ref()
            && crate::available_parallelism() > 1
        {
            let mut white_jobs = Vec::new();
            for (&number, page) in &probed {
                if !page.painted || background.pages.contains_key(&number) {
                    continue;
                }
                let id = ids[&number];
                let angle = super::geometry::rotation(source, id).unwrap_or(0);
                let frame = if angle == 0 {
                    super::geometry::frame(source, id)
                } else {
                    super::geometry::unrotated_frame(source, id)
                };
                let Some(frame) = frame else {
                    continue;
                };
                let Some(page_runs) = runs_map.get(&number) else {
                    continue;
                };
                let items: Vec<(usize, bool, &pdf_inspector::TextItem)> = page
                    .kinds
                    .iter()
                    .enumerate()
                    .filter_map(|(index, kind)| {
                        if *kind != "white text" {
                            return None;
                        }
                        let run = page_runs.get(&index)?;
                        Some((index, angle == 0 && page.captions.contains(&index), run))
                    })
                    .collect();
                if !items.is_empty() {
                    white_jobs.push((number, angle, frame, items));
                }
            }
            let workers = parallel_raster_workers(bytes.len(), white_jobs.len());
            if workers >= 2 {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let budget = lopdf::current_decompress_budget();
                let batches: Vec<_> = std::thread::scope(|scope| {
                    let jobs_ref = &white_jobs;
                    let next_ref = &next;
                    let handles: Vec<_> = (0..workers)
                        .map(|_| {
                            let budget = budget.clone();
                            scope.spawn(move || {
                                lopdf::with_current_decompress_budget(budget, || {
                                    let mut local_bg = super::Background::new(bytes);
                                    let mut local = Vec::new();
                                    loop {
                                        let idx = next_ref
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        let Some((number, angle, frame, items)) = jobs_ref.get(idx)
                                        else {
                                            break;
                                        };
                                        for &(run_idx, is_caption, run) in items {
                                            let under = if is_caption {
                                                caption_luminance(&mut local_bg, run, frame)
                                                    .or_else(|| {
                                                        local_bg.under_rotated(run, frame, *angle)
                                                    })
                                            } else {
                                                local_bg.under_rotated(run, frame, *angle)
                                            };
                                            local.push(((*number, run_idx), under));
                                        }
                                        local_bg.pages.remove(number);
                                    }
                                    local
                                })
                            })
                        })
                        .collect();
                    handles.into_iter().filter_map(|h| h.join().ok()).collect()
                });
                for batch in batches {
                    for (k, v) in batch {
                        precomputed_white.insert(k, v);
                    }
                }
            }
        }
        for (
            number,
            ProbedPage {
                captions,
                streams,
                mut resources,
                kinds,
                painted,
                check_ink,
                probe_bytes,
                ..
            },
        ) in probed
        {
            let id = ids[&number];
            let report = reports
                .get_mut(&number)
                .expect("every probed page has a report");
            let angle = super::geometry::rotation(source, id).unwrap_or(0);
            let frame = if angle == 0 {
                super::geometry::frame(source, id)
            } else {
                super::geometry::unrotated_frame(source, id)
            };
            let page_runs = runs.as_ref().and_then(|runs| runs.get(&number));
            let mut edits = BTreeMap::new();
            let mut texts = Vec::new();
            for (index, kind) in kinds.iter().enumerate() {
                let run = page_runs.and_then(|runs| runs.get(&index));
                let hides = match *kind {
                    contrast::INK => confirmed
                        .get(&number)
                        .is_some_and(|page| page.contains(&index)),
                    super::INVISIBLE_RENDERING => true,
                    "white text" if !painted => true,
                    "white text" => {
                        let under = if let Some(&cached) = precomputed_white.get(&(number, index)) {
                            cached
                        } else {
                            run.zip(frame.as_ref()).and_then(|(run, frame)| {
                                if angle == 0
                                    && captions.contains(&index)
                                    && let Some(mean) =
                                        caption_luminance(&mut background, run, frame)
                                {
                                    return Some(mean);
                                }
                                background.under_rotated(run, frame, angle)
                            })
                        };
                        match under {
                            Some(under) if under > super::Background::WHITE => true,
                            Some(under) => {
                                // Require a visible increase over the muted rendering,
                                // beyond one level of 8-bit quantisation.
                                if muted
                                    .get(&(number, index))
                                    .is_some_and(|without| under - without > 1.0 / 255.0)
                                {
                                    if captions.contains(&index) {
                                        // Rereading a tiny icon as a full line puts its
                                        // caption inside the prose. Supply its verified
                                        // label to the existing callout instead.
                                        if let Some(item) = run {
                                            captions_by_page
                                                .entry(number)
                                                .or_default()
                                                .push(&item.text);
                                        }
                                    } else {
                                        edits.insert(index, Edit::FormLabel);
                                    }
                                }
                                false
                            }
                            None if mode == Mode::Remove => true,
                            None => {
                                report.notes.insert(
                                    "white text whose background could not be checked was retained",
                                );
                                false
                            }
                        }
                    }
                    _ => true,
                };
                if hides {
                    edits.insert(index, Edit::Hide);
                    if *kind == super::INVISIBLE_RENDERING && to_ocr.contains(&number) {
                        continue;
                    }
                    if let Some(text) = run
                        .map(|run| run.text.trim())
                        .filter(|text| !text.is_empty())
                    {
                        texts.push(text.to_owned());
                    }
                }
            }
            // The filter visits each page once, in order.
            background.pages.remove(&number);
            // A complete probe (page + any invoked Form XObjects) with no
            // hidden runs and no notes has nothing to rewrite; `Pass::Filter`
            // with empty edits cannot alter any operator or add new notes.
            // Still charge the exact probed bytes so later pages see the same budget.
            if edits.is_empty()
                && report.notes.is_empty()
                && probe_bytes <= MAX_REWRITE_BYTES.saturating_sub(global_bytes)
            {
                global_bytes += probe_bytes;
                checked.insert(number);
                continue;
            }
            let outcome = Rewriter::new(
                source,
                &mut additions,
                &mut global_bytes,
                report,
                Pass::Filter(&edits),
            )
            .with_ink(check_ink)
            .content(
                streams.bytes(),
                None,
                &mut resources,
                GraphicsState::default(),
                &mut BTreeSet::new(),
                0,
            );
            match outcome {
                Ok((content, true)) => {
                    let content = content.encode().map_err(super::conversion)?;
                    let stream = additions
                        .try_add_object(Stream::new(Dictionary::new(), content))
                        .map_err(super::conversion)?;
                    if source.get_dictionary(id).is_ok() {
                        replacements.push((id, stream, resources));
                        changed.insert(number);
                        checked.insert(number);
                    }
                }
                Ok((_, false)) => {
                    if !kinds.contains(&super::INVISIBLE_RENDERING) {
                        checked.insert(number);
                    }
                }
                Err(why) => {
                    report.notes.insert(why);
                    report.filtered = 0;
                    texts.clear();
                }
            }
            if !texts.is_empty() {
                quoted.insert(number, texts);
            }
        }
    }
    if !changed.is_empty() {
        // A transparent or clipped run can win the font-size vote just as
        // easily as text painted in the same colour as the background.
        // Reconsider an inferred title only if a title page was rewritten.
        let recheck_title = changed
            .iter()
            .any(|n| (*n as usize) <= super::layout::TITLE_PAGES);
        let reread = if let (Some(mut parts), Some(reuse)) = (reuse_parts, reuse_data) {
            parts.doc.max_id = additions.max_id;
            parts.doc.objects.extend(additions.objects);
            for (id, stream, resources) in replacements {
                let page = parts
                    .doc
                    .get_dictionary_mut(id)
                    .map_err(super::conversion)?;
                page.set("Contents", stream);
                page.set("Resources", resources);
            }
            for &number in &changed {
                parts.evict_page(number);
            }
            if recheck_title {
                let mut buffer = BoundedBuffer {
                    bytes: Vec::new(),
                    limit: bytes.len().saturating_add(MAX_REWRITE_BYTES),
                };
                parts.doc.save_to(&mut buffer).ok().and_then(|_| {
                    let loaded = pdf_inspector::LoadedPdf::from_rewrite_parts(parts);
                    let mut preview = super::Background::new(&buffer.bytes);
                    super::extract_pages_inner(
                        &buffer.bytes,
                        max_pages,
                        Some(&mut preview),
                        Some(&changed),
                        trust,
                        Some(super::Pass2Preloaded { loaded, reuse }),
                    )
                    .ok()
                })
            } else {
                let loaded = pdf_inspector::LoadedPdf::from_rewrite_parts(parts);
                super::extract_pages_inner(
                    bytes,
                    max_pages,
                    None,
                    Some(&changed),
                    trust,
                    Some(super::Pass2Preloaded { loaded, reuse }),
                )
                .ok()
            }
        } else {
            let mut rewritten = fallback_doc.expect("source document");
            rewritten.max_id = additions.max_id;
            rewritten.objects.extend(additions.objects);
            for (id, stream, resources) in replacements {
                let page = rewritten
                    .get_dictionary_mut(id)
                    .map_err(super::conversion)?;
                page.set("Contents", stream);
                page.set("Resources", resources);
            }
            // The cap includes the original streams plus bounded additions. Stop
            // serialization before a malformed file can allocate an unbounded Vec.
            let mut buffer = BoundedBuffer {
                bytes: Vec::new(),
                limit: bytes.len().saturating_add(MAX_REWRITE_BYTES),
            };
            rewritten.save_to(&mut buffer).ok().and_then(|_| {
                let mut preview = recheck_title.then(|| super::Background::new(&buffer.bytes));
                super::extract_pages_inner(
                    &buffer.bytes,
                    max_pages,
                    preview.as_mut(),
                    Some(&changed),
                    trust,
                    None,
                )
                .ok()
            })
        };
        if let Some((mut reread, _)) = reread {
            if recheck_title {
                // Visible titles are selected from the first few pages.
                // An explicit Info title is preserved by the same pass.
                if let Some(title) = reread.document.metadata.remove("title") {
                    pages.document.metadata.insert("title".into(), title);
                } else {
                    pages.document.metadata.remove("title");
                }
            }
            let mut by_page: BTreeMap<_, _> = reread
                .pages
                .drain(..)
                .map(|page| (page.number as u32, page))
                .collect();
            for page in &mut pages.pages {
                let number = page.number as u32;
                if !changed.contains(&number) {
                    continue;
                }
                if let Some(mut body) = by_page.remove(&number) {
                    // A forced Tr3 mask must never become newly trusted OCR.
                    if body.ocr_layer.is_some() {
                        body.markdown.clear();
                        body.needs_ocr = true;
                        body.ocr_reason =
                            Some("filtered hidden text is not an accepted OCR layer".into());
                    }
                    if let Some(targets) = reread.anchors.remove(&number) {
                        pages.anchors.insert(number, targets);
                    } else {
                        pages.anchors.remove(&number);
                    }
                    page.markdown = body.markdown;
                    page.needs_ocr = body.needs_ocr;
                    page.ocr_reason = body.ocr_reason;
                    page.omitted_text = body.omitted_text;
                    page.layer_failure = body.layer_failure;
                    page.layer_kept = body.layer_kept;
                } else {
                    let report = reports.get_mut(&number).unwrap();
                    report.filtered = 0;
                    report.notes.insert(
                        "the filtered page could not be read; original reader output retained",
                    );
                    quoted.remove(&number);
                }
            }
            // Merge anchors placed on unchanged destination pages by links from
            // newly layout-eligible rewritten pages without disturbing Pass-1 slugs.
            if !reread.anchors.is_empty() {
                let mut existing: std::collections::HashMap<String, (u32, String)> = pages
                    .anchors
                    .iter()
                    .flat_map(|(&page_num, list)| {
                        list.iter()
                            .map(move |a| (a.slug.clone(), (page_num, a.line_text.clone())))
                    })
                    .collect();
                let mut renames: Vec<(String, String)> = Vec::new();
                for (number, targets) in reread.anchors {
                    if changed.contains(&number) {
                        continue;
                    }
                    let dest = pages.anchors.entry(number).or_default();
                    for mut target in targets {
                        if let Some((prev_page, prev_line)) = existing.get(&target.slug) {
                            if *prev_page == number && *prev_line == target.line_text {
                                continue;
                            }
                            let old = target.slug.clone();
                            let mut suffix = 2u32;
                            let mut fresh = format!("{old}-r{suffix}");
                            while existing.contains_key(&fresh) {
                                suffix += 1;
                                fresh = format!("{old}-r{suffix}");
                            }
                            target.slug = fresh.clone();
                            renames.push((old, fresh));
                        }
                        existing.insert(target.slug.clone(), (number, target.line_text.clone()));
                        dest.push(target);
                    }
                }
                if !renames.is_empty() {
                    for page in &mut pages.pages {
                        if changed.contains(&(page.number as u32)) {
                            for (old, fresh) in &renames {
                                let from = format!("](#pdf-{old})");
                                if page.markdown.contains(&from) {
                                    let to = format!("](#pdf-{fresh})");
                                    page.markdown = page.markdown.replace(&from, &to);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for number in &changed {
                let report = reports.get_mut(number).unwrap();
                report.filtered = 0;
                report.notes.insert("the filtered document could not be read within its bound; original reader output retained");
                quoted.remove(number);
            }
        }
    }
    // A page filtered completely needs no "filtering is not established"
    // signal warning: the notice below says what was left out.
    let complete: BTreeSet<u32> = checked
        .into_iter()
        .filter(|number| reports[number].notes.is_empty())
        .collect();
    for page in &mut pages.pages {
        if complete.contains(&(page.number as u32)) {
            page.visibility_suspect = false;
            if !page.needs_ocr
                && page.ocr_layer.is_none()
                && let Some(labels) = captions_by_page.get(&(page.number as u32))
            {
                caption_callouts(&mut page.markdown, labels);
            }
        }
    }
    remove_warnings(pages, |warning| {
        complete.iter().any(|number| {
            warning.starts_with(&format!("PDF page {number}: contains "))
                && warning.contains("complete hidden-text filtering is not established")
        })
    });
    if !quoted.is_empty() {
        let spans: Vec<&str> = quoted.values().flatten().map(String::as_str).collect();
        let mut excerpt = spans.join("; ");
        if excerpt.chars().count() > EXCERPT_CHARS {
            excerpt = excerpt.chars().take(EXCERPT_CHARS).collect::<String>() + "...";
        }
        let numbers: Vec<usize> = quoted.keys().map(|&number| number as usize).collect();
        pages.document.warnings.push(format!(
            "PDF hidden text: {} span(s) on page(s) {} left out of the Markdown (possible prompt injection; excerpt: {excerpt:?}).",
            spans.len(),
            crate::formats::page_ranges(&numbers),
        ));
    }
    for (number, report) in reports {
        if mode == Mode::Remove && report.filtered > 0 {
            pages.document.warnings.push(format!("PDF page {number}: pdf_sanitize=remove filtered {} suspicious text show operator(s) from the extracted body; the original PDF and assets are unchanged. This is bounded output filtering, not a complete PDF security sanitizer.", report.filtered));
        }
        if !report.notes.is_empty() {
            let advice = if mode == Mode::Warn
                && report
                    .notes
                    .contains("white text whose background could not be checked was retained")
            {
                " Set security.pdf_sanitize to remove to leave such text out."
            } else {
                ""
            };
            pages.document.warnings.push(format!("PDF page {number}: pdf_sanitize={name} was not complete ({}); some text may remain. The original PDF and assets are unchanged.{advice}", report.notes.into_iter().collect::<Vec<_>>().join("; ")));
        }
    }
    Ok(())
}

/// The longest excerpt of hidden text a notice quotes, as in Python.
const EXCERPT_CHARS: usize = 80;

/// Drops the document warnings `drop` names, keeping each page's place
/// among the remaining ones.
fn remove_warnings(pages: &mut PdfPages, drop: impl Fn(&str) -> bool) {
    let removed: Vec<_> = pages
        .document
        .warnings
        .iter()
        .enumerate()
        .filter_map(|(i, w)| drop(w).then_some(i))
        .collect();
    if removed.is_empty() {
        return;
    }
    for page in &mut pages.pages {
        page.warning_index -= removed.iter().filter(|&&i| i < page.warning_index).count();
    }
    pages.document.warnings.retain(|w| !drop(w));
}

/// The colour the probe paints suspicious run `index` with: its number plus
/// one in the three 8-bit channels, never black (the colour of every other
/// run).
fn probe_color(index: usize) -> Option<[u8; 3]> {
    let value = u32::try_from(index).ok()?.checked_add(1)?;
    (value < 1 << 24).then_some([(value >> 16) as u8, (value >> 8) as u8, value as u8])
}

struct ProbedPage {
    check_ink: bool,
    panels: contrast::Panels,
    inks: Vec<(usize, [u8; 3])>,
    streams: pdf_inspector::PageContent,
    resources: Dictionary,
    kinds: Vec<&'static str>,
    painted: bool,
    probe_bytes: usize,
    form_labels: Vec<usize>,
    captions: BTreeSet<usize>,
}

/// Maximum aggregate document-copy bytes allowed across parallel raster
/// worker sessions (both CoreGraphics `CFData::new` and portable `hayro` copy
/// the backing PDF bytes when opening a session).
const MAX_PARALLEL_RASTER_DOC_BYTES: usize = 32 * 1024 * 1024;

/// Bounded worker count for parallel 36 dpi page rendering, derived from the
/// actual snapshot length so large PDFs (up to 500 MiB) fall back to serial
/// rendering instead of multiplying whole-document allocations.
pub(super) fn parallel_raster_workers(doc_bytes: usize, jobs: usize) -> usize {
    if jobs < 2 || doc_bytes == 0 || doc_bytes > MAX_PARALLEL_RASTER_DOC_BYTES / 2 {
        return 1;
    }
    let mem_cap = (MAX_PARALLEL_RASTER_DOC_BYTES / doc_bytes).clamp(1, 6);
    crate::available_parallelism().min(mem_cap).min(jobs)
}

/// Sample a small, isolated caption on the same grid in both
/// renderings. If the mapping is uncertain, retain the page check.
fn caption_luminance(
    background: &mut super::Background<'_>,
    item: &pdf_inspector::TextItem,
    frame: &super::geometry::Frame,
) -> Option<f32> {
    if !item.width.is_finite()
        || !item.height.is_finite()
        || item.width > 256.
        || item.height > 64.
        || item.width <= 0.
        || item.height <= 0.
    {
        return None;
    }
    let bytes = background.bytes;
    let session = background
        .session
        .get_or_insert_with(|| crate::pdf_raster::PdfRasterSession::open(bytes).ok())
        .as_ref()?;
    let n = item.page as usize;
    let (width, height) = session.page_size(n).ok()?;
    if (width as f32 - frame.width).abs() >= 1. || (height as f32 - frame.height).abs() >= 1. {
        return None;
    }
    let region = [
        item.x,
        frame.height - item.y - item.height,
        item.x + item.width,
        frame.height - item.y,
    ];
    let rgb = session
        .render_region(n, super::Background::DPI, region.map(f64::from))
        .ok()?;
    let sum = rgb
        .pixels()
        .map(|pixel| super::luminance(pixel.0))
        .sum::<f32>();
    Some(sum / (rgb.width() * rgb.height()) as f32)
}

/// Compare whole lines with their own ink removed. Only vertically
/// disjoint labels share a view, so one cannot account for another's
/// contrast. Grid lines and opaque objects are unchanged in both views.
fn muted_form_labels(
    source: &Document,
    input_bytes: usize,
    probed: &BTreeMap<u32, ProbedPage>,
    ids: &BTreeMap<u32, ObjectId>,
    runs: &ProbeRuns,
) -> Option<BTreeMap<(u32, usize), f32>> {
    let mut views = BTreeMap::new();
    let mut labels = Vec::new();
    let mut draft = None;
    let mut rewritten = 0;
    let mut remaining = MAX_REWRITE_BYTES;
    for (&number, page) in probed {
        if !page.painted || page.form_labels.is_empty() {
            continue;
        }
        let id = ids[&number];
        let Some(frame) = super::geometry::unrotated_frame(source, id) else {
            continue;
        };
        // Bound both the copies of the source page and their 36 dpi RGB
        // renders. Where the check cannot run, retain the reader's omission.
        let scale = super::Background::DPI / 72.;
        let width = (f64::from(frame.width) * scale).ceil() as usize;
        let height = (f64::from(frame.height) * scale).ceil() as usize;
        let cost = input_bytes.saturating_add(width.saturating_mul(height).saturating_mul(3));
        if cost > remaining {
            continue;
        }
        remaining -= cost;
        let draft = draft.get_or_insert_with(|| source.clone());
        let mut resources = page.resources.clone();
        let mut report = Report::default();
        let edits = page
            .form_labels
            .iter()
            .map(|&i| (i, Edit::Hide))
            .collect::<BTreeMap<_, _>>();
        let Ok((content, changed)) = Rewriter::new(
            source,
            draft,
            &mut rewritten,
            &mut report,
            Pass::Filter(&edits),
        )
        .with_ink(page.check_ink)
        .content(
            page.streams.bytes(),
            None,
            &mut resources,
            GraphicsState::default(),
            &mut BTreeSet::new(),
            0,
        ) else {
            continue;
        };
        if !changed || report.filtered != edits.len() || !report.notes.is_empty() {
            continue;
        }
        let Ok(encoded) = content.encode() else {
            continue;
        };
        let Ok(stream) = draft.try_add_object(Stream::new(Dictionary::new(), encoded)) else {
            continue;
        };
        let Ok(view) = draft.get_dictionary_mut(id) else {
            continue;
        };
        view.set("Rotate", 0i64);
        view.set("Contents", stream);
        view.set("Resources", resources);
        let Some(slot) = u32::try_from(views.len())
            .ok()
            .and_then(|n| n.checked_add(1))
        else {
            continue;
        };
        views.insert(slot, id);
        labels.push((number, slot, frame));
    }
    if views.is_empty() {
        return None;
    }
    let bytes = probe_bytes(draft?, input_bytes, &views)?;
    let mut means = BTreeMap::new();
    if labels.len() >= 2 && crate::available_parallelism() > 1 {
        let jobs: Vec<_> = labels
            .into_iter()
            .filter_map(|(number, slot, frame)| {
                let unrotated = super::geometry::rotation(source, ids[&number]).unwrap_or(0) == 0;
                let items: Vec<(usize, bool, pdf_inspector::TextItem)> = probed[&number]
                    .form_labels
                    .iter()
                    .filter_map(|&index| {
                        let mut item = runs.get(&number)?.get(&index)?.clone();
                        item.page = slot;
                        let is_caption = unrotated && probed[&number].captions.contains(&index);
                        Some((index, is_caption, item))
                    })
                    .collect();
                (!items.is_empty()).then_some((number, slot, frame, items))
            })
            .collect();
        let workers = parallel_raster_workers(bytes.len(), jobs.len());
        if workers >= 2 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let budget = lopdf::current_decompress_budget();
            let bytes_slice = bytes.as_slice();
            let batches: Vec<Vec<((u32, usize), f32)>> = std::thread::scope(|scope| {
                let jobs_ref = &jobs;
                let next_ref = &next;
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        let budget = budget.clone();
                        scope.spawn(move || {
                            lopdf::with_current_decompress_budget(budget, || {
                                let mut background = super::Background::new(bytes_slice);
                                let mut local = Vec::new();
                                loop {
                                    let idx =
                                        next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some((number, slot, frame, items)) = jobs_ref.get(idx)
                                    else {
                                        break;
                                    };
                                    for (index, is_caption, item) in items {
                                        let value = if *is_caption {
                                            caption_luminance(&mut background, item, frame)
                                        } else {
                                            None
                                        };
                                        if let Some(mean) =
                                            value.or_else(|| background.under(item, frame))
                                        {
                                            local.push(((*number, *index), mean));
                                        }
                                    }
                                    background.pages.remove(slot);
                                }
                                local
                            })
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for batch in batches {
                for (k, v) in batch {
                    means.insert(k, v);
                }
            }
            return Some(means);
        }
        let mut background = super::Background::new(&bytes);
        for (number, slot, frame, items) in jobs {
            for (index, is_caption, item) in items {
                let value = if is_caption {
                    caption_luminance(&mut background, &item, &frame)
                } else {
                    None
                };
                if let Some(mean) = value.or_else(|| background.under(&item, &frame)) {
                    means.insert((number, index), mean);
                }
            }
            background.pages.remove(&slot);
        }
        return Some(means);
    }
    let mut background = super::Background::new(&bytes);
    for (number, slot, frame) in labels {
        for &index in &probed[&number].form_labels {
            let Some(mut item) = runs.get(&number).and_then(|page| page.get(&index)).cloned()
            else {
                continue;
            };
            item.page = slot;
            let value = if probed[&number].captions.contains(&index)
                && super::geometry::rotation(source, ids[&number]).unwrap_or(0) == 0
            {
                caption_luminance(&mut background, &item, &frame)
            } else {
                None
            };
            if let Some(mean) = value.or_else(|| background.under(&item, &frame)) {
                means.insert((number, index), mean);
            }
        }
        background.pages.remove(&slot);
    }
    Some(means)
}

type ProbeRuns = BTreeMap<u32, BTreeMap<usize, pdf_inspector::TextItem>>;

fn probe_bytes(
    mut probe: Document,
    input_bytes: usize,
    ids: &BTreeMap<u32, ObjectId>,
) -> Option<Vec<u8>> {
    let root = probe
        .catalog()
        .ok()?
        .get(b"Pages")
        .ok()?
        .as_reference()
        .ok()?;
    for &id in ids.values() {
        // What the page inherits from the nodes it leaves behind.
        let mut inherited = Vec::new();
        let mut node = probe
            .get_dictionary(id)
            .ok()?
            .get(b"Parent")
            .and_then(Object::as_reference)
            .ok();
        let mut seen = BTreeSet::new();
        while let Some(parent) = node.filter(|parent| seen.insert(*parent) && seen.len() <= 64) {
            let Ok(dictionary) = probe.get_dictionary(parent) else {
                break;
            };
            for key in [b"MediaBox".as_slice(), b"CropBox", b"Rotate"] {
                if let Ok(value) = dictionary.get(key) {
                    inherited.push((key.to_vec(), value.clone()));
                }
            }
            node = dictionary
                .get(b"Parent")
                .and_then(Object::as_reference)
                .ok();
        }
        let page = probe.get_dictionary_mut(id).ok()?;
        for (key, value) in inherited {
            if !page.has(&key) {
                page.set(key, value);
            }
        }
        page.set("Parent", root);
    }
    let pages = probe.get_dictionary_mut(root).ok()?;
    pages.set(
        "Kids",
        ids.values()
            .map(|&id| Object::Reference(id))
            .collect::<Vec<_>>(),
    );
    pages.set("Count", ids.len() as i64);
    pages.remove(b"Parent");
    // These private copies are used for painted marks and glyph
    // coordinates only. Navigation and structure references may
    // otherwise retain every unselected page of a tagged book.
    let names = probe
        .get_dict_in_dict(probe.catalog().ok()?, b"Names")
        .ok()
        .filter(|n| n.has(b"Dests"))
        .cloned();
    let catalog = probe.catalog_mut().ok()?;
    for key in [
        b"Outlines".as_slice(),
        b"Dests",
        b"StructTreeRoot",
        b"OpenAction",
        b"PageLabels",
        b"Threads",
    ] {
        catalog.remove(key);
    }
    if let Some(mut names) = names {
        names.remove(b"Dests");
        catalog.set("Names", names);
    }
    probe.prune_objects();
    let mut buffer = BoundedBuffer {
        bytes: Vec::new(),
        limit: input_bytes.saturating_add(MAX_REWRITE_BYTES),
    };
    probe.save_to(&mut buffer).ok()?;
    Some(buffer.bytes)
}

/// Each probed page's suspicious runs as the positioned reader reads them,
/// by their index: the first item painted in a run's colour. A run merged
/// into another item has no entry. `None` when the probe cannot be read.
// Unlike the source PDF, each rewritten probe page has exactly one
// short, uncompressed stream. Walk these pages in parallel into the same
// bounded, page-ordered cache that serves the ordinary reader.
fn prepare_probe(
    loaded: &pdf_inspector::LoadedPdf,
    selected: Option<&BTreeMap<u32, ObjectId>>,
) -> Result<()> {
    let Some(doc) = loaded.as_loaded_by_lopdf() else {
        return Ok(());
    };
    let all_pages;
    let pages: &BTreeMap<u32, ObjectId> = match selected {
        Some(selected) => selected,
        None => {
            all_pages = doc.get_pages();
            &all_pages
        }
    };
    let workers = crate::available_parallelism()
        .min(4)
        .min(pages.len().div_ceil(2));
    if workers < 2 || pages.len() > 128 {
        return Ok(());
    }
    let mut total = 0usize;
    for id in pages.values() {
        let Ok(page) = doc.get_dictionary(*id) else {
            return Ok(());
        };
        let Ok(stream) = page
            .get(b"Contents")
            .and_then(Object::as_reference)
            .and_then(|id| doc.get_object(id))
            .and_then(Object::as_stream)
        else {
            return Ok(());
        };
        total = total.saturating_add(stream.content.len());
        if stream.dict.has(b"Filter")
            || stream.content.len() > 1024 * 1024
            || total > 16 * 1024 * 1024
        {
            return Ok(());
        }
    }
    if total < 64 * 1024 {
        return Ok(());
    }
    super::prepare_in_order(
        pages,
        workers,
        2,
        || {
            let mut reader = loaded.page_run_reader();
            move |number, id| {
                let content = pdf_inspector::PageContent::read(doc, id, MAX_STREAM_BYTES).ok()?;
                let ops = Content::decode(content.bytes()).ok()?;
                reader.read(number, id, &content, &ops)
            }
        },
        |runs| {
            if let Some(runs) = runs {
                loaded.keep_prepared_runs(runs);
            }
            Ok(())
        },
    )
}

const CALLOUT: &str = "> **!** *";

/// A sign and a caption are one icon. Require a single unambiguous
/// label for all callouts on this page. Never generate label text.
fn caption_callouts(md: &mut String, labels: &[&str]) {
    let Some(&first) = labels.first() else { return };
    if !(3..=14).contains(&first.len())
        || !first.bytes().all(|b| b.is_ascii_uppercase())
        || labels.iter().any(|l| *l != first)
        || md.lines().filter(|l| l.starts_with(CALLOUT)).count() != labels.len()
    {
        return;
    }
    let mut out = String::with_capacity(md.len());
    for line in md.split_inclusive('\n') {
        if let Some(tail) = line.strip_prefix(CALLOUT) {
            out.push_str("> **! ");
            out.push_str(first);
            out.push_str("** *");
            out.push_str(tail);
        } else {
            out.push_str(line);
        }
    }
    *md = out;
}

/// Read probe runs directly from an in-memory [`pdf_inspector::LoadedPdf`]
/// (reusing Pass-1 font maps without cloning, pruning, serializing, or
/// re-parsing the PDF).
fn probe_runs_loaded(
    loaded: &pdf_inspector::LoadedPdf,
    probed: &mut BTreeMap<u32, ProbedPage>,
    ids: &BTreeMap<u32, ObjectId>,
    callouts: &BTreeMap<u32, usize>,
) -> Option<ProbeRuns> {
    if probed.is_empty() {
        return None;
    }
    let selected: std::collections::HashSet<u32> = ids.keys().copied().collect();
    prepare_probe(loaded, Some(ids)).ok()?;
    let (items, rotations) = loaded
        .text_with_positions_and_rotations(Some(&selected), pdf_inspector::PositionOptions::new())
        .ok()?;
    collect_probe_runs(items, rotations, None, probed, callouts)
}

/// Only the probed pages are written and read: the probe document's page
/// tree holds just them, so a long document is not read twice for a page.
fn probe_runs(
    probe: Document,
    input_bytes: usize,
    probed: &mut BTreeMap<u32, ProbedPage>,
    ids: &BTreeMap<u32, ObjectId>,
    callouts: &BTreeMap<u32, usize>,
) -> Option<ProbeRuns> {
    if probed.is_empty() {
        return None;
    }
    let original: Vec<u32> = ids.keys().copied().collect();
    let bytes = probe_bytes(probe, input_bytes, ids)?;
    let loaded = pdf_inspector::LoadedPdf::load_mem(&bytes).ok()?;
    prepare_probe(&loaded, None).ok()?;
    let (items, rotations) = loaded
        .text_with_positions_and_rotations(None, pdf_inspector::PositionOptions::new())
        .ok()?;
    collect_probe_runs(items, rotations, Some(&original), probed, callouts)
}

fn collect_probe_runs(
    items: Vec<pdf_inspector::TextItem>,
    rotations: std::collections::HashMap<u32, pdf_inspector::PageRotation>,
    original: Option<&[u32]>,
    probed: &mut BTreeMap<u32, ProbedPage>,
    callouts: &BTreeMap<u32, usize>,
) -> Option<ProbeRuns> {
    let mut runs = ProbeRuns::new();
    let mut rows = BTreeMap::<u32, Vec<_>>::new();
    let mut icons = BTreeMap::<u32, Vec<(f32, f32, f32)>>::new();
    for mut item in items {
        if rotations.contains_key(&item.page) {
            continue;
        }
        let number = match original {
            Some(original) => {
                let Some(&n) = original.get((item.page as usize).wrapping_sub(1)) else {
                    continue;
                };
                n
            }
            None => item.page,
        };
        let Some(page) = probed.get(&number) else {
            continue;
        };
        let index = item.fill_color.and_then(|[r, g, b]| {
            let value = (usize::from(r) << 16) | (usize::from(g) << 8) | usize::from(b);
            value.checked_sub(1).filter(|&i| i < page.kinds.len())
        });
        if !page.form_labels.is_empty() && item.font_size > 0. && !item.text.trim().is_empty() {
            if item.text.trim() == "!"
                && item.is_bold
                && item.font_size >= 10.0
                && callouts.contains_key(&number)
            {
                let found = icons.entry(number).or_default();
                if found.len() < 33 {
                    found.push((item.x + item.width * 0.5, item.y, item.font_size));
                }
            }
            rows.entry(number).or_default().push((
                item.y,
                item.y + item.height,
                item.font_size,
                index,
                item.x,
                item.x + item.width,
            ));
        }
        if let Some(index) = index {
            item.page = number;
            runs.entry(number).or_default().entry(index).or_insert(item);
        }
    }
    for (number, page) in probed {
        if page.form_labels.is_empty() {
            continue;
        }
        // A merged run only carries its first operator's colour. If
        // any Form label lacks its own position we cannot safely unmask
        // its neighbours: doing so could restore just the first letter.
        if !runs
            .get(number)
            .is_some_and(|positions| page.form_labels.iter().all(|i| positions.contains_key(i)))
        {
            page.form_labels.clear();
            continue;
        }
        let Some(lines) = rows.get_mut(number) else {
            page.form_labels.clear();
            continue;
        };
        // Small icon captions and diagram nodes are not body paragraphs.
        // A candidate must be at least as large as a typical text run
        // and occupy a line on its own. Compare in rendered pixel rows.
        let mut sizes: Vec<_> = lines.iter().map(|row| row.2).collect();
        let mid = sizes.len() / 2;
        let typical = *sizes.select_nth_unstable_by(mid, f32::total_cmp).1;
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        let gap = (72. / super::Background::DPI) as f32;
        let mut previous = f32::NEG_INFINITY;
        let mut alone = BTreeSet::new();
        for (i, &(start, end, size, index, left, right)) in lines.iter().enumerate() {
            let stop = end + gap;
            if let Some(index) = index
                && size >= typical
                && ((start >= previous && lines.get(i + 1).is_none_or(|next| next.0 >= stop))
                // A filled panel may contain a visible label beside
                // same-coloured text. Only consider spatially isolated
                // labels, never adjacent letters of one word.
                || (page.check_ink && lines.len()<=256 && lines.iter().enumerate().all(|(j,other)| {
                        j==i || other.0>=stop || other.1+gap<=start ||
                        other.4>right+size || other.5+size<left
                    })))
                && runs[number][&index]
                    .text
                    .chars()
                    .filter(|ch| ch.is_alphabetic())
                    .nth(1)
                    .is_some()
            {
                alone.insert(index);
            }
            // The caption below a warning sign may be smaller than
            // body text. Require the word to be centered, isolated
            // and already part of the Form. The contrast check still
            // has to show that removing the word changes the pixels.
            if let Some(index) = index
                && let Some(marks) = icons.get(number)
                && callouts[number] == marks.len()
                && lines.len() <= 2048
            {
                let run = &runs[number][&index];
                if run.is_bold
                    && size >= 4.
                    && size < typical
                    && (3..=14).contains(&run.text.len())
                    && run.text.bytes().all(|b| b.is_ascii_uppercase())
                    && marks.iter().any(|&(x, y, h)| {
                        (x - (left + right) * 0.5).abs() < size * 0.5
                            && (size..=size * 2.).contains(&(y - start))
                            && h >= size * 2.
                    })
                    && lines.iter().enumerate().all(|(j, other)| {
                        j == i
                            || other.0 >= end
                            || other.1 <= start
                            || other.4 > right + gap
                            || other.5 + gap < left
                    })
                {
                    alone.insert(index);
                    page.captions.insert(index);
                }
            }
            previous = previous.max(stop);
        }
        page.form_labels.retain(|index| alone.contains(index));
    }
    Some(runs)
}

#[derive(Default)]
struct Report {
    filtered: usize,
    notes: BTreeSet<&'static str>,
}

/// The nearest complete Resources entry wins. A page-local dictionary never
/// borrows missing categories/names from an older ancestor.
pub(super) fn page_resources(
    pdf: &Document,
    id: ObjectId,
) -> std::result::Result<Option<&Dictionary>, &'static str> {
    let mut id = id;
    let mut seen = BTreeSet::new();
    for _ in 0..64 {
        if !seen.insert(id) {
            return Err("a cycle was found in the page Parent chain");
        }
        let node = pdf
            .get_dictionary(id)
            .map_err(|_| "a page Parent is not a dictionary")?;
        if let Ok(resource) = node.get(b"Resources") {
            return super::resolved(pdf, resource)
                .ok()
                .and_then(|v| v.as_dict().ok())
                .map(Some)
                .ok_or("the nearest Resources entry is invalid");
        }
        match node.get(b"Parent") {
            Ok(parent) => {
                id = parent
                    .as_reference()
                    .map_err(|_| "a page Parent reference is invalid")?
            }
            Err(_) => return Ok(None),
        }
    }
    Err("the page Parent chain exceeds its inspection limit")
}

/// A direct inherited Resources dictionary is valid PDF. The pinned resource
/// helper reads only referenced ancestors. Materialize just these entries at
/// their pages before extraction; image streams and the input remain unchanged.
pub(super) fn normalize_inherited_resources(
    pdf: &Document,
    input_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    let mut normalized = None;
    for (_, page_id) in pdf.get_pages() {
        let Ok(page) = pdf.get_dictionary(page_id) else {
            continue;
        };
        if page.has(b"Resources") {
            continue;
        }
        let mut ancestor = page.get(b"Parent").ok().and_then(|v| v.as_reference().ok());
        let mut seen = BTreeSet::new();
        for _ in 0..64 {
            let Some(id) = ancestor else {
                break;
            };
            if !seen.insert(id) {
                break;
            }
            let Ok(node) = pdf.get_dictionary(id) else {
                break;
            };
            if let Ok(resource) = node.get(b"Resources") {
                if let Ok(resource) = resource.as_dict() {
                    let copy = normalized.get_or_insert_with(|| pdf.clone());
                    if let Ok(page) = copy.get_dictionary_mut(page_id) {
                        page.set("Resources", resource.clone());
                    }
                }
                break;
            }
            ancestor = node.get(b"Parent").ok().and_then(|v| v.as_reference().ok());
        }
    }
    let Some(mut normalized) = normalized else {
        return Ok(None);
    };
    let mut buffer = BoundedBuffer {
        bytes: Vec::new(),
        limit: input_bytes.saturating_add(MAX_REWRITE_BYTES),
    };
    normalized.save_to(&mut buffer).map_err(super::conversion)?;
    Ok(Some(buffer.bytes))
}

/// Whiteness alone proves nothing on a page with a painted background.
/// Abstain for any path/image/shading/pattern paint, including Forms. This is
/// intentionally conservative rather than approximating coverage rectangles.
fn has_background(pdf: &Document, resources: &Dictionary, page: &super::PageContent) -> bool {
    // Page inspection has already checked the root stream and operation
    // bounds. Charge those bytes before resolving any nested forms.
    Background {
        pdf,
        bytes: page.streams.bytes().len(),
        streams: 1,
    }
    .painted(&page.operations, &[resources], &mut BTreeSet::new(), 0)
}

struct Background<'a> {
    pdf: &'a Document,
    bytes: usize,
    streams: usize,
}
impl Background<'_> {
    fn content(
        &mut self,
        bytes: &[u8],
        resources: &[&Dictionary],
        seen: &mut BTreeSet<ObjectId>,
        depth: usize,
    ) -> bool {
        if depth > 32
            || self.streams >= 256
            || bytes.len() > MAX_STREAM_BYTES.saturating_sub(self.bytes)
        {
            return true;
        }
        self.streams += 1;
        self.bytes += bytes.len();
        let Ok(content) = Content::decode(bytes) else {
            return true;
        };
        self.painted(&content, resources, seen, depth)
    }

    fn painted(
        &mut self,
        content: &Content,
        resources: &[&Dictionary],
        seen: &mut BTreeSet<ObjectId>,
        depth: usize,
    ) -> bool {
        if content.operations.len() > MAX_CONTENT_OPERATIONS {
            return true;
        }
        for op in &content.operations {
            if matches!(
                op.operator.as_str(),
                "S" | "s"
                    | "f"
                    | "f*"
                    | "F"
                    | "B"
                    | "B*"
                    | "b"
                    | "b*"
                    | "sh"
                    | "BI"
                    | "ID"
                    | "scn"
                    | "SCN"
            ) {
                return true;
            }
            if op.operator != "Do" {
                continue;
            }
            let object = op
                .operands
                .first()
                .and_then(|v| v.as_name().ok())
                .and_then(|name| named_resource(self.pdf, resources, b"XObject", name));
            let Some(id) = object.and_then(|v| v.as_reference().ok()) else {
                return true;
            };
            let Ok(stream) = self.pdf.get_object(id).and_then(Object::as_stream) else {
                return true;
            };
            if stream.dict.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Form")
                || !seen.insert(id)
            {
                return true;
            }
            let local;
            let form_resources = if stream.dict.has(b"Resources") {
                let Ok(resource) = self.pdf.get_dict_in_dict(&stream.dict, b"Resources") else {
                    return true;
                };
                local = vec![resource];
                local.as_slice()
            } else {
                resources
            };
            let painted = match decoded(stream) {
                Ok(bytes) => self.content(&bytes, form_resources, seen, depth + 1),
                Err(_) => true,
            };
            seen.remove(&id);
            if painted {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
enum Edit {
    Contrast(bool),
    Hide,
    FormLabel,
}

/// What a [`Rewriter`] pass does with the page's show operators.
#[derive(Clone, Copy)]
enum Pass<'a> {
    /// Paints each suspicious run in its [`probe_color`] (visible, so the
    /// positioned reader reads it) and every other run black.
    Probe,
    /// Apply the visibility decisions for individual show operators.
    Filter(&'a BTreeMap<usize, Edit>),
}

struct Rewriter<'a> {
    isolate: bool,
    check_ink: bool,
    inks: Vec<(usize, [u8; 3])>,
    source: &'a Document,
    output: &'a mut Document,
    global_bytes: &'a mut usize,
    bytes: usize,
    streams: usize,
    serial: usize,
    report: &'a mut Report,
    pass: Pass<'a>,
    /// Why each suspicious run met so far is suspicious, by its index in
    /// content order (Forms walked per invocation), the same in both passes.
    kinds: Vec<&'static str>,
    form_labels: Vec<usize>,
}

impl<'a> Rewriter<'a> {
    fn isolate_glyphs(mut self, enabled: bool) -> Self {
        self.isolate = enabled;
        self
    }
    fn with_ink(mut self, enabled: bool) -> Self {
        self.check_ink = enabled;
        self
    }

    fn new(
        source: &'a Document,
        output: &'a mut Document,
        global_bytes: &'a mut usize,
        report: &'a mut Report,
        pass: Pass<'a>,
    ) -> Self {
        Self {
            source,
            output,
            global_bytes,
            bytes: 0,
            streams: 0,
            serial: 0,
            report,
            pass,
            isolate: false,
            check_ink: false,
            inks: vec![],
            kinds: Vec::new(),
            form_labels: Vec::new(),
        }
    }

    fn content(
        &mut self,
        bytes: &[u8],
        inspected: Option<Content>,
        resources: &mut Dictionary,
        mut state: GraphicsState,
        seen: &mut BTreeSet<ObjectId>,
        depth: usize,
    ) -> std::result::Result<(Content, bool), &'static str> {
        if depth > 32
            || self.streams >= 256
            || bytes.len() > MAX_STREAM_BYTES.saturating_sub(self.bytes)
            || bytes.len() > MAX_REWRITE_BYTES.saturating_sub(*self.global_bytes)
        {
            return Err("operator filtering exceeded its stream, nesting or byte budget");
        }
        self.streams += 1;
        self.bytes += bytes.len();
        *self.global_bytes += bytes.len();
        let content = match inspected {
            Some(content) => content,
            None => Content::decode(bytes).map_err(|_| "content operators could not be decoded")?,
        };
        if content.operations.len() > MAX_CONTENT_OPERATIONS {
            return Err("operator filtering exceeded its operation budget");
        }
        let mut operations = Vec::with_capacity(content.operations.len());
        let mut states = Vec::new();
        let mut changed = false;
        for mut op in content.operations {
            if self.isolate
                && matches!(
                    op.operator.as_str(),
                    "f" | "F" | "f*" | "B" | "B*" | "b" | "b*"
                )
            {
                operations.push(Operation::new("n", vec![]));
                changed = true;
                continue;
            }
            match op.operator.as_str() {
                "q" => {
                    if states.len() >= 1024 {
                        return Err("graphics-state nesting exceeded its limit");
                    }
                    states.push(state);
                }
                "Q" => {
                    if let Some(saved) = states.pop() {
                        state = saved;
                    } else {
                        self.report
                            .notes
                            .insert("an unmatched graphics-state restore was encountered");
                    }
                }
                "Tj" | "TJ" | "'" | "\"" => {
                    if let Some(unknown) = state.unknown() {
                        self.report.notes.insert(unknown);
                    }
                    let reason = state.suspicious().or_else(|| {
                        if self.check_ink
                            && state.render_mode == 0
                            && state.unknown().is_none()
                            && let Some(fill) = state.fill
                        {
                            if let Pass::Probe = self.pass {
                                self.inks.push((self.kinds.len(), fill));
                            }
                            Some(contrast::INK)
                        } else {
                            None
                        }
                    });
                    let Some(reason) = reason else {
                        if let Pass::Probe = self.pass {
                            operations.push(Operation::new("g", vec![0.into()]));
                            operations.push(op);
                            changed = true;
                            continue;
                        }
                        operations.push(op);
                        continue;
                    };
                    let index = self.kinds.len();
                    self.kinds.push(reason);
                    match self.pass {
                        Pass::Probe => {
                            if depth > 0
                                && reason == "white text"
                                && state.unknown().is_none()
                                && matches!(state.render_mode, 0 | 4)
                            {
                                self.form_labels.push(index);
                            }
                            let color = probe_color(index)
                                .map_or([0.0; 3], |c| c.map(|v| f32::from(v) / 255.0));
                            operations.push(Operation::new(
                                "rg",
                                color.iter().map(|&v| Object::Real(v)).collect(),
                            ));
                            if matches!(state.render_mode, 3 | 7) {
                                operations.push(Operation::new("Tr", vec![0.into()]));
                                operations.push(op);
                                operations
                                    .push(Operation::new("Tr", vec![state.render_mode.into()]));
                            } else {
                                operations.push(op);
                            }
                            changed = true;
                            continue;
                        }
                        Pass::Filter(edits) => {
                            if matches!(state.render_mode, 3 | 7) {
                                // Already omitted by the native reader.
                            } else if reason == "white text" && state.unknown().is_some() {
                                self.report
                                    .notes
                                    .insert("white text in an unknown paint was retained");
                            } else if let Some(edit) = edits.get(&index) {
                                let mode = match edit {
                                    Edit::Contrast(bright) => {
                                        let previous =
                                            state.fill.ok_or("unknown comparison color")?;
                                        operations.push(Operation::new(
                                            "g",
                                            vec![i64::from(*bright).into()],
                                        ));
                                        operations.push(op);
                                        operations.push(Operation::new(
                                            "rg",
                                            previous
                                                .map(|v| Object::Real(f32::from(v) / 255.))
                                                .to_vec(),
                                        ));
                                        self.report.filtered += 1;
                                        changed = true;
                                        continue;
                                    }
                                    Edit::Hide => {
                                        self.report.filtered += 1;
                                        if state.render_mode >= 4 { 7 } else { 3 }
                                    }
                                    // The native Form reader discards white fills
                                    // regardless of the background. For this verified
                                    // label only, read the stroke equivalent in the
                                    // private text pass, preserving clips and advances.
                                    Edit::FormLabel
                                        if depth > 0 && matches!(state.render_mode, 0 | 4) =>
                                    {
                                        state.render_mode + 1
                                    }
                                    Edit::FormLabel => {
                                        operations.push(op);
                                        continue;
                                    }
                                };
                                operations.push(Operation::new("Tr", vec![mode.into()]));
                                operations.push(op);
                                operations
                                    .push(Operation::new("Tr", vec![state.render_mode.into()]));
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                "Do" => {
                    let name = op.operands.first().and_then(|v| v.as_name().ok());
                    let object = name.and_then(|name| {
                        named_resource(self.source, &[resources], b"XObject", name)
                    });
                    if let Some(id) = object.and_then(|v| v.as_reference().ok())
                        && let Ok(stream) = self.source.get_object(id).and_then(Object::as_stream)
                        && stream.dict.get(b"Subtype").and_then(Object::as_name).ok()
                            == Some(b"Form")
                    {
                        if !seen.insert(id) {
                            return Err("a recursive Form invocation could not be filtered");
                        }
                        let mut form_resources = if stream.dict.has(b"Resources") {
                            self.source
                                .get_dict_in_dict(&stream.dict, b"Resources")
                                .map_err(|_| "the Form Resources entry is invalid")?
                                .clone()
                        } else {
                            resources.clone()
                        };
                        let mut inherited = state;
                        if let Some(scale) = stream
                            .dict
                            .get(b"Matrix")
                            .and_then(Object::as_array)
                            .ok()
                            .and_then(|v| matrix_scale(v))
                        {
                            inherited.ctm_scale *= scale;
                        }
                        let bytes = decoded(stream).map_err(|_| "a Form could not be decoded")?;
                        let (content, form_changed) = self.content(
                            &bytes,
                            None,
                            &mut form_resources,
                            inherited,
                            seen,
                            depth + 1,
                        )?;
                        seen.remove(&id);
                        if form_changed {
                            let mut dictionary = stream.dict.clone();
                            dictionary.remove(b"Filter");
                            dictionary.remove(b"DecodeParms");
                            dictionary.set("Resources", form_resources);
                            let stream = Stream::new(
                                dictionary,
                                content
                                    .encode()
                                    .map_err(|_| "a Form could not be encoded")?,
                            );
                            let id = self
                                .output
                                .try_add_object(stream)
                                .map_err(|_| "no object ID was available for a Form")?;
                            let mut xobjects = resources
                                .get(b"XObject")
                                .ok()
                                .and_then(|v| super::resolved(self.source, v).ok())
                                .and_then(|v| v.as_dict().ok())
                                .cloned()
                                .unwrap_or_default();
                            let name = loop {
                                self.serial += 1;
                                let name = format!("MarkitaiSanitize{}", self.serial);
                                if !xobjects.has(name.as_bytes()) {
                                    break name;
                                }
                            };
                            xobjects.set(name.clone(), id);
                            resources.set("XObject", xobjects);
                            op.operands[0] = Object::Name(name.into_bytes());
                            changed = true;
                        }
                    }
                }
                _ => state.apply_paint(self.source, &[resources], &op),
            }
            operations.push(op);
        }
        if !states.is_empty() {
            self.report
                .notes
                .insert("an unmatched graphics-state save was encountered");
        }
        Ok((Content { operations }, changed))
    }
}

struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}
impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other(
                "temporary filtered PDF exceeds its byte limit",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod position_tests {
    use super::*;
    #[test]
    fn hidden_show_operators_preserve_following_visible_glyph_geometry_and_font() {
        let content=b"BT /F1 12 Tf 1 0 0 1 40 650 Tm (Before ) Tj /Zero gs [(SECRET) -150 (OFFSET)] TJ /Opaque gs /F2 12 Tf (VISIBLE AFTER) Tj ET";
        let bytes = super::super::sanitize_tests::fixture(&[content.to_vec()], &[]);
        let source = Document::load_mem(&bytes).unwrap();
        let page = source.get_pages()[&1];
        let normalized = normalize_inherited_resources(&source, bytes.len())
            .unwrap()
            .unwrap();
        let original = pdf_inspector::extract_text_with_positions_mem(&normalized).unwrap();
        let mut output = source.clone();
        let mut resources = page_resources(&source, page).unwrap().unwrap().clone();
        let mut total = 0;
        let mut report = Report::default();
        let hidden = BTreeMap::from([(0, Edit::Hide), (1, Edit::Hide)]);
        let (rewritten, changed) = Rewriter::new(
            &source,
            &mut output,
            &mut total,
            &mut report,
            Pass::Filter(&hidden),
        )
        .content(
            content,
            None,
            &mut resources,
            GraphicsState::default(),
            &mut BTreeSet::new(),
            0,
        )
        .unwrap();
        assert!(changed);
        let stream = output.add_object(Stream::new(Dictionary::new(), rewritten.encode().unwrap()));
        let dictionary = output.get_dictionary_mut(page).unwrap();
        dictionary.set("Contents", stream);
        dictionary.set("Resources", resources);
        let mut filtered = Vec::new();
        output.save_to(&mut filtered).unwrap();
        let result = pdf_inspector::extract_text_with_positions_mem(&filtered).unwrap();
        assert!(
            !result
                .iter()
                .any(|v| v.text.contains("SECRET") || v.text.contains("OFFSET"))
        );
        let before = original.iter().find(|v| v.text == "VISIBLE AFTER").unwrap();
        let after = result.iter().find(|v| v.text == "VISIBLE AFTER").unwrap();
        assert!((before.x - after.x).abs() < 0.001 && (before.y - after.y).abs() < 0.001);
        assert!(
            (before.width - after.width).abs() < 0.001
                && (before.height - after.height).abs() < 0.001
        );
        assert_eq!(before.font, after.font);
        assert!(after.font.contains("Bold"));
    }

    #[test]
    fn only_verified_identical_icon_captions_extend_a_callout() {
        let note = "> **!** *Confirm the amount.*";
        let md = format!("{note}\n\n{note}\n\nKeep **!** in prose.");
        for labels in [
            vec!["ATTENTION"],
            vec!["ATTENTION", "NOTICE"],
            vec!["*tag*", "*tag*"],
        ] {
            let mut out = md.clone();
            caption_callouts(&mut out, &labels);
            assert_eq!(out, md);
        }
        let mut out = md.clone();
        caption_callouts(&mut out, &["NOTICE", "NOTICE"]);
        assert_eq!(out, md.replace("> **!**", "> **! NOTICE**"));
    }

    #[test]
    fn the_original_catalog_survives_a_probe_without_navigation() {
        use lopdf::dictionary;
        let bytes = super::super::sanitize_tests::fixture(
            &[b"BT /F1 12 Tf 32 640 Td (Reading order) Tj ET".to_vec()],
            &[],
        );
        let mut doc = Document::load_mem(&bytes).unwrap();
        let ids = doc.get_pages();
        let other = doc.add_object(dictionary! {"Type"=>"Page"});
        let names = doc.add_object(dictionary! {"Dests"=>other,"EmbeddedFiles"=>dictionary!{}});
        let catalog = doc.catalog_mut().unwrap();
        catalog.set("Outlines", other);
        catalog.set("StructTreeRoot", other);
        catalog.set("Names", names);
        catalog.set("OCProperties", dictionary! {});
        let probe = probe_bytes(doc.clone(), bytes.len(), &ids).unwrap();
        let loaded = Document::load_mem(&probe).unwrap();
        let view = loaded.catalog().unwrap();
        assert!(!view.has(b"Outlines") && !view.has(b"StructTreeRoot"));
        assert!(view.has(b"OCProperties"));
        let left = loaded.get_dict_in_dict(view, b"Names").unwrap();
        assert!(left.has(b"EmbeddedFiles") && !left.has(b"Dests"));
        assert!(!loaded.objects.contains_key(&other));
        assert!(doc.catalog().unwrap().has(b"Outlines"));
        assert!(doc.get_dictionary(names).unwrap().has(b"Dests"));
        assert_eq!(loaded.get_pages().len(), 1);
    }

    #[test]
    fn page_preparation_stops_on_the_first_consumer_error() {
        let pages = (1..=15).map(|n| (n, (n, 0))).collect();
        for workers in [1, 3] {
            let mut seen = Vec::new();
            let result = super::super::prepare_in_order(
                &pages,
                workers,
                0,
                || |n, id| (n, id),
                |(n, id)| {
                    assert_eq!(n, id.0);
                    if n == 5 {
                        return Err(Error::Config("fixture failure".into()));
                    }
                    seen.push(n);
                    Ok(())
                },
            );
            assert!(result.is_err());
            assert_eq!(seen, vec![1, 2, 3, 4]);
        }
    }

    #[test]
    fn a_covered_caption_cannot_leak_through_a_visible_warning_sign() {
        use super::super::{Background, Trust, extract_pages_inner};
        let line = "> **!** *Observe the printed instructions.*";
        for (mask, visible) in [("", true), ("0 g 70 575 45 12 re f", false)] {
            let form = format!(
                "q 0 g 70 575 45 40 re f 1 g BT /F2 18 Tf 88 588 Td (!) Tj ET BT /F2 5 Tf 81.4 581 Td (NOTICE) Tj ET {mask} Q"
            );
            let body=b"BT /F1 12 Tf 30 720 Td (First ordinary line containing instructions.) Tj 0 -20 Td (Read the following carefully.) Tj 0 -20 Td (Another text item beside an icon.) Tj 0 -20 Td (The label below is a rendering test.) Tj ET /Panel Do";
            let bytes = super::super::sanitize_tests::fixture(
                &[body.to_vec()],
                &[("Panel", form.into_bytes(), None)],
            );
            let trust = Trust::default();
            let mut background = Background::new(&bytes);
            let (mut pages, source) =
                extract_pages_inner(&bytes, None, Some(&mut background), None, &trust, None)
                    .unwrap();
            assert!(pages.pages[0].visibility_suspect);
            // Supply just the output of the book layout step. The actual
            // icon text still has to be verified from the rendered Form.
            pages.pages[0].markdown = line.to_owned();
            apply(background, None, Mode::Warn, &mut pages, &trust, source).unwrap();
            assert_eq!(
                pages.pages[0].markdown.contains("! NOTICE"),
                visible,
                "{:?}",
                pages.pages[0].markdown
            );
            if !visible {
                assert!(!pages.pages[0].markdown.contains("NOTICE"));
            }
        }
    }
}
