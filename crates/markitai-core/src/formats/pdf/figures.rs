//! Preserve high-confidence vector charts as pixels, never inferred data values.
use super::geometry::{Chart, Frame};
use crate::{Asset, pdf_raster::PdfRasterSession};
use lopdf::ObjectId;
use pdf_inspector::{TextItem, types::ItemType};

pub(super) struct Figure {
    pub bounds: Chart,
    pub name: String,
    /// Its page's number.
    pub page: u32,
    /// Page-frame anchors of text drawn inside a Form XObject outside its `/BBox`.
    pub clipped_text: Vec<[f32; 2]>,
}

/// A chart or composited raster figure candidate together with optional Form
/// XObject metadata.
#[derive(Clone, Debug)]
pub(super) struct Candidate {
    pub chart: Chart,
    pub masked_images: Vec<ObjectId>,
    pub clipped_text: Vec<[f32; 2]>,
}

impl Candidate {
    pub(super) fn from_chart(chart: Chart) -> Self {
        Self {
            chart,
            masked_images: Vec::new(),
            clipped_text: Vec::new(),
        }
    }
}

/// Whether `item` sits at an anchor recorded as Form-`/BBox`-clipped text.
pub(super) fn matches_clipped(item: &TextItem, clipped: &[[f32; 2]]) -> bool {
    clipped
        .iter()
        .any(|&[x, y]| (item.x - x).abs() <= 3.0 && (item.y - y).abs() <= 3.0)
}

/// Only isolated horizontal bands can replace text without changing its order.
/// Require short numeric ticks and labels inside the complete clipping region;
/// refuse prose, crossing text, side columns and overlapping candidate regions.
#[cfg(test)]
pub(super) fn regions(items: &[TextItem], charts: &[Chart]) -> Vec<Chart> {
    let candidates: Vec<Candidate> = charts.iter().copied().map(Candidate::from_chart).collect();
    resolve_regions(items, &candidates)
        .into_iter()
        .map(|candidate| candidate.chart)
        .collect()
}

/// Side of a horizontal subfigure band where per-panel captions sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CaptionSide {
    Above,
    Below,
}

/// Text items belonging to each panel of a side-by-side subfigure band.
#[derive(Clone, Debug)]
pub(super) struct SubfigureCaptions {
    pub side: CaptionSide,
    /// One vector of indices into `items` per panel (in left-to-right order).
    pub panels: Vec<Vec<usize>>,
}

/// Whether `text` begins with a subfigure panel marker such as `(a)`, `a)`,
/// `a.`, `(A)`, `(1)`, `(i)`, `Fig. 1a`, `Figure S1a`, `图 1a`, or `图(a)`.
fn subfigure_marker(text: &str) -> bool {
    let s = text.trim();
    if s.is_empty() {
        return false;
    }
    let bytes = s.as_bytes();
    // `(a)`, `(A)`, `(1)`, `(i)`, `(ii)`, `(iv)`
    if bytes.starts_with(b"(")
        && let Some(close) = s[1..].find(')')
        && (1..=3).contains(&close)
    {
        let inner = &s[1..1 + close];
        let is_alpha = inner.len() == 1 && inner.bytes().all(|b| b.is_ascii_alphabetic());
        let is_digit = inner.bytes().all(|b| b.is_ascii_digit());
        let is_roman = inner
            .bytes()
            .all(|b| matches!(b.to_ascii_lowercase(), b'i' | b'v' | b'x'));
        if is_alpha || is_digit || is_roman {
            return true;
        }
    }
    // `a)`, `A)`, `a.`, `A.` followed by whitespace
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && matches!(bytes[1], b')' | b'.')
        && bytes[2].is_ascii_whitespace()
    {
        return true;
    }
    // Full-width CJK parentheses `（a）` or `图(a)` / `图 1a`
    if let Some(rest) = s.strip_prefix('（')
        && let Some(close) = rest.find('）')
        && (1..=3).contains(&close)
        && rest[..close].bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    lower.starts_with("fig.")
        || lower.starts_with("fig ")
        || lower.starts_with("figure ")
        || lower.starts_with("panel ")
        || s.starts_with("图")
}

/// Detect whether horizontally disjoint charts in one vertical band carry
/// distinct per-panel captions immediately above or below them (for example
/// `(a) ...` over the left chart and `(b) ...` over the right chart).
pub(super) fn subfigure_captions(
    items: &[TextItem],
    charts: &[Chart],
    clipped: &[[f32; 2]],
) -> Option<SubfigureCaptions> {
    if charts.len() < 2 {
        return None;
    }
    let band_y0 = charts.iter().map(|c| c.y0).fold(f32::INFINITY, f32::min);
    let band_y1 = charts
        .iter()
        .map(|c| c.y1)
        .fold(f32::NEG_INFINITY, f32::max);
    let mids: Vec<f32> = charts
        .windows(2)
        .map(|pair| (pair[0].x1 + pair[1].x0) * 0.5)
        .collect();
    let col_of = |cx: f32| -> Option<usize> {
        let col = mids.partition_point(|&mid| cx >= mid);
        let chart = charts.get(col)?;
        (cx >= chart.x0 - 24.0 && cx <= chart.x1 + 24.0).then_some(col)
    };
    let in_any_chart = |item: &TextItem| -> bool {
        let cx = item.x + item.width * 0.5;
        let cy = item.y + item.height * 0.5;
        charts
            .iter()
            .any(|c| cx >= c.x0 - 1.5 && cx <= c.x1 + 1.5 && cy >= c.y0 - 2.5 && cy <= c.y1 + 2.5)
    };

    struct StripRow<'a> {
        y: f32,
        font: f32,
        items: Vec<(usize, &'a TextItem)>,
    }

    let mut best: Option<(bool, SubfigureCaptions)> = None;

    for side in [CaptionSide::Above, CaptionSide::Below] {
        // Collect candidate text items within a bounded vertical strip near the band.
        let mut strip: Vec<(usize, &TextItem)> = items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                if !matches!(item.item_type, ItemType::Text)
                    || item.text.trim().is_empty()
                    || ![item.x, item.y, item.width, item.height, item.font_size]
                        .iter()
                        .all(|v| v.is_finite())
                    || item.rotation.abs() > 5.0
                    || matches_clipped(item, clipped)
                    || in_any_chart(item)
                {
                    return false;
                }
                match side {
                    CaptionSide::Above => item.y >= band_y1 - 1.5 && item.y <= band_y1 + 56.0,
                    CaptionSide::Below => {
                        let top = item.y + item.height;
                        top <= band_y0 + 1.5 && top >= band_y0 - 56.0
                    }
                }
            })
            .collect();
        if strip.is_empty() {
            continue;
        }
        // Order closest to the chart band first.
        match side {
            CaptionSide::Above => {
                strip.sort_by(|a, b| a.1.y.total_cmp(&b.1.y).then(a.1.x.total_cmp(&b.1.x)))
            }
            CaptionSide::Below => {
                strip.sort_by(|a, b| b.1.y.total_cmp(&a.1.y).then(a.1.x.total_cmp(&b.1.x)))
            }
        }

        // Group into baseline rows.
        let mut rows: Vec<StripRow<'_>> = Vec::new();
        for (idx, item) in strip {
            if let Some(row) = rows.last_mut()
                && (row.y - item.y).abs() <= 2.5
            {
                row.font = row.font.max(item.font_size);
                row.items.push((idx, item));
            } else {
                rows.push(StripRow {
                    y: item.y,
                    font: item.font_size,
                    items: vec![(idx, item)],
                });
            }
        }

        let mut panels: Vec<Vec<usize>> = vec![Vec::new(); charts.len()];
        let mut panel_extents: Vec<(f32, f32)> =
            vec![(f32::INFINITY, f32::NEG_INFINITY); charts.len()];
        let mut base_font: Option<f32> = None;
        let mut prev_y: Option<f32> = None;

        for (accepted_rows, mut row) in rows.into_iter().enumerate() {
            if accepted_rows >= 3 {
                break;
            }
            let (row_y, row_font) = (row.y, row.font);
            row.items.sort_by(|a, b| a.1.x.total_cmp(&b.1.x));
            if let Some(bf) = base_font {
                // Stop before headings (larger font) or vertically detached lines.
                if row_font > bf * 1.18 {
                    break;
                }
                if let Some(py) = prev_y
                    && (row_y - py).abs() > (bf * 1.9).max(18.0)
                {
                    break;
                }
            } else {
                // First row must sit close to the chart band.
                let edge_gap = match side {
                    CaptionSide::Above => row_y - band_y1,
                    CaptionSide::Below => band_y0 - (row_y + row_font),
                };
                if edge_gap > (row_font * 4.5).max(40.0) {
                    break;
                }
            }

            // Reject any row with an item straddling a column midpoint or prose running across it.
            let crosses_mid = row.items.iter().any(|(_, item)| {
                mids.iter()
                    .any(|&mid| item.x < mid - 2.0 && item.x + item.width > mid + 2.0)
            });
            if crosses_mid {
                break;
            }
            let mut row_cols: Vec<Vec<(usize, &TextItem)>> = vec![Vec::new(); charts.len()];
            let mut outside = false;
            for (idx, item) in &row.items {
                let cx = item.x + item.width * 0.5;
                if let Some(col) = col_of(cx) {
                    row_cols[col].push((*idx, *item));
                } else {
                    outside = true;
                    break;
                }
            }
            if outside {
                break;
            }
            let prose_bridging = row_cols.windows(2).any(|pair| {
                let Some((_, left_last)) = pair[0].last() else {
                    return false;
                };
                let Some((_, right_first)) = pair[1].first() else {
                    return false;
                };
                let gap = right_first.x - (left_last.x + left_last.width);
                gap < row_font * 0.9
            });
            if prose_bridging {
                break;
            }

            for (col, entries) in row_cols.into_iter().enumerate() {
                for (idx, item) in entries {
                    panels[col].push(idx);
                    panel_extents[col].0 = panel_extents[col].0.min(item.x);
                    panel_extents[col].1 = panel_extents[col].1.max(item.x + item.width);
                }
            }
            base_font.get_or_insert(row_font);
            prev_y = Some(row_y);
        }

        if panels.iter().any(Vec::is_empty) {
            continue;
        }

        // Order each panel's indices by stable baseline row (top-to-bottom), then X.
        let mut texts = Vec::with_capacity(charts.len());
        for indices in &mut panels {
            indices.sort_by(|&a, &b| {
                items[b]
                    .y
                    .total_cmp(&items[a].y)
                    .then(items[a].x.total_cmp(&items[b].x))
            });
            let mut panel_rows: Vec<(f32, Vec<usize>)> = Vec::new();
            for &idx in indices.iter() {
                let y = items[idx].y;
                if let Some(last) = panel_rows.last_mut()
                    && (last.0 - y).abs() <= 2.5
                {
                    last.1.push(idx);
                } else {
                    panel_rows.push((y, vec![idx]));
                }
            }
            indices.clear();
            for (_, mut row_idxs) in panel_rows {
                row_idxs.sort_by(|&a, &b| items[a].x.total_cmp(&items[b].x));
                indices.extend(row_idxs);
            }
            let mut text = String::new();
            for &idx in indices.iter() {
                let part = items[idx].text.trim();
                if part.is_empty() {
                    continue;
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(part);
            }
            texts.push(text);
        }

        if texts
            .iter()
            .any(|t| t.is_empty() || t.chars().count() > 140)
        {
            continue;
        }
        let all_marked = texts.iter().all(|t| subfigure_marker(t));
        let bf = base_font.unwrap_or(9.0);
        let clear_gutter = panel_extents
            .windows(2)
            .all(|pair| pair[1].0 - pair[0].1 >= bf * 2.0);
        let all_short = texts.iter().all(|t| t.chars().count() <= 80);
        if all_marked || (clear_gutter && all_short) {
            let candidate = SubfigureCaptions { side, panels };
            match &best {
                None => best = Some((all_marked, candidate)),
                Some((prev_marked, _)) if all_marked && !prev_marked => {
                    best = Some((true, candidate));
                }
                _ => {}
            }
        }
    }
    best.map(|(_, sc)| sc)
}

/// Validate chart and composited-figure candidates, keeping horizontally
/// adjacent side-by-side subfigures separate when each panel carries its own
/// caption above or below, and otherwise merging them into one horizontal band
/// when no prose lies between them.
pub(super) fn resolve_regions(items: &[TextItem], candidates: &[Candidate]) -> Vec<Candidate> {
    if candidates.len() > 8 || items.len() > 20_000 {
        return Vec::new();
    }
    let all_clipped: Vec<[f32; 2]> = candidates
        .iter()
        .flat_map(|c| c.clipped_text.iter().copied())
        .collect();
    let validate = |chart: Chart, max_bytes: usize, ignore_x_siblings: &[Chart]| -> bool {
        let mut numeric = 0;
        let mut labels = 0;
        let mut bytes = 0;
        for item in items.iter().filter(|i| {
            matches!(i.item_type, ItemType::Text)
                && !i.text.trim().is_empty()
                && !matches_clipped(i, &all_clipped)
        }) {
            let low = item.y - item.font_size * 0.25;
            let high = item.y + item.height;
            if high < chart.y0 || low > chart.y1 {
                continue;
            }
            if ignore_x_siblings.iter().any(|sib| {
                item.x >= sib.x0 - 1.5
                    && item.x + item.width <= sib.x1 + 1.5
                    && low >= sib.y0 - 3.0
                    && high <= sib.y1 + 3.0
            }) {
                continue;
            }
            let y_tol = if item.y >= chart.y0 - 0.5 && item.y <= chart.y1 + 0.5 {
                (item.font_size * 0.25).clamp(1.0, 2.5)
            } else {
                1.0
            };
            if ![item.x, item.y, item.width, item.height, item.font_size]
                .iter()
                .all(|v| v.is_finite())
                || item.x < chart.x0 - 1.5
                || item.x + item.width > chart.x1 + 1.5
                || low < chart.y0 - y_tol
                || high > chart.y1 + y_tol
                || item.text.chars().count() > 80
                || item.text.split_whitespace().count() > 10
            {
                return false;
            }
            bytes += item.text.len();
            if item.text.trim().parse::<f64>().is_ok_and(f64::is_finite) {
                numeric += 1;
            } else if item.text.chars().any(char::is_alphabetic) {
                labels += 1;
            }
        }
        if bytes > max_bytes {
            return false;
        }
        chart.raster_only || (numeric >= 3 && labels >= 2)
    };

    // Expand `labels: true` candidates first so sibling detection uses final bounds.
    let mut expanded: Vec<Candidate> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let chart = if candidate.chart.labels {
            match with_labels(items, candidate.chart) {
                Some(chart) => chart,
                None => continue,
            }
        } else {
            candidate.chart
        };
        expanded.push(Candidate {
            chart,
            masked_images: candidate.masked_images.clone(),
            clipped_text: candidate.clipped_text.clone(),
        });
    }

    let mut accepted = Vec::new();
    for (idx, candidate) in expanded.iter().enumerate() {
        let chart = candidate.chart;
        let siblings: Vec<Chart> = expanded
            .iter()
            .enumerate()
            .filter(|&(other_idx, other)| {
                other_idx != idx
                    && other.chart.y0 <= chart.y1
                    && chart.y0 <= other.chart.y1
                    && (other.chart.x1 <= chart.x0 + 4.0 || chart.x1 <= other.chart.x0 + 4.0)
            })
            .map(|(_, other)| other.chart)
            .collect();
        if validate(chart, 2048, &siblings) {
            accepted.push(candidate.clone());
        }
    }
    accepted.sort_by(|a, b| {
        b.chart
            .y1
            .total_cmp(&a.chart.y1)
            .then(a.chart.x0.total_cmp(&b.chart.x0))
    });

    // Merge horizontally disjoint side-by-side figures that share a vertical band.
    let mut bands: Vec<Vec<Candidate>> = Vec::new();
    for cand in accepted {
        if let Some(band) = bands.last_mut() {
            let band_y0 = band
                .iter()
                .map(|c| c.chart.y0)
                .fold(f32::INFINITY, f32::min);
            let band_y1 = band
                .iter()
                .map(|c| c.chart.y1)
                .fold(f32::NEG_INFINITY, f32::max);
            if cand.chart.y0 <= band_y1 && band_y0 <= cand.chart.y1 {
                band.push(cand);
                continue;
            }
        }
        bands.push(vec![cand]);
    }

    let mut merged = Vec::new();
    for mut band in bands {
        if band.len() == 1 {
            let only = band.pop().unwrap();
            if validate(only.chart, 2048, &[]) {
                merged.push(only);
            }
            continue;
        }
        band.sort_by(|a, b| a.chart.x0.total_cmp(&b.chart.x0));
        if band
            .windows(2)
            .any(|pair| pair[0].chart.x1 > pair[1].chart.x0 + 4.0)
        {
            return Vec::new();
        }
        let band_charts: Vec<Chart> = band.iter().map(|c| c.chart).collect();
        let x0 = band
            .iter()
            .map(|c| c.chart.x0)
            .fold(f32::INFINITY, f32::min);
        let y0 = band
            .iter()
            .map(|c| c.chart.y0)
            .fold(f32::INFINITY, f32::min);
        let x1 = band
            .iter()
            .map(|c| c.chart.x1)
            .fold(f32::NEG_INFINITY, f32::max);
        let y1 = band
            .iter()
            .map(|c| c.chart.y1)
            .fold(f32::NEG_INFINITY, f32::max);
        let raster_only = band.iter().all(|c| c.chart.raster_only);
        let combined_chart = Chart {
            x0,
            y0,
            x1,
            y1,
            labels: false,
            raster_only,
        };
        if !validate(combined_chart, 4096, &[]) {
            continue;
        }
        // Keep side-by-side subfigures separate when each panel has its own caption
        // (e.g. `(a) ...` and `(b) ...`) so Markdown renders caption a + image a,
        // caption b + image b instead of merging both captions and both charts.
        if subfigure_captions(items, &band_charts, &all_clipped).is_some() {
            merged.extend(band);
            continue;
        }
        let mut masked_images = Vec::new();
        let mut clipped_text = Vec::new();
        for c in band {
            for id in c.masked_images {
                if !masked_images.contains(&id) {
                    masked_images.push(id);
                }
            }
            clipped_text.extend(c.clipped_text);
        }
        merged.push(Candidate {
            chart: combined_chart,
            masked_images,
            clipped_text,
        });
    }

    // Order top-to-bottom by vertical band, then left-to-right within a horizontal band.
    merged.sort_by(|a, b| {
        let same_band = a.chart.y0 <= b.chart.y1 && b.chart.y0 <= a.chart.y1;
        if same_band {
            a.chart.x0.total_cmp(&b.chart.x0)
        } else {
            b.chart.y1.total_cmp(&a.chart.y1)
        }
    });
    if merged.len() > 6 {
        return Vec::new();
    }
    // Reject any 2D overlap between final regions; horizontally disjoint panels in
    // the same vertical band are allowed.
    for i in 0..merged.len() {
        for j in (i + 1)..merged.len() {
            let (a, b) = (merged[i].chart, merged[j].chart);
            let y_overlap = a.y0 <= b.y1 && b.y0 <= a.y1;
            let x_overlap = a.x0 <= b.x1 - 4.0 && b.x0 <= a.x1 - 4.0;
            if y_overlap && x_overlap {
                return Vec::new();
            }
        }
    }
    merged
}

/// A plot found without a frame or clip of its own (`Chart::labels`) grown
/// over its labels: text of at most four words and 24 characters, no larger
/// than its tick numbers (a heading set above the chart is larger), within
/// two ems of it, as each label joined brings the next in reach.
/// `None` without three tick numbers next to the plot.
fn with_labels(items: &[TextItem], plot: Chart) -> Option<Chart> {
    let text = || {
        items.iter().filter(|i| {
            matches!(i.item_type, ItemType::Text)
                && !i.text.trim().is_empty()
                && [i.x, i.y, i.width, i.height, i.font_size]
                    .iter()
                    .all(|v| v.is_finite())
        })
    };
    let rect = |i: &TextItem| [i.x, i.y - i.font_size * 0.25, i.x + i.width, i.y + i.height];
    let near = |i: &TextItem, chart: &Chart| {
        let [x0, y0, x1, y1] = rect(i);
        let reach = i.font_size * 2.;
        (chart.x0 - x1).max(x0 - chart.x1) <= reach && (chart.y0 - y1).max(y0 - chart.y1) <= reach
    };
    let mut ticks: Vec<f32> = text()
        .filter(|i| i.text.trim().parse::<f64>().is_ok_and(f64::is_finite) && near(i, &plot))
        .map(|i| i.font_size)
        .collect();
    if ticks.len() < 3 {
        return None;
    }
    ticks.sort_by(f32::total_cmp);
    let tick = ticks[ticks.len() / 2];
    let mut chart = Chart {
        labels: false,
        ..plot
    };
    for _ in 0..4 {
        let mut grew = false;
        for item in text() {
            let [x0, y0, x1, y1] = rect(item);
            let within = x0 >= chart.x0 && x1 <= chart.x1 && y0 >= chart.y0 && y1 <= chart.y1;
            if within
                || !near(item, &chart)
                || item.font_size > tick * 1.15
                || item.text.chars().count() > 24
                || item.text.split_whitespace().count() > 4
            {
                continue;
            }
            chart.x0 = chart.x0.min(x0);
            chart.y0 = chart.y0.min(y0);
            chart.x1 = chart.x1.max(x1);
            chart.y1 = chart.y1.max(y1);
            grew = true;
        }
        if !grew {
            break;
        }
    }
    // A little room round the labels' glyphs.
    let pad = tick * 0.3;
    chart.x0 = (chart.x0 - pad).max(0.);
    chart.y0 = (chart.y0 - pad).max(0.);
    chart.x1 += pad;
    chart.y1 += pad;
    Some(chart)
}

#[derive(Default)]
pub(super) struct Raster {
    session: Option<std::result::Result<PdfRasterSession, ()>>,
    pixels: u64,
}

pub(super) type PreRenderedCharts =
    std::collections::BTreeMap<u32, std::result::Result<Vec<(Figure, Asset)>, &'static str>>;

impl Raster {
    /// One lazy document session, one raster per candidate page. No screenshot
    /// option, OCR, provider call or external executable is involved.
    pub(super) fn render(
        &mut self,
        bytes: &[u8],
        number: u32,
        frame: Frame,
        candidates: &[Candidate],
    ) -> std::result::Result<Vec<(Figure, Asset)>, &'static str> {
        let session = self
            .session
            .get_or_insert_with(|| PdfRasterSession::open(bytes).map_err(|_| ()));
        let session = session
            .as_ref()
            .map_err(|_| "page renderer could not open the PDF")?;
        let dpi = 144.;
        let (width, height) = session
            .dimensions(number as usize, dpi)
            .map_err(|_| "page geometry could not be rendered")?;
        let pixels = u64::from(width) * u64::from(height);
        if pixels > 8_000_000 || self.pixels + pixels > 64_000_000 || candidates.len() > 6 {
            return Err("chart rendering exceeds the pixel budget");
        }
        // Upright frame only; tolerate the renderer's integer rounding.
        if width == 0
            || height == 0
            || frame.width <= 0.
            || frame.height <= 0.
            || (width as f64 / frame.width as f64 - height as f64 / frame.height as f64).abs()
                > 0.01
        {
            return Err("chart and rendered page coordinates disagree");
        }
        self.pixels += pixels;
        let image = session
            .render(number as usize, dpi)
            .map_err(|_| "chart page rendering failed")?;
        encode_crops(number, frame, width, height, candidates, &image)
    }

    /// Pre-render multiple chart pages in parallel while enforcing the exact
    /// same ascending-page pixel and candidate budgets as [`Self::render`].
    pub(super) fn render_many(
        &mut self,
        bytes: &[u8],
        pages: &[(u32, Frame, Vec<Candidate>)],
    ) -> PreRenderedCharts {
        let mut results = std::collections::BTreeMap::new();
        if pages.is_empty() {
            return results;
        }
        let session = self
            .session
            .get_or_insert_with(|| PdfRasterSession::open(bytes).map_err(|_| ()));
        let Ok(session) = session.as_ref() else {
            for &(number, _, _) in pages {
                results.insert(number, Err("page renderer could not open the PDF"));
            }
            return results;
        };
        let dpi = 144.;
        let mut jobs: Vec<(u32, Frame, u32, u32, &[Candidate])> = Vec::with_capacity(pages.len());
        for (number, frame, candidates) in pages {
            let (width, height) = match session.dimensions(*number as usize, dpi) {
                Ok(dims) => dims,
                Err(_) => {
                    results.insert(*number, Err("page geometry could not be rendered"));
                    continue;
                }
            };
            let pixels = u64::from(width) * u64::from(height);
            if pixels > 8_000_000 || self.pixels + pixels > 64_000_000 || candidates.len() > 6 {
                results.insert(*number, Err("chart rendering exceeds the pixel budget"));
                continue;
            }
            if width == 0
                || height == 0
                || frame.width <= 0.
                || frame.height <= 0.
                || (width as f64 / frame.width as f64 - height as f64 / frame.height as f64).abs()
                    > 0.01
            {
                results.insert(*number, Err("chart and rendered page coordinates disagree"));
                continue;
            }
            self.pixels += pixels;
            jobs.push((*number, *frame, width, height, candidates.as_slice()));
        }
        if jobs.len() <= 1 {
            for (number, frame, width, height, candidates) in jobs {
                let outcome = session
                    .render(number as usize, dpi)
                    .map_err(|_| "chart page rendering failed")
                    .and_then(|image| {
                        encode_crops(number, frame, width, height, candidates, &image)
                    });
                results.insert(number, outcome);
            }
            return results;
        }
        let workers = crate::available_parallelism().min(4).min(jobs.len());
        if workers <= 1 {
            for (number, frame, width, height, candidates) in jobs {
                let outcome = session
                    .render(number as usize, dpi)
                    .map_err(|_| "chart page rendering failed")
                    .and_then(|image| {
                        encode_crops(number, frame, width, height, candidates, &image)
                    });
                results.insert(number, outcome);
            }
            return results;
        }
        let chunks = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for worker in 0..workers {
                let jobs = &jobs;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::new();
                    let worker_session = match PdfRasterSession::open(bytes) {
                        Ok(s) => s,
                        Err(_) => {
                            for &(number, _, _, _, _) in jobs.iter().skip(worker).step_by(workers) {
                                out.push((number, Err("page renderer could not open the PDF")));
                            }
                            return out;
                        }
                    };
                    for &(number, frame, width, height, candidates) in
                        jobs.iter().skip(worker).step_by(workers)
                    {
                        let outcome = worker_session
                            .render(number as usize, dpi)
                            .map_err(|_| "chart page rendering failed")
                            .and_then(|image| {
                                encode_crops(number, frame, width, height, candidates, &image)
                            });
                        out.push((number, outcome));
                    }
                    out
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("chart raster worker"))
                .collect::<Vec<_>>()
        });
        for (number, outcome) in chunks {
            results.insert(number, outcome);
        }
        results
    }
}

fn encode_crops(
    number: u32,
    frame: Frame,
    width: u32,
    height: u32,
    candidates: &[Candidate],
    image: &image::RgbImage,
) -> std::result::Result<Vec<(Figure, Asset)>, &'static str> {
    if image.dimensions() != (width, height) {
        return Err("rendered page dimensions changed");
    }
    let mut output = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        let chart = candidate.chart;
        let (x, y, w, h) =
            crop(chart, frame, width, height).ok_or("chart bounds do not fit the rendered page")?;
        let pixels = image::imageops::crop_imm(image, x, y, w, h).to_image();
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, w, h);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder
                .write_header()
                .map_err(|_| "chart PNG header failed")?;
            writer
                .write_image_data(pixels.as_raw())
                .map_err(|_| "chart PNG encoding failed")?;
        }
        let name = format!("pdf-chart-{number}-{}.png", index + 1);
        output.push((
            Figure {
                bounds: chart,
                name: name.clone(),
                page: number,
                clipped_text: candidate.clipped_text.clone(),
            },
            Asset { name, bytes: png },
        ));
    }
    Ok(output)
}

fn crop(chart: Chart, frame: Frame, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    if ![
        chart.x0,
        chart.x1,
        chart.y0,
        chart.y1,
        frame.width,
        frame.height,
    ]
    .iter()
    .all(|n| n.is_finite())
        || frame.width <= 0.
        || frame.height <= 0.
        || chart.x0 < 0.
        || chart.y0 < 0.
        || chart.x1 > frame.width
        || chart.y1 > frame.height
        || chart.x0 >= chart.x1
        || chart.y0 >= chart.y1
    {
        return None;
    }
    let sx = width as f64 / frame.width as f64;
    let sy = height as f64 / frame.height as f64;
    let x0 = (chart.x0 as f64 * sx).floor() as u32;
    let x1 = (chart.x1 as f64 * sx).ceil().min(width as f64) as u32;
    let y0 = ((frame.height - chart.y1) as f64 * sy).floor() as u32;
    let y1 = ((frame.height - chart.y0) as f64 * sy)
        .ceil()
        .min(height as f64) as u32;
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crop_uses_top_origin_and_page_scale_without_clamping_invalid_regions() {
        let frame = Frame {
            x: 10.,
            y: 20.,
            width: 200.,
            height: 300.,
        };
        let chart = Chart {
            x0: 20.,
            y0: 40.,
            x1: 120.,
            y1: 140.,
            labels: false,
            raster_only: false,
        };
        assert_eq!(crop(chart, frame, 400, 600), Some((40, 320, 200, 200)));
        assert_eq!(crop(Chart { x0: -1., ..chart }, frame, 400, 600), None);
        assert_eq!(
            crop(
                Chart {
                    y1: f32::NAN,
                    ..chart
                },
                frame,
                400,
                600
            ),
            None
        );
    }
}
