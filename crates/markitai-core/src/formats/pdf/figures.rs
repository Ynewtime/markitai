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

/// Validate chart and composited-figure candidates, merging horizontally
/// adjacent side-by-side subfigures in the same horizontal band when no prose
/// lies between them.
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

    merged.sort_by(|a, b| b.chart.y1.total_cmp(&a.chart.y1));
    if merged.len() > 4
        || merged
            .windows(2)
            .any(|pair| pair[0].chart.y0 <= pair[1].chart.y1)
    {
        return Vec::new();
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
        if pixels > 8_000_000 || self.pixels + pixels > 64_000_000 || candidates.len() > 4 {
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
        if image.dimensions() != (width, height) {
            return Err("rendered page dimensions changed");
        }
        let mut output = Vec::new();
        for (index, candidate) in candidates.iter().enumerate() {
            let chart = candidate.chart;
            let (x, y, w, h) = crop(chart, frame, width, height)
                .ok_or("chart bounds do not fit the rendered page")?;
            let pixels = image::imageops::crop_imm(&image, x, y, w, h).to_image();
            let mut png = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png, w, h);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(png::BitDepth::Eight);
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
