//! Conservative geometry for ruled tables, list marks and vector charts.
use lopdf::{Object, ObjectId, content::Content};
use std::collections::{HashMap, HashSet};

const TOLERANCE: f32 = 1.5;
const MAX_EDGES: usize = 8192;

#[path = "charts.rs"]
mod charts;

/// A conservatively identified chart's complete local clipping rectangle,
/// in unrotated page coordinates relative to `Frame` (origin at bottom left).
#[derive(Clone, Copy, Debug)]
pub(super) struct Chart {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    /// The rectangle is the plot alone (no clip or frame bounds the chart):
    /// its labels around it are found from the page's text
    /// (`figures::regions`).
    pub labels: bool,
    /// True when the figure is a composited raster Form XObject (holding
    /// SMask/Mask/ImageMask images that require compositing) which may carry
    /// no text labels or numeric ticks.
    pub raster_only: bool,
}

/// A chart or composited raster figure embedded via a PDF Form XObject.
#[derive(Clone, Debug)]
pub(super) struct FormFigure {
    pub chart: Chart,
    /// Indirect IDs of masked raster images drawn inside this Form.
    pub masked_images: Vec<ObjectId>,
    /// Page-frame anchor coordinates `[x, y]` of text drawn inside this Form
    /// outside its `/BBox` (clipped away by PDF viewers).
    pub clipped_text: Vec<[f32; 2]>,
}

#[derive(Clone, Copy, Debug)]
struct Bar {
    bounds: [f32; 4],
    clip: [f32; 4],
}

/// A painted path that is not a rule or a rectangle: stroked with a curve or
/// a slanted segment (a line chart's series), or filled with a curve, with
/// the clip it was drawn in.
#[derive(Clone, Copy, Debug)]
struct Trace {
    bounds: [f32; 4],
    clip: [f32; 4],
    filled: bool,
}

/// Rules, list marks, chart bars, series lines, and closed rectangles of
/// any colour at least [`BOX_MIN`] wide (a chart's frame or background),
/// and filled cell rectangles for alternating-row tables.
type Shapes = (
    Vec<Edge>,
    Vec<Mark>,
    Vec<Bar>,
    Vec<Trace>,
    Vec<[f32; 4]>,
    Vec<[f32; 4]>,
);

/// The smallest rectangle, in points, kept as a possible chart frame.
const BOX_MIN: [f32; 2] = [40., 30.];
const MAX_TRACES: usize = 2048;
const MAX_BOXES: usize = 512;

#[derive(Clone, Copy, Debug)]
pub(super) struct Frame {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

fn inherited<'a>(pdf: &'a lopdf::Document, mut id: ObjectId, name: &[u8]) -> Option<&'a Object> {
    for _ in 0..64 {
        let dict = pdf.get_dictionary(id).ok()?;
        if let Ok(value) = dict.get(name) {
            return pdf.dereference(value).ok().map(|(_, value)| value);
        }
        id = dict.get(b"Parent").and_then(Object::as_reference).ok()?;
    }
    None
}

fn rectangle(value: &Object) -> Option<[f32; 4]> {
    let values = value.as_array().ok()?;
    if values.len() != 4 {
        return None;
    }
    let mut result = [0.0; 4];
    for (to, from) in result.iter_mut().zip(values) {
        *to = from.as_float().ok()?;
    }
    (result
        .iter()
        .all(|v| v.is_finite() && v.abs() < 1_000_000.0)
        && result[0] < result[2]
        && result[1] < result[3])
        .then_some(result)
}

pub(super) fn rotation(pdf: &lopdf::Document, id: ObjectId) -> Option<i64> {
    let angle = inherited(pdf, id, b"Rotate")?
        .as_i64()
        .ok()?
        .rem_euclid(360);
    matches!(angle, 90 | 180 | 270).then_some(angle)
}

pub(super) fn frame(pdf: &lopdf::Document, id: ObjectId) -> Option<Frame> {
    // Positioned items may be rotated into a synthetic frame. Pages whose
    // displayed orientation differs are kept on the original reader's path.
    if inherited(pdf, id, b"Rotate")
        .is_some_and(|v| v.as_i64().map_or(true, |n| n.rem_euclid(360) != 0))
    {
        return None;
    }
    unrotated_frame(pdf, id)
}

/// Coordinates of a private page copy with its display rotation cleared.
pub(super) fn unrotated_frame(pdf: &lopdf::Document, id: ObjectId) -> Option<Frame> {
    let mut bounds = rectangle(inherited(pdf, id, b"MediaBox")?)?;
    if let Some(crop) = inherited(pdf, id, b"CropBox").and_then(rectangle) {
        let intersection = [
            bounds[0].max(crop[0]),
            bounds[1].max(crop[1]),
            bounds[2].min(crop[2]),
            bounds[3].min(crop[3]),
        ];
        if intersection[0] < intersection[2] && intersection[1] < intersection[3] {
            bounds = intersection;
        }
    }
    Some(Frame {
        x: bounds[0],
        y: bounds[1],
        width: bounds[2] - bounds[0],
        height: bounds[3] - bounds[1],
    })
}

#[derive(Clone, Copy)]
struct State {
    matrix: [f32; 6],
    clip: [f32; 4],
    /// Inside a curved or polygonal clip, visible rule extents are unknown;
    /// such a scope contributes no edges until its graphics state is restored.
    shaped_clip: bool,
    white_fill: bool,
    white_stroke: bool,
    /// The fill and stroke colours in sRGB, as the page reader converts
    /// device colours for text.
    fill: [u8; 3],
    stroke: [u8; 3],
}

impl State {
    fn point(self, x: f32, y: f32) -> Option<[f32; 2]> {
        let [a, b, c, d, e, f] = self.matrix;
        let p = [a * x + c * y + e, b * x + d * y + f];
        p.iter()
            .all(|v| v.is_finite() && v.abs() < 1_000_000.0)
            .then_some(p)
    }
    fn inside(self, p: [f32; 2]) -> bool {
        p[0] >= self.clip[0] - TOLERANCE
            && p[0] <= self.clip[2] + TOLERANCE
            && p[1] >= self.clip[1] - TOLERANCE
            && p[1] <= self.clip[3] + TOLERANCE
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    horizontal: bool,
    position: f32,
    start: f32,
    end: f32,
}

fn edge(a: [f32; 2], b: [f32; 2]) -> Option<Edge> {
    if (a[1] - b[1]).abs() < 0.3 && (a[0] - b[0]).abs() > 3.0 {
        Some(Edge {
            horizontal: true,
            position: (a[1] + b[1]) / 2.0,
            start: a[0].min(b[0]),
            end: a[0].max(b[0]),
        })
    } else if (a[0] - b[0]).abs() < 0.3 && (a[1] - b[1]).abs() > 3.0 {
        Some(Edge {
            horizontal: false,
            position: (a[0] + b[0]) / 2.0,
            start: a[1].min(b[1]),
            end: a[1].max(b[1]),
        })
    } else {
        None
    }
}

/// Page resources a rule verdict may pass over: graphics states that change
/// nothing it depends on (full opacity, normal blending, no soft mask; line and
/// rendering parameters are allowed) and image XObjects, which paint pixels but
/// no rules. An isolated Form in the page margin excludes the
/// margin from table detection. Other Forms and unknown names decline it.
#[derive(Debug, Default)]
pub(super) struct RuleResources {
    pub states: HashSet<Vec<u8>>,
    pub images: HashSet<Vec<u8>>,
    forms: HashMap<Vec<u8>, [f32; 4]>,
}

fn resolved<'a>(pdf: &'a lopdf::Document, value: &'a Object) -> Option<&'a Object> {
    pdf.dereference(value).ok().map(|(_, value)| value)
}

fn neutral_state(pdf: &lopdf::Document, state: &lopdf::Dictionary) -> bool {
    state.iter().all(|(key, value)| {
        let value = resolved(pdf, value);
        match key.as_slice() {
            b"Type" | b"LW" | b"LC" | b"LJ" | b"ML" | b"D" | b"RI" | b"FL" | b"SM" | b"SA"
            | b"OP" | b"op" | b"OPM" => true,
            b"CA" | b"ca" => value
                .and_then(|value| value.as_float().ok())
                .is_some_and(|alpha| alpha >= 0.999),
            b"BM" => value.is_some_and(|value| {
                value
                    .as_name()
                    .is_ok_and(|name| matches!(name, b"Normal" | b"Compatible"))
            }),
            b"SMask" => {
                value.is_some_and(|value| value.as_name().is_ok_and(|name| name == b"None"))
            }
            b"AIS" => value.is_some_and(|value| value.as_bool().is_ok_and(|flag| !flag)),
            _ => false,
        }
    })
}

pub(super) fn rule_resources(pdf: &lopdf::Document, id: ObjectId) -> RuleResources {
    let mut found = RuleResources::default();
    let Ok((direct, ids)) = pdf.get_page_resources(id) else {
        return found;
    };
    let mut seen_states = HashSet::new();
    let mut seen_objects = HashSet::new();
    for resources in direct
        .into_iter()
        .chain(ids.iter().filter_map(|id| pdf.get_dictionary(*id).ok()))
    {
        // The nearest dictionary defining a name decides it, even when that
        // definition is malformed; an inherited safe entry cannot mask it.
        if let Some(states) = resources
            .get(b"ExtGState")
            .ok()
            .and_then(|value| resolved(pdf, value))
            .and_then(|value| value.as_dict().ok())
        {
            for (name, value) in states.iter() {
                if seen_states.insert(name.clone())
                    && resolved(pdf, value)
                        .and_then(|value| value.as_dict().ok())
                        .is_some_and(|state| neutral_state(pdf, state))
                {
                    found.states.insert(name.clone());
                }
            }
        }
        if let Some(objects) = resources
            .get(b"XObject")
            .ok()
            .and_then(|value| resolved(pdf, value))
            .and_then(|value| value.as_dict().ok())
        {
            for (name, value) in objects.iter() {
                if !seen_objects.insert(name.clone()) {
                    continue;
                }
                let Some(stream) = resolved(pdf, value).and_then(|v| v.as_stream().ok()) else {
                    continue;
                };
                let dict = &stream.dict;
                match dict.get(b"Subtype").and_then(Object::as_name) {
                    Ok(b"Image") => {
                        found.images.insert(name.clone());
                    }
                    Ok(b"Form") if !dict.has(b"Matrix") && !requires_compositing(stream) => {
                        if let Some(bounds) = dict.get(b"BBox").ok().and_then(rectangle) {
                            found.forms.insert(name.clone(), bounds);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    found
}

/// A small painted shape — the disc, ring or square a browser draws as a
/// list bullet instead of a bullet character — in frame coordinates: filled,
/// or stroked with curves only (a stroked shape with straight sides is a
/// checkbox or a frame).
pub(super) use pdf_inspector::painted_bullets::PaintedMark as Mark;

/// A device colour in sRGB, as the page reader converts it for text: gray,
/// RGB, or each of red, green and blue `1 - min(1, c + k)` for CMYK.
pub(super) fn srgb(values: &[f32]) -> Option<[u8; 3]> {
    let unit = |v: f32| v.clamp(0., 1.);
    let byte = |v: f32| (unit(v) * 255.).round() as u8;
    match *values {
        [gray] => Some([byte(gray); 3]),
        [r, g, b] => Some([byte(r), byte(g), byte(b)]),
        [c, m, y, k] => {
            let channel = |ink: f32| byte(1. - (unit(ink) + unit(k)).min(1.));
            Some([channel(c), channel(m), channel(y)])
        }
        _ => None,
    }
}

const MAX_MARKS: usize = 4096;
/// Extent, in points, of a shape that can be a list bullet: a browser's
/// disc is about 0.35 em, so this spans 5–20pt type.
const MARK_MIN: f32 = 1.0;
const MARK_MAX: f32 = 8.0;

fn shapes(content: &Content, frame: Frame, resources: &RuleResources) -> Option<Shapes> {
    if content.operations.len() > 200_000 {
        return None;
    }
    let mut state = State {
        matrix: [1., 0., 0., 1., -frame.x, -frame.y],
        clip: [0., 0., frame.width, frame.height],
        white_fill: false,
        white_stroke: false,
        shaped_clip: false,
        fill: [0; 3],
        stroke: [0; 3],
    };
    let mut margin_form = false;
    let mut stack = Vec::new();
    let mut points = Vec::<[f32; 2]>::new();
    let mut segments = Vec::new();
    let mut current = None;
    let mut start = None;
    let mut rectangular = false;
    let mut pending_clip = false;
    let mut curved = false;
    // The path has a straight segment (`l`, `re`); `h` closing a curved
    // outline adds none.
    let mut straight = false;
    let mut output = Vec::new();
    let mut marks = Vec::new();
    let mut bars = Vec::new();
    let mut bars_overflow = false;
    let mut traces = Vec::new();
    let mut boxes = Vec::new();
    let mut fills = Vec::new();
    let mut subpaths = 0usize;
    for op in &content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    return None;
                }
                stack.push(state);
            }
            "Q" => {
                state = stack.pop()?;
            }
            "cm" => {
                let n = numbers()?;
                let [a, b, c, d, e, f] = n.as_slice() else {
                    return None;
                };
                let [g, h, i, j, k, l] = state.matrix;
                state.matrix = [
                    g * a + i * b,
                    h * a + j * b,
                    g * c + i * d,
                    h * c + j * d,
                    g * e + i * f + k,
                    h * e + j * f + l,
                ];
            }
            "g" | "G" | "rg" | "RG" | "k" | "K" => {
                let n = numbers()?;
                let white = match n.as_slice() {
                    [v] => *v >= 0.98,
                    [r, g, b] => r.min(*g).min(*b) >= 0.98,
                    [c, m, y, k] => c.max(*m).max(*y).max(*k) <= 0.02,
                    _ => return None,
                };
                let colour = srgb(&n)?;
                if op.operator.chars().all(char::is_uppercase) {
                    state.white_stroke = white;
                    state.stroke = colour;
                } else {
                    state.white_fill = white;
                    state.fill = colour;
                }
            }
            "m" | "l" => {
                let n = numbers()?;
                let [x, y] = n.as_slice() else {
                    return None;
                };
                let p = state.point(*x, *y)?;
                if op.operator == "m" {
                    subpaths += 1;
                    start = Some(p);
                } else if let Some(previous) = current {
                    segments.push((previous, p));
                }
                straight |= op.operator == "l";
                current = Some(p);
                points.push(p);
                rectangular = false;
            }
            "re" => {
                let n = numbers()?;
                let [x, y, w, h] = n.as_slice() else {
                    return None;
                };
                let p = [
                    state.point(*x, *y)?,
                    state.point(x + w, *y)?,
                    state.point(x + w, y + h)?,
                    state.point(*x, y + h)?,
                ];
                subpaths += 1;
                rectangular = points.is_empty();
                straight = true;
                for i in 0..4 {
                    segments.push((p[i], p[(i + 1) % 4]));
                }
                points.extend(p);
                current = Some(p[0]);
                start = current;
            }
            "h" => {
                if let (Some(a), Some(b)) = (current, start) {
                    segments.push((a, b));
                    current = Some(b);
                }
            }
            "c" | "v" | "y" => {
                // A curve's control points do not describe a table rule. Never
                // infer a closed cell from the straight portions only: the
                // whole path contributes no edges, and cannot be a clip.
                let n = numbers()?;
                let [.., x, y] = n.as_slice() else {
                    return None;
                };
                let p = state.point(*x, *y)?;
                current = Some(p);
                points.push(p);
                curved = true;
                rectangular = false;
            }
            "W" | "W*" => {
                pending_clip = true;
            }
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                let bounds = points.iter().fold(
                    [
                        f32::INFINITY,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::NEG_INFINITY,
                    ],
                    |a, p| {
                        [
                            a[0].min(p[0]),
                            a[1].min(p[1]),
                            a[2].max(p[0]),
                            a[3].max(p[1]),
                        ]
                    },
                );
                let clipping = pending_clip;
                if pending_clip {
                    let outlined =
                        subpaths == 1 && charts::closed_rectangle(&points, &segments, bounds);
                    if (!rectangular && !outlined) || curved {
                        state.shaped_clip = true;
                    }
                    state.clip = [
                        state.clip[0].max(bounds[0]),
                        state.clip[1].max(bounds[1]),
                        state.clip[2].min(bounds[2]),
                        state.clip[3].min(bounds[3]),
                    ];
                    pending_clip = false;
                }
                let fill = matches!(
                    op.operator.as_str(),
                    "f" | "F" | "f*" | "B" | "B*" | "b" | "b*"
                ) && !state.white_fill;
                let stroke = matches!(op.operator.as_str(), "S" | "s" | "B" | "B*" | "b" | "b*")
                    && !state.white_stroke;
                if stroke && !curved && !state.shaped_clip {
                    for &(a, b) in &segments {
                        if state.inside(a)
                            && state.inside(b)
                            && let Some(e) = edge(a, b)
                        {
                            output.push(e);
                        }
                    }
                }
                // Office exporters often paint rules as narrow polygons,
                // including bevelled corners, rather than stroke a line.
                if fill && !curved && !state.shaped_clip && points.iter().all(|&p| state.inside(p))
                {
                    let [x0, y0, x1, y1] = bounds;
                    if x1 - x0 >= 24.
                        && y1 - y0 >= 7.
                        && !clipping
                        && subpaths == 1
                        && fills.len() <= MAX_BOXES
                        && charts::closed_rectangle(&points, &segments, bounds)
                    {
                        fills.push(bounds);
                    }
                    if y1 - y0 <= 1.5 && x1 - x0 >= 3.0 {
                        output.push(Edge {
                            horizontal: true,
                            position: (y0 + y1) / 2.0,
                            start: x0,
                            end: x1,
                        });
                    }
                    if x1 - x0 <= 1.5 && y1 - y0 >= 3.0 {
                        output.push(Edge {
                            horizontal: false,
                            position: (x0 + x1) / 2.0,
                            start: y0,
                            end: y1,
                        });
                    }
                }
                // Keep only a single closed axis-aligned rectangular fill.
                // The chart detector additionally requires axes, grid lines,
                // varied bar heights and a separate local clipping rectangle.
                if fill
                    && !curved
                    && !clipping
                    && !state.shaped_clip
                    && subpaths == 1
                    && points.iter().all(|&p| state.inside(p))
                    && charts::rectangle(&points, &segments, bounds)
                    && !bars_overflow
                {
                    if bars.len() >= 2048 {
                        bars.clear();
                        bars_overflow = true;
                    } else {
                        bars.push(Bar {
                            bounds,
                            clip: state.clip,
                        });
                    }
                }
                // A plot's series: a stroked path with a curve or a slanted
                // segment; a filled curve is a shape a plot may not hold.
                let slanted = segments
                    .iter()
                    .any(|(a, b)| (a[0] - b[0]).abs() > 0.3 && (a[1] - b[1]).abs() > 0.3);
                if ((stroke && (curved || slanted)) || (fill && curved))
                    && !clipping
                    && traces.len() < MAX_TRACES
                    && points.iter().all(|&p| state.inside(p))
                {
                    traces.push(Trace {
                        bounds,
                        clip: state.clip,
                        filled: fill && curved,
                    });
                }
                // A chart's frame or background, whatever its colour (often
                // white): it may run past the clip, which bounds the chart.
                let painted = matches!(
                    op.operator.as_str(),
                    "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "S" | "s"
                );
                if painted
                    && !curved
                    && !clipping
                    && subpaths == 1
                    && boxes.len() < MAX_BOXES
                    && bounds[2] - bounds[0] >= BOX_MIN[0]
                    && bounds[3] - bounds[1] >= BOX_MIN[1]
                    && charts::closed_rectangle(&points, &segments, bounds)
                {
                    boxes.push(bounds);
                }
                // A compact filled shape, curved or not, or a stroked ring
                // may be a bullet; a stroked shape with straight sides is a
                // checkbox or a frame.
                let [x0, y0, x1, y1] = bounds;
                let (width, height) = (x1 - x0, y1 - y0);
                if (fill || (stroke && curved && !straight))
                    && !clipping
                    && marks.len() < MAX_MARKS
                    && (MARK_MIN..=MARK_MAX).contains(&width)
                    && (MARK_MIN..=MARK_MAX).contains(&height)
                    && width.max(height) <= width.min(height) * 1.5
                    && points.iter().all(|&p| state.inside(p))
                {
                    marks.push(Mark {
                        x0,
                        y0,
                        x1,
                        y1,
                        color: if fill { state.fill } else { state.stroke },
                    });
                }
                if output.len() > MAX_EDGES {
                    return None;
                }
                points.clear();
                segments.clear();
                current = None;
                start = None;
                rectangular = false;
                curved = false;
                straight = false;
                subpaths = 0;
            }
            "gs" if op
                .operands
                .first()
                .and_then(|name| name.as_name().ok())
                .is_some_and(|name| resources.states.contains(name)) => {}
            "Do" if op
                .operands
                .first()
                .and_then(|name| name.as_name().ok())
                .is_some_and(|name| resources.images.contains(name)) => {}
            // Unknown resource colours, transparency, Forms and shading make
            // a geometrical table verdict unsafe. Text can still be recovered.
            // A logo in a margin cannot supply rules in the page body.
            // Only use the body rules; never infer a chart from this pass.
            "Do" => {
                let name = op.operands.first()?.as_name().ok()?;
                let [x0, y0, x1, y1] = *resources.forms.get(name)?;
                let mut low = f32::INFINITY;
                let mut high = f32::NEG_INFINITY;
                for [x, y] in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
                    let [_, v] = state.point(x, y)?;
                    low = low.min(v);
                    high = high.max(v);
                }
                if high > frame.height * 0.08 && low < frame.height * 0.92 {
                    return None;
                }
                margin_form = true;
            }
            "gs" | "cs" | "CS" | "sc" | "SC" | "scn" | "SCN" | "sh" | "BI" => return None,
            _ => {}
        }
        if points.len() > MAX_EDGES || segments.len() > MAX_EDGES {
            return None;
        }
    }
    if margin_form {
        output.retain(|edge| {
            let (low, high) = if edge.horizontal {
                (edge.position, edge.position)
            } else {
                (edge.start, edge.end)
            };
            low > frame.height * 0.08 && high < frame.height * 0.92
        });
        marks.clear();
        bars.clear();
        traces.clear();
        boxes.clear();
        fills.clear();
    }
    Some((output, marks, bars, traces, boxes, fills))
}

#[cfg(test)]
fn edges(content: &Content, frame: Frame, resources: &RuleResources) -> Option<Vec<Edge>> {
    shapes(content, frame, resources).map(|(edges, ..)| edges)
}

/// A stable sort of edges. Its comparator is a trait object, so the two
/// orders `merge` sorts by share one compiled sort.
fn sort_edges(edges: &mut [Edge], compare: &mut dyn FnMut(&Edge, &Edge) -> std::cmp::Ordering) {
    edges.sort_by(|a, b| compare(a, b));
}

fn merge(mut edges: Vec<Edge>) -> Vec<Edge> {
    sort_edges(&mut edges, &mut |a, b| {
        a.horizontal
            .cmp(&b.horizontal)
            .then(a.position.total_cmp(&b.position))
            .then(a.start.total_cmp(&b.start))
    });
    let mut bands: Vec<Vec<Edge>> = Vec::new();
    for e in edges {
        if let Some(band) = bands.last_mut()
            && band[0].horizontal == e.horizontal
            && (band[0].position - e.position).abs() <= TOLERANCE
        {
            band.push(e);
        } else {
            bands.push(vec![e]);
        }
    }
    let mut out: Vec<Edge> = Vec::new();
    for mut band in bands {
        sort_edges(&mut band, &mut |a, b| a.start.total_cmp(&b.start));
        let position = band[0].position;
        for mut e in band {
            e.position = position;
            if let Some(last) = out.last_mut()
                && last.horizontal == e.horizontal
                && last.position == e.position
                && e.start <= last.end + TOLERANCE
            {
                last.end = last.end.max(e.end);
            } else {
                out.push(e);
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
pub(super) struct Grid {
    /// Full-height borders for the top row only, if a second header
    /// row introduces additional divisions that run through the body.
    pub group_xs: Vec<f32>,
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
}

/// A table whose rows are bounded by matching horizontal rules (`ys`,
/// ascending) across `[left, right]`, with optional internal full-height
/// vertical dividers (`verticals`, ascending inside `(left, right)`).
#[derive(Clone, Debug)]
pub(super) struct HorizontalBand {
    pub left: f32,
    pub right: f32,
    pub ys: Vec<f32>,
    pub verticals: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct PageMarks {
    pub bullets: Vec<Mark>,
    /// Short, visible, horizontal rules in page coordinates (x0, x1, y).
    pub short_rules: Vec<[f32; 3]>,
}

impl PageMarks {
    fn add_rules(&mut self, edges: &[Edge]) {
        self.short_rules.extend(
            edges
                .iter()
                .filter(|e| e.horizontal && e.end - e.start <= 36.)
                .take(256usize.saturating_sub(self.short_rules.len()))
                .map(|e| [e.start, e.end, e.position]),
        );
    }
}

/// Geometry collected for one page: its visible frame, ruled table grids,
/// horizontal-ruled table bands, and painted list marks.
pub(super) type PageGeometry = (Frame, Vec<Grid>, Vec<HorizontalBand>, PageMarks);

#[cfg(test)]
pub(super) fn grids(content: &Content, frame: Frame, resources: &RuleResources) -> Vec<Grid> {
    page_shapes(content, frame, resources).0
}

/// In a borderless table some producers fill alternate rows one
/// rectangle per cell. Insist on a unique stack of at least three such
/// strips with the very same column edges. The unpainted intervals are
/// rows too. The text pass still checks that the words fit their cells.
fn striped_table(fills: &[[f32; 4]]) -> Option<HorizontalBand> {
    if !(9..=MAX_BOXES).contains(&fills.len()) {
        return None;
    }
    let mut rects = fills.to_vec();
    rects.sort_by(|a, b| a[1].total_cmp(&b[1]).then(a[0].total_cmp(&b[0])));
    let mut ys = Vec::new();
    let mut columns: Vec<f32> = Vec::new();
    for strip in rects.chunk_by(|a, b| (a[1] - b[1]).abs() <= 0.5 && (a[3] - b[3]).abs() <= 0.5) {
        if strip.len() == 1 {
            continue;
        }
        if strip
            .iter()
            .any(|r| (r[1] - strip[0][1]).abs() > 0.5 || (r[3] - strip[0][3]).abs() > 0.5)
        {
            return None;
        }
        if !(3..=32).contains(&strip.len())
            || strip.windows(2).any(|p| (p[0][2] - p[1][0]).abs() > 0.5)
        {
            return None;
        }
        let mut edges = vec![strip[0][0]];
        edges.extend(strip.iter().map(|b| b[2]));
        if columns.is_empty() {
            columns = edges;
        } else if columns.len() != edges.len()
            || columns.iter().zip(edges).any(|(a, b)| (a - b).abs() > 0.5)
        {
            return None;
        }
        if let Some(&last) = ys.last()
            && !(7.0..=160.0).contains(&(strip[0][1] - last))
        {
            return None;
        }
        ys.extend([strip[0][1], strip[0][3]]);
    }
    if ys.len() < 6 || (ys.len() - 1) * (columns.len() - 1) > 4096 {
        return None;
    }
    Some(HorizontalBand {
        left: columns[0],
        right: *columns.last()?,
        ys,
        verticals: columns[1..columns.len() - 1].to_vec(),
    })
}

/// One bounded geometry walk supplies ruled grids, horizontal-ruled table
/// bands, bullet marks and chart candidates.
pub(super) fn page_shapes_and_bands(
    content: &Content,
    frame: Frame,
    resources: &RuleResources,
) -> (Vec<Grid>, Vec<HorizontalBand>, PageMarks, Vec<Chart>) {
    let Some((edges, marks, bars, traces, boxes, fills)) = shapes(content, frame, resources) else {
        return (Vec::new(), Vec::new(), PageMarks::default(), Vec::new());
    };
    let edges = merge(edges);
    let mut charts = charts::detect(&edges, &bars, frame);
    charts::plots(&edges, &bars, &traces, &boxes, frame, &mut charts);
    let grids = detect_grids(&edges);
    let mut bands = detect_horizontal_bands(&edges, &grids, &charts);
    if grids.is_empty()
        && bands.is_empty()
        && charts.is_empty()
        && let Some(band) = striped_table(&fills)
    {
        bands.push(band);
    }
    let mut found = PageMarks {
        bullets: marks,
        short_rules: Vec::new(),
    };
    found.add_rules(&edges);
    (grids, bands, found, charts)
}

/// One bounded geometry walk supplies tables, bullet marks and chart candidates.
#[cfg(test)]
pub(super) fn page_shapes_with_charts(
    content: &Content,
    frame: Frame,
    resources: &RuleResources,
) -> (Vec<Grid>, Vec<Mark>, Vec<Chart>) {
    let (grids, _, marks, charts) = page_shapes_and_bands(content, frame, resources);
    (grids, marks.bullets, charts)
}

#[cfg(test)]
pub(super) fn page_shapes(
    content: &Content,
    frame: Frame,
    resources: &RuleResources,
) -> (Vec<Grid>, Vec<Mark>) {
    let (grids, marks, _) = page_shapes_with_charts(content, frame, resources);
    (grids, marks)
}

#[cfg(test)]
pub(super) fn page_charts(
    content: &Content,
    frame: Frame,
    resources: &RuleResources,
) -> Vec<Chart> {
    page_shapes_with_charts(content, frame, resources).2
}

pub(super) fn concat_matrix(m: [f32; 6], n: [f32; 6]) -> [f32; 6] {
    let [g, h, i, j, k, l] = m;
    let [a, b, c, d, e, f] = n;
    [
        g * a + i * b,
        h * a + j * b,
        g * c + i * d,
        h * c + j * d,
        g * e + i * f + k,
        h * e + j * f + l,
    ]
}

pub(super) fn transform_point(m: [f32; 6], x: f32, y: f32) -> Option<[f32; 2]> {
    let p = [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
    p.iter()
        .all(|v| v.is_finite() && v.abs() < 1_000_000.0)
        .then_some(p)
}

fn matrix_array(value: &Object) -> Option<[f32; 6]> {
    let values = value.as_array().ok()?;
    if values.len() != 6 {
        return None;
    }
    let mut m = [0.0; 6];
    for (to, from) in m.iter_mut().zip(values) {
        *to = from.as_float().ok()?;
    }
    m.iter()
        .all(|v| v.is_finite() && v.abs() < 1_000_000.0)
        .then_some(m)
}

fn requires_compositing(stream: &lopdf::Stream) -> bool {
    let dict = &stream.dict;
    dict.has(b"SMask")
        || dict.has(b"Mask")
        || dict
            .get(b"ImageMask")
            .and_then(Object::as_bool)
            .unwrap_or(false)
}

fn collect_page_resources(pdf: &lopdf::Document, page_id: ObjectId) -> Vec<&lopdf::Dictionary> {
    let Ok((direct, ids)) = pdf.get_page_resources(page_id) else {
        return Vec::new();
    };
    direct
        .into_iter()
        .chain(ids.iter().filter_map(|id| pdf.get_dictionary(*id).ok()))
        .collect()
}

fn form_local_resources<'a>(
    pdf: &'a lopdf::Document,
    stream: &'a lopdf::Stream,
    fallback: &[&'a lopdf::Dictionary],
) -> Option<Vec<&'a lopdf::Dictionary>> {
    if stream.dict.has(b"Resources") {
        pdf.get_dict_in_dict(&stream.dict, b"Resources")
            .ok()
            .map(|dict| vec![dict])
    } else {
        Some(fallback.to_vec())
    }
}

/// Detect vector charts and composited masked-raster figures embedded inside
/// Form XObjects invoked on a page (for example LaTeX `\includegraphics{fig.pdf}`
/// from R/ggplot2, matplotlib or Illustrator). Root table grids never descend
/// into Form XObjects; this walk supplies figure candidates only.
pub(super) fn form_figures(
    pdf: &lopdf::Document,
    page_id: ObjectId,
    content: &Content,
    frame: Frame,
) -> Vec<FormFigure> {
    if content.operations.len() > 200_000 {
        return Vec::new();
    }
    let resources = collect_page_resources(pdf, page_id);
    if resources.is_empty() {
        return Vec::new();
    }
    #[derive(Clone, Copy)]
    struct Walk {
        matrix: [f32; 6],
        clip: [f32; 4],
    }
    let mut state = Walk {
        matrix: [1., 0., 0., 1., -frame.x, -frame.y],
        clip: [0., 0., frame.width, frame.height],
    };
    let mut stack = Vec::new();
    let mut path_bounds: Option<[f32; 4]> = None;
    let mut pending_clip = false;
    let mut figures = Vec::new();
    let mut non_figure_forms = HashSet::<ObjectId>::new();
    let mut form_invocations = 0usize;

    let extend = |bounds: &mut Option<[f32; 4]>, p: [f32; 2]| {
        *bounds = Some(match *bounds {
            Some([x0, y0, x1, y1]) => [x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1])],
            None => [p[0], p[1], p[0], p[1]],
        });
    };

    for op in &content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    break;
                }
                stack.push(state);
            }
            "Q" => {
                let Some(saved) = stack.pop() else {
                    break;
                };
                state = saved;
            }
            "cm" => {
                if let Some(n) = numbers()
                    && let [a, b, c, d, e, f] = n.as_slice()
                {
                    state.matrix = concat_matrix(state.matrix, [*a, *b, *c, *d, *e, *f]);
                }
            }
            "m" | "l" => {
                if let Some(n) = numbers()
                    && let [x, y] = n.as_slice()
                    && let Some(p) = transform_point(state.matrix, *x, *y)
                {
                    extend(&mut path_bounds, p);
                }
            }
            "re" => {
                if let Some(n) = numbers()
                    && let [x, y, w, h] = n.as_slice()
                {
                    for (px, py) in [(*x, *y), (*x + *w, *y), (*x + *w, *y + *h), (*x, *y + *h)] {
                        if let Some(p) = transform_point(state.matrix, px, py) {
                            extend(&mut path_bounds, p);
                        }
                    }
                }
            }
            "c" | "v" | "y" => {
                if let Some(n) = numbers()
                    && let [.., x, y] = n.as_slice()
                    && let Some(p) = transform_point(state.matrix, *x, *y)
                {
                    extend(&mut path_bounds, p);
                }
            }
            "W" | "W*" => {
                pending_clip = true;
            }
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                if pending_clip {
                    if let Some(b) = path_bounds {
                        state.clip = [
                            state.clip[0].max(b[0]),
                            state.clip[1].max(b[1]),
                            state.clip[2].min(b[2]),
                            state.clip[3].min(b[3]),
                        ];
                    }
                    pending_clip = false;
                }
                path_bounds = None;
            }
            "Do" => {
                if figures.len() >= 16 || form_invocations >= 256 {
                    break;
                }
                let Some(name) = op.operands.first().and_then(|v| v.as_name().ok()) else {
                    continue;
                };
                let Some(obj) = super::named_resource(pdf, &resources, b"XObject", name) else {
                    continue;
                };
                let Ok(id) = obj.as_reference() else {
                    continue;
                };
                if non_figure_forms.contains(&id) {
                    continue;
                }
                let Ok(stream) = pdf.get_object(id).and_then(Object::as_stream) else {
                    continue;
                };
                if stream.dict.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Form") {
                    continue;
                }
                let Some(bbox) = stream
                    .dict
                    .get(b"BBox")
                    .ok()
                    .and_then(|v| resolved(pdf, v))
                    .and_then(rectangle)
                else {
                    continue;
                };
                let form_matrix = match stream
                    .dict
                    .get(b"Matrix")
                    .ok()
                    .and_then(|v| resolved(pdf, v))
                {
                    Some(obj) => {
                        let Some(m) = matrix_array(obj) else {
                            continue;
                        };
                        concat_matrix(state.matrix, m)
                    }
                    None => state.matrix,
                };
                let corners = [
                    transform_point(form_matrix, bbox[0], bbox[1]),
                    transform_point(form_matrix, bbox[2], bbox[1]),
                    transform_point(form_matrix, bbox[2], bbox[3]),
                    transform_point(form_matrix, bbox[0], bbox[3]),
                ];
                let (Some(c0), Some(c1), Some(c2), Some(c3)) =
                    (corners[0], corners[1], corners[2], corners[3])
                else {
                    continue;
                };
                let x0 = c0[0]
                    .min(c1[0])
                    .min(c2[0])
                    .min(c3[0])
                    .max(state.clip[0])
                    .max(0.);
                let y0 = c0[1]
                    .min(c1[1])
                    .min(c2[1])
                    .min(c3[1])
                    .max(state.clip[1])
                    .max(0.);
                let x1 = c0[0]
                    .max(c1[0])
                    .max(c2[0])
                    .max(c3[0])
                    .min(state.clip[2])
                    .min(frame.width);
                let y1 = c0[1]
                    .max(c1[1])
                    .max(c2[1])
                    .max(c3[1])
                    .min(state.clip[3])
                    .min(frame.height);
                let area = (x1 - x0) * (y1 - y0);
                if x1 - x0 < 50. || y1 - y0 < 30. || area > frame.width * frame.height * 0.85 {
                    continue;
                }
                form_invocations += 1;
                if let Some(figure) = analyze_form_figure(
                    pdf,
                    id,
                    stream,
                    &resources,
                    bbox,
                    form_matrix,
                    [x0, y0, x1, y1],
                ) {
                    figures.push(figure);
                } else {
                    non_figure_forms.insert(id);
                }
            }
            _ => {}
        }
    }
    figures
}

fn analyze_form_figure(
    pdf: &lopdf::Document,
    id: ObjectId,
    stream: &lopdf::Stream,
    parent_resources: &[&lopdf::Dictionary],
    bbox: [f32; 4],
    form_matrix: [f32; 6],
    page_rect: [f32; 4],
) -> Option<FormFigure> {
    let bytes = super::decoded(stream).ok()?;
    let form_content = Content::decode(&bytes).ok()?;
    if form_content.operations.len() > 200_000 {
        return None;
    }
    let form_resources = form_local_resources(pdf, stream, parent_resources)?;
    let form_frame = Frame {
        x: bbox[0],
        y: bbox[1],
        width: bbox[2] - bbox[0],
        height: bbox[3] - bbox[1],
    };
    let is_vector_chart = form_has_chart(pdf, &form_content, form_frame, &form_resources);
    let mut masked_images = Vec::new();
    let mut seen = HashSet::from([id]);
    collect_form_masked_images(
        pdf,
        &form_content,
        &form_resources,
        &mut seen,
        0,
        &mut masked_images,
    );
    if !is_vector_chart && masked_images.is_empty() {
        return None;
    }
    let clipped_text = collect_clipped_text_anchors(&form_content, bbox, form_matrix);
    Some(FormFigure {
        chart: Chart {
            x0: page_rect[0],
            y0: page_rect[1],
            x1: page_rect[2],
            y1: page_rect[3],
            labels: false,
            raster_only: !is_vector_chart,
        },
        masked_images,
        clipped_text,
    })
}

fn collect_form_masked_images(
    pdf: &lopdf::Document,
    content: &Content,
    resources: &[&lopdf::Dictionary],
    seen_forms: &mut HashSet<ObjectId>,
    depth: usize,
    out: &mut Vec<ObjectId>,
) {
    if depth > 8 || content.operations.len() > 200_000 {
        return;
    }
    for op in &content.operations {
        if op.operator != "Do" {
            continue;
        }
        let Some(name) = op.operands.first().and_then(|v| v.as_name().ok()) else {
            continue;
        };
        let Some(obj) = super::named_resource(pdf, resources, b"XObject", name) else {
            continue;
        };
        let Ok(id) = obj.as_reference() else {
            continue;
        };
        let Ok(stream) = pdf.get_object(id).and_then(Object::as_stream) else {
            continue;
        };
        match stream.dict.get(b"Subtype").and_then(Object::as_name).ok() {
            Some(b"Image") => {
                if requires_compositing(stream) && !out.contains(&id) {
                    out.push(id);
                }
            }
            Some(b"Form") if seen_forms.insert(id) => {
                if let (Ok(bytes), Some(local)) = (
                    super::decoded(stream),
                    form_local_resources(pdf, stream, resources),
                ) && let Ok(nested) = Content::decode(&bytes)
                {
                    collect_form_masked_images(pdf, &nested, &local, seen_forms, depth + 1, out);
                }
                seen_forms.remove(&id);
            }
            _ => {}
        }
    }
}

/// Inspect a Form XObject's own drawing operators for a vector chart (bars or
/// stroked curve series on evenly-spaced gridlines/axes). Supports ICCBased
/// and Calibrated color spaces as well as normal-blend translucent graphics
/// states commonly emitted by R/ggplot2 and matplotlib.
fn form_has_chart(
    pdf: &lopdf::Document,
    content: &Content,
    frame: Frame,
    resources: &[&lopdf::Dictionary],
) -> bool {
    #[derive(Clone, Copy)]
    struct FormState {
        matrix: [f32; 6],
        clip: [f32; 4],
        shaped_clip: bool,
        fill_space: super::sanitize::ColorSpace,
        stroke_space: super::sanitize::ColorSpace,
        white_fill: bool,
        white_stroke: bool,
        fill_alpha: f32,
        stroke_alpha: f32,
    }
    let mut state = FormState {
        matrix: [1., 0., 0., 1., -frame.x, -frame.y],
        clip: [0., 0., frame.width, frame.height],
        shaped_clip: false,
        fill_space: super::sanitize::ColorSpace::Gray,
        stroke_space: super::sanitize::ColorSpace::Gray,
        white_fill: false,
        white_stroke: false,
        fill_alpha: 1.0,
        stroke_alpha: 1.0,
    };
    let mut stack = Vec::new();
    let mut rect_points = Vec::<[f32; 2]>::new();
    let mut rect_segments = Vec::new();
    let mut axis_segments = Vec::new();
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut point_count = 0usize;
    let mut current: Option<[f32; 2]> = None;
    let mut start: Option<[f32; 2]> = None;
    let mut rectangular = false;
    let mut pending_clip = false;
    let mut curved = false;
    let mut slanted = false;
    let mut subpaths = 0usize;

    let mut edges = Vec::new();
    let mut bars = Vec::new();
    let mut bars_overflow = false;
    let mut traces = Vec::new();
    let mut boxes = Vec::new();

    let push_segment = |a: [f32; 2],
                        b: [f32; 2],
                        slanted: &mut bool,
                        axis_segments: &mut Vec<([f32; 2], [f32; 2])>,
                        rect_segments: &mut Vec<([f32; 2], [f32; 2])>| {
        if (a[0] - b[0]).abs() > 0.3 && (a[1] - b[1]).abs() > 0.3 {
            *slanted = true;
        } else if edge(a, b).is_some() && axis_segments.len() < MAX_EDGES {
            axis_segments.push((a, b));
        }
        if rect_segments.len() < 12 {
            rect_segments.push((a, b));
        }
    };

    for op in &content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    return false;
                }
                stack.push(state);
            }
            "Q" => {
                let Some(saved) = stack.pop() else {
                    return false;
                };
                state = saved;
            }
            "cm" => {
                let Some(n) = numbers() else {
                    return false;
                };
                let [a, b, c, d, e, f] = n.as_slice() else {
                    return false;
                };
                state.matrix = concat_matrix(state.matrix, [*a, *b, *c, *d, *e, *f]);
            }
            "g" | "rg" | "k" => {
                let space = match op.operator.as_str() {
                    "g" => super::sanitize::ColorSpace::Gray,
                    "rg" => super::sanitize::ColorSpace::Rgb,
                    _ => super::sanitize::ColorSpace::Cmyk,
                };
                state.fill_space = space;
                state.white_fill = space.white(&op.operands);
            }
            "G" | "RG" | "K" => {
                let space = match op.operator.as_str() {
                    "G" => super::sanitize::ColorSpace::Gray,
                    "RG" => super::sanitize::ColorSpace::Rgb,
                    _ => super::sanitize::ColorSpace::Cmyk,
                };
                state.stroke_space = space;
                state.white_stroke = space.white(&op.operands);
            }
            "cs" | "CS" => {
                let space = op
                    .operands
                    .last()
                    .and_then(|v| v.as_name().ok())
                    .map(|name| super::sanitize::ColorSpace::named(pdf, resources, name))
                    .unwrap_or(super::sanitize::ColorSpace::Unknown);
                if op.operator == "cs" {
                    state.fill_space = space;
                    state.white_fill = false;
                } else {
                    state.stroke_space = space;
                    state.white_stroke = false;
                }
            }
            "sc" | "scn" => {
                state.white_fill = state.fill_space.white(&op.operands);
            }
            "SC" | "SCN" => {
                state.white_stroke = state.stroke_space.white(&op.operands);
            }
            "gs" => {
                let gs = op
                    .operands
                    .last()
                    .and_then(|v| v.as_name().ok())
                    .and_then(|name| super::named_resource(pdf, resources, b"ExtGState", name))
                    .and_then(|v| resolved(pdf, v))
                    .and_then(|v| v.as_dict().ok());
                let Some(gs) = gs else {
                    continue;
                };
                if let Ok(v) = gs.get(b"ca")
                    && let Ok(a) = v.as_float()
                    && a.is_finite()
                {
                    state.fill_alpha = a;
                }
                if let Ok(v) = gs.get(b"CA")
                    && let Ok(a) = v.as_float()
                    && a.is_finite()
                {
                    state.stroke_alpha = a;
                }
            }
            "m" | "l" => {
                let Some(n) = numbers() else {
                    return false;
                };
                let [x, y] = n.as_slice() else {
                    return false;
                };
                let Some(p) = transform_point(state.matrix, *x, *y) else {
                    return false;
                };
                if op.operator == "m" {
                    subpaths += 1;
                    start = Some(p);
                } else if let Some(prev) = current {
                    push_segment(
                        prev,
                        p,
                        &mut slanted,
                        &mut axis_segments,
                        &mut rect_segments,
                    );
                }
                current = Some(p);
                bounds = [
                    bounds[0].min(p[0]),
                    bounds[1].min(p[1]),
                    bounds[2].max(p[0]),
                    bounds[3].max(p[1]),
                ];
                point_count += 1;
                if rect_points.len() < 10 {
                    rect_points.push(p);
                }
                rectangular = false;
            }
            "re" => {
                let Some(n) = numbers() else {
                    return false;
                };
                let [x, y, w, h] = n.as_slice() else {
                    return false;
                };
                let Some(p0) = transform_point(state.matrix, *x, *y) else {
                    return false;
                };
                let Some(p1) = transform_point(state.matrix, x + w, *y) else {
                    return false;
                };
                let Some(p2) = transform_point(state.matrix, x + w, y + h) else {
                    return false;
                };
                let Some(p3) = transform_point(state.matrix, *x, y + h) else {
                    return false;
                };
                let p = [p0, p1, p2, p3];
                subpaths += 1;
                rectangular = point_count == 0;
                for i in 0..4 {
                    push_segment(
                        p[i],
                        p[(i + 1) % 4],
                        &mut slanted,
                        &mut axis_segments,
                        &mut rect_segments,
                    );
                }
                for pt in p {
                    bounds = [
                        bounds[0].min(pt[0]),
                        bounds[1].min(pt[1]),
                        bounds[2].max(pt[0]),
                        bounds[3].max(pt[1]),
                    ];
                    point_count += 1;
                    if rect_points.len() < 10 {
                        rect_points.push(pt);
                    }
                }
                current = Some(p[0]);
                start = current;
            }
            "h" => {
                if let (Some(a), Some(b)) = (current, start) {
                    push_segment(a, b, &mut slanted, &mut axis_segments, &mut rect_segments);
                    current = Some(b);
                }
            }
            "c" | "v" | "y" => {
                let Some(n) = numbers() else {
                    return false;
                };
                let [.., x, y] = n.as_slice() else {
                    return false;
                };
                let Some(p) = transform_point(state.matrix, *x, *y) else {
                    return false;
                };
                current = Some(p);
                bounds = [
                    bounds[0].min(p[0]),
                    bounds[1].min(p[1]),
                    bounds[2].max(p[0]),
                    bounds[3].max(p[1]),
                ];
                point_count += 1;
                curved = true;
                rectangular = false;
            }
            "W" | "W*" => {
                pending_clip = true;
            }
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                let clipping = pending_clip;
                if pending_clip {
                    if !rectangular || curved {
                        state.shaped_clip = true;
                    }
                    if point_count > 0 {
                        state.clip = [
                            state.clip[0].max(bounds[0]),
                            state.clip[1].max(bounds[1]),
                            state.clip[2].min(bounds[2]),
                            state.clip[3].min(bounds[3]),
                        ];
                    }
                    pending_clip = false;
                }
                if point_count > 0 {
                    let fill = matches!(
                        op.operator.as_str(),
                        "f" | "F" | "f*" | "B" | "B*" | "b" | "b*"
                    ) && !state.white_fill
                        && state.fill_alpha > 0.01;
                    let stroke =
                        matches!(op.operator.as_str(), "S" | "s" | "B" | "B*" | "b" | "b*")
                            && !state.white_stroke
                            && state.stroke_alpha > 0.01;
                    let inside_clip = |p: [f32; 2]| {
                        p[0] >= state.clip[0] - TOLERANCE
                            && p[0] <= state.clip[2] + TOLERANCE
                            && p[1] >= state.clip[1] - TOLERANCE
                            && p[1] <= state.clip[3] + TOLERANCE
                    };
                    if stroke && !curved && !state.shaped_clip {
                        for &(a, b) in &axis_segments {
                            if inside_clip(a)
                                && inside_clip(b)
                                && let Some(e) = edge(a, b)
                            {
                                edges.push(e);
                            }
                        }
                    }
                    if fill
                        && !curved
                        && !state.shaped_clip
                        && bounds[0] >= state.clip[0] - TOLERANCE
                        && bounds[2] <= state.clip[2] + TOLERANCE
                        && bounds[1] >= state.clip[1] - TOLERANCE
                        && bounds[3] <= state.clip[3] + TOLERANCE
                    {
                        let [x0, y0, x1, y1] = bounds;
                        if y1 - y0 <= 1.5 && x1 - x0 >= 3.0 {
                            edges.push(Edge {
                                horizontal: true,
                                position: (y0 + y1) / 2.0,
                                start: x0,
                                end: x1,
                            });
                        }
                        if x1 - x0 <= 1.5 && y1 - y0 >= 3.0 {
                            edges.push(Edge {
                                horizontal: false,
                                position: (x0 + x1) / 2.0,
                                start: y0,
                                end: y1,
                            });
                        }
                    }
                    if fill
                        && !curved
                        && !clipping
                        && !state.shaped_clip
                        && subpaths == 1
                        && point_count <= 8
                        && bounds[0] >= state.clip[0] - TOLERANCE
                        && bounds[2] <= state.clip[2] + TOLERANCE
                        && bounds[1] >= state.clip[1] - TOLERANCE
                        && bounds[3] <= state.clip[3] + TOLERANCE
                        && charts::rectangle(&rect_points, &rect_segments, bounds)
                        && !bars_overflow
                    {
                        if bars.len() >= 2048 {
                            bars.clear();
                            bars_overflow = true;
                        } else {
                            bars.push(Bar {
                                bounds,
                                clip: state.clip,
                            });
                        }
                    }
                    if ((stroke && (curved || slanted)) || (fill && curved))
                        && !clipping
                        && traces.len() < MAX_TRACES
                    {
                        let clamped = [
                            bounds[0].max(state.clip[0]),
                            bounds[1].max(state.clip[1]),
                            bounds[2].min(state.clip[2]),
                            bounds[3].min(state.clip[3]),
                        ];
                        if clamped[0] < clamped[2] && clamped[1] < clamped[3] {
                            traces.push(Trace {
                                bounds: clamped,
                                clip: state.clip,
                                filled: fill && curved,
                            });
                        }
                    }
                    let painted = matches!(
                        op.operator.as_str(),
                        "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "S" | "s"
                    );
                    if painted
                        && !curved
                        && !clipping
                        && subpaths == 1
                        && point_count <= 8
                        && boxes.len() < MAX_BOXES
                        && bounds[2] - bounds[0] >= BOX_MIN[0]
                        && bounds[3] - bounds[1] >= BOX_MIN[1]
                        && charts::closed_rectangle(&rect_points, &rect_segments, bounds)
                    {
                        boxes.push(bounds);
                    }
                }
                if edges.len() > MAX_EDGES {
                    return false;
                }
                rect_points.clear();
                rect_segments.clear();
                axis_segments.clear();
                bounds = [
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ];
                point_count = 0;
                current = None;
                start = None;
                rectangular = false;
                curved = false;
                slanted = false;
                subpaths = 0;
            }
            _ => {}
        }
    }
    let edges = merge(edges);
    let mut found = charts::detect(&edges, &bars, frame);
    charts::plots(&edges, &bars, &traces, &boxes, frame, &mut found);
    !found.is_empty()
}

fn has_non_empty_text_operand(op: &lopdf::content::Operation) -> bool {
    match op.operator.as_str() {
        "Tj" | "'" => op
            .operands
            .first()
            .and_then(|o| o.as_str().ok())
            .is_some_and(|s| s.iter().any(|&b| !b.is_ascii_whitespace())),
        "\"" => op
            .operands
            .get(2)
            .and_then(|o| o.as_str().ok())
            .is_some_and(|s| s.iter().any(|&b| !b.is_ascii_whitespace())),
        "TJ" => op
            .operands
            .first()
            .and_then(|o| o.as_array().ok())
            .is_some_and(|arr| {
                arr.iter().any(|item| {
                    item.as_str()
                        .ok()
                        .is_some_and(|s| s.iter().any(|&b| !b.is_ascii_whitespace()))
                })
            }),
        _ => false,
    }
}

/// Record page-frame positions of text painted inside a Form XObject outside
/// its `/BBox` (which PDF viewers clip away, e.g. cropped `*_no_title.pdf`
/// plots whose original title still sits in the stream above `/BBox`).
fn collect_clipped_text_anchors(
    content: &Content,
    bbox: [f32; 4],
    form_matrix: [f32; 6],
) -> Vec<[f32; 2]> {
    let mut ctm = [1., 0., 0., 1., 0., 0.];
    let mut stack = Vec::new();
    let mut tm = [1., 0., 0., 1., 0., 0.];
    let mut tlm = [1., 0., 0., 1., 0., 0.];
    let mut leading = 0.0f32;
    let mut anchors = Vec::new();

    for op in &content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    break;
                }
                stack.push(ctm);
            }
            "Q" => {
                let Some(saved) = stack.pop() else {
                    break;
                };
                ctm = saved;
            }
            "cm" => {
                if let Some(n) = numbers()
                    && let [a, b, c, d, e, f] = n.as_slice()
                {
                    ctm = concat_matrix(ctm, [*a, *b, *c, *d, *e, *f]);
                }
            }
            "BT" => {
                tm = [1., 0., 0., 1., 0., 0.];
                tlm = tm;
            }
            "TL" => {
                if let Some(v) = op.operands.first().and_then(|o| o.as_float().ok())
                    && v.is_finite()
                {
                    leading = v;
                }
            }
            "Tm" => {
                if let Some(n) = numbers()
                    && let [a, b, c, d, e, f] = n.as_slice()
                {
                    tm = [*a, *b, *c, *d, *e, *f];
                    tlm = tm;
                }
            }
            "Td" | "TD" => {
                if let Some(n) = numbers()
                    && let [tx, ty] = n.as_slice()
                {
                    if op.operator == "TD" {
                        leading = -*ty;
                    }
                    tlm = concat_matrix(tlm, [1., 0., 0., 1., *tx, *ty]);
                    tm = tlm;
                }
            }
            "T*" => {
                tlm = concat_matrix(tlm, [1., 0., 0., 1., 0., -leading]);
                tm = tlm;
            }
            "Tj" | "TJ" | "'" | "\"" => {
                if matches!(op.operator.as_str(), "'" | "\"") {
                    tlm = concat_matrix(tlm, [1., 0., 0., 1., 0., -leading]);
                    tm = tlm;
                }
                if anchors.len() < 64
                    && has_non_empty_text_operand(op)
                    && let Some([lx, ly]) = transform_point(concat_matrix(ctm, tm), 0., 0.)
                    && (lx < bbox[0] - 1.0
                        || lx > bbox[2] + 1.0
                        || ly < bbox[1] - 1.0
                        || ly > bbox[3] + 1.0)
                    && let Some(page_pt) = transform_point(form_matrix, lx, ly)
                {
                    anchors.push(page_pt);
                }
            }
            _ => {}
        }
    }
    anchors
}

fn detect_grids(edges: &[Edge]) -> Vec<Grid> {
    let mut groups: Vec<Vec<Edge>> = Vec::new();
    for &e in edges
        .iter()
        .filter(|e| e.horizontal && e.end - e.start >= 40.0)
    {
        if let Some(group) = groups.iter_mut().find(|group| {
            (group[0].start - e.start).abs() <= TOLERANCE
                && (group[0].end - e.end).abs() <= TOLERANCE
        }) {
            group.push(e);
        } else {
            groups.push(vec![e]);
        }
        if groups.len() > 128 {
            return Vec::new();
        }
    }
    let mut grids = Vec::new();
    for group in groups {
        let first = group[0];
        let verticals = edges
            .iter()
            .filter(|e| {
                !e.horizontal
                    && e.position >= first.start - TOLERANCE
                    && e.position <= first.end + TOLERANCE
            })
            .collect::<Vec<_>>();
        let mut ys = group.iter().map(|e| e.position).collect::<Vec<_>>();
        ys.sort_by(f32::total_cmp);
        // Separately ruled boxes of the same width (a table and a bordered
        // block below it) share a width group; only rules joined by a
        // vertical border belong to one grid.
        let mut runs: Vec<Vec<f32>> = Vec::new();
        for y in ys {
            if let Some(run) = runs.last_mut()
                && verticals
                    .iter()
                    .any(|e| e.start <= run[run.len() - 1] + TOLERANCE && e.end >= y - TOLERANCE)
            {
                run.push(y);
            } else {
                runs.push(vec![y]);
            }
        }
        for ys in runs {
            if !(3..=513).contains(&ys.len()) {
                continue;
            }
            let mut xs = verticals
                .iter()
                .filter(|e| e.start <= ys[0] + TOLERANCE && e.end >= ys[ys.len() - 1] - TOLERANCE)
                .map(|e| e.position)
                .collect::<Vec<_>>();
            xs.sort_by(f32::total_cmp);
            if !(3..=33).contains(&xs.len())
                || (xs.len() - 1) * (ys.len() - 1) > 4096
                || (xs[0] - first.start).abs() > TOLERANCE
                || (xs[xs.len() - 1] - first.end).abs() > TOLERANCE
                || xs.windows(2).any(|w| w[1] - w[0] < 4.0)
                || ys.windows(2).any(|w| w[1] - w[0] < 4.0)
            {
                continue;
            }
            // A shared group label above several fields stops the inner
            // rules precisely one row short of the top. Do not mistake
            // isolated ticks or dividers spanning a few rows for columns.
            let mut group_xs = Vec::new();
            if ys.len() >= 5 {
                let mut extra = verticals
                    .iter()
                    .filter(|e| {
                        e.start <= ys[0] + TOLERANCE
                            && (e.end - ys[ys.len() - 2]).abs() <= TOLERANCE
                    })
                    .map(|e| e.position)
                    .collect::<Vec<_>>();
                if !extra.is_empty()
                    && xs.len() + extra.len() <= 33
                    && (xs.len() + extra.len() - 1) * (ys.len() - 1) <= 4096
                {
                    extra.extend_from_slice(&xs);
                    extra.sort_by(f32::total_cmp);
                    if extra.windows(2).all(|w| w[1] - w[0] >= 4.) {
                        group_xs = std::mem::replace(&mut xs, extra);
                    }
                }
            }
            grids.push(Grid { xs, ys, group_xs });
            if grids.len() > 32 {
                return Vec::new();
            }
        }
    }
    grids
}

/// Horizontal-ruled tables (such as booktabs or survey tables with 0, 1, or
/// partial vertical dividers): at least 3 matching horizontal rules spanning
/// the same `[left, right]` that do not overlap an existing full `Grid` or
/// `Chart`.
fn detect_horizontal_bands(
    edges: &[Edge],
    grids: &[Grid],
    charts: &[Chart],
) -> Vec<HorizontalBand> {
    let mut groups: Vec<Vec<Edge>> = Vec::new();
    for &e in edges
        .iter()
        .filter(|e| e.horizontal && e.end - e.start >= 40.0)
    {
        if let Some(group) = groups.iter_mut().find(|group| {
            (group[0].start - e.start).abs() <= TOLERANCE
                && (group[0].end - e.end).abs() <= TOLERANCE
        }) {
            group.push(e);
        } else {
            groups.push(vec![e]);
        }
        if groups.len() > 128 {
            return Vec::new();
        }
    }
    let mut bands = Vec::new();
    for group in groups {
        if group.len() < 3 {
            continue;
        }
        let left = group.iter().map(|e| e.start).fold(f32::INFINITY, f32::min);
        let right = group
            .iter()
            .map(|e| e.end)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut ys: Vec<f32> = group.iter().map(|e| e.position).collect();
        ys.sort_by(f32::total_cmp);
        ys.dedup_by(|a, b| (*a - *b).abs() <= TOLERANCE);
        // Repeated hairlines at the bottom/top of a table can be one
        // decorative border. Keep the innermost rule of each edge cluster.
        let leading = ys.windows(2).take_while(|w| w[1] - w[0] < 4.).count();
        let trailing = ys.windows(2).rev().take_while(|w| w[1] - w[0] < 4.).count();
        if leading > 2 || trailing > 2 || ys.len() < leading + trailing + 3 {
            continue;
        }
        ys.truncate(ys.len() - trailing);
        ys.drain(..leading);
        if !(3..=513).contains(&ys.len())
            || ys.windows(2).any(|w| w[1] - w[0] < 4.0)
            || (ys[ys.len() - 1] - ys[0]) / (ys.len() - 1) as f32 > 250.0
        {
            continue;
        }
        let bottom = ys[0];
        let top = ys[ys.len() - 1];
        let overlaps_grid = grids.iter().any(|g| {
            left < g.xs[g.xs.len() - 1] - TOLERANCE
                && right > g.xs[0] + TOLERANCE
                && bottom < g.ys[g.ys.len() - 1] - TOLERANCE
                && top > g.ys[0] + TOLERANCE
        });
        let overlaps_chart = charts.iter().any(|c| {
            left < c.x1 - TOLERANCE
                && right > c.x0 + TOLERANCE
                && bottom < c.y1 - TOLERANCE
                && top > c.y0 + TOLERANCE
        });
        if overlaps_grid || overlaps_chart {
            continue;
        }
        let mut verticals: Vec<f32> = edges
            .iter()
            .filter(|e| {
                !e.horizontal
                    && e.position > left + TOLERANCE
                    && e.position < right - TOLERANCE
                    && e.start <= bottom + TOLERANCE
                    && e.end >= top - TOLERANCE
            })
            .map(|e| e.position)
            .collect();
        verticals.sort_by(f32::total_cmp);
        verticals.dedup_by(|a, b| (*a - *b).abs() <= TOLERANCE);
        bands.push(HorizontalBand {
            left,
            right,
            ys,
            verticals,
        });
        if bands.len() > 32 {
            return Vec::new();
        }
    }
    bands
}

/// Detect ruled tables and horizontal-ruled table bands drawn inside non-chart
/// Form XObjects on a page (for example LaTeX `\includegraphics{table.pdf}`
/// exported from Google Sheets, Excel or Illustrator).
pub(super) fn form_tables(
    pdf: &lopdf::Document,
    page_id: ObjectId,
    content: &Content,
    frame: Frame,
    charts: &[Chart],
    marks: &mut PageMarks,
) -> (Vec<Grid>, Vec<HorizontalBand>) {
    if content.operations.len() > 200_000 {
        return (Vec::new(), Vec::new());
    }
    let resources = collect_page_resources(pdf, page_id);
    if resources.is_empty() {
        return (Vec::new(), Vec::new());
    }
    #[derive(Clone, Copy)]
    struct Walk {
        matrix: [f32; 6],
        clip: [f32; 4],
    }
    let mut state = Walk {
        matrix: [1., 0., 0., 1., -frame.x, -frame.y],
        clip: [0., 0., frame.width, frame.height],
    };
    const MAX_FORM_DECODES_PER_PAGE: usize = 64;
    const MAX_FORM_DECODED_BYTES_PER_PAGE: usize = 32 * 1024 * 1024;
    const MAX_FORM_INVOCATIONS_PER_PAGE: usize = 256;

    let mut stack = Vec::new();
    let mut path_bounds: Option<[f32; 4]> = None;
    let mut pending_clip = false;
    let mut grids = Vec::new();
    let mut bands = Vec::new();
    let mut decoded_forms = HashMap::<ObjectId, Option<Content>>::new();
    let mut decoded_bytes = 0usize;
    let mut form_invocations = 0usize;

    let extend = |bounds: &mut Option<[f32; 4]>, p: [f32; 2]| {
        *bounds = Some(match *bounds {
            Some([x0, y0, x1, y1]) => [x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1])],
            None => [p[0], p[1], p[0], p[1]],
        });
    };

    for op in &content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    break;
                }
                stack.push(state);
            }
            "Q" => {
                let Some(saved) = stack.pop() else {
                    break;
                };
                state = saved;
            }
            "cm" => {
                if let Some(n) = numbers()
                    && let [a, b, c, d, e, f] = n.as_slice()
                {
                    state.matrix = concat_matrix(state.matrix, [*a, *b, *c, *d, *e, *f]);
                }
            }
            "m" | "l" => {
                if let Some(n) = numbers()
                    && let [x, y] = n.as_slice()
                    && let Some(p) = transform_point(state.matrix, *x, *y)
                {
                    extend(&mut path_bounds, p);
                }
            }
            "re" => {
                if let Some(n) = numbers()
                    && let [x, y, w, h] = n.as_slice()
                {
                    for (px, py) in [(*x, *y), (*x + *w, *y), (*x + *w, *y + *h), (*x, *y + *h)] {
                        if let Some(p) = transform_point(state.matrix, px, py) {
                            extend(&mut path_bounds, p);
                        }
                    }
                }
            }
            "c" | "v" | "y" => {
                if let Some(n) = numbers()
                    && let [.., x, y] = n.as_slice()
                    && let Some(p) = transform_point(state.matrix, *x, *y)
                {
                    extend(&mut path_bounds, p);
                }
            }
            "W" | "W*" => {
                pending_clip = true;
            }
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                if pending_clip {
                    if let Some(b) = path_bounds {
                        state.clip = [
                            state.clip[0].max(b[0]),
                            state.clip[1].max(b[1]),
                            state.clip[2].min(b[2]),
                            state.clip[3].min(b[3]),
                        ];
                    }
                    pending_clip = false;
                }
                path_bounds = None;
            }
            "Do" => {
                if grids.len() + bands.len() >= 16
                    || form_invocations >= MAX_FORM_INVOCATIONS_PER_PAGE
                {
                    break;
                }
                let Some(name) = op.operands.first().and_then(|v| v.as_name().ok()) else {
                    continue;
                };
                let Some(obj) = super::named_resource(pdf, &resources, b"XObject", name) else {
                    continue;
                };
                let Ok(id) = obj.as_reference() else {
                    continue;
                };
                let Ok(stream) = pdf.get_object(id).and_then(Object::as_stream) else {
                    continue;
                };
                if stream.dict.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Form") {
                    continue;
                }
                let Some(bbox) = stream
                    .dict
                    .get(b"BBox")
                    .ok()
                    .and_then(|v| resolved(pdf, v))
                    .and_then(rectangle)
                else {
                    continue;
                };
                let form_matrix = match stream
                    .dict
                    .get(b"Matrix")
                    .ok()
                    .and_then(|v| resolved(pdf, v))
                {
                    Some(obj) => {
                        let Some(m) = matrix_array(obj) else {
                            continue;
                        };
                        concat_matrix(state.matrix, m)
                    }
                    None => state.matrix,
                };
                let corners = [
                    transform_point(form_matrix, bbox[0], bbox[1]),
                    transform_point(form_matrix, bbox[2], bbox[1]),
                    transform_point(form_matrix, bbox[2], bbox[3]),
                    transform_point(form_matrix, bbox[0], bbox[3]),
                ];
                let (Some(c0), Some(c1), Some(c2), Some(c3)) =
                    (corners[0], corners[1], corners[2], corners[3])
                else {
                    continue;
                };
                let x0 = c0[0]
                    .min(c1[0])
                    .min(c2[0])
                    .min(c3[0])
                    .max(state.clip[0])
                    .max(0.);
                let y0 = c0[1]
                    .min(c1[1])
                    .min(c2[1])
                    .min(c3[1])
                    .max(state.clip[1])
                    .max(0.);
                let x1 = c0[0]
                    .max(c1[0])
                    .max(c2[0])
                    .max(c3[0])
                    .min(state.clip[2])
                    .min(frame.width);
                let y1 = c0[1]
                    .max(c1[1])
                    .max(c2[1])
                    .max(c3[1])
                    .min(state.clip[3])
                    .min(frame.height);
                if x1 - x0 < 40. || y1 - y0 < 20. {
                    continue;
                }
                if charts.iter().any(|c| {
                    x0 < c.x1 - TOLERANCE
                        && x1 > c.x0 + TOLERANCE
                        && y0 < c.y1 - TOLERANCE
                        && y1 > c.y0 + TOLERANCE
                }) {
                    continue;
                }
                form_invocations += 1;
                if !decoded_forms.contains_key(&id) {
                    let parsed = if decoded_forms.len() >= MAX_FORM_DECODES_PER_PAGE
                        || decoded_bytes >= MAX_FORM_DECODED_BYTES_PER_PAGE
                    {
                        None
                    } else if let Ok(bytes) = super::decoded(stream) {
                        decoded_bytes = decoded_bytes.saturating_add(bytes.len());
                        if decoded_bytes <= MAX_FORM_DECODED_BYTES_PER_PAGE {
                            Content::decode(&bytes)
                                .ok()
                                .filter(|c| c.operations.len() <= 200_000)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    decoded_forms.insert(id, parsed);
                }
                let Some(Some(form_content)) = decoded_forms.get(&id) else {
                    continue;
                };
                let Some(raw_edges) = form_rule_edges(
                    pdf,
                    stream,
                    form_content,
                    &resources,
                    form_matrix,
                    [x0, y0, x1, y1],
                ) else {
                    continue;
                };
                let merged = merge(raw_edges);
                marks.add_rules(&merged);
                let form_grids = detect_grids(&merged);
                let form_bands = detect_horizontal_bands(&merged, &form_grids, charts);
                grids.extend(form_grids);
                bands.extend(form_bands);
            }
            _ => {}
        }
    }
    (grids, bands)
}

/// Extract axis-aligned non-white stroked/thin-filled rule edges from a Form
/// XObject, transformed directly into page `Frame` coordinates. Returns `None`
/// if the Form draws curves or slanted lines (indicating a vector diagram/chart
/// rather than a table).
fn form_rule_edges(
    pdf: &lopdf::Document,
    stream: &lopdf::Stream,
    form_content: &Content,
    parent_resources: &[&lopdf::Dictionary],
    form_matrix: [f32; 6],
    form_clip: [f32; 4],
) -> Option<Vec<Edge>> {
    let form_resources = form_local_resources(pdf, stream, parent_resources)?;
    #[derive(Clone, Copy)]
    struct RuleState {
        matrix: [f32; 6],
        clip: [f32; 4],
        white_fill: bool,
        white_stroke: bool,
        fill_space: super::sanitize::ColorSpace,
        stroke_space: super::sanitize::ColorSpace,
    }
    let mut state = RuleState {
        matrix: form_matrix,
        clip: form_clip,
        white_fill: false,
        white_stroke: false,
        fill_space: super::sanitize::ColorSpace::Gray,
        stroke_space: super::sanitize::ColorSpace::Gray,
    };
    let mut stack = Vec::new();
    let mut segments: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut path_bounds: Option<[f32; 4]> = None;
    let mut current: Option<[f32; 2]> = None;
    let mut start: Option<[f32; 2]> = None;
    let mut pending_clip = false;
    let mut subpaths = 0usize;
    let mut rectangular = false;
    let mut output = Vec::new();

    let extend = |bounds: &mut Option<[f32; 4]>, p: [f32; 2]| {
        *bounds = Some(match *bounds {
            Some([x0, y0, x1, y1]) => [x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1])],
            None => [p[0], p[1], p[0], p[1]],
        });
    };
    let clip_edge = |e: Edge, clip: [f32; 4]| -> Option<Edge> {
        if e.horizontal {
            if e.position < clip[1] - TOLERANCE || e.position > clip[3] + TOLERANCE {
                return None;
            }
            let s = e.start.max(clip[0]);
            let t = e.end.min(clip[2]);
            (t - s > 3.0).then_some(Edge {
                horizontal: true,
                position: e.position,
                start: s,
                end: t,
            })
        } else {
            if e.position < clip[0] - TOLERANCE || e.position > clip[2] + TOLERANCE {
                return None;
            }
            let s = e.start.max(clip[1]);
            let t = e.end.min(clip[3]);
            (t - s > 3.0).then_some(Edge {
                horizontal: false,
                position: e.position,
                start: s,
                end: t,
            })
        }
    };

    for op in &form_content.operations {
        let numbers = || {
            op.operands
                .iter()
                .map(Object::as_float)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        };
        match op.operator.as_str() {
            "q" => {
                if stack.len() >= 64 {
                    return None;
                }
                stack.push(state);
            }
            "Q" => {
                state = stack.pop()?;
            }
            "cm" => {
                let n = numbers()?;
                let [a, b, c, d, e, f] = n.as_slice() else {
                    return None;
                };
                state.matrix = concat_matrix(state.matrix, [*a, *b, *c, *d, *e, *f]);
            }
            "g" | "rg" | "k" => {
                let space = match op.operator.as_str() {
                    "g" => super::sanitize::ColorSpace::Gray,
                    "rg" => super::sanitize::ColorSpace::Rgb,
                    _ => super::sanitize::ColorSpace::Cmyk,
                };
                state.fill_space = space;
                state.white_fill = space.white(&op.operands);
            }
            "G" | "RG" | "K" => {
                let space = match op.operator.as_str() {
                    "G" => super::sanitize::ColorSpace::Gray,
                    "RG" => super::sanitize::ColorSpace::Rgb,
                    _ => super::sanitize::ColorSpace::Cmyk,
                };
                state.stroke_space = space;
                state.white_stroke = space.white(&op.operands);
            }
            "cs" | "CS" => {
                let space = op
                    .operands
                    .last()
                    .and_then(|v| v.as_name().ok())
                    .map(|name| super::sanitize::ColorSpace::named(pdf, &form_resources, name))
                    .unwrap_or(super::sanitize::ColorSpace::Unknown);
                if op.operator == "cs" {
                    state.fill_space = space;
                    state.white_fill = false;
                } else {
                    state.stroke_space = space;
                    state.white_stroke = false;
                }
            }
            "sc" | "scn" => state.white_fill = state.fill_space.white(&op.operands),
            "SC" | "SCN" => state.white_stroke = state.stroke_space.white(&op.operands),
            "m" | "l" => {
                let n = numbers()?;
                let [x, y] = n.as_slice() else {
                    return None;
                };
                let p = transform_point(state.matrix, *x, *y)?;
                if op.operator == "m" {
                    subpaths += 1;
                    start = Some(p);
                } else if let Some(prev) = current {
                    if (prev[0] - p[0]).abs() > 0.3 && (prev[1] - p[1]).abs() > 0.3 {
                        return None;
                    }
                    segments.push((prev, p));
                }
                current = Some(p);
                extend(&mut path_bounds, p);
                rectangular = false;
            }
            "re" => {
                let n = numbers()?;
                let [x, y, w, h] = n.as_slice() else {
                    return None;
                };
                let p = [
                    transform_point(state.matrix, *x, *y)?,
                    transform_point(state.matrix, x + w, *y)?,
                    transform_point(state.matrix, x + w, y + h)?,
                    transform_point(state.matrix, *x, y + h)?,
                ];
                subpaths += 1;
                rectangular = segments.is_empty();
                for i in 0..4 {
                    segments.push((p[i], p[(i + 1) % 4]));
                    extend(&mut path_bounds, p[i]);
                }
                current = Some(p[0]);
                start = current;
            }
            "h" => {
                if let (Some(a), Some(b)) = (current, start) {
                    if (a[0] - b[0]).abs() > 0.3 && (a[1] - b[1]).abs() > 0.3 {
                        return None;
                    }
                    segments.push((a, b));
                    current = Some(b);
                }
            }
            "c" | "v" | "y" => return None,
            "W" | "W*" => pending_clip = true,
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                if pending_clip {
                    if let Some(b) = path_bounds {
                        state.clip = [
                            state.clip[0].max(b[0]),
                            state.clip[1].max(b[1]),
                            state.clip[2].min(b[2]),
                            state.clip[3].min(b[3]),
                        ];
                    }
                    pending_clip = false;
                }
                if matches!(op.operator.as_str(), "s" | "b" | "b*")
                    && let (Some(a), Some(b)) = (current, start)
                {
                    segments.push((a, b));
                }
                let strokes = matches!(op.operator.as_str(), "S" | "s" | "B" | "B*" | "b" | "b*");
                let fills = matches!(
                    op.operator.as_str(),
                    "f" | "F" | "f*" | "B" | "B*" | "b" | "b*"
                );
                if strokes && !state.white_stroke {
                    for &(a, b) in &segments {
                        if let Some(e) = edge(a, b).and_then(|e| clip_edge(e, state.clip)) {
                            output.push(e);
                        }
                    }
                }
                if fills
                    && !state.white_fill
                    && subpaths == 1
                    && (rectangular || segments.len() == 4)
                    && let Some([x0, y0, x1, y1]) = path_bounds
                {
                    let (w, h) = (x1 - x0, y1 - y0);
                    if h <= 3.0 && w > 3.0 {
                        if let Some(e) = clip_edge(
                            Edge {
                                horizontal: true,
                                position: (y0 + y1) / 2.0,
                                start: x0,
                                end: x1,
                            },
                            state.clip,
                        ) {
                            output.push(e);
                        }
                    } else if w <= 3.0
                        && h > 3.0
                        && let Some(e) = clip_edge(
                            Edge {
                                horizontal: false,
                                position: (x0 + x1) / 2.0,
                                start: y0,
                                end: y1,
                            },
                            state.clip,
                        )
                    {
                        output.push(e);
                    }
                }
                segments.clear();
                path_bounds = None;
                current = None;
                start = None;
                subpaths = 0;
                rectangular = false;
            }
            "Do" | "sh" | "BI" => return None,
            _ => {}
        }
        if segments.len() > MAX_EDGES || output.len() > MAX_EDGES {
            return None;
        }
    }
    (!output.is_empty()).then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed_edges(bytes: &[u8], frame: Frame) -> Option<Vec<Edge>> {
        edges(
            &Content::decode(bytes).unwrap(),
            frame,
            &RuleResources::default(),
        )
    }

    #[test]
    fn bullet_sized_marks_are_filled_shapes_or_rings_in_their_colour() {
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        let marks = |bytes: &str| {
            shapes(
                &Content::decode(bytes.as_bytes()).unwrap(),
                frame,
                &RuleResources::default(),
            )
            .unwrap()
            .1
            .iter()
            .map(|m| (m.x0, m.y0, m.color))
            .collect::<Vec<_>>()
        };
        let ring = "10 7 m 10 8.4 8.4 10 7 10 c 5.6 10 4 8.4 4 7 c 4 5.6 5.6 4 7 4 c 8.4 4 10 5.6 10 7 c h";
        // A filled square and disc keep their fill, a stroked ring its stroke.
        assert_eq!(
            marks(&format!(
                "0.2 0.4 0.6 rg 20 20 5 5 re f 0 0 1 0 k {ring} f 0.5 G {ring} S"
            )),
            [
                (20., 20., [51, 102, 153]),
                (4., 4., [255, 255, 0]),
                (4., 4., [128, 128, 128])
            ]
        );
        // Stroked squares (checkboxes, one with rounded corners), a white
        // fill, a clip, a rule.
        assert_eq!(
            marks(
                "20 20 5 5 re S 60 20 m 65 20 l 65 25 l 60 25 l h S \
                 71 20 m 74 20 l 75 20 75 21 75 21 c 75 25 l 70 25 l h S \
                 1 g 30 20 5 5 re f 40 20 5 5 re W n 50 20 8 1 re f"
            ),
            []
        );
    }
    #[test]
    fn separate_strokes_and_thin_fills_form_one_complete_grid() {
        let frame = Frame {
            x: 10.,
            y: 20.,
            width: 300.,
            height: 400.,
        };
        let bytes=b"q 1 0 0 1 10 20 cm 0 g 0 G 20 50 m 220 50 l S 20 100 200 0.2 re f 20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 0.2 100 re f 220 50 m 220 150 l S Q";
        let grids = detect_grids(&merge(parsed_edges(bytes, frame).unwrap()));
        assert_eq!(grids.len(), 1);
        assert_eq!(grids[0].xs.len(), 3);
        assert_eq!(grids[0].ys.len(), 3);
        assert!((grids[0].xs[0] - 20.).abs() < 0.1);
    }
    #[test]
    fn only_neutral_graphics_states_keep_rule_geometry() {
        use lopdf::{Dictionary, Stream, dictionary};
        let mut pdf = lopdf::Document::with_version("1.7");
        let soft_mask = pdf.add_object(dictionary! {"Type"=>"Mask","S"=>"Luminosity"});
        let states = dictionary! {
            "Plain"=>dictionary!{"Type"=>"ExtGState","ca"=>1,"CA"=>1.0,"BM"=>"Normal","LW"=>2,"SA"=>true,"SMask"=>"None"},
            "Faded"=>dictionary!{"ca"=>0.5},
            "Multiply"=>dictionary!{"BM"=>"Multiply"},
            "Masked"=>dictionary!{"SMask"=>soft_mask},
            "Font"=>dictionary!{"Font"=>vec![]},
        };
        let resources = pdf.add_object(dictionary! {"ExtGState"=>states});
        let content = pdf.add_object(Stream::new(Dictionary::new(), vec![]));
        let page =
            pdf.add_object(dictionary! {"Type"=>"Page","Contents"=>content,"Resources"=>resources});
        let neutral = rule_resources(&pdf, page);
        assert_eq!(neutral.states, HashSet::from([b"Plain".to_vec()]));
        // A page's own unsafe or malformed definition shadows an inherited
        // neutral state of the same name.
        let inherited = pdf.add_object(dictionary! {"ExtGState"=>dictionary!{"Near"=>dictionary!{"ca"=>1},"Broken"=>dictionary!{"ca"=>1},"Far"=>dictionary!{"ca"=>1}}});
        let parent = pdf.add_object(dictionary! {"Type"=>"Pages","Resources"=>inherited});
        let own = pdf.add_object(
            dictionary! {"ExtGState"=>dictionary!{"Near"=>dictionary!{"ca"=>0.2},"Broken"=>3}},
        );
        let child = pdf.add_object(
            dictionary! {"Type"=>"Page","Parent"=>parent,"Contents"=>content,"Resources"=>own},
        );
        assert_eq!(
            rule_resources(&pdf, child).states,
            HashSet::from([b"Far".to_vec()])
        );
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        let rules = b"20 50 m 220 50 l S 20 100 m 220 100 l S 20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 m 100 150 l S 220 50 m 220 150 l S";
        for (state, kept) in [
            ("Plain", true),
            ("Faded", false),
            ("Multiply", false),
            ("Masked", false),
            ("Font", false),
            ("Missing", false),
        ] {
            let mut bytes = format!("/{state} gs ").into_bytes();
            bytes.extend_from_slice(rules);
            let found = edges(&Content::decode(&bytes).unwrap(), frame, &neutral)
                .map(merge)
                .map(|edges| detect_grids(&edges).len());
            assert_eq!(found.is_some(), kept, "{state}");
            if kept {
                assert_eq!(found, Some(1));
            }
        }
    }
    #[test]
    fn image_invocations_and_curved_marks_leave_the_rule_grid_intact() {
        use lopdf::{Dictionary, Stream, dictionary};
        let mut pdf = lopdf::Document::with_version("1.7");
        let image = pdf.add_object(Stream::new(
            dictionary! {"Subtype"=>"Image","Width"=>1,"Height"=>1},
            vec![0],
        ));
        let form = pdf.add_object(Stream::new(dictionary! {"Subtype"=>"Form"}, vec![]));
        let resources = pdf.add_object(
            dictionary! {"XObject"=>dictionary!{"Im0"=>image,"Fm0"=>form,"Im1"=>image}},
        );
        let parent_resources = pdf.add_object(dictionary! {"XObject"=>dictionary!{"Fm1"=>image}});
        let parent = pdf.add_object(dictionary! {"Type"=>"Pages","Resources"=>parent_resources});
        let own = pdf.add_object(dictionary! {"XObject"=>dictionary!{"Fm1"=>form}});
        let content = pdf.add_object(Stream::new(Dictionary::new(), vec![]));
        let page =
            pdf.add_object(dictionary! {"Type"=>"Page","Contents"=>content,"Resources"=>resources});
        let child = pdf.add_object(
            dictionary! {"Type"=>"Page","Parent"=>parent,"Contents"=>content,"Resources"=>own},
        );
        let found = rule_resources(&pdf, page);
        assert_eq!(
            found.images,
            HashSet::from([b"Im0".to_vec(), b"Im1".to_vec()])
        );
        // A nearer Form of the same name shadows an inherited image.
        assert!(rule_resources(&pdf, child).images.is_empty());
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        let rules = "20 50 m 220 50 l S 20 100 m 220 100 l S 20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 m 100 150 l S 220 50 m 220 150 l S";
        // A bullet drawn with curves and an image beside the table.
        let marks = "q 10 0 0 10 240 60 cm /Im0 Do Q 5 5 m 5 8 8 8 8 5 c 8 2 5 2 5 5 c f";
        for (extra, grids) in [(marks, Some(1)), ("/Fm0 Do", None), ("/Missing Do", None)] {
            let bytes = format!("{rules} {extra}");
            let found = edges(
                &Content::decode(bytes.as_bytes()).unwrap(),
                frame,
                &rule_resources(&pdf, page),
            )
            .map(|edges| detect_grids(&merge(edges)).len());
            assert_eq!(found, grids, "{extra}");
        }
    }

    #[test]
    fn alternating_fills_require_repeated_aligned_cells() {
        let mut fills = Vec::new();
        for y in [50., 90., 130.] {
            for x in [10., 90., 170.] {
                fills.push([x, y, x + 80., y + 20.]);
            }
        }
        let band = striped_table(&fills).unwrap();
        assert_eq!(band.ys, [50., 70., 90., 110., 130., 150.]);
        assert_eq!(band.verticals, [90., 170.]);
        assert!(striped_table(&fills[..6]).is_none());
        fills[4][2] -= 6.;
        assert!(striped_table(&fills).is_none());
    }

    #[test]
    fn a_footer_form_leaves_body_rules_but_a_body_form_does_not() {
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        let mut resources = RuleResources::default();
        resources.forms.insert(b"Logo".to_vec(), [0., 0., 50., 14.]);
        let scan = |y| {
            let data = format!(
                "q 1 0 0 1 0 {y} cm /Logo Do Q 10 325 m 290 325 l S 10 110 m 290 110 l S 10 80 m 290 80 l S 10 77 m 290 77 l S 10 74 m 290 74 l S"
            );
            let content = Content::decode(data.as_bytes()).unwrap();
            page_shapes_and_bands(&content, frame, &resources).1
        };
        assert_eq!(scan(10)[0].ys, [80., 110., 325.]);
        assert!(scan(210).is_empty());
        let edges = parsed_edges(
            b"q 0 49 m 100 49 l 100 51 l 0 51 l h W n 10 50 m 90 50 l S Q",
            frame,
        )
        .unwrap();
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn a_same_width_box_below_a_table_is_a_separate_region() {
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        // A three-row ruled table, then a bordered block of the same width
        // below it whose rules are not joined to the table's.
        let table = "20 300 m 220 300 l S 20 330 m 220 330 l S 20 360 m 220 360 l S 20 390 m 220 390 l S 20 300 m 20 390 l S 120 300 m 120 390 l S 220 300 m 220 390 l S";
        let block = "20.4 200 m 219.6 200 l S 20.4 280 m 219.6 280 l S 20.4 200 m 20.4 280 l S 219.6 200 m 219.6 280 l S";
        let bytes = format!("{table} {block}");
        let grids = detect_grids(&merge(parsed_edges(bytes.as_bytes(), frame).unwrap()));
        assert_eq!(grids.len(), 1);
        assert_eq!(grids[0].ys.len(), 4);
        assert!((grids[0].ys[0] - 300.).abs() < 0.1);
        assert_eq!(grids[0].xs.len(), 3);
    }

    #[test]
    fn clipped_incomplete_or_transparent_rules_do_not_invent_tables() {
        let frame = Frame {
            x: 0.,
            y: 0.,
            width: 300.,
            height: 400.,
        };
        let bytes=b"0 0 10 10 re W n 20 50 m 220 50 l S 20 100 m 220 100 l S 20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 m 100 150 l S 220 50 m 220 150 l S";
        assert!(detect_grids(&merge(parsed_edges(bytes, frame).unwrap())).is_empty());
        assert!(parsed_edges(b"/GS gs", frame).is_none());
        // A curved path contributes no edges instead of declining the page,
        // and cannot define a clip.
        assert!(
            parsed_edges(b"0 0 m 30 0 l 40 0 40 0.2 30 0.2 c h f", frame)
                .unwrap()
                .is_empty()
        );
        // Rules inside a curved or polygonal clip are withheld until the
        // graphics state is restored; rules after it still count.
        let rules = "20 50 m 220 50 l S 20 100 m 220 100 l S 20 150 m 220 150 l S 20 50 m 20 150 l S 100 50 m 100 150 l S 220 50 m 220 150 l S";
        for clip in [
            "0 0 m 300 0 l 300 390 300 400 290 400 c 0 400 l h W n",
            "0 0 m 300 0 l 0 400 l h W n",
        ] {
            let inside = format!("q {clip} {rules} Q");
            let edges = parsed_edges(inside.as_bytes(), frame).unwrap();
            assert!(detect_grids(&merge(edges)).is_empty(), "{clip}");
            let after = format!("q {clip} Q {rules}");
            let edges = parsed_edges(after.as_bytes(), frame).unwrap();
            assert_eq!(detect_grids(&merge(edges)).len(), 1, "{clip}");
        }
        assert!(parsed_edges(b"/Im0 Do", frame).is_none());
        assert!(
            parsed_edges(b"0 0 m 30 40 l W n", frame)
                .unwrap()
                .is_empty()
        );
    }
}
