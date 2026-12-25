//! What a page's pixels add to the lines a recognizer read from it: the
//! weight and slant of each word (bold, italic), the list bullets a
//! recognizer drops (a lone dot is not text to it), the ruled grids of
//! tables, and the pictures (charts, photographs) whose labels are not body
//! text. Measured on 150 DPI renderings of printed pages (scans of a
//! LibreOffice document, 2026-10-23): the stroke of a word in a regular face
//! is 1.6–2.3 pixels, of the same word in bold 2.5–3.3; an italic word's
//! columns line up best sheared by a quarter, with 1.17–1.55 times the
//! upright profile's peak, an upright word's by none (at most 1.02).

use super::Line;
use image::RgbImage;

/// A pixel darker than this share of the paper's luminance is ink (text).
const INK: f32 = 0.6;
/// A pixel darker than this share, or colored, is marked: the light gray
/// rules of a table and a picture's pale areas are marked, not ink.
const MARK: f32 = 0.88;
/// A pixel whose channels differ by this much is colored.
const CHROMA: u8 = 48;
/// A page whose paper is darker than this is not read for marks.
const MIN_PAPER: f32 = 80.0;

/// A word whose stroke is this many times the body's is bold; next to a
/// bold word, [`BOLD_NEXT`] is enough.
pub(super) const BOLD: f32 = 1.5;
pub(super) const BOLD_NEXT: f32 = 1.35;
/// The shears tried for a word's slant, and the share its best one must
/// sharpen the column profile by to be italic.
const SHEARS: [f32; 6] = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3];
const ITALIC_GAIN: f32 = 1.12;
/// A word needs this many ink pixels before its stroke and slant count.
const MIN_WORD_INK: u32 = 30;

/// What the pixels tell of one recognized line.
#[derive(Clone, Debug, Default)]
pub(super) struct Marks {
    /// The line's stroke width, in pixels.
    pub stroke: Option<f32>,
    /// Its words' stroke and slant, one per whitespace-separated word of its
    /// text; none when the ink's words do not match the text's.
    pub words: Option<Vec<Word>>,
    /// The left edge of a bullet drawn left of it, which the recognizer
    /// left out.
    pub bullet: Option<f32>,
    /// Its type size: the rows from the top of its ink to its baseline
    /// ([`Page::type_size`]); none for a line of fewer than four letters,
    /// whose ink may hold no ascender.
    pub size: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Word {
    pub stroke: f32,
    pub italic: bool,
}

/// Classify each pixel once for the horizontal and vertical scans.
/// A byte is 0 (paper), 1 (marked only) or 2 (dark ink, also marked).
/// This takes the same space as the luminance plane it replaces.
pub(super) struct Page<'a> {
    image: &'a RgbImage,
    width: u32,
    height: u32,
    levels: Vec<u8>,
}

/// Rules of one table: its box, the x of its column edges and the y of its
/// row edges, each sorted, the box's own edges included.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Grid {
    pub bounds: [f32; 4],
    pub columns: Vec<f32>,
    pub rows: Vec<f32>,
}

impl<'a> Page<'a> {
    /// `None` for a dark or empty image: its ink cannot be told.
    pub(super) fn new(image: &'a RgbImage) -> Option<Self> {
        let (width, height) = image.dimensions();
        if width < 8 || height < 8 {
            return None;
        }
        let n = width as usize * height as usize;
        let pixels = image.as_raw()[..n * 3].as_chunks::<3>().0;
        let mut histogram = [0u64; 256];
        for p in pixels.iter().step_by(3) {
            let luma =
                (299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])) / 1000;
            histogram[luma as usize] += 1;
        }
        let total: u64 = histogram.iter().sum();
        let mut seen = 0;
        let mut paper = 255;
        for (level, count) in histogram.iter().enumerate() {
            seen += count;
            if seen * 10 >= total * 9 {
                paper = level;
                break;
            }
        }
        let paper = paper as f32;
        if paper < MIN_PAPER {
            return None;
        }
        let ink = (INK * paper) as u8;
        let mark = (MARK * paper) as u8;
        let mut levels = vec![0u8; n];
        let classify = |src: &[[u8; 3]], dst: &mut [u8]| {
            for (level, &[r, g, b]) in dst.iter_mut().zip(src) {
                let luma =
                    ((299 * u32::from(r) + 587 * u32::from(g) + 114 * u32::from(b)) / 1000) as u8;
                let color = r.max(g).max(b) - r.min(g).min(b);
                *level = u8::from(luma < ink) + u8::from(luma < mark || color >= CHROMA);
            }
        };
        let threads = crate::available_parallelism().min(8);
        if n >= 262_144 && threads > 1 {
            let chunk = n.div_ceil(threads);
            #[cfg(any(not(target_os = "macos"), feature = "portable-ocr"))]
            if let Some(pool) = super::paddle::pool() {
                use rayon::prelude::*;
                pool.install(|| {
                    pixels
                        .par_chunks(chunk)
                        .zip(levels.par_chunks_mut(chunk))
                        .for_each(|(src, dst)| classify(src, dst));
                });
            } else {
                std::thread::scope(|scope| {
                    for (src, dst) in pixels.chunks(chunk).zip(levels.chunks_mut(chunk)) {
                        scope.spawn(move || classify(src, dst));
                    }
                });
            }
            #[cfg(all(target_os = "macos", not(feature = "portable-ocr")))]
            std::thread::scope(|scope| {
                for (src, dst) in pixels.chunks(chunk).zip(levels.chunks_mut(chunk)) {
                    scope.spawn(move || classify(src, dst));
                }
            });
        } else {
            classify(pixels, &mut levels);
        }
        Some(Self {
            image,
            width,
            height,
            levels,
        })
    }

    fn band(&self, y: u32, left: u32, right: u32) -> &[u8] {
        let row = y as usize * self.width as usize;
        &self.levels[row + left as usize..row + right as usize]
    }

    fn ink(&self, x: u32, y: u32) -> bool {
        self.levels[(y * self.width + x) as usize] == 2
    }

    fn marked(&self, x: u32, y: u32) -> bool {
        self.levels[(y * self.width + x) as usize] != 0
    }

    /// The whole pixels of `bounds` within the page; none when empty.
    fn area(&self, [l, t, r, b]: [f32; 4]) -> Option<[u32; 4]> {
        let clamp = |v: f32, max: u32| (v.max(0.0) as u32).min(max);
        let area = [
            clamp(l.floor(), self.width),
            clamp(t.floor(), self.height),
            clamp(r.ceil(), self.width),
            clamp(b.ceil(), self.height),
        ];
        (area[0] < area[2] && area[1] < area[3]).then_some(area)
    }

    /// The stroke width of the ink in `bounds`: twice its area over its
    /// edges (a stroke of width w and length L has area wL and 2L edges).
    fn stroke_in(&self, [l, t, r, b]: [u32; 4]) -> Option<(f32, u32)> {
        let (mut area, mut edges) = (0u32, 0u32);
        for y in t..b {
            let row = self.band(y, l, r);
            area += row.iter().filter(|&&a| a == 2).count() as u32;
            edges += row
                .windows(2)
                .filter(|pair| (pair[0] == 2) != (pair[1] == 2))
                .count() as u32;
            if y + 1 < b {
                edges += row
                    .iter()
                    .zip(self.band(y + 1, l, r))
                    .filter(|&(&a, &b)| (a == 2) != (b == 2))
                    .count() as u32;
            }
        }
        (area >= MIN_WORD_INK && edges > 0).then(|| (2.0 * area as f32 / edges as f32, area))
    }

    /// Whether the ink in `bounds` stands slanted: some shear right lines its
    /// columns up [`ITALIC_GAIN`] times better than none.
    fn italic_in(&self, [l, t, r, b]: [u32; 4]) -> bool {
        // Every shear moves a row left by less than this.
        let margin = (0.35 * (b - t) as f32).ceil() as usize + 1;
        let mut best = 0u64;
        let mut upright = 0u64;
        let mut profile = vec![0u32; (r - l) as usize + margin];
        for shear in SHEARS {
            profile.iter_mut().for_each(|count| *count = 0);
            for y in t..b {
                // Higher rows lean right in italic: shift them back left.
                let shift = (shear * (b - 1 - y) as f32).round() as usize;
                let start = margin - shift.min(margin);
                for (count, &pixel) in profile[start..].iter_mut().zip(self.band(y, l, r)) {
                    *count += u32::from(pixel == 2);
                }
            }
            let score: u64 = profile.iter().map(|&c| u64::from(c) * u64::from(c)).sum();
            if shear == 0.0 {
                upright = score;
            }
            best = best.max(score);
        }
        upright > 0 && best as f32 >= ITALIC_GAIN * upright as f32
    }

    /// The x spans of the words in `area`: runs of columns with ink, apart
    /// by gaps of a fifth of the line's height or more.
    fn words_in(&self, [l, t, r, b]: [u32; 4]) -> Vec<[u32; 2]> {
        let gap = (((b - t) as f32 * 0.2).round() as u32).max(2);
        let mut col_ink = vec![0u8; (r - l) as usize];
        for y in t..b {
            for (c, &pixel) in col_ink.iter_mut().zip(self.band(y, l, r)) {
                *c |= u8::from(pixel == 2);
            }
        }
        let mut words: Vec<[u32; 2]> = Vec::new();
        let mut empty = 0;
        for (dx, &has_ink) in col_ink.iter().enumerate() {
            let x = l + dx as u32;
            if has_ink != 0 {
                match words.last_mut() {
                    Some(word) if empty < gap => word[1] = x + 1,
                    _ => words.push([x, x + 1]),
                }
                empty = 0;
            } else {
                empty += 1;
            }
        }
        words
    }

    /// What the pixels tell of `line`.
    pub(super) fn marks(&self, line: &Line) -> Marks {
        let Some(area) = self.area(line.bounds) else {
            return Marks::default();
        };
        let stroke = self.stroke_in(area).map(|(stroke, _)| stroke);
        let tokens: Vec<&str> = line.text.split_whitespace().collect();
        let spans = self.words_in(area);
        let words = (!tokens.is_empty() && spans.len() == tokens.len()).then(|| {
            spans
                .iter()
                .zip(&tokens)
                .map(|(&[l, r], token)| {
                    let word = [l, area[1], r, area[3]];
                    // Punctuation such as `/` leans rightward naturally; require
                    // at least two alphabetic letters before testing slant.
                    let slantable = token.chars().filter(|c| c.is_alphabetic()).count() >= 2;
                    match self.stroke_in(word) {
                        Some((stroke, _)) => Word {
                            stroke,
                            italic: slantable && self.italic_in(word),
                        },
                        None => Word::default(),
                    }
                })
                .collect()
        });
        let letters = line.text.chars().filter(|c| c.is_alphanumeric()).count();
        Marks {
            stroke,
            words,
            bullet: self.bullet(line.bounds).map(|bullet| bullet[0]),
            size: (letters >= 4).then(|| self.type_size(area)).flatten(),
        }
    }

    /// The height of the type in `area`: from the first row holding a
    /// twentieth of the fullest row's ink (the ascenders' and capitals' tops)
    /// to the last row holding half of it (the baseline; descenders hold
    /// less).
    fn type_size(&self, [l, t, r, b]: [u32; 4]) -> Option<f32> {
        let rows: Vec<u32> = (t..b)
            .map(|y| {
                self.band(y, l, r)
                    .iter()
                    .filter(|&&pixel| pixel == 2)
                    .count() as u32
            })
            .collect();
        let fullest = *rows.iter().max()?;
        if fullest == 0 {
            return None;
        }
        let top = rows.iter().position(|&n| n * 20 >= fullest)?;
        let base = rows.iter().rposition(|&n| n * 2 >= fullest)?;
        (base >= top).then(|| (base - top + 1) as f32)
    }

    /// A bullet drawn left of a line: the one solid mark (of a few pixels at
    /// least) within three and a half line heights of its left edge, from a
    /// tenth to three fifths of the line's height on each side, about as
    /// wide as tall, at least a third filled, around the middle of the line.
    pub(super) fn bullet(&self, [l, t, r, b]: [f32; 4]) -> Option<[f32; 4]> {
        let h = b - t;
        if h < 6.0 || r <= l {
            return None;
        }
        let area = self.area([l - 3.5 * h, t, l - 0.1 * h, b])?;
        // Most prose lines have no mark in their left margin; count ink before
        // allocating the connected-component mask.
        let mut ink_count = 0u32;
        'scan: for y in area[1]..area[3] {
            for &pixel in self.band(y, area[0], area[2]) {
                if pixel == 2 {
                    ink_count += 1;
                    if ink_count >= 4 {
                        break 'scan;
                    }
                }
            }
        }
        if ink_count < 4 {
            return None;
        }
        let parts = self.parts(area, |page, x, y| page.ink(x, y), 4)?;
        let [part] = parts.as_slice() else {
            return None;
        };
        let ([pl, pt, pr, pb], count) = *part;
        let (w, ht) = ((pr - pl) as f32, (pb - pt) as f32);
        let middle = (pt + pb) as f32 / 2.0;
        let sized = |side: f32| (0.1 * h..=0.6 * h).contains(&side);
        (sized(w)
            && sized(ht)
            && (0.5..=2.0).contains(&(w / ht))
            && count as f32 >= 0.3 * w * ht
            && middle > t + 0.15 * h
            && middle < b - 0.1 * h)
            .then_some([pl as f32, pt as f32, pr as f32, pb as f32])
    }

    /// The 8-connected parts of the pixels `on` in `area`, with their pixel
    /// counts, ignoring specks of fewer than `min` pixels; `None` past 16
    /// parts.
    #[allow(clippy::type_complexity)]
    fn parts(
        &self,
        [l, t, r, b]: [u32; 4],
        on: impl Fn(&Self, u32, u32) -> bool,
        min: u32,
    ) -> Option<Vec<([u32; 4], u32)>> {
        let (w, h) = ((r - l) as usize, (b - t) as usize);
        let mut seen = vec![false; w * h];
        let mut parts = Vec::new();
        let mut stack = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if seen[y * w + x] || !on(self, l + x as u32, t + y as u32) {
                    continue;
                }
                seen[y * w + x] = true;
                stack.push((x, y));
                let (mut bounds, mut count) = ([x, y, x + 1, y + 1], 0u32);
                while let Some((px, py)) = stack.pop() {
                    count += 1;
                    bounds = [
                        bounds[0].min(px),
                        bounds[1].min(py),
                        bounds[2].max(px + 1),
                        bounds[3].max(py + 1),
                    ];
                    for ny in py.saturating_sub(1)..(py + 2).min(h) {
                        for nx in px.saturating_sub(1)..(px + 2).min(w) {
                            if !seen[ny * w + nx] && on(self, l + nx as u32, t + ny as u32) {
                                seen[ny * w + nx] = true;
                                stack.push((nx, ny));
                            }
                        }
                    }
                }
                if count >= min {
                    parts.push((
                        [
                            l + bounds[0] as u32,
                            t + bounds[1] as u32,
                            l + bounds[2] as u32,
                            t + bounds[3] as u32,
                        ],
                        count,
                    ));
                    if parts.len() > 16 {
                        return None;
                    }
                }
            }
        }
        Some(parts)
    }

    /// Thin straight marks at least `long` pixels long, as `[x0, y0, x1,
    /// y1]`: horizontal ones (`across`) or vertical ones. A run may skip two
    /// unmarked pixels (a rule's JPEG noise, a crossing); runs on next rows
    /// that overlap are one rule, kept when at most `thick` pixels thick.
    fn rules(&self, across: bool, long: u32, thick: u32) -> Vec<[u32; 4]> {
        // Open rules: [start, end, first line, last line].
        let mut open: Vec<[u32; 4]> = Vec::new();
        let mut done: Vec<[u32; 4]> = Vec::new();
        let mut runs: Vec<[u32; 2]> = Vec::new();
        let mut next: Vec<[u32; 4]> = Vec::new();
        let scan_line = |line: u32,
                         slice: &[u8],
                         runs: &mut Vec<[u32; 2]>,
                         open: &mut Vec<[u32; 4]>,
                         done: &mut Vec<[u32; 4]>,
                         next: &mut Vec<[u32; 4]>| {
            runs.clear();
            let (mut start, mut last) = (None::<u32>, 0u32);
            for (idx, &v) in slice.iter().enumerate() {
                let at = idx as u32;
                if v != 0 {
                    if start.is_none() {
                        start = Some(at);
                    }
                    last = at;
                } else if let Some(s) = start
                    && at - last > 2
                {
                    if last + 1 - s >= long {
                        runs.push([s, last + 1]);
                    }
                    start = None;
                }
            }
            if let Some(s) = start
                && last + 1 - s >= long
            {
                runs.push([s, last + 1]);
            }
            next.clear();
            for &run in runs.iter() {
                match open
                    .iter()
                    .position(|rule| rule[3] + 1 == line && run[0] < rule[1] && rule[0] < run[1])
                {
                    Some(index) => {
                        let mut rule = open.swap_remove(index);
                        rule = [rule[0].min(run[0]), rule[1].max(run[1]), rule[2], line];
                        next.push(rule);
                    }
                    None => next.push([run[0], run[1], line, line]),
                }
            }
            done.append(open);
            std::mem::swap(open, next);
        };
        if across {
            for line in 0..self.height {
                scan_line(
                    line,
                    self.band(line, 0, self.width),
                    &mut runs,
                    &mut open,
                    &mut done,
                    &mut next,
                );
                if done.len() + open.len() > 4096 {
                    break;
                }
            }
        } else {
            // Transpose column strips into an L2-resident buffer (<= 256 KiB,
            // never wider than the image itself) so vertical rule detection
            // avoids row-stride cache misses without memory amplification on
            // tall narrow strips.
            const TILE: usize = 128;
            const MAX_TILE_BYTES: usize = 256 * 1024;
            let (w, h) = (self.width as usize, self.height as usize);
            let strip = (MAX_TILE_BYTES / h.max(1)).clamp(1, TILE).min(w.max(1));
            let mut tile = vec![0u8; strip * h];
            'strips: for x0 in (0..self.width).step_by(strip) {
                let cols = (self.width - x0).min(strip as u32) as usize;
                for y in 0..h {
                    let row = &self.levels[y * w + x0 as usize..y * w + x0 as usize + cols];
                    for (c, &v) in row.iter().enumerate() {
                        tile[c * h + y] = v;
                    }
                }
                for c in 0..cols {
                    scan_line(
                        x0 + c as u32,
                        &tile[c * h..(c + 1) * h],
                        &mut runs,
                        &mut open,
                        &mut done,
                        &mut next,
                    );
                    if done.len() + open.len() > 4096 {
                        break 'strips;
                    }
                }
            }
        }
        done.append(&mut open);
        done.into_iter()
            .filter(|rule| rule[3] - rule[2] < thick)
            .map(|[s, e, first, last]| {
                if across {
                    [s, first, e, last + 1]
                } else {
                    [first, s, last + 1, e]
                }
            })
            .collect()
    }

    /// The ruled tables of the page: horizontal and vertical rules that
    /// cross, two rows and two columns of cells at least, `body` being the
    /// height of a line of text.
    pub(super) fn grids(&self, body: f32) -> Vec<Grid> {
        let thick = ((0.15 * body) as u32).max(3) + 1;
        let across = self.rules(true, ((3.0 * body) as u32).max(self.width / 16), thick);
        if !(2..=1998).contains(&across.len()) {
            return Vec::new();
        }
        let down = self.rules(false, ((1.2 * body) as u32).max(8), thick);
        if down.len() < 2 || across.len() + down.len() > 2000 {
            return Vec::new();
        }
        let tolerance = (0.3 * body).max(4.0) as u32;
        let rules: Vec<[u32; 4]> = across.iter().chain(&down).copied().collect();
        let mut group: Vec<usize> = (0..rules.len()).collect();
        fn root(group: &mut [usize], mut i: usize) -> usize {
            while group[i] != i {
                group[i] = group[group[i]];
                i = group[i];
            }
            i
        }
        for (a, h) in across.iter().enumerate() {
            for (b, v) in down.iter().enumerate() {
                let crosses = v[0] + tolerance >= h[0]
                    && v[2] <= h[2] + tolerance
                    && h[1] + tolerance >= v[1]
                    && h[3] <= v[3] + tolerance;
                if crosses {
                    let (x, y) = (root(&mut group, a), root(&mut group, across.len() + b));
                    group[x] = y;
                }
            }
        }
        let mut grids = Vec::new();
        let roots: std::collections::BTreeSet<usize> =
            (0..rules.len()).map(|i| root(&mut group, i)).collect();
        for top in roots {
            let members: Vec<usize> = (0..rules.len())
                .filter(|&i| root(&mut group, i) == top)
                .collect();
            let (hs, vs): (Vec<usize>, Vec<usize>) =
                members.iter().partition(|&&i| i < across.len());
            if hs.len() < 2 || vs.len() < 2 {
                continue;
            }
            let bounds = members.iter().fold([u32::MAX, u32::MAX, 0, 0], |b, &i| {
                let r = rules[i];
                [
                    b[0].min(r[0]),
                    b[1].min(r[1]),
                    b[2].max(r[2]),
                    b[3].max(r[3]),
                ]
            });
            let edges = |values: Vec<f32>, low: u32, high: u32| {
                let mut values = values;
                values.push(low as f32);
                values.push(high as f32);
                values.sort_by(f32::total_cmp);
                let mut kept: Vec<f32> = Vec::new();
                for value in values {
                    match kept.last() {
                        Some(&last) if value - last <= tolerance as f32 => {}
                        _ => kept.push(value),
                    }
                }
                kept
            };
            // Rules across most of the table divide its rows; rules down
            // a substantial share of the table divide its columns (filtering out
            // short vertical letter stems or scan cracks on noisy scans).
            let width = (bounds[2] - bounds[0]) as f32;
            let height = (bounds[3] - bounds[1]) as f32;
            let min_col_height = (0.4 * height).max(1.8 * body);
            let rows = edges(
                hs.iter()
                    .map(|&i| rules[i])
                    .filter(|r| (r[2] - r[0]) as f32 >= 0.5 * width)
                    .map(|r| (r[1] + r[3]) as f32 / 2.0)
                    .collect(),
                bounds[1],
                bounds[3],
            );
            let columns = edges(
                vs.iter()
                    .map(|&i| rules[i])
                    .filter(|r| (r[3] - r[1]) as f32 >= min_col_height)
                    .map(|r| (r[0] + r[2]) as f32 / 2.0)
                    .collect(),
                bounds[0],
                bounds[2],
            );
            if rows.len() >= 3 && columns.len() >= 3 && rows.len() <= 500 && columns.len() <= 64 {
                grids.push(Grid {
                    bounds: bounds.map(|v| v as f32),
                    columns,
                    rows,
                });
            }
        }
        grids
    }

    /// Thin horizontal rules across a possibly skewed page (`slope = dy / dx`),
    /// returned in deskewed `[x0, y0, x1, y1]` coordinates where `y0` is the
    /// rule's height at the page's horizontal midpoint `width / 2`.
    pub(super) fn horizontal_rules_skewed(&self, body: f32, slope: f32) -> Vec<[f32; 4]> {
        let thick = ((0.15 * body) as u32).max(3) + 1;
        let long = ((3.0 * body) as u32).max(self.width / 16);
        if !slope.is_finite() || slope.abs() < 0.005 {
            return self
                .rules(true, long, thick)
                .into_iter()
                .map(|r| r.map(|v| v as f32))
                .collect();
        }
        if slope.abs() > 0.5 || long > self.width {
            return Vec::new();
        }
        let w = self.width as usize;
        let w_i32 = self.width as i32;
        let h = self.height as i32;
        // Any skewed scanline intersects `[0, h)` across at most
        // `ceil(h / |slope|) + 2` columns; if that cannot hold a run of length
        // `long`, no skewed horizontal rules can exist.
        let abs_slope = f64::from(slope.abs());
        if long > 0 && (f64::from(self.height) / abs_slope).ceil() + 2.0 < f64::from(long) {
            return Vec::new();
        }
        let cx = self.width as f32 / 2.0;
        let cx64 = f64::from(cx);
        let slope64 = f64::from(slope);
        let dy_at = |x: i32| -> i32 { (slope * (x as f32 - cx)).round() as i32 };
        let dy_first = dy_at(0);
        let dy_last = dy_at(w_i32 - 1);
        let (dy_min, dy_max) = (dy_first.min(dy_last), dy_first.max(dy_last));
        let y0_start = -dy_max;
        let y0_end = h - dy_min;
        let mut open: Vec<[i32; 4]> = Vec::new();
        let mut done: Vec<[i32; 4]> = Vec::new();
        let mut runs: Vec<[i32; 2]> = Vec::new();
        let mut next: Vec<[i32; 4]> = Vec::new();
        for y0 in y0_start..y0_end {
            // Analytically compute the exact monotonic in-bounds x interval
            // `[x_lo, x_hi)` where `0 <= y0 + dy_at(x) < h` so each image pixel
            // is visited at most once across the entire deskew scan.
            let min_dy = f64::from(-y0) - 0.5;
            let max_dy = f64::from(h - 1 - y0) + 0.5;
            let (x_start_f, x_end_f) = if slope > 0.0 {
                (
                    (cx64 + min_dy / slope64).floor(),
                    (cx64 + max_dy / slope64).ceil() + 1.0,
                )
            } else {
                (
                    (cx64 + max_dy / slope64).floor(),
                    (cx64 + min_dy / slope64).ceil() + 1.0,
                )
            };
            let mut x_lo = (x_start_f.clamp(0.0, f64::from(w_i32)) as i32).clamp(0, w_i32);
            let mut x_hi = (x_end_f.clamp(0.0, f64::from(w_i32)) as i32).clamp(x_lo, w_i32);
            let in_bounds = |x: i32| (0..h).contains(&(y0 + dy_at(x)));
            while x_lo > 0 && in_bounds(x_lo - 1) {
                x_lo -= 1;
            }
            while x_lo < x_hi && !in_bounds(x_lo) {
                x_lo += 1;
            }
            while x_hi < w_i32 && in_bounds(x_hi) {
                x_hi += 1;
            }
            while x_hi > x_lo && !in_bounds(x_hi - 1) {
                x_hi -= 1;
            }
            if (x_hi - x_lo) < long as i32 {
                if !open.is_empty() {
                    done.append(&mut open);
                }
                continue;
            }
            runs.clear();
            let (mut start, mut last) = (None::<i32>, 0i32);
            for x in x_lo..x_hi {
                let y = y0 + dy_at(x);
                debug_assert!((0..h).contains(&y));
                let v = self.levels[y as usize * w + x as usize];
                if v != 0 {
                    if start.is_none() {
                        start = Some(x);
                    }
                    last = x;
                } else if let Some(s) = start
                    && x - last > 2
                {
                    if (last + 1 - s) as u32 >= long {
                        runs.push([s, last + 1]);
                    }
                    start = None;
                }
            }
            if let Some(s) = start
                && (last + 1 - s) as u32 >= long
            {
                runs.push([s, last + 1]);
            }
            next.clear();
            for &run in &runs {
                match open
                    .iter()
                    .position(|rule| rule[3] + 1 == y0 && run[0] < rule[1] && rule[0] < run[1])
                {
                    Some(index) => {
                        let mut rule = open.swap_remove(index);
                        rule = [rule[0].min(run[0]), rule[1].max(run[1]), rule[2], y0];
                        next.push(rule);
                    }
                    None => next.push([run[0], run[1], y0, y0]),
                }
            }
            done.append(&mut open);
            std::mem::swap(&mut open, &mut next);
            if done.len() + open.len() > 4096 {
                break;
            }
        }
        done.append(&mut open);
        done.into_iter()
            .filter(|rule| (rule[3] - rule[2]) < thick as i32)
            .map(|[s, e, first, last]| [s as f32, first as f32, e as f32, (last + 1) as f32])
            .collect()
    }

    /// Bounding boxes (in original image pixel coordinates) of horizontal-ruled
    /// tables (framed or booktabs tables without internal vertical column rules)
    /// so `pictures()` never mistakes their borders/header tint and short
    /// numeric columns for a figure crop. Handles slightly skewed scans using
    /// `slope = dy / dx`.
    #[cfg(test)]
    pub(super) fn horizontal_table_boxes(
        &self,
        lines: &[Line],
        body: f32,
        slope: f32,
    ) -> Vec<[f32; 4]> {
        let across = self.horizontal_rules_skewed(body, slope);
        self.horizontal_table_boxes_with_rules(lines, &across, body, slope)
    }

    /// Same as [`Self::horizontal_table_boxes`], reusing already-detected
    /// skewed horizontal rules instead of scanning the page twice.
    pub(super) fn horizontal_table_boxes_with_rules(
        &self,
        lines: &[Line],
        across: &[[f32; 4]],
        body: f32,
        slope: f32,
    ) -> Vec<[f32; 4]> {
        if across.len() < 2 {
            return Vec::new();
        }
        let mut across = across.to_vec();
        crate::sort::by(&mut across, |a, b| a[1].total_cmp(&b[1]));
        let cx = self.width as f32 / 2.0;
        let deskew = |[l, t, r, b]: [f32; 4]| -> [f32; 4] {
            if slope.abs() < 0.005 {
                [l, t, r, b]
            } else {
                let shift = slope * ((l + r) / 2.0 - cx);
                [l, t - shift, r, b - shift]
            }
        };
        let tol_x = (0.6 * body).max(8.0);
        let min_width = 4.0 * body;
        // Group horizontal rules sharing the same left/right span.
        let mut clusters: Vec<([f32; 2], Vec<[f32; 4]>)> = Vec::new();
        for rule in across {
            if rule[2] - rule[0] < min_width {
                continue;
            }
            if let Some((span, group)) = clusters.iter_mut().find(|(span, _)| {
                (rule[0] - span[0]).abs() <= tol_x && (rule[2] - span[1]).abs() <= tol_x
            }) {
                span[0] = span[0].min(rule[0]);
                span[1] = span[1].max(rule[2]);
                group.push(rule);
            } else {
                clusters.push(([rule[0], rule[2]], vec![rule]));
            }
        }
        // Group `subset` lines into horizontal rows (60% vertical overlap in
        // deskewed coordinates) and return each row's `(top, bottom, piece_count)`.
        let row_summary = |subset: &[&Line]| -> Vec<(f32, f32, usize)> {
            let mut ordered: Vec<[f32; 4]> = subset.iter().map(|l| deskew(l.bounds)).collect();
            crate::sort::by(&mut ordered, |a, b| {
                a[1].total_cmp(&b[1]).then_with(|| a[0].total_cmp(&b[0]))
            });
            let mut rows: Vec<Vec<[f32; 4]>> = Vec::new();
            for next in ordered {
                let joins = rows.last().is_some_and(|row| {
                    let first = row[0];
                    let overlap = first[3].min(next[3]) - first[1].max(next[1]);
                    let min_h = (first[3] - first[1]).min(next[3] - next[1]);
                    overlap > 0.0 && overlap >= 0.6 * min_h
                });
                if joins {
                    rows.last_mut().unwrap().push(next);
                } else {
                    rows.push(vec![next]);
                }
            }
            rows.into_iter()
                .map(|mut row| {
                    crate::sort::by(&mut row, |a, b| a[0].total_cmp(&b[0]));
                    let mut top = f32::INFINITY;
                    let mut bottom = f32::NEG_INFINITY;
                    let mut pieces = 0usize;
                    let mut prev_right = f32::NEG_INFINITY;
                    for [l, t, r, b] in row {
                        let h = b - t;
                        if pieces == 0 || l - prev_right >= 0.6 * h {
                            pieces += 1;
                        }
                        prev_right = prev_right.max(r);
                        top = top.min(t);
                        bottom = bottom.max(b);
                    }
                    (top, bottom, pieces)
                })
                .collect()
        };
        let in_span = |line: &Line, x0: f32, x1: f32, y0: f32, y1: f32| {
            let [l, t, r, b] = deskew(line.bounds);
            let (lx, ly) = ((l + r) / 2.0, (t + b) / 2.0);
            lx >= x0 && lx <= x1 && ly >= y0 && ly <= y1
        };
        let mut boxes = Vec::new();
        for ([x0, x1], group) in clusters {
            if group.len() < 2 {
                continue;
            }
            let pad_x = 0.5 * tol_x;
            let mut segments: Vec<Vec<[f32; 4]>> = vec![vec![group[0]]];
            for rule in group.into_iter().skip(1) {
                let prev = *segments.last().unwrap().last().unwrap();
                let gap = rule[1] - prev[3];
                let contiguous = if gap <= 4.0 * body {
                    true
                } else {
                    let between: Vec<&Line> = lines
                        .iter()
                        .filter(|line| in_span(line, x0 - pad_x, x1 + pad_x, prev[3], rule[1]))
                        .collect();
                    let summary = row_summary(&between);
                    let multi = summary.iter().filter(|&&(_, _, p)| p >= 2).count();
                    let dense = !summary.is_empty()
                        && summary[0].0 - prev[3] <= 2.5 * body
                        && rule[1] - summary.last().unwrap().1 <= 2.5 * body
                        && summary
                            .windows(2)
                            .all(|pair| pair[1].0 - pair[0].1 <= 2.5 * body);
                    multi >= 2 && dense
                };
                if contiguous {
                    segments.last_mut().unwrap().push(rule);
                } else {
                    segments.push(vec![rule]);
                }
            }
            for seg in segments {
                if seg.len() < 2 {
                    continue;
                }
                let mut gy0 = seg[0][1];
                let mut gy1 = seg.last().unwrap()[3];
                if gy1 - gy0 < 2.0 * body {
                    continue;
                }
                let bx0 = (x0 - pad_x).max(0.0);
                let bx1 = (x1 + pad_x).min(self.width as f32);
                let above: Vec<&Line> = lines
                    .iter()
                    .filter(|line| in_span(line, bx0, bx1, gy0 - 1.8 * body, gy0))
                    .collect();
                if let Some(&(top, _, pieces)) = row_summary(&above).last()
                    && pieces >= 2
                {
                    gy0 = gy0.min(top - 0.35 * body);
                }
                let below: Vec<&Line> = lines
                    .iter()
                    .filter(|line| in_span(line, bx0, bx1, gy1, gy1 + 1.8 * body))
                    .collect();
                if let Some(&(_, bottom, pieces)) = row_summary(&below).first()
                    && pieces >= 2
                {
                    gy1 = gy1.max(bottom + 0.35 * body);
                }
                let area_d = [bx0, gy0 - 0.35 * body, bx1, gy1 + 0.35 * body];
                let inside: Vec<&Line> = lines
                    .iter()
                    .filter(|line| in_span(line, area_d[0], area_d[2], area_d[1], area_d[3]))
                    .collect();
                let multi_rows = row_summary(&inside)
                    .into_iter()
                    .filter(|&(_, _, pieces)| pieces >= 2)
                    .count();
                if multi_rows >= 2 {
                    // Project deskewed bounds back to the enclosing axis-aligned
                    // image rectangle so tilted rules & outer borders are cleared.
                    let (dy_min, dy_max) = if slope.abs() < 0.005 {
                        (0.0, 0.0)
                    } else {
                        let d0 = slope * (bx0 - cx);
                        let d1 = slope * (bx1 - cx);
                        (d0.min(d1), d0.max(d1))
                    };
                    boxes.push([
                        bx0,
                        (area_d[1] + dy_min).max(0.0),
                        bx1,
                        (area_d[3] + dy_max).min(self.height as f32),
                    ]);
                }
            }
        }
        boxes
    }

    /// The pictures of the page: marked areas that no text line, `skip`
    /// box or rule-thin mark explains, of at least two and a half `body`
    /// line heights each way. Their raw boxes, before labels join them.
    pub(super) fn pictures(&self, lines: &[Line], skip: &[[f32; 4]], body: f32) -> Vec<[f32; 4]> {
        let cell = ((body / 3.0).round() as u32).max(3);
        let (cw, ch) = (self.width.div_ceil(cell), self.height.div_ceil(cell));
        let (cw, ch) = (cw as usize, ch as usize);
        let mut busy = vec![false; cw * ch];
        let threshold = (cell * cell / 20).max(2);
        for cy in 0..ch {
            for cx in 0..cw {
                let (x0, y0) = (cx as u32 * cell, cy as u32 * cell);
                let mut count = 0;
                'cell: for y in y0..(y0 + cell).min(self.height) {
                    for x in x0..(x0 + cell).min(self.width) {
                        if self.marked(x, y) {
                            count += 1;
                            if count >= threshold {
                                break 'cell;
                            }
                        }
                    }
                }
                busy[cy * cw + cx] = count >= threshold;
            }
        }
        let pad = 0.15 * body;
        let mut clear = |[l, t, r, b]: [f32; 4]| {
            let to = |v: f32, max: usize| ((v.max(0.0) / cell as f32) as usize).min(max);
            for cy in to(t, ch)..to(b, ch - 1) + 1 {
                for cx in to(l, cw)..to(r, cw - 1) + 1 {
                    if cy < ch && cx < cw {
                        busy[cy * cw + cx] = false;
                    }
                }
            }
        };
        for line in lines {
            let [l, t, r, b] = line.bounds;
            clear([l - pad, t - pad, r + pad, b + pad]);
        }
        for &area in skip {
            clear(area);
        }
        // Parts of busy cells, two cells apart at most.
        const REACH: usize = 2;
        let mut part = vec![usize::MAX; cw * ch];
        let mut boxes: Vec<([usize; 4], usize)> = Vec::new();
        let mut stack = Vec::new();
        for start in 0..cw * ch {
            if !busy[start] || part[start] != usize::MAX {
                continue;
            }
            let id = boxes.len();
            part[start] = id;
            stack.push(start);
            let (sx, sy) = (start % cw, start / cw);
            let mut bounds = [sx, sy, sx + 1, sy + 1];
            let mut count = 0;
            while let Some(at) = stack.pop() {
                count += 1;
                let (x, y) = (at % cw, at / cw);
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x + 1),
                    bounds[3].max(y + 1),
                ];
                for ny in y.saturating_sub(REACH)..(y + REACH + 1).min(ch) {
                    for nx in x.saturating_sub(REACH)..(x + REACH + 1).min(cw) {
                        let next = ny * cw + nx;
                        if busy[next] && part[next] == usize::MAX {
                            part[next] = id;
                            stack.push(next);
                        }
                    }
                }
            }
            boxes.push((bounds, count));
            if boxes.len() > 4096 {
                return Vec::new();
            }
        }
        let side = 2.5 * body;
        let mut pictures: Vec<[f32; 4]> = boxes
            .into_iter()
            .filter(|(_, count)| *count >= 12)
            .map(|(b, _)| {
                [
                    (b[0] as u32 * cell) as f32,
                    (b[1] as u32 * cell) as f32,
                    ((b[2] as u32 * cell).min(self.width)) as f32,
                    ((b[3] as u32 * cell).min(self.height)) as f32,
                ]
            })
            .filter(|b| b[2] - b[0] >= side && b[3] - b[1] >= side)
            .collect();
        pictures.truncate(32);
        pictures
    }

    /// The pixels of `bounds`.
    pub(super) fn crop(&self, bounds: [f32; 4]) -> Option<RgbImage> {
        let [l, t, r, b] = self.area(bounds)?;
        Some(image::imageops::crop_imm(self.image, l, t, r - l, b - t).to_image())
    }

    /// The x spans of the words of `bounds`, for splitting a line across
    /// table cells.
    pub(super) fn word_spans(&self, bounds: [f32; 4]) -> Vec<[f32; 2]> {
        self.area(bounds).map_or_else(Vec::new, |area| {
            self.words_in(area)
                .into_iter()
                .map(|[l, r]| [l as f32, r as f32])
                .collect()
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn cached_marks_and_strokes_match_direct_rgb_measurements() {
        let image = RgbImage::from_fn(64, 36, |x, y| {
            let i = x + 64 * y;
            if i % 3 == 0 {
                Rgb([255; 3]) // The paper sample.
            } else {
                Rgb([i as u8, (i * 57) as u8, (i / 3) as u8])
            }
        });
        let page = Page::new(&image).unwrap();
        let level = |x, y| {
            let [r, g, b] = image.get_pixel(x, y).0.map(u32::from);
            let y = (299 * r + 587 * g + 114 * b) / 1000;
            let color = r.max(g).max(b) - r.min(g).min(b);
            (
                y < (INK * 255.) as u32,
                y < (MARK * 255.) as u32 || color >= 48,
            )
        };
        for (x, y, _) in image.enumerate_pixels() {
            assert_eq!((page.ink(x, y), page.marked(x, y)), level(x, y));
        }
        for [l, t, r, b] in [
            [1, 3, 59, 36],
            [0, 0, 64, 36],
            [17, 1, 18, 20],
            [0, 1, 8, 2],
        ] {
            let (mut area, mut edges) = (0, 0);
            for y in t..b {
                for x in l..r {
                    let ink = level(x, y).0;
                    area += u32::from(ink);
                    edges += u32::from(x + 1 < r && ink != level(x + 1, y).0);
                    edges += u32::from(y + 1 < b && ink != level(x, y + 1).0);
                }
            }
            let expected = (area >= MIN_WORD_INK && edges > 0)
                .then(|| (2. * area as f32 / edges as f32, area));
            assert_eq!(page.stroke_in([l, t, r, b]), expected);
        }
    }

    pub(crate) fn paper(width: u32, height: u32) -> RgbImage {
        RgbImage::from_pixel(width, height, Rgb([255; 3]))
    }

    pub(crate) fn fill(image: &mut RgbImage, [l, t, r, b]: [u32; 4], color: [u8; 3]) {
        for y in t..b {
            for x in l..r {
                image.put_pixel(x, y, Rgb(color));
            }
        }
    }

    /// A word of `letters` letters drawn as stems `stroke` pixels wide,
    /// leaning right by `shear` per row; returns its right edge.
    pub(crate) fn word(
        image: &mut RgbImage,
        left: u32,
        top: u32,
        letters: u32,
        stroke: u32,
        shear: f32,
    ) -> u32 {
        let mut x = left;
        for _ in 0..letters {
            for y in top + 4..top + 22 {
                let lean = (shear * (top + 22 - y) as f32) as u32;
                fill(image, [x + lean, y, x + lean + stroke, y + 1], [0; 3]);
            }
            // A bar across the letter's foot.
            fill(image, [x, top + 20, x + 8, top + 22], [0; 3]);
            x += 10;
        }
        x
    }

    fn line(text: &str, bounds: [f32; 4]) -> Line {
        Line {
            text: text.into(),
            confidence: 1.0,
            bounds,
            direction: [1.0, 0.0],
            marks: Marks::default(),
        }
    }

    #[test]
    fn words_are_bold_or_italic_by_their_stroke_and_slant() {
        let mut image = paper(400, 40);
        let mut x = 10;
        x = word(&mut image, x, 4, 5, 2, 0.0) + 8;
        x = word(&mut image, x, 4, 5, 4, 0.0) + 8;
        word(&mut image, x, 4, 5, 2, 0.3);
        let page = Page::new(&image).unwrap();
        let marks = page.marks(&line("plain bold slanted", [8., 2., 390., 30.]));
        let words = marks.words.expect("three words, as the text");
        assert!(words[1].stroke >= BOLD * words[0].stroke, "{words:?}");
        assert!(
            !words[0].italic && !words[1].italic && words[2].italic,
            "{words:?}"
        );
        // A text of another word count gets no word marks.
        assert!(
            page.marks(&line("two words", [8., 2., 390., 30.]))
                .words
                .is_none()
        );
    }

    #[test]
    fn type_size_runs_from_the_ink_top_to_the_baseline_whatever_descends() {
        let mut image = paper(300, 80);
        word(&mut image, 10, 4, 6, 2, 0.0);
        word(&mut image, 10, 40, 6, 2, 0.0);
        // A descender below the second line's baseline.
        fill(&mut image, [20, 62, 22, 72], [0; 3]);
        let page = Page::new(&image).unwrap();
        let plain = page.type_size([8, 4, 80, 32]).unwrap();
        assert_eq!(plain, 18.0);
        assert_eq!(page.type_size([8, 40, 80, 74]).unwrap(), plain);
    }

    #[test]
    fn a_lone_dot_left_of_a_line_is_its_bullet() {
        let mut image = paper(300, 60);
        fill(&mut image, [20, 12, 28, 20], [0; 3]);
        word(&mut image, 40, 2, 4, 2, 0.0);
        // Text, not a dot: the line beside a word.
        word(&mut image, 100, 32, 3, 2, 0.0);
        let page = Page::new(&image).unwrap();
        assert!(page.bullet([40., 2., 80., 30.]).is_some());
        assert!(page.bullet([140., 32., 200., 58.]).is_none());
        // A long dash is not a bullet.
        let mut dash = paper(300, 40);
        fill(&mut dash, [10, 14, 34, 17], [0; 3]);
        let page = Page::new(&dash).unwrap();
        assert!(page.bullet([40., 2., 80., 30.]).is_none());
    }

    #[test]
    fn light_rules_that_cross_are_a_grid() {
        let mut image = paper(600, 400);
        for y in [50, 110, 170, 230] {
            fill(&mut image, [40, y, 560, y + 1], [190; 3]);
        }
        for x in [40, 200, 559] {
            fill(&mut image, [x, 50, x + 1, 231], [190; 3]);
        }
        let page = Page::new(&image).unwrap();
        let grids = page.grids(28.0);
        assert_eq!(grids.len(), 1, "{grids:?}");
        assert_eq!(grids[0].rows.len(), 4);
        assert_eq!(grids[0].columns.len(), 3);
        // Rules that never cross (underlines) are no grid.
        let mut underlines = paper(600, 400);
        for y in [50, 110] {
            fill(&mut underlines, [40, y, 560, y + 1], [0; 3]);
        }
        assert!(Page::new(&underlines).unwrap().grids(28.0).is_empty());
    }

    #[test]
    fn colored_shapes_without_text_are_a_picture() {
        let mut image = paper(800, 800);
        // Bars of a chart, one pale yellow.
        fill(&mut image, [200, 300, 240, 500], [0, 60, 140]);
        fill(&mut image, [250, 350, 290, 500], [255, 204, 0]);
        fill(&mut image, [300, 250, 340, 500], [255, 69, 0]);
        // A text line drawn and recognized.
        word(&mut image, 100, 100, 30, 2, 0.0);
        let text = line("words", [100., 100., 400., 128.]);
        let page = Page::new(&image).unwrap();
        let pictures = page.pictures(&[text], &[], 28.0);
        assert_eq!(pictures.len(), 1, "{pictures:?}");
        let [l, t, r, b] = pictures[0];
        assert!(
            l <= 200. && t <= 250. && r >= 340. && b >= 500.,
            "{pictures:?}"
        );
        assert!(b - t < 300.);
    }

    #[test]
    fn slash_and_punctuation_tokens_never_trigger_italic() {
        let mut image = paper(420, 48);
        let mut x = 10;
        // Upright "EN"
        x = word(&mut image, x, 6, 2, 2, 0.0) + 12;
        // Forward slash "/" drawn leaning right (30+ ink px so stroke_in succeeds)
        for y in 8..34 {
            let lean = (0.35 * (34 - y) as f32) as u32;
            fill(&mut image, [x + lean, y, x + lean + 3, y + 1], [0; 3]);
        }
        x += 24;
        // Upright "ZH"
        x = word(&mut image, x, 6, 2, 2, 0.0) + 12;
        // Genuinely italic alphabetic word "slanted"
        word(&mut image, x, 6, 5, 2, 0.3);
        let page = Page::new(&image).unwrap();
        let marks = page.marks(&line("EN / ZH slanted", [8., 4., 410., 40.]));
        let words = marks.words.expect("four tokens");
        assert!(!words[0].italic, "EN should stay upright");
        assert!(!words[1].italic, "/ must never be flagged italic");
        assert!(!words[2].italic, "ZH should stay upright");
        assert!(words[3].italic, "genuine slanted word stays italic");
    }

    #[test]
    fn horizontal_ruled_table_is_detected_and_cleared_from_pictures() {
        let mut image = paper(800, 400);
        // Framed table with horizontal row rules + shaded header, NO internal
        // vertical rules (same structure as invoice / sales tables).
        fill(&mut image, [60, 60, 740, 100], [238, 241, 246]);
        for y in [60, 100, 140, 180, 220] {
            fill(&mut image, [60, y, 740, y + 2], [90; 3]);
        }
        for x in [60, 738] {
            fill(&mut image, [x, 60, x + 2, 222], [90; 3]);
        }
        let mut lines = Vec::new();
        for (row, (a, b, c)) in [
            ("Item", "Qty", "Total"),
            ("Apple", "12", "$42.00"),
            ("Banana", "30", "$36.00"),
            ("Orange", "25", "$120.00"),
        ]
        .iter()
        .enumerate()
        {
            let top = 68 + row as u32 * 40;
            word(&mut image, 80, top, 4, 2, 0.0);
            word(&mut image, 300, top, 2, 2, 0.0);
            word(&mut image, 520, top, 4, 2, 0.0);
            lines.push(line(a, [80., top as f32, 140., (top + 24) as f32]));
            lines.push(line(b, [300., top as f32, 340., (top + 24) as f32]));
            lines.push(line(c, [520., top as f32, 580., (top + 24) as f32]));
        }
        let page = Page::new(&image).unwrap();
        assert!(page.grids(24.0).is_empty(), "no internal vertical rules");
        let h_boxes = page.horizontal_table_boxes(&lines, 24.0, 0.0);
        assert_eq!(h_boxes.len(), 1, "{h_boxes:?}");
        assert!(
            h_boxes[0][0] <= 60. && h_boxes[0][2] >= 740.,
            "box must cover outer table border: {h_boxes:?}"
        );
        assert!(
            page.pictures(&lines, &h_boxes, 24.0).is_empty(),
            "horizontal-ruled table must not emit a figure crop"
        );
    }

    #[test]
    fn short_vertical_noise_strokes_do_not_fabricate_many_column_grids() {
        let mut image = paper(600, 400);
        for y in [50, 150, 250, 350] {
            fill(&mut image, [40, y, 560, y + 2], [180; 3]);
        }
        // Only outer vertical borders span the table height; add 12 short
        // letter-height vertical strokes crossing one horizontal rule.
        for x in [40, 558] {
            fill(&mut image, [x, 50, x + 2, 352], [180; 3]);
        }
        for i in 0..12 {
            let x = 80 + i * 35;
            fill(&mut image, [x, 130, x + 2, 170], [180; 3]);
        }
        let page = Page::new(&image).unwrap();
        assert!(
            page.grids(28.0).is_empty(),
            "short vertical ticks must not create bogus column dividers"
        );
    }

    #[test]
    fn skewed_horizontal_rules_match_full_scan_for_positive_and_negative_slopes() {
        fn brute_force(page: &Page<'_>, body: f32, slope: f32) -> Vec<[f32; 4]> {
            let thick = ((0.15 * body) as u32).max(3) + 1;
            let long = ((3.0 * body) as u32).max(page.width / 16);
            let w = page.width as usize;
            let h = page.height as i32;
            let cx = page.width as f32 / 2.0;
            let pad = (slope.abs() * cx).ceil() as i32;
            let mut open: Vec<[i32; 4]> = Vec::new();
            let mut done: Vec<[i32; 4]> = Vec::new();
            let mut runs: Vec<[i32; 2]> = Vec::new();
            let mut next: Vec<[i32; 4]> = Vec::new();
            let mut row_buf = vec![0u8; w];
            let x_offsets: Vec<i32> = (0..page.width)
                .map(|x| (slope * (x as f32 - cx)).round() as i32)
                .collect();
            for y0 in -pad..(h + pad) {
                for (x, (&dy, slot)) in x_offsets.iter().zip(row_buf.iter_mut()).enumerate() {
                    let y = y0 + dy;
                    *slot = if (0..h).contains(&y) {
                        page.levels[y as usize * w + x]
                    } else {
                        0
                    };
                }
                runs.clear();
                let (mut start, mut last) = (None::<i32>, 0i32);
                for (idx, &v) in row_buf.iter().enumerate() {
                    let at = idx as i32;
                    if v != 0 {
                        if start.is_none() {
                            start = Some(at);
                        }
                        last = at;
                    } else if let Some(s) = start
                        && at - last > 2
                    {
                        if (last + 1 - s) as u32 >= long {
                            runs.push([s, last + 1]);
                        }
                        start = None;
                    }
                }
                if let Some(s) = start
                    && (last + 1 - s) as u32 >= long
                {
                    runs.push([s, last + 1]);
                }
                next.clear();
                for &run in &runs {
                    match open
                        .iter()
                        .position(|rule| rule[3] + 1 == y0 && run[0] < rule[1] && rule[0] < run[1])
                    {
                        Some(index) => {
                            let mut rule = open.swap_remove(index);
                            rule = [rule[0].min(run[0]), rule[1].max(run[1]), rule[2], y0];
                            next.push(rule);
                        }
                        None => next.push([run[0], run[1], y0, y0]),
                    }
                }
                done.append(&mut open);
                std::mem::swap(&mut open, &mut next);
                if done.len() + open.len() > 4096 {
                    break;
                }
            }
            done.append(&mut open);
            done.into_iter()
                .filter(|rule| (rule[3] - rule[2]) < thick as i32)
                .map(|[s, e, first, last]| [s as f32, first as f32, e as f32, (last + 1) as f32])
                .collect()
        }

        for slope in [-0.08_f32, -0.035, -0.008, 0.008, 0.035, 0.08] {
            let (w, h) = (640u32, 240u32);
            let cx = w as f32 / 2.0;
            let mut image = paper(w, h);
            // Draw three skewed rules, including one clipping near top/bottom edges.
            for y_mid in [22i32, 110, 215] {
                for x in 15..(w - 15) {
                    let y = y_mid + (slope * (x as f32 - cx)).round() as i32;
                    for dy in 0..2 {
                        if (0..h as i32).contains(&(y + dy)) {
                            image.put_pixel(x, (y + dy) as u32, Rgb([40; 3]));
                        }
                    }
                }
            }
            let page = Page::new(&image).unwrap();
            let actual = page.horizontal_rules_skewed(20.0, slope);
            let expected = brute_force(&page, 20.0, slope);
            assert_eq!(actual, expected, "slope={slope}");
            assert!(!actual.is_empty(), "slope={slope} should detect rules");
        }
    }

    #[cfg(unix)]
    fn thread_cpu_time() -> Option<std::time::Duration> {
        // SAFETY: `libc::timespec` is a plain C struct; zero-initialization avoids
        // platform-specific padding issues and `clock_gettime` populates `ts` on success.
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        if rc != 0 {
            return None;
        }
        let secs = u64::try_from(ts.tv_sec).ok()?;
        let nanos = u32::try_from(ts.tv_nsec).ok()?;
        Some(std::time::Duration::new(secs, nanos))
    }

    #[cfg(windows)]
    fn thread_cpu_time() -> Option<std::time::Duration> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};

        let mut creation = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        // SAFETY: `GetCurrentThread` is a valid pseudo-handle and all four outputs
        // are initialized stack `FILETIME` values.
        let ok = unsafe {
            GetThreadTimes(
                GetCurrentThread(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok == 0 {
            return None;
        }
        let to_100ns =
            |ft: FILETIME| (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
        let total_100ns = to_100ns(kernel).checked_add(to_100ns(user))?;
        let secs = total_100ns / 10_000_000;
        let nanos = ((total_100ns % 10_000_000) * 100) as u32;
        Some(std::time::Duration::new(secs, nanos))
    }

    #[cfg(not(any(unix, windows)))]
    fn thread_cpu_time() -> Option<std::time::Duration> {
        None
    }

    fn measure_cpu_and_wall<T>(
        f: impl FnOnce() -> T,
    ) -> (T, std::time::Duration, std::time::Duration) {
        let cpu_start = thread_cpu_time();
        let wall_start = std::time::Instant::now();
        let out = f();
        let wall = wall_start.elapsed();
        let cpu = match (cpu_start, thread_cpu_time()) {
            (Some(start), Some(end)) => end.saturating_sub(start),
            _ => wall,
        };
        (out, cpu, wall)
    }

    #[test]
    fn skewed_horizontal_rules_on_wide_strip_is_not_quadratic() {
        // Reproduces P1-8: wide low-height page with maximum skew slope 0.08
        // previously iterated `(150 + 2*8000) * 200_000 = 3.23B` positions.
        let image = paper(64_000, 120);
        let page = Page::new(&image).unwrap();
        let (rules, cpu, wall) = measure_cpu_and_wall(|| page.horizontal_rules_skewed(20.0, 0.08));
        assert!(rules.is_empty());
        assert!(
            cpu < std::time::Duration::from_secs(1) && wall < std::time::Duration::from_secs(5),
            "skewed rule scan took cpu={cpu:?} wall={wall:?}"
        );
        // Also exercise a slope where skewed scanlines DO exceed `long` in-bounds.
        let mut wide = paper(16_000, 160);
        let cx = 8_000.0_f32;
        let slope = 0.015_f32;
        for x in 4_000..12_000u32 {
            let y = 80 + (slope * (x as f32 - cx)).round() as i32;
            if (0..160).contains(&y) {
                wide.put_pixel(x, y as u32, Rgb([20; 3]));
                if y + 1 < 160 {
                    wide.put_pixel(x, (y + 1) as u32, Rgb([20; 3]));
                }
            }
        }
        let wide_page = Page::new(&wide).unwrap();
        let (found, cpu, wall) =
            measure_cpu_and_wall(|| wide_page.horizontal_rules_skewed(20.0, slope));
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            cpu < std::time::Duration::from_secs(1) && wall < std::time::Duration::from_secs(5),
            "in-bounds skewed scan took cpu={cpu:?} wall={wall:?}"
        );
    }
}
