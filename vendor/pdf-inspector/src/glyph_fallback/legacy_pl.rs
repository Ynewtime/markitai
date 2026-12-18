//! markitai: Some Polish Type 1 fonts replaced a few glyphs but retained their old
//! names (e.g. /product for ł). A generated Unicode table can repeat this
//! mistake. Do not translate text by language or assume a code position.
//! Require agreement between the name-based encoding and the CMap, and
//! check the drawing against an ordinary letter in the very same subset.

use crate::tounicode::ToUnicodeCMap;
use ttf_parser::{cff, OutlineBuilder, Rect};

/// Old name, declared text, unaccented glyph, replacement.
const LETTERS: &[(&str, char, &str, char)] = &[
    ("agrave", 'à', "a", 'ą'),
    ("acute", '´', "e", 'ę'),
    ("ccedilla", 'ç', "c", 'ć'),
    ("florin", 'ƒ', "n", 'ń'),
    ("Ecircumflex", 'Ê', "s", 'ś'),
    ("ecircumflex", 'ê', "z", 'ź'),
    ("hungarumlaut", '˝', "z", 'ż'),
    ("product", '∏', "l", 'ł'),
];

pub(crate) fn repair<'a>(
    map: &mut ToUnicodeCMap,
    font: &lopdf::Dictionary,
    doc: &lopdf::Document,
    program: impl FnOnce() -> Option<&'a [u8]>,
) {
    let Some(name) = font.get(b"BaseFont").ok().and_then(|n| n.as_name().ok()) else {
        return;
    };
    if map.code_byte_length != 1
        || !name
            .split(|&c| c == b'-')
            .next()
            .is_some_and(|family| family.ends_with(b"PL"))
    {
        return;
    }
    let Some(encoding) = crate::extractor::fonts::parse_font_encoding(doc, font) else {
        return;
    };
    let Some(face) = program().and_then(cff::Table::parse) else {
        return;
    };
    if face.number_of_glyphs() > 256 {
        return;
    }
    let mut changes = Vec::new();
    for &(glyph, old, base, new) in LETTERS {
        let mut codes = encoding
            .map
            .iter()
            .filter_map(|(&c, &dest)| (dest == old).then_some(u16::from(c)));
        let Some(code) = codes.next() else { continue };
        if codes.next().is_some() || map.lookup(code) != Some(old.to_string()) {
            continue;
        }
        let (Some(original), Some(accented)) = (drawing(&face, base), drawing(&face, glyph)) else {
            continue;
        };
        if based_on(&original, &accented, new) {
            changes.push((code, new));
        }
    }
    // A partial resemblance, even one that looks like a struck l, is
    // insufficient evidence for changing an explicit Unicode table.
    if changes.len() >= 4
        && changes
            .iter()
            .any(|(_, letter)| matches!(letter, 'ą' | 'ę'))
    {
        for (code, new) in changes {
            map.char_map.insert(code, new.to_string());
        }
    }
}

#[derive(Default)]
struct Points(Vec<(i16, i16)>);

impl Points {
    fn add(&mut self, x: f32, y: f32) {
        if self.0.len() <= 256 {
            self.0.push((x.round() as i16, y.round() as i16));
        }
    }
}

impl OutlineBuilder for Points {
    fn move_to(&mut self, x: f32, y: f32) {
        self.add(x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.add(x, y);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.add(x1, y1);
        self.add(x, y);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.add(x1, y1);
        self.add(x2, y2);
        self.add(x, y);
    }
    fn close(&mut self) {}
}

struct Drawing {
    points: Vec<(i16, i16)>,
    bounds: Rect,
}

fn drawing(face: &cff::Table<'_>, name: &str) -> Option<Drawing> {
    let id = face.glyph_index_by_name(name)?;
    let mut pen = Points::default();
    let bounds = face.outline(id, &mut pen).ok()?;
    if pen.0.len() > 256 {
        return None;
    }
    pen.0.sort_unstable();
    pen.0.dedup();
    (pen.0.len() >= 8).then_some(Drawing {
        points: pen.0,
        bounds,
    })
}

fn based_on(base: &Drawing, letter: &Drawing, new: char) -> bool {
    let a = base.bounds;
    let b = letter.bounds;
    let h = i32::from(a.y_max) - i32::from(a.y_min);
    if h <= 0 || letter.points.len() < base.points.len() + 4 {
        return false;
    }
    let extra_above = i32::from(b.y_max) - i32::from(a.y_max);
    let extra_below = i32::from(a.y_min) - i32::from(b.y_min);
    let extends = |length| (h / 8..=h * 3 / 4).contains(&length);
    match new {
        // An ogonek extends below x-height letters; a grave accent
        // does not, and an acute accent alone isn't an e.
        'ą' | 'ę' => {
            extra_above == 0
                && extends(extra_below)
                && base
                    .points
                    .iter()
                    .filter(|p| letter.points.binary_search(p).is_ok())
                    .count()
                    * 5
                    >= base.points.len() * 4
        }
        // A stroke can shift the stem a few font units horizontally.
        'ł' => {
            extra_above == 0
                && extra_below == 0
                && base
                    .points
                    .iter()
                    .filter(|&&(x, y)| {
                        letter
                            .points
                            .iter()
                            .any(|&(u, v)| y == v && (i32::from(x) - i32::from(u)).abs() <= h / 30)
                    })
                    .count()
                    * 5
                    >= base.points.len() * 3
        }
        // A free-standing accent above an otherwise unchanged base.
        _ => {
            if extra_below != 0
                || !extends(extra_above)
                || !base
                    .points
                    .iter()
                    .all(|p| letter.points.binary_search(p).is_ok())
            {
                return false;
            }
            let mut top = (i16::MIN, i16::MIN);
            let mut low = (i16::MAX, i16::MAX);
            for &(x, y) in &letter.points {
                if y <= a.y_max {
                    if base.points.binary_search(&(x, y)).is_err() {
                        return false;
                    }
                } else {
                    low = (low.0.min(x), low.1.min(y));
                    top = (top.0.max(x), top.1.max(y));
                }
            }
            let width = i32::from(top.0) - i32::from(low.0);
            let height = i32::from(top.1) - i32::from(low.1);
            if width <= 0 || height <= 0 {
                return false;
            }
            // Both z variants have a mark. Require the dot to be round
            // and the acute to rise to the right.
            if new == 'ż' {
                return (width - height).abs() * 5 <= height;
            }
            let middle = i32::from(low.0) + i32::from(top.0);
            letter.points.iter().all(|&(x, y)| {
                (y != top.1 || i32::from(x) * 2 >= middle)
                    && (y != low.1 || i32::from(x) * 2 <= middle)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_accent_above_the_same_letter_is_not_an_ogonek() {
        let draw = |extra: &[(i16, i16)]| {
            let mut points = vec![
                (0, 0),
                (0, 100),
                (0, 300),
                (10, 500),
                (40, 500),
                (50, 400),
                (50, 100),
                (50, 0),
            ];
            points.extend_from_slice(extra);
            points.sort_unstable();
            let bounds = Rect {
                x_min: 0,
                x_max: 50,
                y_min: points.iter().map(|p| p.1).min().unwrap(),
                y_max: points.iter().map(|p| p.1).max().unwrap(),
            };
            Drawing { points, bounds }
        };
        let base = draw(&[]);
        let high = draw(&[(10, 600), (20, 600), (40, 700), (50, 700)]);
        let low = draw(&[(40, -20), (30, -100), (45, -100), (50, -15)]);
        assert!(based_on(&base, &high, 'ć'));
        assert!(!based_on(&base, &high, 'ę'));
        assert!(based_on(&base, &low, 'ę'));
        assert!(!based_on(&base, &low, 'ć'));
        assert!(!based_on(&base, &base, 'ł'));
    }

    #[test]
    fn a_normal_font_does_not_open_the_program() {
        let mut dict = lopdf::Dictionary::new();
        dict.set("BaseFont", lopdf::Object::Name(b"Sample-Regular".to_vec()));
        let mut map = ToUnicodeCMap::new();
        map.code_byte_length = 1;
        map.char_map.insert(123, "∏".into());
        repair(&mut map, &dict, &lopdf::Document::new(), || {
            panic!("unneeded program")
        });
        assert_eq!(map.lookup(123).as_deref(), Some("∏"));
    }
}
