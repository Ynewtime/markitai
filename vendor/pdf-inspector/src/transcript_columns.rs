//! markitai: reading order for dense, two-column OCR transcripts.
//!
//! Invisible OCR text over a scan often consists of hundreds of short,
//! slightly tilted lines. A narrow gutter is too small for the general
//! side-by-side table heuristic. Look for two tall parallel regions of
//! prose, render each by the ordinary Markdown reader, then require that
//! the page kept its characters.

use crate::types::{ItemType, TextItem};

/// Reject tables, sparse layouts and crossings in the body of the page.
fn gutter(items: &[TextItem], page_box: [f64; 4]) -> Option<(f32, f32)> {
    let [left, bottom, right, top] = page_box.map(|v| v as f32);
    let (w, h) = (right - left, top - bottom);
    if !(w > 0. && h > 0.)
        || !(50..=6000).contains(&items.len())
        || items.iter().map(|item| item.text.len()).sum::<usize>() > 256 * 1024
    {
        return None;
    }
    let center = (left + right) / 2.;
    let mut end = Vec::new();
    let mut start = Vec::new();
    let mut high = [bottom; 2];
    let mut low = [top; 2];
    let mut letters = [0usize; 2];
    for item in items {
        if matches!(item.item_type, ItemType::Image) {
            continue;
        }
        if !matches!(item.item_type, ItemType::Text)
            || item.rotation.min(360. - item.rotation).abs() > 1.5
            || ![item.x, item.y, item.width, item.height, item.rotation]
                .iter()
                .all(|v| v.is_finite())
            || item.text.chars().any(crate::text_utils::is_rtl_char)
        {
            return None;
        }
        if item.width < 0.22 * w
            || item.width > 0.51 * w
            || item.text.split_whitespace().count() < 4
        {
            continue;
        }
        let count = item.text.chars().filter(|c| c.is_alphabetic()).count();
        if count < 18 {
            continue;
        }
        let side = usize::from(item.x + item.width * 0.5 > center);
        if side == 0 {
            end.push(item.x + item.width);
        } else {
            start.push(item.x);
        }
        high[side] = high[side].max(item.y);
        low[side] = low[side].min(item.y);
        letters[side] += count;
    }
    if end.len().min(start.len()) < 16
        || letters[0].min(letters[1]) < 600
        || high[0].min(high[1]) - low[0].max(low[1]) < 0.47 * h
    {
        return None;
    }
    // A few OCR boxes can overshoot the ink. Both edges must still
    // leave a gutter near the middle of the sheet.
    crate::sort::f32_ascending(&mut end);
    crate::sort::f32_ascending(&mut start);
    let x0 = end[end.len() - 1 - end.len() / 20];
    let x1 = start[start.len() / 20];
    let split = (x0 + x1) / 2.;
    if !(0.004..0.14).contains(&((x1 - x0) / w)) || (split - center).abs() > 0.07 * w {
        return None;
    }
    let mut across = 0;
    let first = high[0].max(high[1]);
    for item in items {
        if matches!(item.item_type, ItemType::Text)
            && item.x < split
            && item.x + item.width > split
            && item.y <= first
        {
            if item.x < split - 0.06 * w && item.x + item.width > split + 0.06 * w {
                return None;
            }
            // Standalone numbers between prose columns can be line numbers.
            if item.width < 0.04 * w && item.text.trim().bytes().all(|c| c.is_ascii_digit()) {
                continue;
            }
            across += 1;
        }
    }
    (across <= items.len() / 40).then_some((split, first))
}

type Part = (Vec<TextItem>, Vec<bool>);

pub(crate) struct Columns {
    pub(crate) parts: [Part; 3],
    pub(crate) removed: String,
    pub(crate) hyphens: usize,
}

/// Marginal line numbers are a narrow, right-aligned arithmetic sequence
/// *inside* the gutter. A gap in the sequence must occupy the right number
/// of lines. No other numbers on a page qualify.
fn line_numbers(items: &[TextItem], split: f32) -> Vec<usize> {
    let mut candidates: Vec<_> = items
        .iter()
        .enumerate()
        .filter_map(|(index, i)| {
            let t = i.text.trim();
            if !matches!(i.item_type, ItemType::Text)
                || !(i.x < split && split < i.x + i.width)
                || i.width > i.height * 2.
                || t.len() > 3
                || !t.starts_with(|c: char| c.is_ascii_digit())
            {
                return None;
            }
            // Some OCR layers read a zero as a capital O.
            let n = t.replace('O', "0").parse::<u16>().ok()?;
            (n > 0 && n % 5 == 0).then_some((index, i, n))
        })
        .collect();
    if candidates.len() < 6 {
        return vec![];
    }
    candidates.sort_by_key(|(_, _, n)| *n);
    let Some(&(_, first, lo)) = candidates.first() else {
        return vec![];
    };
    let (_, last, hi) = *candidates.last().unwrap();
    let pitch = (first.y - last.y) / f32::from(hi - lo);
    if !(0.6..=2.).contains(&(pitch / first.height))
        || first.y - last.y < first.height * 20.
        || candidates.windows(2).any(|p| p[0].2 == p[1].2)
        || candidates.iter().any(|(_, i, n)| {
            (first.x + first.width - i.x - i.width).abs() > pitch * 0.25
                || (first.y - i.y - f32::from(*n - lo) * pitch).abs() > pitch * 0.35
        })
    {
        return vec![];
    }
    let mut indices: Vec<_> = candidates.into_iter().map(|(index, _, _)| index).collect();
    indices.sort_unstable();
    indices
}

pub(crate) fn partition(items: &[TextItem], mask: &[bool], page_box: [f64; 4]) -> Option<Columns> {
    let (split, first) = gutter(items, page_box)?;
    let mut groups: [Part; 3] = Default::default();
    let mut removed = String::new();
    let mut hyphens = 0;
    let numbers = line_numbers(items, split);
    for (i, (item, &remove)) in items.iter().zip(mask).enumerate() {
        if !matches!(item.item_type, ItemType::Text) {
            continue;
        }
        if numbers.binary_search(&i).is_ok() {
            if !remove {
                removed.push_str(item.text.trim());
            }
            continue;
        }
        if item.text.trim_end().ends_with('-') {
            hyphens += 1;
        }
        let index = if item.y > first + item.height {
            0
        } else if item.x + 0.5 * item.width < split {
            1
        } else {
            2
        };
        groups[index].0.push(item.clone());
        groups[index].1.push(remove);
    }
    Some(Columns {
        parts: groups,
        removed,
        hyphens,
    })
}

pub(crate) fn same_text(a: &str, b: &str, numbers: &str, hyphens: usize) -> bool {
    // The Markdown reader rejoins words split by a line-end hyphen. All
    // other non-whitespace characters must be accounted for, including
    // the exact characters of the detected marginal labels.
    let glyphs = |s: &str, suffix: &str| {
        let mut v: Vec<char> = s
            .chars()
            .chain(suffix.chars())
            .filter(|&c| !c.is_whitespace() && c != '-')
            .collect();
        v.sort_unstable();
        v
    };
    a.len().max(b.len()) <= 256 * 1024
        && !a.contains('|')
        && !b.contains('|')
        && a.matches('-').count().abs_diff(b.matches('-').count()) <= hyphens
        && glyphs(a, "") == glyphs(b, numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(text: &str, x: f32, y: f32, width: f32) -> TextItem {
        TextItem {
            text: text.into(),
            x,
            y,
            width,
            height: 11.0,
            font: "F1".into(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: 11.0,
            page: 1,
            is_bold: false,
            is_italic: false,
            font_weight: None,
            bold_source: None,
            fixed_pitch: None,
            fill_color: None,
            stroke_color: None,
            render_mode: None,
            is_underline: false,
            is_strikeout: false,
            rotation: 0.0,
            advance_known: true,
            item_type: ItemType::Text,
            mcid: None,
            baseline_shift: 0.0,
        }
    }

    fn columns() -> Vec<TextItem> {
        let mut items = Vec::new();
        for n in 0..50 {
            for x in [30., 305.] {
                items.push(item(
                    "A sufficiently long passage of ordinary prose for a test.",
                    x,
                    730. - n as f32 * 13.,
                    265.,
                ));
            }
        }
        items
    }

    #[test]
    fn prose_columns_preserve_masks_and_decline_crossing_text_or_tables() {
        let page = [0., 0., 600., 800.];
        let mut items = columns();
        let mut mask = vec![false; items.len()];
        mask[17] = true;
        let cols = partition(&items, &mask, page).unwrap();
        assert_eq!(cols.parts[1].0.len(), 50);
        assert_eq!(cols.parts[2].0.len(), 50);
        assert!(cols.parts[2].1[8]);
        items[24].width = 400.;
        assert!(gutter(&items, page).is_none());
        for i in &mut items {
            i.text = "4.75".into();
        }
        assert!(gutter(&items, page).is_none());
        assert!(same_text("pref- ix 20", "prefix", "20", 1));
        assert!(!same_text("pref- ix 20", "prefiz", "20", 1));
        assert!(!same_text("|table|", "|table|", "", 0));
    }

    #[test]
    fn gutter_labels_need_the_full_arithmetic_and_geometric_pattern() {
        let mut marks: Vec<_> = (1..=8)
            .map(|i| item(&(i * 5).to_string(), 296., 700. - 50. * i as f32, 8.))
            .collect();
        marks[1].text = "1O".into();
        assert_eq!(line_numbers(&marks, 300.).len(), 8);
        marks[4].text = "30".into();
        assert!(line_numbers(&marks, 300.).is_empty());
        marks[4].text = "25".into();
        marks[3].y += 12.;
        assert!(line_numbers(&marks, 300.).is_empty());
        assert!(line_numbers(&marks[..4], 300.).is_empty());
    }
}
