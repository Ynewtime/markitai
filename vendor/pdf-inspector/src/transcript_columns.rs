//! markitai: reading order for dense, two-column OCR transcripts.
//!
//! Invisible OCR text over a scan often consists of hundreds of short,
//! slightly tilted lines. A narrow gutter is too small for the general
//! side-by-side table heuristic. Look for two tall parallel regions of
//! prose, render each by the ordinary Markdown reader, then require that
//! the page kept its characters.

use crate::types::{ItemType, TextItem};

struct Gutter {
    split: f32,
    first: f32,
    /// Page item indices for word-by-word transcripts. Keep the
    /// removal mask indexed by the original items, even after sorting.
    row_order: Option<Vec<usize>>,
}

/// Reject tables, sparse layouts and crossings in the body of the page.
fn gutter(items: &[TextItem], page_box: [f64; 4]) -> Option<Gutter> {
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
    if end.len().min(start.len()) < 16 {
        return word_gutter(items, center, w, h);
    }
    if letters[0].min(letters[1]) < 600 || high[0].min(high[1]) - low[0].max(low[1]) < 0.47 * h {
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
    (across <= items.len() / 40).then_some(Gutter {
        split,
        first,
        row_order: None,
    })
}

/// Some transcripts position each word separately. With too few
/// whole lines, use the span of neighbouring words as evidence. Keep
/// their individual coordinates for the normal paragraph renderer.
/// Require a continuous gutter through the entire body, not just
/// through lines that qualify as prose.
fn word_gutter(items: &[TextItem], center: f32, w: f32, h: f32) -> Option<Gutter> {
    if items.len() < 180 {
        return None;
    }
    let mut sides = [Vec::new(), Vec::new()];
    let mut heights = Vec::new();
    for (id, item) in items
        .iter()
        .enumerate()
        .filter(|(_, i)| matches!(i.item_type, ItemType::Text))
    {
        if item.width <= 0. || item.height <= 0. {
            return None;
        }
        heights.push(item.height);
        sides[usize::from(item.x + item.width / 2. >= center)].push(id);
    }
    if sides.iter().any(|s| s.len() < 80) {
        return None;
    }
    crate::sort::f32_ascending(&mut heights);
    let tolerance = heights[heights.len() / 2] * 0.45;
    let mut high = [f32::NEG_INFINITY; 2];
    let mut low = [f32::INFINITY; 2];
    for (side, runs) in sides.iter_mut().enumerate() {
        runs.sort_by(|&a, &b| items[b].y.total_cmp(&items[a].y));
        let mut lines = 0;
        let mut letters = 0;
        let mut rest = runs.as_mut_slice();
        while let Some(top) = rest.first().map(|&i| items[i].y) {
            let n = rest.partition_point(|&i| top - items[i].y <= tolerance);
            let row;
            (row, rest) = rest.split_at_mut(n);
            row.sort_by(|&a, &b| items[a].x.total_cmp(&items[b].x));
            if n < 3 {
                continue;
            }
            let last = &items[row[n - 1]];
            let width = last.x + last.width - items[row[0]].x;
            if !(0.22 * w..=0.51 * w).contains(&width)
                || row
                    .windows(2)
                    .any(|p| items[p[1]].x - (items[p[0]].x + items[p[0]].width) > 0.04 * w)
                || row
                    .iter()
                    .map(|&i| items[i].text.split_whitespace().count())
                    .sum::<usize>()
                    < 4
            {
                continue;
            }
            let count = row
                .iter()
                .flat_map(|&i| items[i].text.chars())
                .filter(|c| c.is_alphabetic())
                .count();
            if count < 18 {
                continue;
            }
            high[side] = high[side].max(top);
            low[side] = low[side].min(top);
            letters += count;
            lines += 1;
        }
        if lines < 16 || letters < 600 {
            return None;
        }
    }
    if high[0].min(high[1]) - low[0].max(low[1]) < 0.47 * h {
        return None;
    }
    let first = high[0].max(high[1]);
    let body = |&&id: &&usize| items[id].y <= first + items[id].height;
    let mut left_ends: Vec<f32> = sides[0]
        .iter()
        .filter(body)
        .map(|&i| items[i].x + items[i].width)
        .collect();
    let mut right_starts: Vec<f32> = sides[1]
        .iter()
        .filter(body)
        .map(|&i| items[i].x)
        .collect();
    if left_ends.len() < 40 || right_starts.len() < 40 {
        return None;
    }
    // markitai: Like whole-line `gutter`, allow a few OCR word boxes to
    // overshoot slightly past the ink by anchoring the gutter on the
    // 95th/5th percentiles, then explicitly vetting every body item against
    // the resulting split.
    crate::sort::f32_ascending(&mut left_ends);
    crate::sort::f32_ascending(&mut right_starts);
    let left = left_ends[left_ends.len() - 1 - left_ends.len() / 20];
    let right = right_starts[right_starts.len() / 20];
    let split = (left + right) / 2.;
    if !(0.004..0.14).contains(&((right - left) / w)) || (split - center).abs() > 0.07 * w {
        return None;
    }
    let mut body_count = 0usize;
    let mut across = 0usize;
    let mut split_sides = [Vec::new(), Vec::new()];
    for (i, item) in items.iter().enumerate() {
        if !matches!(item.item_type, ItemType::Text) || item.y > first + item.height {
            continue;
        }
        body_count += 1;
        if item.x < split && item.x + item.width > split {
            // Any word spanning substantially into both columns rejects the gutter.
            if item.x < split - 0.025 * w && item.x + item.width > split + 0.025 * w {
                return None;
            }
            if !(item.width < 0.04 * w && item.text.trim().bytes().all(|c| c.is_ascii_digit())) {
                across += 1;
            }
        }
        split_sides[usize::from(item.x + item.width / 2. >= split)].push(i);
    }
    if across > body_count / 40 {
        return None;
    }
    // Re-sort each split-side independently into reading order (row bands by Y,
    // then X) so items sitting between `center` and `split` stay in their true
    // column order.
    for runs in &mut split_sides {
        runs.sort_by(|&a, &b| items[b].y.total_cmp(&items[a].y));
        let mut rest = runs.as_mut_slice();
        while let Some(top) = rest.first().map(|&i| items[i].y) {
            let n = rest.partition_point(|&i| top - items[i].y <= tolerance);
            let row;
            (row, rest) = rest.split_at_mut(n);
            row.sort_by(|&a, &b| items[a].x.total_cmp(&items[b].x));
        }
    }
    // The original whole-page row sort may have interleaved neighbouring
    // baselines. Keep headers in the original order, followed by the two
    // independently sorted columns.
    let mut order: Vec<_> = items
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (t.y > first + t.height).then_some(i))
        .collect();
    order.extend(split_sides.into_iter().flatten());
    Some(Gutter {
        split,
        first,
        row_order: Some(order),
    })
}

type Part = (Vec<TextItem>, Vec<bool>);

pub(crate) struct Columns {
    pub(crate) parts: [Part; 3],
    pub(crate) removed: String,
    pub(crate) hyphens: usize,
    pub(crate) labels: Vec<(u16, f32)>,
}

/// Leave a pointer to the printed line numbers in the Markdown source.
/// Use only checked numeric values, never interpolate text from the file.
/// Keep gaps, as a missing marker may not actually have been printed.
pub(crate) fn append_labels(md: &mut String, labels: &[(u16, f32)]) {
    if labels.is_empty() {
        return;
    }
    use std::fmt::Write;
    md.push_str("\n\n<!-- Source lines (number@PDF-y):");
    for (number, y) in labels {
        let _ = write!(md, " {number}@{y:.1}");
    }
    md.push_str(" -->");
}

/// Marginal line numbers are a narrow, right-aligned arithmetic sequence
/// *inside* the gutter. A gap in the sequence must occupy the right number
/// of lines. No other numbers on a page qualify.
fn line_numbers(items: &[TextItem], split: f32) -> Vec<(usize, u16)> {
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
    let mut indices: Vec<_> = candidates
        .into_iter()
        .map(|(index, _, n)| (index, n))
        .collect();
    indices.sort_unstable();
    indices
}

pub(crate) fn partition(items: &[TextItem], mask: &[bool], page_box: [f64; 4]) -> Option<Columns> {
    if items.len() != mask.len() {
        return None;
    }
    let Gutter {
        split,
        first,
        row_order,
    } = gutter(items, page_box)?;
    let mut groups: [Part; 3] = Default::default();
    let mut removed = String::new();
    let mut hyphens = 0;
    let mut labels = Vec::new();
    let numbers = line_numbers(items, split);
    for pos in 0..row_order.as_ref().map_or(items.len(), Vec::len) {
        let i = row_order.as_ref().map_or(pos, |order| order[pos]);
        let (item, remove) = (&items[i], mask[i]);
        if !matches!(item.item_type, ItemType::Text) {
            continue;
        }
        if let Ok(pos) = numbers.binary_search_by_key(&i, |&(index, _)| index) {
            if !remove {
                removed.push_str(item.text.trim());
                labels.push((numbers[pos].1, item.y));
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
    labels.sort_unstable_by_key(|&(n, _)| n);
    Some(Columns {
        labels,
        parts: groups,
        removed,
        hyphens,
    })
}

pub(crate) fn same_text(a: &str, b: &str, numbers: &str, hyphens: usize) -> bool {
    same_text_with_options(a, b, numbers, hyphens, false)
}

/// markitai: character-conservation check for prose-only OCR column rendering
/// where table detection was intentionally skipped on both sides (so any `|`
/// character is a literal OCR glyph rather than Markdown table syntax).
pub(crate) fn same_text_prose(a: &str, b: &str, numbers: &str, hyphens: usize) -> bool {
    same_text_with_options(a, b, numbers, hyphens, true)
}

fn same_text_with_options(
    a: &str,
    b: &str,
    numbers: &str,
    hyphens: usize,
    allow_literal_pipes: bool,
) -> bool {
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
        && (allow_literal_pipes || (!a.contains('|') && !b.contains('|')))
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
    fn word_boxes_use_independent_baselines_and_the_original_removal_mask() {
        let page = [0., 0., 600., 800.];
        let mut runs = vec![item("Page title", 220., 775., 160.)];
        let mut mask = vec![false];
        // Neighbouring baselines in the two columns are offset. Feed
        // words from different rows interleaved and in reversed x order.
        for word in (0..4).rev() {
            for n in (0..48).rev() {
                for side in [1, 0] {
                    let x = 30. + 280. * side as f32 + 65. * word as f32;
                    let y = 720. - 13. * n as f32 - 6. * side as f32 + 0.3 * word as f32;
                    runs.push(item(&format!("sample{side}{n}_{word}"), x, y, 60.));
                    mask.push((side, n, word) == (1, 31, 2));
                }
            }
        }
        let cols = partition(&runs, &mask, page).unwrap();
        assert_eq!(cols.parts[0].0[0].text, "Page title");
        for side in [0, 1] {
            let (words, flags) = &cols.parts[side + 1];
            assert_eq!(words.len(), 48 * 4);
            for (i, word) in words.iter().enumerate() {
                assert_eq!(word.text, format!("sample{side}{}_{}", i / 4, i % 4));
                assert_eq!(flags[i], side == 1 && i == 31 * 4 + 2);
            }
        }
        assert!(partition(&runs, &mask[1..], page).is_none());
        for odd in [
            item("crossing the middle", 280., 610., 70.),
            item("שלום", 320., 205., 60.),
            item("unpositioned", f32::NAN, 310., 60.),
            item("broken", 60., f32::INFINITY, 60.),
        ] {
            runs.push(odd);
            assert!(gutter(&runs, page).is_none());
            runs.pop();
        }
        assert!(gutter(&runs[..160], page).is_none());
        for run in &mut runs {
            run.text = "12345678".into();
        }
        assert!(gutter(&runs, page).is_none());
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
    fn source_markers_keep_gaps_and_respect_existing_masks() {
        let mut items = columns();
        // The gutter's centre is 300. Numbering starts at 10.
        for n in [20, 15, 10, 30, 35, 40, 45] {
            let text = if n == 10 { "1O".into() } else { n.to_string() };
            items.push(item(&text, 296., 720. - n as f32 * 10., 8.));
        }
        let mut mask = vec![false; items.len()];
        *mask.last_mut().unwrap() = true;
        let cols = partition(&items, &mask, [0., 0., 600., 800.]).unwrap();
        assert_eq!(cols.removed, "20151O303540");
        let mut md = String::from("text");
        append_labels(&mut md, &[]);
        assert_eq!(md, "text");
        append_labels(&mut md, &cols.labels);
        assert_eq!(md,"text\n\n<!-- Source lines (number@PDF-y): 10@620.0 15@570.0 20@520.0 30@420.0 35@370.0 40@320.0 -->");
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

    #[test]
    fn word_gutter_tolerates_minor_ocr_overshoot_and_same_text_prose_allows_pipes() {
        let page = [0., 0., 600., 800.];
        let mut runs = Vec::new();
        for n in 0..50 {
            for word in 0..4 {
                runs.push(item(
                    &format!("sample0_{n}_{word}"),
                    30. + 62. * word as f32,
                    720. - 12. * n as f32,
                    58.,
                ));
                runs.push(item(
                    &format!("sample1_{n}_{word}"),
                    312. + 62. * word as f32,
                    720. - 12. * n as f32,
                    58.,
                ));
            }
        }
        // One slightly wide OCR word box intruding a few points past the split
        // (<= 0.025 * 600 = 15pt on the far side) must not defeat gutter detection.
        runs.push(item("slightovershoot", 240., 400., 65.));
        let mask = vec![false; runs.len()];
        let cols = partition(&runs, &mask, page).expect("minor OCR overshoot tolerated");
        assert!(cols.parts[1].0.len() >= 200);
        assert!(cols.parts[2].0.len() >= 200);

        // A genuinely wide spanning line crossing deeply (>15pt on both sides)
        // must still be rejected.
        runs.push(item("genuinely spanning text", 240., 450., 120.));
        assert!(gutter(&runs, page).is_none());

        // `same_text_prose` preserves literal OCR pipe noise while `same_text` rejects it.
        assert!(!same_text("word | noise", "word | noise", "", 0));
        assert!(same_text_prose("word | noise", "word | noise", "", 0));
    }
}
