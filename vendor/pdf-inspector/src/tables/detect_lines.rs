//! Line-based table detection.
//!
//! Detects tables from PDF path operators (`m`/`l`/`S`) that draw ruled
//! gridlines.  Many IRS forms and government PDFs use these instead of
//! `re` (rectangle) operators.

use std::collections::{HashMap, HashSet};

use crate::tables::Table;
use crate::types::{PdfLine, PdfRect, TextItem};

use super::cell_text::{cell_fragment, join_cell_items, push_cell_item};
use super::detect_rects::{assign_items_to_grid, snap_edges};

const RULE_Y_TOLERANCE: f32 = 2.0;
const RULE_JOIN_GAP: f32 = 6.0;
const RULE_SPAN_TOLERANCE: f32 = 8.0;
const TEXT_ROW_TOLERANCE: f32 = 2.5;
const DENSE_CHART_MIN_VERTICAL_EDGES: usize = 27;
const DENSE_CHART_LABEL_PAD: f32 = 20.0;
const DENSE_CHART_MAX_SHARED_PANEL_GRIDS: usize = 4;

type HorizontalRule = (f32, f32, f32); // (y, x_min, x_max)
type VerticalRule = (f32, f32, f32); // (x, y_min, y_max)
type AnchoredRow<'a> = (f32, Vec<(usize, &'a TextItem)>);

fn dense_chart_grids_are_co_located(
    left: (f32, f32, f32, f32),
    right: (f32, f32, f32, f32),
) -> bool {
    let left_width = left.2 - left.0;
    let right_width = right.2 - right.0;
    let left_height = left.3 - left.1;
    let right_height = right.3 - right.1;
    let horizontal_overlap = (left.2.min(right.2) - left.0.max(right.0)).max(0.0);
    let vertical_overlap = (left.3.min(right.3) - left.1.max(right.1)).max(0.0);
    let horizontal_gap = (left.0.max(right.0) - left.2.min(right.2)).max(0.0);
    let vertical_gap = (left.1.max(right.1) - left.3.min(right.3)).max(0.0);

    (vertical_overlap >= left_height.min(right_height) * 0.5
        && horizontal_gap <= left_width.min(right_width) * 0.5)
        || (horizontal_overlap >= left_width.min(right_width) * 0.5
            && vertical_gap <= left_height.min(right_height) * 0.5)
}

#[derive(Debug)]
struct TextAnchorTable {
    table: Table,
    x_left: f32,
    x_right: f32,
    y_bottom: f32,
    y_top: f32,
}

/// Merge touching path segments into logical horizontal rules.
///
/// Forms and segmented-cell tables often stroke one segment per cell at the
/// same y coordinate. Treating those as unrelated rules manufactures column
/// edges from path endpoints; joining them first exposes the actual table
/// band while text anchors recover the columns.
fn merge_horizontal_segments(horizontals: &[HorizontalRule]) -> Vec<HorizontalRule> {
    let mut sorted = horizontals.to_vec();
    crate::sort::stable(&mut sorted, &mut |left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });

    let mut y_groups: Vec<Vec<HorizontalRule>> = Vec::new();
    for rule in sorted {
        if y_groups
            .last()
            .and_then(|group| group.first())
            .is_some_and(|first| (first.0 - rule.0).abs() <= RULE_Y_TOLERANCE)
        {
            y_groups.last_mut().expect("checked above").push(rule);
        } else {
            y_groups.push(vec![rule]);
        }
    }

    let mut merged = Vec::new();
    for mut group in y_groups {
        crate::sort::stable(&mut group, &mut |left, right| left.1.total_cmp(&right.1));
        let y = group.iter().map(|rule| rule.0).sum::<f32>() / group.len() as f32;
        let mut current = (y, group[0].1, group[0].2);
        for rule in group.into_iter().skip(1) {
            if rule.1 <= current.2 + RULE_JOIN_GAP {
                current.2 = current.2.max(rule.2);
            } else {
                merged.push(current);
                current = (y, rule.1, rule.2);
            }
        }
        merged.push(current);
    }
    crate::sort::stable(&mut merged, &mut |left, right| right.0.total_cmp(&left.0));
    merged
}

/// markitai: quantize a finite horizontal coordinate into a tolerance bucket of
/// width `RULE_SPAN_TOLERANCE`. Any two coordinates within `RULE_SPAN_TOLERANCE`
/// land in the same or immediately adjacent buckets (`|b1 - b2| <= 1`).
fn span_bucket_key(x0: f32, x1: f32) -> Option<(i64, i64)> {
    if !x0.is_finite() || !x1.is_finite() || x0.abs() >= 1.0e9 || x1.abs() >= 1.0e9 {
        return None;
    }
    let scale = f64::from(RULE_SPAN_TOLERANCE);
    Some((
        (f64::from(x0) / scale).floor() as i64,
        (f64::from(x1) / scale).floor() as i64,
    ))
}

fn group_rules_by_span(rules: &[HorizontalRule]) -> Vec<Vec<HorizontalRule>> {
    let mut groups: Vec<Vec<HorizontalRule>> = Vec::new();
    // markitai: each `(bx, by)` bucket can hold at most one group because any
    // two spans in the same bucket are already within `RULE_SPAN_TOLERANCE` on
    // both endpoints; checking the 9 adjacent buckets matches the linear scan
    // identically in O(N) time instead of O(N^2).
    let mut bucket_to_group: HashMap<(i64, i64), usize> = HashMap::new();
    for &rule in rules {
        let Some((bx, by)) = span_bucket_key(rule.1, rule.2) else {
            continue;
        };
        let mut best_group: Option<(usize, f32)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let Some(&index) = bucket_to_group.get(&(bx + dx, by + dy)) else {
                    continue;
                };
                let first = groups[index][0];
                if (first.1 - rule.1).abs() <= RULE_SPAN_TOLERANCE
                    && (first.2 - rule.2).abs() <= RULE_SPAN_TOLERANCE
                {
                    let endpoint_error = (first.1 - rule.1).abs() + (first.2 - rule.2).abs();
                    let better = match best_group {
                        None => true,
                        Some((best_idx, best_err)) => match endpoint_error.total_cmp(&best_err) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Equal => index < best_idx,
                            std::cmp::Ordering::Greater => false,
                        },
                    };
                    if better {
                        best_group = Some((index, endpoint_error));
                    }
                }
            }
        }
        if let Some((index, _)) = best_group {
            groups[index].push(rule);
        } else {
            let index = groups.len();
            groups.push(vec![rule]);
            bucket_to_group.entry((bx, by)).or_insert(index);
        }
    }
    for group in &mut groups {
        crate::sort::stable(group, &mut |left, right| right.0.total_cmp(&left.0));
    }
    groups
}

fn numbered_table_caption(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("table ") else {
        return false;
    };
    rest.split_whitespace().next().is_some_and(|token| {
        if token
            .trim_matches(|c: char| !c.is_ascii_digit())
            .parse::<u32>()
            .is_ok()
        {
            return true;
        }
        // markitai: also recognize IEEE/academic Roman-numeral table captions
        // (`TABLE I`, `TABLE II`, ...) so stacked tables split cleanly.
        let roman = token.trim_matches(|c: char| !c.is_ascii_alphabetic());
        matches!(
            roman,
            "i" | "ii"
                | "iii"
                | "iv"
                | "v"
                | "vi"
                | "vii"
                | "viii"
                | "ix"
                | "x"
                | "xi"
                | "xii"
                | "xiii"
                | "xiv"
                | "xv"
                | "xvi"
                | "xvii"
                | "xviii"
                | "xix"
                | "xx"
        )
    })
}

/// Split equal-width rules into independent vertical runs.
///
/// Consecutive booktabs tables often share identical x endpoints. A numbered
/// caption is an explicit separator; a large mostly-empty gap is the fallback
/// for captionless tables. Requiring at least two rules on both sides and a
/// proportionally large empty interval protects long tables whose top/middle/
/// bottom rules surround many regularly spaced text rows.
fn split_independent_rule_runs(
    rules: &[HorizontalRule],
    items: &[TextItem],
    page: u32,
) -> Vec<Vec<HorizontalRule>> {
    let Some(&first) = rules.first() else {
        return Vec::new();
    };
    let mut groups = Vec::new();
    let mut current = vec![first];
    for (index, pair) in rules.windows(2).enumerate() {
        let y_min = pair[0].0.min(pair[1].0);
        let y_max = pair[0].0.max(pair[1].0);
        let has_caption = items.iter().any(|item| {
            item.page == page
                && item.y > y_min
                && item.y < y_max
                && numbered_table_caption(&item.text)
        });
        let can_form_two_runs = index + 1 >= 2 && rules.len() - (index + 1) >= 2;
        let rule_gap = y_max - y_min;
        let has_empty_separator = can_form_two_runs && rule_gap >= 36.0 && {
            let x_min = pair[0].1.min(pair[1].1) - RULE_JOIN_GAP;
            let x_max = pair[0].2.max(pair[1].2) + RULE_JOIN_GAP;
            let mut occupied_y: Vec<f32> = items
                .iter()
                .filter(|item| {
                    item.page == page
                        && crate::extractor::is_text_layout_item(item)
                        && !item.text.trim().is_empty()
                        && item.y > y_min
                        && item.y < y_max
                        && item.x + item.width.max(0.0) >= x_min
                        && item.x <= x_max
                })
                .map(|item| item.y)
                .collect();
            occupied_y.push(y_min);
            occupied_y.push(y_max);
            crate::sort::f32_ascending(&mut occupied_y);
            occupied_y.dedup_by(|left, right| (*left - *right).abs() <= TEXT_ROW_TOLERANCE);
            let largest_empty_gap = occupied_y
                .windows(2)
                .map(|window| window[1] - window[0])
                .fold(0.0_f32, f32::max);
            largest_empty_gap >= 36.0_f32.max(rule_gap * 0.45)
        };
        if has_caption || has_empty_separator {
            groups.push(current);
            current = vec![pair[1]];
        } else {
            current.push(pair[1]);
        }
    }
    groups.push(current);
    groups
}

fn collect_anchored_rows<'a>(
    items: &'a [TextItem],
    rules: &[HorizontalRule],
    page: u32,
) -> Vec<AnchoredRow<'a>> {
    let y_top = rules
        .iter()
        .map(|rule| rule.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let y_bottom = rules
        .iter()
        .map(|rule| rule.0)
        .fold(f32::INFINITY, f32::min);
    let x_min = rules
        .iter()
        .map(|rule| rule.1)
        .fold(f32::INFINITY, f32::min);
    let x_max = rules
        .iter()
        .map(|rule| rule.2)
        .fold(f32::NEG_INFINITY, f32::max);

    // Detection clusters rows on raw glyph baselines on purpose. Switching
    // these paths to `line_y()` changed which table hypotheses win on the
    // eval corpus (a footnoted location list became a grid and dissolved a
    // neighbouring header row), so only cell ASSIGNMENT and rendering are
    // script-aware (`assign_items_to_grid`, `cell_text`).
    let mut selected: Vec<(usize, &TextItem)> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            item.page == page
                && crate::extractor::is_text_layout_item(item)
                && !item.text.trim().is_empty()
                && item.y >= y_bottom - RULE_Y_TOLERANCE
                && item.y <= y_top + RULE_Y_TOLERANCE
                && item.x + item.width.max(0.0) >= x_min - RULE_JOIN_GAP
                && item.x <= x_max + RULE_JOIN_GAP
        })
        .collect();
    crate::sort::stable(&mut selected, &mut |left, right| {
        right
            .1
            .y
            .total_cmp(&left.1.y)
            .then_with(|| left.1.x.total_cmp(&right.1.x))
    });

    let mut rows: Vec<AnchoredRow<'a>> = Vec::new();
    for (index, item) in selected {
        if let Some((row_y, row_items)) = rows.last_mut() {
            if (*row_y - item.y).abs() <= TEXT_ROW_TOLERANCE {
                row_items.push((index, item));
                continue;
            }
        }
        rows.push((item.y, vec![(index, item)]));
    }
    for (_, row) in &mut rows {
        crate::sort::stable(row, &mut |left, right| left.1.x.total_cmp(&right.1.x));
    }
    rows
}

fn rules_are_uniform_grid(rules: &[HorizontalRule]) -> bool {
    if rules.len() < 5 {
        return false;
    }
    let spacings: Vec<f32> = rules
        .windows(2)
        .map(|pair| (pair[0].0 - pair[1].0).abs())
        .collect();
    let mean = spacings.iter().sum::<f32>() / spacings.len() as f32;
    if mean <= 0.1 {
        return false;
    }
    let variance = spacings
        .iter()
        .map(|spacing| (spacing - mean).powi(2))
        .sum::<f32>()
        / spacings.len() as f32;
    variance.sqrt() / mean < 0.02
}

fn build_stacked_token_table(rows: &[AnchoredRow<'_>], rules: &[HorizontalRule]) -> Option<Table> {
    if rules.len() != 3 || rows.len() < 5 || rows.iter().any(|(_, row)| row.len() != 1) {
        return None;
    }
    let anchor_x = rows[0].1[0].1.x;
    if rows
        .iter()
        .any(|(_, row)| (row[0].1.x - anchor_x).abs() > RULE_JOIN_GAP)
    {
        return None;
    }
    let body = &rows[1..];
    let token_rows = body
        .iter()
        .filter(|(_, row)| {
            let text = row[0].1.text.trim();
            text.split_whitespace().count() == 1 && text.chars().any(|c| c == '_' || c == ':')
        })
        .count();
    if token_rows * 4 < body.len() * 3 {
        return None;
    }

    let header = cell_fragment(rows[0].1[0].1, rows[0].1[0].1.text.trim());
    let value = body
        .iter()
        .map(|(_, row)| cell_fragment(row[0].1, row[0].1.text.trim()))
        .collect::<Vec<_>>()
        .join(" ");
    let mut item_indices: Vec<usize> = rows
        .iter()
        .flat_map(|(_, row)| row.iter().map(|(index, _)| *index))
        .collect();
    item_indices.sort_unstable();
    item_indices.dedup();

    let x_min = rules
        .iter()
        .map(|rule| rule.1)
        .fold(f32::INFINITY, f32::min);
    let x_max = rules
        .iter()
        .map(|rule| rule.2)
        .fold(f32::NEG_INFINITY, f32::max);
    let split = x_min + (x_max - x_min) * 0.35;
    Some(Table::new(
        vec![x_min, split, x_max],
        vec![rows[0].0],
        vec![vec![header, value]],
        item_indices,
    ))
}

fn build_text_anchor_table(
    items: &[TextItem],
    rules: &[HorizontalRule],
    page: u32,
) -> Option<Table> {
    if rules.len() < 2 || rules_are_uniform_grid(rules) {
        return None;
    }
    let rows = collect_anchored_rows(items, rules, page);
    if rows.len() < 2 {
        return None;
    }

    let mut anchors: Vec<f32> = Vec::new();
    for (_, item) in &rows[0].1 {
        if anchors
            .last()
            .is_none_or(|last| (item.x - *last).abs() > RULE_JOIN_GAP)
        {
            anchors.push(item.x);
        }
    }
    if anchors.len() == 1 {
        return build_stacked_token_table(&rows, rules);
    }
    if !(2..=25).contains(&anchors.len()) || anchors.last()? - anchors[0] < 30.0 {
        return None;
    }
    let numeric_header_cells = rows[0]
        .1
        .iter()
        .filter(|(_, item)| {
            let text = item.text.trim();
            text.chars().any(|c| c.is_ascii_digit()) && !text.chars().any(char::is_alphabetic)
        })
        .count();
    if rows[0]
        .1
        .iter()
        .all(|(_, item)| !item.text.chars().any(char::is_alphabetic))
        || numeric_header_cells * 2 > rows[0].1.len()
        || rows[1..]
            .iter()
            .flat_map(|(_, row)| row)
            .any(|(_, item)| item.x < anchors[0] - RULE_JOIN_GAP)
    {
        // Header anchors must describe every column. A numeric data row is
        // weak evidence for a header, and a body stub to the left of the
        // first header anchor proves that the inferred grid omitted a column.
        // Let the legacy line/segment detector handle these partial views.
        return None;
    }
    if rules.len() == 2 {
        // A bounded response form can have only top/bottom rules: the header
        // names both columns, while each prompt row fills the leading column
        // and deliberately leaves the response column blank.
        let response_form = rows.len() >= 5
            && anchors.len() <= 4
            && rows[1..].iter().all(|(_, row)| {
                !row.is_empty()
                    && row.len() < anchors.len()
                    && row.iter().all(|(_, item)| {
                        item.text.split_whitespace().count() <= 4
                            && (item.x - anchors[0]).abs() <= RULE_JOIN_GAP
                    })
            });
        if !response_form {
            return None;
        }
    } else if anchors.len() == 2 && (rules.len() < 5 || rows.len() > rules.len() + 2) {
        // Two text columns bracketed by a few decorative rules are
        // indistinguishable from a two-column prose layout using geometry
        // alone. Keep the high-confidence cases: response forms (above), the
        // stacked-token special case, and densely ruled forms where rule and
        // row counts corroborate one another. Wider booktabs tables have much
        // stronger anchor evidence and do not need this restriction.
        return None;
    }
    if anchors.len() > 2 && rules.len() > 3 {
        // Four or more full-width rules describe row structure, not a sparse
        // booktabs band. Other table detectors can combine that evidence with
        // rectangles, segments, or whitespace; first-row anchors alone may
        // start below a real header and preempt a better hypothesis.
        return None;
    }

    let x_min = rules
        .iter()
        .map(|rule| rule.1)
        .fold(f32::INFINITY, f32::min)
        .min(anchors[0]);
    let x_max = rules
        .iter()
        .map(|rule| rule.2)
        .fold(f32::NEG_INFINITY, f32::max)
        .max(*anchors.last()?);
    if x_max - x_min < 50.0 {
        return None;
    }
    let mut columns = vec![x_min];
    columns.extend(anchors.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0));
    columns.push(x_max);

    let mut cells = vec![vec![String::new(); anchors.len()]; rows.len()];
    let mut last_items: Vec<Vec<Option<&TextItem>>> = vec![vec![None; anchors.len()]; rows.len()];
    let mut item_indices = Vec::new();
    let mut wide_items = 0usize;
    let mut measured_items = 0usize;
    let row_baselines: Vec<f32> = rows.iter().map(|(y, _)| *y).collect();
    for (row_index, (_, row)) in rows.iter().enumerate() {
        for (item_index, item) in row {
            if super::crosses_other_rows(item, &row_baselines, Some(row_index)) {
                continue;
            }
            let column = anchors
                .iter()
                .enumerate()
                .min_by(|left, right| (left.1 - item.x).abs().total_cmp(&(right.1 - item.x).abs()))
                .map(|(index, _)| index)?;
            let column_width = columns[column + 1] - columns[column];
            if column_width > 0.0 {
                measured_items += 1;
                if item.width.max(0.0) > column_width * 0.72 {
                    wide_items += 1;
                }
            }
            push_cell_item(
                &mut cells[row_index][column],
                &mut last_items[row_index][column],
                item,
                item.text.trim(),
            );
            item_indices.push(*item_index);
        }
    }
    item_indices.sort_unstable();
    item_indices.dedup();

    let occupied_rows = cells
        .iter()
        .filter(|row| row.iter().any(|cell| !cell.is_empty()))
        .count();
    let occupied_columns = (0..anchors.len())
        .filter(|&column| cells.iter().any(|row| !row[column].is_empty()))
        .count();
    if occupied_rows < 2 || occupied_columns < 2 {
        return None;
    }

    // Sparse rules around a full multi-column text region can expose dozens
    // of paragraph baselines whose starts repeat at the column margins. Reject
    // sustained prose, not height alone: long tables made of short labels and
    // values remain valid regardless of their row count.
    let body_cells: Vec<&str> = cells
        .iter()
        .skip(1)
        .flatten()
        .map(String::as_str)
        .filter(|cell| !cell.is_empty())
        .collect();
    let prose_like_body_cells = body_cells
        .iter()
        .filter(|cell| {
            let alpha_words = cell
                .split_whitespace()
                .filter(|word| word.chars().any(char::is_alphabetic))
                .count();
            alpha_words >= 3 && cell.chars().count() >= 12
        })
        .count();
    let sustained_sparse_prose = rules.len() <= 4
        && rows.len() > rules.len() * 2 + 2
        && !body_cells.is_empty()
        && prose_like_body_cells * 2 >= body_cells.len();
    if sustained_sparse_prose
        || (anchors.len() >= 3
            && rows.len() >= 4
            && measured_items > 0
            && wide_items * 3 >= measured_items)
    {
        log::trace!(
            "detect_lines p{}: rejected unbounded text-anchor candidate ({} rows, {} wide of {} items)",
            page,
            rows.len(),
            wide_items,
            measured_items
        );
        return None;
    }

    // A handful of long decorative rules can bracket an entire multi-column
    // prose region. Its first baseline then looks like a header and the text
    // anchors look like columns, but assigning the intervening paragraphs to
    // those anchors produces very large "cells". Real ruled tables can wrap
    // labels, so use a deliberately loose guard: reject only an extreme cell,
    // or a sustained concentration of paragraph-sized cells.
    let nonempty_cells: Vec<&str> = cells
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|cell| !cell.is_empty())
        .collect();
    let long_cells = nonempty_cells
        .iter()
        .filter(|cell| cell.chars().count() > 100)
        .count();
    if nonempty_cells.iter().any(|cell| cell.chars().count() > 240)
        || (long_cells >= 2 && long_cells * 5 >= nonempty_cells.len())
    {
        log::trace!(
            "detect_lines p{}: rejected prose-like text-anchor candidate ({} long of {} cells)",
            page,
            long_cells,
            nonempty_cells.len()
        );
        return None;
    }

    Some(Table::new(
        columns,
        rows.iter().map(|(y, _)| *y).collect(),
        cells,
        item_indices,
    ))
}

/// markitai: collapse double horizontal rules (e.g. LaTeX `\hline\hline` or
/// APA double top/bottom rules 2–4.5pt apart with no text baseline between
/// them) into a single logical rule level so booktabs rule-count and spacing
/// heuristics see the true structural rules.
fn collapse_double_rules(
    rules: &[HorizontalRule],
    items: &[TextItem],
    page: u32,
) -> Vec<HorizontalRule> {
    if rules.len() < 2 {
        return rules.to_vec();
    }
    let mut collapsed: Vec<HorizontalRule> = Vec::with_capacity(rules.len());
    let mut i = 0;
    while i < rules.len() {
        let current = rules[i];
        if i + 1 < rules.len() {
            let next = rules[i + 1];
            let gap = (current.0 - next.0).abs();
            let same_span = (current.1 - next.1).abs() <= RULE_SPAN_TOLERANCE
                && (current.2 - next.2).abs() <= RULE_SPAN_TOLERANCE;
            if gap <= 4.5 && same_span {
                let y_lo = current.0.min(next.0);
                let y_hi = current.0.max(next.0);
                let x_lo = current.1.min(next.1) - RULE_JOIN_GAP;
                let x_hi = current.2.max(next.2) + RULE_JOIN_GAP;
                let has_text_between = items.iter().any(|item| {
                    item.page == page
                        && crate::extractor::is_text_layout_item(item)
                        && !item.text.trim().is_empty()
                        && item.y > y_lo + 0.5
                        && item.y < y_hi - 0.5
                        && item.x + item.width.max(0.0) >= x_lo
                        && item.x <= x_hi
                });
                if !has_text_between {
                    // Preserve outer boundary y for top/bottom pairs so no
                    // table text near the rule is clipped.
                    let chosen_y = if collapsed.is_empty() {
                        y_hi
                    } else if i + 2 == rules.len() {
                        y_lo
                    } else {
                        (current.0 + next.0) * 0.5
                    };
                    collapsed.push((chosen_y, current.1.min(next.1), current.2.max(next.2)));
                    i += 2;
                    continue;
                }
            }
        }
        collapsed.push(current);
        i += 1;
    }
    collapsed
}

/// markitai: sorted spatial-bucket entry supporting exact O(log k) 2D
/// L-infinity tolerance membership queries (`|sx0 - x0| <= tol && |sx1 - x1| <= tol`)
/// without any O(N^2) linear scan even when many distinct spans share a bucket.
#[derive(Clone, Copy)]
struct SpanBucketEntry {
    x0: f32,
    prefix_min_x1: f32,
    prefix_max_x1: f32,
    suffix_min_x1: f32,
    suffix_max_x1: f32,
}

/// markitai: spatial index over full-width single horizontal rule spans `(x0, x1)`.
struct SingleSpanIndex {
    buckets: HashMap<(i64, i64), Vec<SpanBucketEntry>>,
}

impl SingleSpanIndex {
    fn build(spans: impl IntoIterator<Item = (f32, f32)>) -> Self {
        let mut raw: HashMap<(i64, i64), Vec<(f32, f32)>> = HashMap::new();
        for (x0, x1) in spans {
            if let Some(key) = span_bucket_key(x0, x1) {
                raw.entry(key).or_default().push((x0, x1));
            }
        }
        let mut buckets = HashMap::with_capacity(raw.len());
        for (key, mut pts) in raw {
            crate::sort::stable(&mut pts, &mut |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
            });
            pts.dedup_by(|a, b| a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits());
            let n = pts.len();
            let mut entries = Vec::with_capacity(n);
            let mut pmin = f32::INFINITY;
            let mut pmax = f32::NEG_INFINITY;
            for &(x0, x1) in &pts {
                pmin = pmin.min(x1);
                pmax = pmax.max(x1);
                entries.push(SpanBucketEntry {
                    x0,
                    prefix_min_x1: pmin,
                    prefix_max_x1: pmax,
                    suffix_min_x1: f32::INFINITY,
                    suffix_max_x1: f32::NEG_INFINITY,
                });
            }
            let mut smin = f32::INFINITY;
            let mut smax = f32::NEG_INFINITY;
            for i in (0..n).rev() {
                let x1 = pts[i].1;
                smin = smin.min(x1);
                smax = smax.max(x1);
                entries[i].suffix_min_x1 = smin;
                entries[i].suffix_max_x1 = smax;
            }
            buckets.insert(key, entries);
        }
        Self { buckets }
    }

    fn has_match(&self, x_min: f32, x_max: f32) -> bool {
        let Some((qbx, qby)) = span_bucket_key(x_min, x_max) else {
            return false;
        };
        let tol = RULE_SPAN_TOLERANCE;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let Some(entries) = self.buckets.get(&(qbx + dx, qby + dy)) else {
                    continue;
                };
                if entries.is_empty() {
                    continue;
                }
                let matched = match (dx, dy) {
                    // Same bucket: every entry is within `tol` on both axes.
                    (0, 0) => true,
                    (-1, 0) => (x_min - entries[entries.len() - 1].x0).abs() <= tol,
                    (1, 0) => (entries[0].x0 - x_min).abs() <= tol,
                    (0, -1) => (x_max - entries[0].suffix_max_x1).abs() <= tol,
                    (0, 1) => (entries[0].suffix_min_x1 - x_max).abs() <= tol,
                    (-1, -1) => {
                        let idx = entries.partition_point(|e| x_min - e.x0 > tol);
                        idx < entries.len() && (x_max - entries[idx].suffix_max_x1).abs() <= tol
                    }
                    (-1, 1) => {
                        let idx = entries.partition_point(|e| x_min - e.x0 > tol);
                        idx < entries.len() && (entries[idx].suffix_min_x1 - x_max).abs() <= tol
                    }
                    (1, -1) => {
                        let end = entries.partition_point(|e| e.x0 - x_min <= tol);
                        end > 0 && (x_max - entries[end - 1].prefix_max_x1).abs() <= tol
                    }
                    (1, 1) => {
                        let end = entries.partition_point(|e| e.x0 - x_min <= tol);
                        end > 0 && (entries[end - 1].prefix_min_x1 - x_max).abs() <= tol
                    }
                    _ => false,
                };
                if matched {
                    return true;
                }
            }
        }
        false
    }
}

/// markitai: merge same-y horizontal segments that together span ≥ 75% of an
/// existing full-width rule's [x_left, x_right] envelope (e.g. a segmented
/// booktabs bottom rule with one un-underlined column gap).
fn logical_rules_with_segmented_envelopes(logical_rules: &[HorizontalRule]) -> Vec<HorizontalRule> {
    let mut by_y: Vec<Vec<HorizontalRule>> = Vec::new();
    for &rule in logical_rules {
        if by_y
            .last()
            .and_then(|g| g.first())
            .is_some_and(|first| (first.0 - rule.0).abs() <= RULE_Y_TOLERANCE)
        {
            by_y.last_mut().unwrap().push(rule);
        } else {
            by_y.push(vec![rule]);
        }
    }
    let single_spans = SingleSpanIndex::build(
        by_y.iter()
            .filter(|g| g.len() == 1 && g[0].2 - g[0].1 >= 80.0)
            .map(|g| (g[0].1, g[0].2)),
    );
    let mut out = Vec::with_capacity(logical_rules.len());
    for group in by_y {
        if group.len() >= 2 {
            let y = group.iter().map(|r| r.0).sum::<f32>() / group.len() as f32;
            let x_min = group.iter().map(|r| r.1).fold(f32::INFINITY, f32::min);
            let x_max = group.iter().map(|r| r.2).fold(f32::NEG_INFINITY, f32::max);
            let env_w = x_max - x_min;
            let covered: f32 = group.iter().map(|r| (r.2 - r.1).max(0.0)).sum();
            let matches_full =
                env_w >= 80.0 && covered >= env_w * 0.72 && single_spans.has_match(x_min, x_max);
            if matches_full {
                out.push((y, x_min, x_max));
                continue;
            }
        }
        out.extend(group);
    }
    crate::sort::stable(&mut out, &mut |a, b| b.0.total_cmp(&a.0));
    out
}

/// markitai: check if an adjacent cell pair inside a column looks like a
/// running prose sentence continuing across rows (unterminated line followed
/// by a lowercase start).
fn booktabs_prose_continuation(prev: &str, curr: &str) -> bool {
    let prev = prev.trim().trim_end_matches(['"', '\'', '”', ')', ']']);
    let curr = curr.trim();
    if prev.is_empty() || curr.is_empty() {
        return false;
    }
    let prev_open = prev
        .chars()
        .next_back()
        .is_some_and(|c| !matches!(c, '.' | '!' | '?' | ':' | ';'));
    let curr_lower = curr
        .chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(|c| c.is_lowercase());
    prev_open && curr_lower
}

/// markitai: Recover horizontal-rule-only (LaTeX `booktabs` / academic) tables
/// whose columns are separated by whitespace rather than vertical rules.
///
/// Unlike `build_text_anchor_table` (which only reads first-row left edges and
/// rejects >3 rules or 2-column booktabs tables), this projects cell fragments
/// across body rows (plus the leaf header row) into a 1pt X-occupancy profile
/// to infer clean column boundaries even under multi-level spanning headers,
/// `\cmidrule` sub-rules, double rules, right-aligned numbers, or blank col-0
/// headers. Strictly guards against 2-column ruled prose and header/footer
/// frames.
fn build_booktabs_table(
    items: &[TextItem],
    all_logical_rules: &[HorizontalRule],
    raw_rules: &[HorizontalRule],
    page: u32,
) -> Option<Table> {
    // Check if the body has repeated multi-segment horizontal rules (≥ 2 body
    // Y-levels with segmented rules). Booktabs `\cmidrule` lives in the header;
    // repeated segmented rules across body rows are a segmented-grid table that
    // `derive_columns_from_horizontal_segments` should own instead.
    let mut rules = collapse_double_rules(raw_rules, items, page);
    if rules.len() < 2 || rules.len() > 14 || rules_are_uniform_grid(&rules) {
        return None;
    }

    // If the very top pair of rules encloses only a numbered caption row
    // ("Table 3. Continued."), trim the top rule so the table starts at the
    // actual header rule.
    if rules.len() >= 4 {
        let top_band = [rules[0], rules[1]];
        let top_rows = collect_anchored_rows(items, &top_band, page);
        if top_rows.len() == 1 {
            let text = top_rows[0]
                .1
                .iter()
                .map(|(_, it)| it.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            if numbered_table_caption(&text) {
                rules.remove(0);
            }
        }
    }

    let x_left = rules.iter().map(|r| r.1).fold(f32::INFINITY, f32::min);
    let x_right = rules.iter().map(|r| r.2).fold(f32::NEG_INFINITY, f32::max);
    let table_width = x_right - x_left;
    if table_width < 80.0 {
        return None;
    }

    let y_top_rule = rules[0].0;
    let y_bottom_rule = rules.last()?.0;
    if y_top_rule - y_bottom_rule < 20.0 {
        return None;
    }

    // Determine header/body split and whether this is a 2-rule open-top
    // booktabs table (header sitting immediately above top rule + mid/bottom
    // rules, e.g. journal tables omitting `\toprule`).
    let (open_top, effective_y_top, mid_rule_y): (bool, f32, f32) = if rules.len() == 2 {
        // Require a compact header row sitting 2..24pt above `rules[0]`.
        let probe_band = [
            (y_top_rule + 24.0, x_left, x_right),
            (y_top_rule + 1.0, x_left, x_right),
        ];
        let above_rows = collect_anchored_rows(items, &probe_band, page);
        // Take at most the bottom 2 rows directly above the rule, stopping at
        // any gap > 14pt or numbered caption.
        let mut header_above: Vec<AnchoredRow<'_>> = Vec::new();
        let mut prev_y = y_top_rule;
        for row in above_rows.into_iter().rev() {
            if row.0 - prev_y > 16.0 || header_above.len() >= 2 {
                break;
            }
            let row_text = row
                .1
                .iter()
                .map(|(_, it)| it.text.trim())
                .collect::<Vec<_>>()
                .join(" ");
            if numbered_table_caption(&row_text) || row_text.split_whitespace().count() > 14 {
                break;
            }
            prev_y = row.0;
            header_above.push(row);
        }
        if header_above.is_empty() {
            return None;
        }
        let top_y = header_above.last()?.0 + 2.0;
        (true, top_y, y_top_rule)
    } else {
        // 3+ full-width rules: find the header separator rule (the interior
        // rule below `rules[0]` with 1..=5 rows above it and >= 2 rows below).
        let band_rows = collect_anchored_rows(items, &rules, page);
        if band_rows.len() < 3 || band_rows.len() > 80 {
            return None;
        }
        // Booktabs tables have unruled body rows (multiple text rows between
        // rules). A fully row-ruled grid (every rule interval holds at most
        // one row) should defer to the other line/heuristic table detectors.
        let has_unruled_multi_row_band = rules.windows(2).any(|pair| {
            let hi = pair[0].0.max(pair[1].0);
            let lo = pair[0].0.min(pair[1].0);
            band_rows
                .iter()
                .filter(|(y, _)| *y < hi - 0.5 && *y > lo + 0.5)
                .count()
                >= 2
        });
        if !has_unruled_multi_row_band {
            return None;
        }
        let mut chosen_mid = None;
        for rule in &rules[1..rules.len() - 1] {
            let above_cnt = band_rows.iter().filter(|(y, _)| *y > rule.0).count();
            let below_cnt = band_rows.iter().filter(|(y, _)| *y < rule.0).count();
            if (1..=5).contains(&above_cnt) && below_cnt >= 2 && (y_top_rule - rule.0) <= 115.0 {
                chosen_mid = Some(rule.0);
                break;
            }
        }
        let mid_y = chosen_mid?;
        (false, y_top_rule, mid_y)
    };

    let full_band = [
        (effective_y_top, x_left, x_right),
        (y_bottom_rule, x_left, x_right),
    ];
    // Fold script-only rows (lone raised superscripts / lowered subscripts
    // whose `line_y()` anchors to an adjacent row) back into their anchor row
    // so footnote markers like `1^c` or `Yield^a` do not open empty phantom rows.
    let raw_all_rows = collect_anchored_rows(items, &full_band, page);
    let mut all_rows: Vec<AnchoredRow<'_>> = Vec::with_capacity(raw_all_rows.len());
    let mut deferred_scripts: Vec<(usize, &TextItem)> = Vec::new();
    for (y, row_items) in raw_all_rows {
        if row_items.iter().all(|(_, it)| it.is_script()) {
            deferred_scripts.extend(row_items);
        } else {
            all_rows.push((y, row_items));
        }
    }
    for (idx, item) in deferred_scripts {
        let anchor_y = item.line_y();
        let target = all_rows
            .iter_mut()
            .filter(|(ry, _)| (*ry - anchor_y).abs() <= item.font_size.max(8.0) * 1.4)
            .min_by(|a, b| (a.0 - anchor_y).abs().total_cmp(&(b.0 - anchor_y).abs()));
        if let Some((_, row_items)) = target {
            row_items.push((idx, item));
            crate::sort::stable(row_items, &mut |a, b| a.1.x.total_cmp(&b.1.x));
        } else {
            all_rows.push((item.y, vec![(idx, item)]));
        }
    }
    crate::sort::stable(&mut all_rows, &mut |a, b| b.0.total_cmp(&a.0));
    if all_rows.len() < 3 || all_rows.len() > 80 {
        return None;
    }

    let header_rows: Vec<&AnchoredRow<'_>> =
        all_rows.iter().filter(|(y, _)| *y > mid_rule_y).collect();
    let body_rows: Vec<&AnchoredRow<'_>> =
        all_rows.iter().filter(|(y, _)| *y < mid_rule_y).collect();
    if header_rows.is_empty() || header_rows.len() > 5 || body_rows.len() < 2 {
        return None;
    }

    // Reject tables whose body has repeated multi-segment horizontal rules
    // (e.g. a per-row segmented grid like 3 separate column underlines on every
    // body row). Booktabs `\cmidrule` appears in the header; per-row segmented
    // grids should defer to `derive_columns_from_horizontal_segments`.
    {
        let mut body_seg_ys: Vec<f32> = all_logical_rules
            .iter()
            .filter(|&&(y, rx0, rx1)| {
                y < mid_rule_y - RULE_Y_TOLERANCE
                    && y > y_bottom_rule + RULE_Y_TOLERANCE
                    && rx1 >= x_left - RULE_JOIN_GAP
                    && rx0 <= x_right + RULE_JOIN_GAP
            })
            .map(|r| r.0)
            .collect();
        crate::sort::f32_descending(&mut body_seg_ys);
        let mut segmented_levels = 0usize;
        let mut idx = 0;
        while idx < body_seg_ys.len() {
            let y0 = body_seg_ys[idx];
            let mut count = 1usize;
            idx += 1;
            while idx < body_seg_ys.len() && (y0 - body_seg_ys[idx]).abs() <= RULE_Y_TOLERANCE {
                count += 1;
                idx += 1;
            }
            if count >= 2 {
                segmented_levels += 1;
            }
        }
        if rules.len() >= 6 && segmented_levels >= 3 {
            return None;
        }
    }

    // Collect any interior horizontal rules (including `\cmidrule` sub-rules)
    // inside the header so super-headers above a `\cmidrule` stay separate from
    // sub-headers below it.
    let mut header_sub_rules: Vec<f32> = all_logical_rules
        .iter()
        .filter(|&&(y, rx0, rx1)| {
            y < effective_y_top - RULE_Y_TOLERANCE
                && y > mid_rule_y + RULE_Y_TOLERANCE
                && rx1 >= x_left - RULE_JOIN_GAP
                && rx0 <= x_right + RULE_JOIN_GAP
        })
        .map(|r| r.0)
        .collect();
    crate::sort::f32_descending(&mut header_sub_rules);
    header_sub_rules.dedup_by(|a, b| (*a - *b).abs() <= RULE_Y_TOLERANCE);

    // Helper: merge touching/overlapping style-split items within a row into
    // cell fragments (x0, x1). `extractor::merge_text_items` already merges
    // word-spaced text into single `TextItem`s, so a tight 1.5pt join keeps
    // style/script splits together without fusing compact adjacent columns.
    let row_fragments = |row: &[(usize, &TextItem)]| -> Vec<(f32, f32)> {
        let mut frags: Vec<(f32, f32)> = Vec::new();
        for &(_, item) in row {
            if item.is_script() {
                continue;
            }
            let x0 = item.x.max(x_left);
            let x1 = (item.x + item.width.max(1.0)).min(x_right);
            if x1 <= x0 {
                continue;
            }
            if let Some(last) = frags.last_mut() {
                if x0 - last.1 <= 1.5 {
                    last.1 = last.1.max(x1);
                    continue;
                }
            }
            frags.push((x0, x1));
        }
        frags
    };

    // Build 1pt X-occupancy histograms over [x_left, x_right]:
    // - `body_hist`: multi-fragment body rows only (`frags.len() >= 2`,
    //   skipping fragments wider than 65% of table width). Ignoring lone
    //   single-fragment rows (panel subheadings like "BLOCK-RELATED") keeps
    //   them from bridging col 0 and col 1.
    // - `header_hist`: leaf header row fragments (`<= 50%` of table width) so
    //   columns that are empty in the body (e.g. presence/absence matrices)
    //   remain visible without letting a merged header run bridge populated
    //   body columns.
    let n_bins = ((table_width.ceil() as usize).max(1)).min(4096);
    let bin_w = table_width / n_bins as f32;
    let mut body_hist = vec![0u32; n_bins];
    let mut header_hist = vec![0u32; n_bins];
    let mut projected_body_rows = 0usize;

    let project_into = |target: &mut [u32], frags: &[(f32, f32)], max_frac: f32| -> bool {
        if frags.len() == 1 && (frags[0].1 - frags[0].0) > table_width * max_frac {
            return false;
        }
        let mut any = false;
        for &(x0, x1) in frags {
            if x1 - x0 > table_width * max_frac {
                continue;
            }
            let lo = (((x0 - x_left) / bin_w).floor() as isize).clamp(0, n_bins as isize) as usize;
            let hi = (((x1 - x_left) / bin_w).ceil() as isize).clamp(0, n_bins as isize) as usize;
            for count in target.iter_mut().take(hi).skip(lo) {
                *count += 1;
                any = true;
            }
        }
        any
    };

    for row in &body_rows {
        let frags = row_fragments(&row.1);
        if frags.len() < 2 {
            continue;
        }
        if project_into(&mut body_hist, &frags, 0.65) {
            projected_body_rows += 1;
        }
    }
    if let Some(leaf_header) = header_rows.last() {
        let frags = row_fragments(&leaf_header.1);
        project_into(&mut header_hist, &frags, 0.50);
    }
    if projected_body_rows < 2 {
        return None;
    }

    // Extract occupied peaks from a histogram given a noise cap, minimum
    // valley width (in 1pt bins), and minimum peak contrast above `noise_cap`.
    let extract_peaks = |hist: &[u32],
                         noise_cap: u32,
                         min_valley_bins: usize,
                         min_peak: u32|
     -> Vec<(usize, usize, u32)> {
        let mut peaks: Vec<(usize, usize, u32)> = Vec::new();
        let mut i = 0;
        while i < n_bins {
            if hist[i] > noise_cap {
                let start = i;
                let mut peak_max = hist[i];
                while i < n_bins && hist[i] > noise_cap {
                    peak_max = peak_max.max(hist[i]);
                    i += 1;
                }
                peaks.push((start, i, peak_max));
            } else {
                i += 1;
            }
        }
        if peaks.len() < 2 {
            return peaks;
        }
        let mut merged: Vec<(usize, usize, u32)> = vec![peaks[0]];
        for p in peaks.into_iter().skip(1) {
            let last = merged.last_mut().unwrap();
            let valley_bins = p.0.saturating_sub(last.1);
            let enough_contrast = last.2.min(p.2) >= min_peak;
            if valley_bins < min_valley_bins || !enough_contrast {
                last.1 = p.1;
                last.2 = last.2.max(p.2);
            } else {
                merged.push(p);
            }
        }
        merged
    };

    // Start from zero-occupancy valleys in `body_hist` alone so a merged
    // spanning header run cannot bridge cleanly separated body columns.
    let mut peaks = extract_peaks(&body_hist, 0, 2, 1);
    log::trace!(
        "detect_lines p{}: booktabs initial body peaks={} (projected_body_rows={}, rules={})",
        page,
        peaks.len(),
        projected_body_rows,
        rules.len()
    );

    // Refine any wide peak bridged by 1–2 spanning outlier rows (e.g. an
    // inline equation row carpeting across columns) using deep valleys (>=5pt
    // wide, peak height >= max(3, cap * 3)) so word spaces never split cells.
    if projected_body_rows >= 4 {
        let max_cap = if projected_body_rows >= 6 { 2 } else { 1 };
        let mut refined: Vec<(usize, usize, u32)> = Vec::with_capacity(peaks.len());
        for peak in peaks {
            let mut sub_peaks = vec![peak];
            for cap in 1..=max_cap {
                let min_peak = (cap * 3).max(3);
                let slice = &body_hist[peak.0..peak.1];
                let mut local: Vec<(usize, usize, u32)> = Vec::new();
                let mut i = 0;
                while i < slice.len() {
                    if slice[i] > cap {
                        let s = i;
                        let mut pm = slice[i];
                        while i < slice.len() && slice[i] > cap {
                            pm = pm.max(slice[i]);
                            i += 1;
                        }
                        local.push((peak.0 + s, peak.0 + i, pm));
                    } else {
                        i += 1;
                    }
                }
                if local.len() >= 2 {
                    let mut merged: Vec<(usize, usize, u32)> = vec![local[0]];
                    for p in local.into_iter().skip(1) {
                        let last = merged.last_mut().unwrap();
                        if p.0.saturating_sub(last.1) < 5 || last.2.min(p.2) < min_peak {
                            last.1 = p.1;
                            last.2 = last.2.max(p.2);
                        } else {
                            merged.push(p);
                        }
                    }
                    if merged.len() > sub_peaks.len() {
                        sub_peaks = merged;
                        break;
                    }
                }
            }
            refined.extend(sub_peaks);
        }
        peaks = refined;
    }

    // Re-insert any header-only columns (e.g. empty matrix columns) that sit
    // strictly inside a body gap with >= 2pt clearance on both sides.
    {
        let mut h_idx = 0;
        let mut extra_header_peaks: Vec<(usize, usize, u32)> = Vec::new();
        while h_idx < n_bins {
            if header_hist[h_idx] > 0 {
                let s = h_idx;
                while h_idx < n_bins && header_hist[h_idx] > 0 {
                    h_idx += 1;
                }
                let e = h_idx;
                let clear_of_body = peaks.iter().all(|&(ps, pe, _)| e + 2 <= ps || s >= pe + 2);
                if clear_of_body && (e - s) >= 2 {
                    extra_header_peaks.push((s, e, 1));
                }
            } else {
                h_idx += 1;
            }
        }
        if !extra_header_peaks.is_empty() {
            peaks.extend(extra_header_peaks);
            peaks.sort_by_key(|p| p.0);
        }
    }

    if !(2..=22).contains(&peaks.len()) {
        return None;
    }
    let mut col_edges = Vec::with_capacity(peaks.len() + 1);
    col_edges.push(x_left);
    for pair in peaks.windows(2) {
        let mid_bin = (pair[0].1 + pair[1].0) as f32 * 0.5;
        col_edges.push(x_left + mid_bin * bin_w);
    }
    col_edges.push(x_right);
    let num_cols = col_edges.len() - 1;

    // Group header rows into logical header bands separated by any `\cmidrule`
    // sub-rules (or a lone spanning banner title row above a multi-column
    // header row) so wrapped multi-line column headers merge into one cell
    // while multi-level super-headers stay on their own row. Store each item's
    // logical row baseline alongside it so folded superscripts keep their
    // anchor row ordering (e.g. `SE<sup>a</sup>`, never `<sup>a</sup> SE`).
    let mut logical_rows: Vec<(f32, Vec<(f32, usize, &TextItem)>)> = Vec::new();
    let mut current_band: Vec<(f32, usize, &TextItem)> = Vec::new();
    let mut current_band_y: Option<f32> = None;
    let mut prev_header_y: Option<f32> = None;
    let mut prev_header_len: usize = 0;
    for row in &header_rows {
        let rule_separated = prev_header_y
            .is_some_and(|py| header_sub_rules.iter().any(|&ry| ry < py && ry > row.0));
        let banner_separated = prev_header_len == 1 && row.1.len() >= 2;
        if (rule_separated || banner_separated) && !current_band.is_empty() {
            let y = current_band_y.unwrap_or(row.0);
            logical_rows.push((y, std::mem::take(&mut current_band)));
            current_band_y = None;
        }
        if current_band_y.is_none() {
            current_band_y = Some(row.0);
        }
        current_band.extend(row.1.iter().map(|&(idx, it)| (row.0, idx, it)));
        prev_header_y = Some(row.0);
        prev_header_len = row.1.len();
    }
    if !current_band.is_empty() {
        let y = current_band_y.unwrap_or(mid_rule_y);
        logical_rows.push((y, current_band));
    }
    let num_header_rows = logical_rows.len();
    for row in &body_rows {
        logical_rows.push((
            row.0,
            row.1.iter().map(|&(idx, it)| (row.0, idx, it)).collect(),
        ));
    }

    let assign_column = |item: &TextItem| -> usize {
        let ix0 = item.x;
        let ix1 = item.x + item.width.max(1.0);
        let mut best_col = 0usize;
        let mut best_overlap = -1.0_f32;
        for c in 0..num_cols {
            let ov = (ix1.min(col_edges[c + 1]) - ix0.max(col_edges[c])).max(0.0);
            if ov > best_overlap {
                best_overlap = ov;
                best_col = c;
            }
        }
        if best_overlap > 0.0 {
            return best_col;
        }
        let cx = (ix0 + ix1) * 0.5;
        (0..num_cols)
            .min_by(|&a, &b| {
                let ca = (col_edges[a] + col_edges[a + 1]) * 0.5;
                let cb = (col_edges[b] + col_edges[b + 1]) * 0.5;
                (ca - cx).abs().total_cmp(&(cb - cx).abs())
            })
            .unwrap_or(0)
    };

    let row_baselines: Vec<f32> = logical_rows.iter().map(|(y, _)| *y).collect();
    let mut cells = vec![vec![String::new(); num_cols]; logical_rows.len()];
    let mut last_items: Vec<Vec<Option<&TextItem>>> =
        vec![vec![None; num_cols]; logical_rows.len()];
    let mut item_indices = Vec::new();
    for (row_idx, (_, row_items)) in logical_rows.iter().enumerate() {
        let mut sorted_items = row_items.clone();
        if row_idx < num_header_rows {
            // Within a merged multi-line header band, sort by logical row
            // baseline top-to-bottom then left-to-right.
            crate::sort::stable(&mut sorted_items, &mut |a, b| {
                b.0.total_cmp(&a.0).then_with(|| a.2.x.total_cmp(&b.2.x))
            });
        }
        for (_, item_idx, item) in sorted_items {
            if super::crosses_other_rows(item, &row_baselines, Some(row_idx)) {
                continue;
            }
            let col = assign_column(item);
            push_cell_item(
                &mut cells[row_idx][col],
                &mut last_items[row_idx][col],
                item,
                item.text.trim(),
            );
            item_indices.push(item_idx);
        }
    }
    item_indices.sort_unstable();
    item_indices.dedup();

    // Drop completely empty columns (e.g. rotated vertical row-group margin
    // labels skipped by `crosses_other_rows`) so an empty col 0 never causes
    // downstream continuation-row merging to collapse all body rows into one.
    let kept_cols: Vec<usize> = (0..num_cols)
        .filter(|&c| cells.iter().any(|row| !row[c].is_empty()))
        .collect();
    if kept_cols.len() < 2 {
        return None;
    }
    let (col_edges, cells, num_cols) = if kept_cols.len() < num_cols {
        let mut new_edges = Vec::with_capacity(kept_cols.len() + 1);
        new_edges.push(col_edges[kept_cols[0]]);
        for pair in kept_cols.windows(2) {
            new_edges.push((col_edges[pair[0] + 1] + col_edges[pair[1]]) * 0.5);
        }
        new_edges.push(col_edges[*kept_cols.last().unwrap() + 1]);
        let new_cells: Vec<Vec<String>> = cells
            .into_iter()
            .map(|row| kept_cols.iter().map(|&c| row[c].clone()).collect())
            .collect();
        (new_edges, new_cells, kept_cols.len())
    } else {
        (col_edges, cells, num_cols)
    };

    // --- Strict anti-false-positive validation ---
    let occupied_rows = cells
        .iter()
        .filter(|row| row.iter().any(|c| !c.is_empty()))
        .count();
    let occupied_cols = (0..num_cols)
        .filter(|&c| cells.iter().any(|row| !row[c].is_empty()))
        .count();
    if occupied_rows < 3 || occupied_cols < 2 {
        return None;
    }

    // Header sanity: reject long prose sentences masquerading as headers.
    let header_slice = &cells[..num_header_rows];
    if header_slice
        .iter()
        .flatten()
        .any(|c| c.split_whitespace().count() > 12 || c.chars().count() > 90)
    {
        return None;
    }
    let leaf_header_filled = header_slice
        .last()
        .map_or(0, |r| r.iter().filter(|c| !c.is_empty()).count());
    if leaf_header_filled < 2 {
        log::trace!(
            "detect_lines p{}: booktabs reject leaf_header_filled={}",
            page,
            leaf_header_filled
        );
        return None;
    }

    let body_slice = &cells[num_header_rows..];
    let min_body_cols_per_row = if num_cols >= 4 {
        (num_cols / 2).max(2)
    } else {
        2
    };
    let multi_col_body_rows = body_slice
        .iter()
        .filter(|r| r.iter().filter(|c| !c.is_empty()).count() >= 2)
        .count();
    let dense_body_rows = body_slice
        .iter()
        .filter(|r| r.iter().filter(|c| !c.is_empty()).count() >= min_body_cols_per_row)
        .count();
    if multi_col_body_rows < 2 {
        return None;
    }

    let body_cells: Vec<&str> = body_slice
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|c| !c.is_empty())
        .collect();
    if body_cells.is_empty() {
        return None;
    }
    let numeric_body_cells = body_cells
        .iter()
        .filter(|c| c.chars().any(|ch| ch.is_ascii_digit()))
        .count();

    // Open-top 2-rule tables (missing `\toprule`) require stronger structural
    // and numeric confirmation so decorative divider lines never misfire.
    if open_top
        && (num_cols < 3 || dense_body_rows < 2 || numeric_body_cells * 10 < body_cells.len() * 3)
    {
        return None;
    }

    // Minimum cell fill density (slightly looser for wide presence/absence
    // matrices with ≥ 6 columns, stricter for narrow tables).
    let total_cells = cells.len() * num_cols;
    let filled_cells = cells.iter().flatten().filter(|c| !c.is_empty()).count();
    let min_density = if num_cols >= 6 { 0.18 } else { 0.28 };
    if (filled_cells as f32 / total_cells.max(1) as f32) < min_density {
        log::trace!(
            "detect_lines p{}: booktabs reject density {}/{} < {}",
            page,
            filled_cells,
            total_cells,
            min_density
        );
        return None;
    }

    // Extreme cell length / paragraph guard.
    let nonempty_cells: Vec<&str> = cells
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|c| !c.is_empty())
        .collect();
    let long_cells = nonempty_cells
        .iter()
        .filter(|c| c.chars().count() > 110)
        .count();
    if nonempty_cells.iter().any(|c| c.chars().count() > 240)
        || (long_cells >= 2 && long_cells * 4 >= nonempty_cells.len())
    {
        return None;
    }

    // Count cross-row prose continuations per column inside the body.
    let mut col_continuations = vec![0usize; num_cols];
    let mut col_avg_chars = vec![0.0_f32; num_cols];
    for c in 0..num_cols {
        let mut prev: Option<&str> = None;
        let mut chars_sum = 0usize;
        let mut cnt = 0usize;
        for row in body_slice {
            let cur = row[c].trim();
            if cur.is_empty() {
                continue;
            }
            chars_sum += cur.chars().count();
            cnt += 1;
            if let Some(p) = prev {
                if booktabs_prose_continuation(p, cur) {
                    col_continuations[c] += 1;
                }
            }
            prev = Some(cur);
        }
        if cnt > 0 {
            col_avg_chars[c] = chars_sum as f32 / cnt as f32;
        }
    }

    // Strict 2-column anti-prose guard: two-column paragraphs bracketed by
    // horizontal rules have running prose in BOTH columns. Real 2-column
    // booktabs tables have compact headers and at least one compact/categorical
    // or numeric column.
    if num_cols == 2 {
        let compact_header = header_slice.last().is_some_and(|r| {
            r.iter().all(|c| {
                !c.is_empty() && c.split_whitespace().count() <= 6 && c.chars().count() <= 45
            })
        });
        let has_numeric = numeric_body_cells * 5 >= body_cells.len();
        if !compact_header && !has_numeric {
            return None;
        }
        if col_continuations[0] >= 2 && col_continuations[1] >= 2 {
            return None;
        }
        if col_avg_chars[0] > 28.0 && col_avg_chars[1] > 28.0 && !has_numeric {
            return None;
        }
    } else {
        let prose_like_body = body_cells
            .iter()
            .filter(|c| {
                let words = c
                    .split_whitespace()
                    .filter(|w| w.chars().any(char::is_alphabetic))
                    .count();
                words >= 4 && c.chars().count() >= 20
            })
            .count();
        let continuing_cols = col_continuations.iter().filter(|&&n| n >= 3).count();
        if continuing_cols >= 2
            && prose_like_body * 2 >= body_cells.len()
            && numeric_body_cells * 6 < body_cells.len()
        {
            return None;
        }
    }

    log::debug!(
        "detect_lines p{}: accepted booktabs table {}x{} from {} rules (open_top={})",
        page,
        cells.len(),
        num_cols,
        rules.len(),
        open_top
    );
    Some(Table::new(col_edges, row_baselines, cells, item_indices))
}

fn detect_text_anchor_rule_tables(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    verticals: &[VerticalRule],
    path_lines: &[PdfLine],
    page: u32,
) -> Vec<TextAnchorTable> {
    let raw_logical_rules = merge_horizontal_segments(horizontals);
    let logical_rules = logical_rules_with_segmented_envelopes(&raw_logical_rules);
    log::trace!(
        "detect_lines p{}: logical horizontal rules: {:?}",
        page,
        logical_rules
    );
    let mut tables = Vec::new();
    for span_group in group_rules_by_span(&logical_rules) {
        for rules in split_independent_rule_runs(&span_group, items, page) {
            let y_top = rules
                .iter()
                .map(|rule| rule.0)
                .fold(f32::NEG_INFINITY, f32::max);
            let y_bottom = rules
                .iter()
                .map(|rule| rule.0)
                .fold(f32::INFINITY, f32::min);
            let x_left = rules
                .iter()
                .map(|rule| rule.1)
                .fold(f32::INFINITY, f32::min);
            let x_right = rules
                .iter()
                .map(|rule| rule.2)
                .fold(f32::NEG_INFINITY, f32::max);
            let dense_path_region = path_lines
                .iter()
                .filter(|line| {
                    line.page == page
                        && line.x1.max(line.x2) >= x_left - RULE_JOIN_GAP
                        && line.x1.min(line.x2) <= x_right + RULE_JOIN_GAP
                        && line.y1.max(line.y2) >= y_bottom - RULE_Y_TOLERANCE
                        && line.y1.min(line.y2) <= y_top + RULE_Y_TOLERANCE
                })
                .take(200)
                .count()
                >= 200;
            if dense_path_region {
                // Text-anchor inference is a sparse-geometry fallback. Dense
                // line art inside the same band is a chart/schematic signal;
                // physical grid and chart detectors should own that region.
                continue;
            }
            let band_verticals: Vec<VerticalRule> = verticals
                .iter()
                .filter(|&&(x, y_min, y_max)| {
                    x >= x_left - RULE_JOIN_GAP
                        && x <= x_right + RULE_JOIN_GAP
                        && y_max >= y_bottom - RULE_Y_TOLERANCE
                        && y_min <= y_top + RULE_Y_TOLERANCE
                })
                .copied()
                .collect();
            let spanning_xs: Vec<f32> = band_verticals
                .iter()
                .filter(|&&(_, y_min, y_max)| {
                    y_min <= y_bottom + RULE_Y_TOLERANCE && y_max >= y_top - RULE_Y_TOLERANCE
                })
                .map(|rule| rule.0)
                .collect();
            let band_xs: Vec<f32> = band_verticals.iter().map(|rule| rule.0).collect();
            // Two coordinates can be the outer borders of an otherwise
            // borderless table. A physical multi-column grid needs at least
            // one interior divider spanning the candidate as well. Conversely,
            // many short coordinates are strong diagram/chart evidence even
            // though no single mark proves a cell grid.
            let band_x_count = snap_edges(&band_xs, 3.0).len();
            if snap_edges(&spanning_xs, 3.0).len() >= 3 || band_x_count >= 6 {
                continue;
            }
            // Horizontal-rule-only (booktabs) tables have no interior vertical
            // dividers (0 verticals, or at most 2 outer frame borders). Bands
            // with >= 3 vertical coordinates are physical grids and must defer
            // to the geometry grid detector.
            if let Some(table) = build_text_anchor_table(items, &rules, page).or_else(|| {
                (band_x_count < 3)
                    .then(|| build_booktabs_table(items, &raw_logical_rules, &rules, page))
                    .flatten()
            }) {
                let eff_y_top = table.rows.first().copied().map_or(y_top, |r| r.max(y_top));
                log::debug!(
                    "detect_lines p{}: accepted text-anchor/booktabs rule table {}x{} from {} rules",
                    page,
                    table.cells.len(),
                    table.cells.first().map_or(0, Vec::len),
                    rules.len()
                );
                tables.push(TextAnchorTable {
                    table,
                    x_left,
                    x_right,
                    y_bottom,
                    y_top: eff_y_top,
                });
            }
        }
    }
    tables.sort_by(|left, right| {
        right
            .table
            .rows
            .first()
            .copied()
            .unwrap_or_default()
            .total_cmp(&left.table.rows.first().copied().unwrap_or_default())
    });
    tables
}

fn line_overlaps_text_anchor_band(line: &PdfLine, table: &TextAnchorTable) -> bool {
    let line_x_min = line.x1.min(line.x2);
    let line_x_max = line.x1.max(line.x2);
    let line_y_min = line.y1.min(line.y2);
    let line_y_max = line.y1.max(line.y2);
    line_x_max >= table.x_left - RULE_JOIN_GAP
        && line_x_min <= table.x_right + RULE_JOIN_GAP
        && line_y_max >= table.y_bottom - RULE_Y_TOLERANCE
        && line_y_min <= table.y_top + RULE_Y_TOLERANCE
}

fn combine_non_overlapping_tables(mut primary: Vec<Table>, secondary: Vec<Table>) -> Vec<Table> {
    let claimed_items: HashSet<usize> = primary
        .iter()
        .flat_map(|table| table.item_indices.iter().copied())
        .collect();
    primary.extend(secondary.into_iter().filter(|table| {
        table
            .item_indices
            .iter()
            .all(|index| !claimed_items.contains(index))
    }));
    crate::sort::stable(&mut primary, &mut |left, right| {
        right
            .rows
            .first()
            .copied()
            .unwrap_or_default()
            .total_cmp(&left.rows.first().copied().unwrap_or_default())
    });
    primary
}

fn logical_row_anchors(row: &[(usize, &TextItem)]) -> Vec<f32> {
    let mut spans: Vec<(f32, f32)> = row
        .iter()
        .map(|(_, item)| (item.x, item.x + item.width.max(0.0)))
        .collect();
    crate::sort::stable(&mut spans, &mut |left, right| left.0.total_cmp(&right.0));

    let mut anchors = Vec::new();
    let mut current_right = f32::NEG_INFINITY;
    for (x, right) in spans {
        if anchors.is_empty() || x > current_right + RULE_JOIN_GAP {
            anchors.push(x);
            current_right = right;
        } else {
            current_right = current_right.max(right);
        }
    }
    anchors
}

fn nearest_anchor_column(item: &TextItem, anchors: &[f32]) -> Option<usize> {
    anchors
        .iter()
        .enumerate()
        .min_by(|left, right| (left.1 - item.x).abs().total_cmp(&(right.1 - item.x).abs()))
        .map(|(index, _)| index)
}

fn matched_anchor_column_count(row: &[(usize, &TextItem)], anchors: &[f32]) -> usize {
    row.iter()
        .filter_map(|(_, item)| nearest_anchor_column(item, anchors))
        .collect::<HashSet<_>>()
        .len()
}

/// Build a table hypothesis from the densest text row inside a ruled band.
///
/// Multi-level booktabs headers often put one or two spanning labels on the
/// first baselines, while a later data row exposes every real column. Using
/// only the first row therefore collapses the table before the legacy segment
/// detector gets a chance to compare structures. This deliberately strict
/// alternative requires repeated dense rows and numeric body evidence.
fn build_dense_row_anchor_table(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    verticals: &[VerticalRule],
    page: u32,
) -> Option<Table> {
    let rules = merge_horizontal_segments(horizontals);
    if rules.len() < 4 || rules_are_uniform_grid(&rules) {
        return None;
    }

    // A page with several stacked charts can contribute one dense numeric
    // row per chart. Do not combine separated rule bands into a synthetic
    // page-wide table; a valid competing hypothesis must be one contiguous
    // ruled region.
    let mut distinct_rule_ys: Vec<f32> = rules.iter().map(|rule| rule.0).collect();
    crate::sort::f32_descending(&mut distinct_rule_ys);
    distinct_rule_ys.dedup_by(|left, right| (*left - *right).abs() <= RULE_Y_TOLERANCE);
    let mut rule_gaps: Vec<f32> = distinct_rule_ys
        .windows(2)
        .map(|pair| pair[0] - pair[1])
        .collect();
    rule_gaps.sort_by(f32::total_cmp);
    if let Some(&median_gap) = rule_gaps.get(rule_gaps.len() / 2) {
        if median_gap > 0.0
            && rule_gaps
                .last()
                .is_some_and(|largest_gap| *largest_gap > median_gap * 2.5)
        {
            return None;
        }
    }
    let has_uniform_run = distinct_rule_ys.windows(4).any(|window| {
        let spacings = [
            window[0] - window[1],
            window[1] - window[2],
            window[2] - window[3],
        ];
        let mean = spacings.iter().sum::<f32>() / spacings.len() as f32;
        if mean <= 0.1 {
            return false;
        }
        let variance = spacings
            .iter()
            .map(|spacing| (spacing - mean).powi(2))
            .sum::<f32>()
            / spacings.len() as f32;
        variance.sqrt() / mean < 0.02
    });
    if has_uniform_run {
        return None;
    }

    let x_min = rules
        .iter()
        .map(|rule| rule.1)
        .fold(f32::INFINITY, f32::min);
    let x_max = rules
        .iter()
        .map(|rule| rule.2)
        .fold(f32::NEG_INFINITY, f32::max);
    let table_width = x_max - x_min;
    if table_width < 100.0 {
        return None;
    }
    let y_top = *distinct_rule_ys.first()?;
    let y_bottom = *distinct_rule_ys.last()?;
    let band_vertical_xs: Vec<f32> = verticals
        .iter()
        .filter(|&&(x, y_min, y_max)| {
            x >= x_min - RULE_JOIN_GAP
                && x <= x_max + RULE_JOIN_GAP
                && y_max >= y_bottom - RULE_Y_TOLERANCE
                && y_min <= y_top + RULE_Y_TOLERANCE
        })
        .map(|rule| rule.0)
        .collect();
    if snap_edges(&band_vertical_xs, 3.0).len() >= 2 {
        // Dense-row anchors are a horizontal-rule fallback. Vertical strokes
        // elsewhere on the page are irrelevant, but a pair inside this ruled
        // band means the physical-grid hypotheses should own the region.
        return None;
    }
    let spanning_rules = rules
        .iter()
        .filter(|rule| rule.2 - rule.1 >= table_width * 0.8)
        .count();
    if spanning_rules < 2 {
        return None;
    }

    let rows = collect_anchored_rows(items, &rules, page);
    if !(3..=30).contains(&rows.len()) {
        return None;
    }
    if rows.len() > distinct_rule_ys.len() * 2 + 2 {
        // Sparse page decorations around prose can expose many aligned text
        // starts, but their rule levels do not corroborate the row schema.
        return None;
    }
    let anchors = rows
        .iter()
        .map(|(_, row)| logical_row_anchors(row))
        .max_by_key(Vec::len)?;
    if !(4..=25).contains(&anchors.len()) || anchors.last()? - anchors[0] < table_width * 0.6 {
        return None;
    }

    // At least two rows must independently expose nearly the whole schema.
    // A single busy line inside a chart or form is not enough evidence.
    let dense_threshold = (anchors.len() * 3).div_ceil(4);
    let dense_rows = rows
        .iter()
        .filter(|(_, row)| matched_anchor_column_count(row, &anchors) >= dense_threshold)
        .count();
    if dense_rows < 2 {
        return None;
    }

    let mut columns = vec![x_min.min(anchors[0])];
    columns.extend(anchors.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0));
    columns.push(x_max.max(*anchors.last()?));

    let mut cells = vec![vec![String::new(); anchors.len()]; rows.len()];
    let mut last_items: Vec<Vec<Option<&TextItem>>> = vec![vec![None; anchors.len()]; rows.len()];
    let mut item_indices = Vec::new();
    let row_baselines: Vec<f32> = rows.iter().map(|(y, _)| *y).collect();
    for (row_index, (_, row)) in rows.iter().enumerate() {
        for (item_index, item) in row {
            if super::crosses_other_rows(item, &row_baselines, Some(row_index)) {
                continue;
            }
            let column = nearest_anchor_column(item, &anchors)?;
            push_cell_item(
                &mut cells[row_index][column],
                &mut last_items[row_index][column],
                item,
                item.text.trim(),
            );
            item_indices.push(*item_index);
        }
    }
    item_indices.sort_unstable();
    item_indices.dedup();

    let body_rows = &cells[1..];
    let numeric_cells = body_rows
        .iter()
        .flatten()
        .filter(|cell| cell.chars().any(|character| character.is_ascii_digit()))
        .count();
    let nonempty_body_cells = body_rows
        .iter()
        .flatten()
        .filter(|cell| !cell.is_empty())
        .count();
    if numeric_cells < anchors.len().min(3) || numeric_cells * 4 < nonempty_body_cells.max(1) {
        return None;
    }

    Some(Table::new(
        columns,
        rows.iter().map(|(y, _)| *y).collect(),
        cells,
        item_indices,
    ))
}

/// Recover grids whose horizontal rules provide the outer x bounds while
/// vertical strokes draw only the internal column dividers. A header may sit
/// immediately above the top rule, as is common in presentation tables.
fn build_open_edge_grid_table_for_rules(
    items: &[TextItem],
    logical_rules: &[HorizontalRule],
    rules: &[HorizontalRule],
    verticals: &[(f32, f32, f32)],
    page: u32,
) -> Option<Table> {
    let x_min = rules
        .iter()
        .map(|rule| rule.1)
        .fold(f32::INFINITY, f32::min);
    let x_max = rules
        .iter()
        .map(|rule| rule.2)
        .fold(f32::NEG_INFINITY, f32::max);
    let y_top = rules
        .iter()
        .map(|rule| rule.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let y_bottom = rules
        .iter()
        .map(|rule| rule.0)
        .fold(f32::INFINITY, f32::min);
    let width = x_max - x_min;
    let height = y_top - y_bottom;
    if width < 100.0 || height < 20.0 {
        return None;
    }

    // Closed boxed grids already have both outer vertical walls drawn and
    // must not be treated as open-edge presentation tables that pull prose
    // from above the top horizontal rule into a synthetic header row.
    let has_left_wall = verticals.iter().any(|(x, y_min, y_max)| {
        (*x - x_min).abs() <= RULE_JOIN_GAP
            && *y_min <= y_bottom + RULE_Y_TOLERANCE
            && *y_max >= y_top - RULE_Y_TOLERANCE
            && *y_max - *y_min >= height * 0.8
    });
    let has_right_wall = verticals.iter().any(|(x, y_min, y_max)| {
        (*x - x_max).abs() <= RULE_JOIN_GAP
            && *y_min <= y_bottom + RULE_Y_TOLERANCE
            && *y_max >= y_top - RULE_Y_TOLERANCE
            && *y_max - *y_min >= height * 0.8
    });
    if has_left_wall && has_right_wall {
        return None;
    }

    let scoped_vertical_xs: Vec<f32> = verticals
        .iter()
        .filter(|(x, y_min, y_max)| {
            *x > x_min + RULE_JOIN_GAP
                && *x < x_max - RULE_JOIN_GAP
                && *y_min <= y_bottom + RULE_Y_TOLERANCE
                && *y_max >= y_top - RULE_Y_TOLERANCE
                && *y_max - *y_min >= height * 0.8
        })
        .map(|(x, _, _)| *x)
        .collect();
    let interior_edges = snap_edges(&scoped_vertical_xs, 3.0);
    if !(1..=24).contains(&interior_edges.len()) {
        return None;
    }

    let mut col_edges = Vec::with_capacity(interior_edges.len() + 2);
    col_edges.push(x_min);
    col_edges.extend(interior_edges);
    col_edges.push(x_max);

    let row_y_values: Vec<f32> = rules.iter().map(|rule| rule.0).collect();
    let mut row_edges = snap_edges(&row_y_values, 3.0);
    crate::sort::f32_descending(&mut row_edges);
    if row_edges.len() < 3 {
        return None;
    }

    let (body_cells, mut item_indices) = assign_items_to_grid(items, &col_edges, &row_edges, page);
    let column_count = col_edges.len() - 1;
    let occupied_body_rows = body_cells
        .iter()
        .filter(|row| row.iter().any(|cell| !cell.is_empty()))
        .count();
    let occupied_body_columns = (0..column_count)
        .filter(|&column| body_cells.iter().any(|row| !row[column].is_empty()))
        .count();
    if occupied_body_rows < 2 || occupied_body_columns != column_count {
        return None;
    }

    let header_band = [
        (y_top + 30.0, x_min, x_max),
        (y_top + RULE_Y_TOLERANCE, x_min, x_max),
    ];
    let header_rows = collect_anchored_rows(items, &header_band, page);
    let header_y = header_rows.first()?.0;
    let mut header_cells = vec![String::new(); column_count];
    let mut header_last: Vec<Option<&TextItem>> = vec![None; column_count];
    let mut header_indices = Vec::new();
    for (_, header_items) in &header_rows {
        for (item_index, item) in header_items {
            let center_x = item.x + item.width / 2.0;
            let column = (0..column_count)
                .find(|&index| center_x >= col_edges[index] && center_x <= col_edges[index + 1])?;
            push_cell_item(
                &mut header_cells[column],
                &mut header_last[column],
                item,
                item.text.trim(),
            );
            header_indices.push(*item_index);
        }
    }
    let mixed_rule_span_in_band = logical_rules.iter().any(|rule| {
        rule.0 >= y_bottom - RULE_Y_TOLERANCE
            && rule.0 <= y_top + RULE_Y_TOLERANCE
            && rule.2 >= x_min - RULE_JOIN_GAP
            && rule.1 <= x_max + RULE_JOIN_GAP
            && !rules.contains(rule)
    });
    if header_cells[1..].iter().any(String::is_empty)
        || (!header_cells[0].is_empty() && mixed_rule_span_in_band)
    {
        // The first column may be either an unlabeled row-header stub or a
        // normal labeled column. A fully populated header is less distinctive,
        // so only accept it when every logical horizontal rule corroborates
        // the same open-edge band; mixed rule spans are better left to the
        // physical-grid detector.
        return None;
    }

    let mut cells = Vec::with_capacity(body_cells.len() + 1);
    cells.push(header_cells);
    cells.extend(body_cells);
    item_indices.extend(header_indices);
    item_indices.sort_unstable();
    item_indices.dedup();

    let mut rows = Vec::with_capacity(row_edges.len());
    rows.push(header_y);
    rows.extend_from_slice(&row_edges[..row_edges.len() - 1]);
    Some(Table::new(col_edges, rows, cells, item_indices))
}

fn build_open_edge_grid_tables(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    verticals: &[(f32, f32, f32)],
    page: u32,
) -> Vec<Table> {
    let logical_rules = merge_horizontal_segments(horizontals);
    group_rules_by_span(&logical_rules)
        .into_iter()
        .flat_map(|span_group| split_independent_rule_runs(&span_group, items, page))
        .filter(|rules| rules.len() >= 3)
        .filter_map(|rules| {
            build_open_edge_grid_table_for_rules(items, &logical_rules, &rules, verticals, page)
        })
        .collect()
}

fn table_evidence_score(table: &Table) -> usize {
    let filled_cells = table
        .cells
        .iter()
        .flatten()
        .filter(|cell| !cell.is_empty())
        .count();
    let occupied_rows = table
        .cells
        .iter()
        .filter(|row| row.iter().any(|cell| !cell.is_empty()))
        .count();
    let column_count = table.cells.first().map_or(0, Vec::len);
    let occupied_columns = (0..column_count)
        .filter(|&column| {
            table
                .cells
                .iter()
                .any(|row| row.get(column).is_some_and(|cell| !cell.is_empty()))
        })
        .count();
    let empty_cells = table.cells.len() * column_count - filled_cells;

    let positive_evidence = table.item_indices.len() * 100
        + filled_cells * 25
        + occupied_columns * 60
        + occupied_rows * 20;
    positive_evidence.saturating_sub(empty_cells.saturating_mul(4))
}

fn select_non_overlapping_hypotheses(mut candidates: Vec<Table>) -> Vec<Table> {
    crate::sort::stable(&mut candidates, &mut |left, right| {
        table_evidence_score(right)
            .cmp(&table_evidence_score(left))
            .then_with(|| right.item_indices.len().cmp(&left.item_indices.len()))
    });

    let mut selected = Vec::new();
    let mut claimed_items = HashSet::new();
    for table in candidates {
        if table
            .item_indices
            .iter()
            .any(|index| claimed_items.contains(index))
        {
            continue;
        }
        claimed_items.extend(table.item_indices.iter().copied());
        selected.push(table);
    }
    crate::sort::stable(&mut selected, &mut |left, right| {
        right
            .rows
            .first()
            .copied()
            .unwrap_or_default()
            .total_cmp(&left.rows.first().copied().unwrap_or_default())
    });
    selected
}

fn tables_share_items(left: &Table, right: &Table) -> bool {
    left.item_indices
        .iter()
        .any(|index| right.item_indices.contains(index))
}

fn overlaps_multiple_tables(candidate: &Table, tables: &[Table]) -> bool {
    tables
        .iter()
        .filter(|table| tables_share_items(candidate, table))
        .take(2)
        .count()
        > 1
}

fn select_table_hypothesis(legacy: Vec<Table>, alternatives: Vec<Table>, page: u32) -> Vec<Table> {
    if alternatives.is_empty() {
        return legacy;
    }
    if legacy.is_empty() {
        let selected = select_non_overlapping_hypotheses(alternatives);
        log::debug!(
            "detect_lines p{}: accepted {} alternative table(s) (no legacy candidate)",
            page,
            selected.len()
        );
        return selected;
    }

    let legacy_count = legacy.len();
    let mut candidates = legacy;
    candidates.extend(alternatives);
    let selected = select_non_overlapping_hypotheses(candidates);
    log::debug!(
        "detect_lines p{}: selected {} table(s) from {} legacy and alternative hypotheses",
        page,
        selected.len(),
        legacy_count
    );
    selected
}

/// Derive column edges from the x-endpoints of horizontal-rule
/// segments when no vertical lines were drawn.
///
/// Catalog and archival-finding-aid tables are commonly drawn with
/// per-row horizontal rules broken into N segments (one segment per
/// cell), with no vertical dividers at all. The segment break points
/// (e.g. `[50, 127], [127, 485], [485, 562]` per row) implicitly
/// encode the column boundaries.
///
/// Returns column edges if ≥3 distinct x-positions each show up as a
/// segment endpoint on ≥50% of the unique horizontal-line rows.
/// Returns `None` otherwise — decorative rules with varying widths
/// shouldn't be mistaken for a table.
fn derive_columns_from_horizontal_segments(horizontals: &[(f32, f32, f32)]) -> Option<Vec<f32>> {
    if horizontals.len() < 3 {
        return None;
    }

    let mut endpoints: Vec<f32> = Vec::with_capacity(horizontals.len() * 2);
    for &(_, x_min, x_max) in horizontals {
        endpoints.push(x_min);
        endpoints.push(x_max);
    }
    let clusters = snap_edges(&endpoints, 5.0);
    if clusters.len() < 3 {
        return None;
    }

    // Bucket y-values to count unique rows. Tolerance ~0.1pt (×10
    // rounding) tolerates the snap_edges 3pt clustering used later
    // for row edges.
    let unique_rows: HashSet<i32> = horizontals
        .iter()
        .map(|&(y, _, _)| (y * 10.0).round() as i32)
        .collect();
    if unique_rows.len() < 2 {
        return None;
    }
    let min_rows = (unique_rows.len() as f32 * 0.5).ceil() as usize;

    let qualifying: Vec<f32> = clusters
        .iter()
        .copied()
        .filter(|&cluster_x| {
            let rows_touched: HashSet<i32> = horizontals
                .iter()
                .filter(|&&(_, x_min, x_max)| {
                    (x_min - cluster_x).abs() < 5.0 || (x_max - cluster_x).abs() < 5.0
                })
                .map(|&(y, _, _)| (y * 10.0).round() as i32)
                .collect();
            rows_touched.len() >= min_rows
        })
        .collect();

    if qualifying.len() < 3 {
        return None;
    }
    Some(qualifying)
}

/// Build independently scoped grids when several horizontal-segment tables
/// share a page.
///
/// The legacy implicit-grid path derives its row and column edges from every
/// horizontal segment on the page. Stacked tables with different spans can
/// therefore be joined through the prose between them, while the combined
/// endpoint frequency drops real outer columns. Logical rule spans already
/// identify the independent bands; validate each band through the same legacy
/// grid path before allowing the scoped set to compete with the page-wide grid.
fn build_independent_segment_grid_tables(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    page: u32,
) -> Vec<Table> {
    let logical_rules = merge_horizontal_segments(horizontals);
    let rule_runs: Vec<Vec<HorizontalRule>> = group_rules_by_span(&logical_rules)
        .into_iter()
        .flat_map(|span_group| split_independent_rule_runs(&span_group, items, page))
        .filter(|rules| rules.len() >= 3)
        .collect();
    if rule_runs.len() < 2 {
        return Vec::new();
    }

    let scopes: Vec<(f32, f32, f32, f32)> = rule_runs
        .iter()
        .map(|rules| {
            let x_left = rules
                .iter()
                .map(|rule| rule.1)
                .fold(f32::INFINITY, f32::min);
            let y_bottom = rules
                .iter()
                .map(|rule| rule.0)
                .fold(f32::INFINITY, f32::min);
            let x_right = rules
                .iter()
                .map(|rule| rule.2)
                .fold(f32::NEG_INFINITY, f32::max);
            let y_top = rules
                .iter()
                .map(|rule| rule.0)
                .fold(f32::NEG_INFINITY, f32::max);
            (x_left, y_bottom, x_right, y_top)
        })
        .collect();
    // Local density is safe for truly stacked bands. Overlapping bands can be
    // side-by-side fragments of one wide table, so preserve the page-wide
    // density check that rejects those partial hypotheses.
    let use_scoped_density = scopes.iter().enumerate().all(|(index, left)| {
        scopes[index + 1..]
            .iter()
            .all(|right| left.3.min(right.3) - left.1.max(right.1) <= RULE_Y_TOLERANCE)
    });

    let mut tables = Vec::new();
    for (rules, scope) in rule_runs.into_iter().zip(scopes) {
        let (x_left, y_bottom, x_right, y_top) = scope;

        let scoped_lines: Vec<PdfLine> = horizontals
            .iter()
            .filter(|&&(y, x_min, x_max)| {
                y >= y_bottom - RULE_Y_TOLERANCE
                    && y <= y_top + RULE_Y_TOLERANCE
                    && x_min >= x_left - RULE_JOIN_GAP
                    && x_max <= x_right + RULE_JOIN_GAP
            })
            .map(|&(y, x_min, x_max)| PdfLine {
                x1: x_min,
                y1: y,
                x2: x_max,
                y2: y,
                page,
            })
            .collect();
        let detected = if use_scoped_density {
            detect_segment_grid_in_scope(items, &scoped_lines, page, scope)
        } else {
            detect_tables_from_lines_inner(items, &scoped_lines, page, false, false)
        };
        tables.extend(detected.into_iter().map(|table| {
            refine_segment_grid_text_rows(items, &rules, page, &table).unwrap_or(table)
        }));
    }

    let tables = select_non_overlapping_hypotheses(tables);
    if tables.len() < 2 {
        return Vec::new();
    }
    log::debug!(
        "detect_lines p{}: recovered {} independent horizontal-segment grids",
        page,
        tables.len()
    );
    tables
}

/// Run one independent segment-grid hypothesis against only the text in its
/// physical band, then translate the detector's local item indices back to the
/// caller's collection. Keeping this adaptation outside the legacy detector
/// avoids adding a second density mode to every line-table strategy.
fn detect_segment_grid_in_scope(
    items: &[TextItem],
    lines: &[PdfLine],
    page: u32,
    (x_left, y_bottom, x_right, y_top): (f32, f32, f32, f32),
) -> Vec<Table> {
    let scoped_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            let center_x = item.x + item.width.max(0.0) / 2.0;
            item.page == page
                && center_x >= x_left - RULE_JOIN_GAP
                && center_x <= x_right + RULE_JOIN_GAP
                && item.y >= y_bottom - RULE_Y_TOLERANCE
                && item.y <= y_top + RULE_Y_TOLERANCE
        })
        .map(|(index, _)| index)
        .collect();
    let scoped_items: Vec<TextItem> = scoped_indices
        .iter()
        .map(|&index| items[index].clone())
        .collect();
    let mut tables = detect_tables_from_lines_inner(&scoped_items, lines, page, false, false);
    for table in &mut tables {
        for index in &mut table.item_indices {
            *index = scoped_indices[*index];
        }
    }
    tables
}

/// Replace broad physical row bands with repeated text baselines when the
/// segment grid proves the columns but only sparse booktabs-style rules were
/// painted for the rows.
fn refine_segment_grid_text_rows(
    items: &[TextItem],
    rules: &[HorizontalRule],
    page: u32,
    table: &Table,
) -> Option<Table> {
    let column_count = table.columns.len().saturating_sub(1);
    if column_count < 2 {
        return None;
    }
    let anchored_rows = collect_anchored_rows(items, rules, page);
    if anchored_rows.len() <= table.cells.len() || anchored_rows.len() > 80 {
        return None;
    }

    let mut cell_items = vec![vec![Vec::new(); column_count]; anchored_rows.len()];
    let mut item_indices = Vec::new();
    for (row_index, (_, row_items)) in anchored_rows.iter().enumerate() {
        for (item_index, item) in row_items {
            let center_x = item.x + item.width.max(0.0) / 2.0;
            let Some(column) = (0..column_count).find(|&index| {
                center_x >= table.columns[index] - RULE_Y_TOLERANCE
                    && center_x <= table.columns[index + 1] + RULE_Y_TOLERANCE
            }) else {
                continue;
            };
            cell_items[row_index][column].push(*item);
            item_indices.push(*item_index);
        }
    }

    let cells: Vec<Vec<String>> = cell_items
        .iter_mut()
        .map(|row| {
            row.iter_mut()
                .map(|items| {
                    if crate::text_utils::is_rtl_text(items.iter().map(|item| &item.text)) {
                        crate::text_utils::sort_rtl_cell_items(items, |item| *item);
                    } else {
                        crate::sort::stable(items, &mut |left, right| left.x.total_cmp(&right.x));
                    }
                    join_cell_items(items)
                })
                .collect()
        })
        .collect();

    // Wrapped prose inside a wide cell can expose many baselines without any
    // row schema. Require repeated baselines that independently populate at
    // least half of the physical columns before treating baselines as rows.
    let min_dense_columns = column_count.div_ceil(2).max(2);
    let dense_rows = cells
        .iter()
        .filter(|row| row.iter().filter(|cell| !cell.is_empty()).count() >= min_dense_columns)
        .count();
    if dense_rows < 3 || dense_rows * 2 < cells.len() {
        return None;
    }

    item_indices.sort_unstable();
    item_indices.dedup();
    log::debug!(
        "detect_lines p{}: refined segment grid from {} physical rows to {} text rows ({} dense)",
        page,
        table.cells.len(),
        cells.len(),
        dense_rows
    );
    Some(Table::new(
        table.columns.clone(),
        anchored_rows.iter().map(|(y, _)| *y).collect(),
        cells,
        item_indices,
    ))
}

/// markitai: the column edges of each run of three or more abutting
/// segments drawn at one height, with that height: `[(y, edges)]`, the
/// edges the run's two ends and the joins between its segments.
fn segmented_rule_runs(horizontals: &[HorizontalRule]) -> Vec<(f32, Vec<f32>)> {
    let mut rules = horizontals.to_vec();
    crate::sort::stable(&mut rules, &mut |left, right| {
        right.0.total_cmp(&left.0).then(left.1.total_cmp(&right.1))
    });
    let mut runs = Vec::new();
    let mut start = 0;
    while start < rules.len() {
        let mut end = start + 1;
        while end < rules.len() && (rules[start].0 - rules[end].0).abs() <= RULE_Y_TOLERANCE {
            end += 1;
        }
        let mut level = rules[start..end].to_vec();
        crate::sort::stable(&mut level, &mut |left, right| left.1.total_cmp(&right.1));
        let mut run: Vec<HorizontalRule> = Vec::new();
        let mut close = |run: &mut Vec<HorizontalRule>| {
            if run.len() >= 3 {
                let mut edges = vec![run[0].1];
                edges.extend(run.windows(2).map(|pair| (pair[0].2 + pair[1].1) / 2.0));
                edges.push(run[run.len() - 1].2);
                runs.push((rules[start].0, edges));
            }
            run.clear();
        };
        for rule in level {
            if run
                .last()
                .is_some_and(|last| (rule.1 - last.2).abs() > RULE_JOIN_GAP || rule.1 < last.1)
            {
                close(&mut run);
            }
            run.push(rule);
        }
        close(&mut run);
        start = end;
    }
    runs
}

/// markitai: a table whose header row is boxed by two rules each drawn as
/// the same run of abutting segments, one per column, over rows drawn
/// without rules (a course schedule: `序号 | 课程名称 | 累计课时分钟 |
/// …`). The joins of the segments are the column edges. The body runs down
/// from the lower rule to the next rule across the table, a gap of three
/// lines, or a line that leaves the columns. A body line holding text in
/// half the columns or more is a row; a line holding less (the wrapped
/// lines of a long name, beside which the row's other cells sit centred)
/// belongs to the nearest such row, and wrapped CJK lines join without a
/// space.
/// Each table comes with its band, `(left, bottom, right, top)`: the
/// header's upper rule down to the rule or line that ends the body.
fn build_segmented_header_tables(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    page: u32,
) -> Vec<(Table, (f32, f32, f32, f32))> {
    const SAME_EDGE: f32 = 3.0;
    const MAX_HEADER_HEIGHT: f32 = 60.0;
    let runs = segmented_rule_runs(horizontals);
    let mut tables = Vec::new();
    for (upper, (top, edges)) in runs.iter().enumerate() {
        let Some((bottom, _)) = runs[upper + 1..].iter().find(|(y, other)| {
            top - y > RULE_Y_TOLERANCE
                && top - y <= MAX_HEADER_HEIGHT
                && other.len() == edges.len()
                && other
                    .iter()
                    .zip(edges)
                    .all(|(a, b)| (a - b).abs() <= SAME_EDGE)
        }) else {
            continue;
        };
        if let Some(table) = segmented_header_table(items, horizontals, page, *top, *bottom, edges)
        {
            tables.push(table);
        }
    }
    tables
}

fn segmented_header_table(
    items: &[TextItem],
    horizontals: &[HorizontalRule],
    page: u32,
    top: f32,
    bottom: f32,
    edges: &[f32],
) -> Option<(Table, (f32, f32, f32, f32))> {
    let columns = edges.len() - 1;
    let (left, right) = (edges[0], edges[columns]);
    let column_of = |item: &TextItem| -> Option<usize> {
        let (x0, x1) = (item.x, item.x + item.width.max(0.0));
        if x0 < left - RULE_JOIN_GAP || x1 > right + RULE_JOIN_GAP {
            return None;
        }
        let center = (x0 + x1) / 2.0;
        let column = (0..columns)
            .find(|&c| center < edges[c + 1])
            .unwrap_or(columns - 1);
        // A run across a column edge is prose or a spanning label.
        let crosses = |edge: f32| x0 < edge - 2.0 && x1 > edge + 2.0;
        (!edges[1..columns].iter().any(|&edge| crosses(edge))).then_some(column)
    };
    let text = |item: &&TextItem| {
        item.page == page
            && crate::extractor::is_text_layout_item(item)
            && item.is_horizontal()
            && !item.text.trim().is_empty()
    };
    let indexed: Vec<(usize, &TextItem)> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| text(item))
        .collect();

    // The header: every run between the two rules, in the columns.
    let header: Vec<(usize, &TextItem)> = indexed
        .iter()
        .copied()
        .filter(|(_, item)| item.y < top && item.y > bottom)
        .collect();
    let mut header_cells = vec![Vec::new(); columns];
    for &(index, item) in &header {
        header_cells[column_of(item)?].push((index, item));
    }
    let named = header_cells.iter().filter(|cell| !cell.is_empty()).count();
    if named * 3 < columns * 2 {
        return None;
    }

    // The body ends at the next rule across most of the table.
    let floor = horizontals
        .iter()
        .filter(|&&(y, x0, x1)| {
            y < bottom - RULE_Y_TOLERANCE && x1.min(right) - x0.max(left) >= (right - left) * 0.5
        })
        .map(|rule| rule.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut below: Vec<(usize, &TextItem)> = indexed
        .iter()
        .copied()
        .filter(|(_, item)| {
            item.y < bottom && item.y > floor && item.x < right && item.x + item.width > left
        })
        .collect();
    crate::sort::stable(&mut below, &mut |a, b| {
        b.1.y.total_cmp(&a.1.y).then(a.1.x.total_cmp(&b.1.x))
    });
    let mut lines: Vec<(f32, f32, Vec<(usize, &TextItem, usize)>)> = Vec::new();
    let mut previous = bottom;
    let mut size = header
        .iter()
        .map(|(_, item)| item.font_size)
        .fold(0.0, f32::max);
    for (index, item) in below {
        if let Some((y, _, line)) = lines.last_mut() {
            if (*y - item.y).abs() <= TEXT_ROW_TOLERANCE {
                let Some(column) = column_of(item) else {
                    lines.pop();
                    break;
                };
                line.push((index, item, column));
                continue;
            }
        }
        size = size.max(item.font_size);
        if previous - item.y > size * 3.0 {
            break;
        }
        let Some(column) = column_of(item) else {
            break;
        };
        previous = item.y;
        lines.push((item.y, item.font_size, vec![(index, item, column)]));
    }
    let filled = |line: &[(usize, &TextItem, usize)]| {
        line.iter()
            .map(|&(_, _, column)| column)
            .collect::<HashSet<_>>()
            .len()
    };
    let dense = columns.div_ceil(2).max(2);
    let anchors: Vec<usize> = (0..lines.len())
        .filter(|&index| filled(&lines[index].2) >= dense)
        .collect();
    if anchors.is_empty() {
        return None;
    }
    // Lines past the last full row that are no wrap of it end the table.
    let last = *anchors.last()?;
    // A wrapped line lies within two and a half lines of its row.
    fn reach<T>(lines: &[(f32, f32, T)], from: usize, to: usize) -> bool {
        (lines[from].0 - lines[to].0).abs() <= lines[to].1 * 2.5
    }
    let mut kept = lines.len();
    for index in last + 1..lines.len() {
        if !reach(&lines, index, last) {
            kept = index;
            break;
        }
    }
    lines.truncate(kept);

    let mut rows: Vec<Vec<Vec<(f32, &TextItem)>>> = vec![vec![Vec::new(); columns]];
    let mut row_ys = vec![header
        .iter()
        .map(|(_, item)| item.y)
        .fold(f32::NEG_INFINITY, f32::max)];
    let mut item_indices: Vec<usize> = header.iter().map(|&(index, _)| index).collect();
    for (column, cell) in header_cells.iter().enumerate() {
        rows[0][column] = cell.iter().map(|&(_, item)| (item.y, item)).collect();
    }
    for &anchor in &anchors {
        rows.push(vec![Vec::new(); columns]);
        row_ys.push(lines[anchor].0);
    }
    for (index, (y, _, line)) in lines.iter().enumerate() {
        let nearest = anchors
            .iter()
            .enumerate()
            .min_by(|a, b| {
                (lines[*a.1].0 - y)
                    .abs()
                    .total_cmp(&(lines[*b.1].0 - y).abs())
            })
            .map(|(row, &anchor)| (row, anchor))?;
        if !anchors.contains(&index) && !reach(&lines, index, nearest.1) {
            return None;
        }
        for &(item_index, item, column) in line {
            rows[nearest.0 + 1][column].push((*y, item));
            item_indices.push(item_index);
        }
    }
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|row| row.iter().map(|cell| wrapped_cell_text(cell)).collect())
        .collect();
    item_indices.sort_unstable();
    item_indices.dedup();
    log::debug!(
        "detect_lines p{}: segmented header table, {} columns, {} body rows",
        page,
        columns,
        cells.len() - 1
    );
    // The band reaches the rule that ends the body, or its last line.
    let last_line = lines.last().map_or(bottom, |(y, size, _)| y - size);
    let band_bottom = if floor.is_finite() { floor } else { last_line };
    Some((
        Table::new(edges.to_vec(), row_ys, cells, item_indices),
        (left, band_bottom, right, top),
    ))
}

/// markitai: a cell's text from its runs, line by line from the top; a
/// line wrapped between two CJK characters joins without a space.
fn wrapped_cell_text(cell: &[(f32, &TextItem)]) -> String {
    let mut runs: Vec<(f32, &TextItem)> = cell.to_vec();
    crate::sort::stable(&mut runs, &mut |a, b| {
        b.0.total_cmp(&a.0).then(a.1.x.total_cmp(&b.1.x))
    });
    let mut text = String::new();
    let mut start = 0;
    while start < runs.len() {
        let mut end = start + 1;
        while end < runs.len() && (runs[start].0 - runs[end].0).abs() <= TEXT_ROW_TOLERANCE {
            end += 1;
        }
        let line: Vec<&TextItem> = runs[start..end].iter().map(|&(_, item)| item).collect();
        let line = join_cell_items(&line);
        let joins_tight = text
            .chars()
            .next_back()
            .is_some_and(crate::text_utils::is_cjk_char)
            && line
                .chars()
                .next()
                .is_some_and(crate::text_utils::is_cjk_char);
        if !text.is_empty() && !line.is_empty() && !joins_tight {
            text.push_str(if super::cell_text::bullet(&line) {
                "<br>"
            } else {
                " "
            });
        }
        text.push_str(&line);
        start = end;
    }
    text
}

/// Detect tables from line segments on a given page.
///
/// Lines are classified as horizontal or vertical, snapped into grid edges,
/// and validated before assigning text items to the resulting grid.
pub fn detect_tables_from_lines(items: &[TextItem], lines: &[PdfLine], page: u32) -> Vec<Table> {
    detect_tables_from_lines_inner(items, lines, page, true, true)
}

/// markitai: Detect horizontal-rule-only (booktabs / segmented-header) tables
/// from synthesized thin-rect rules without triggering the implicit
/// horizontal-segment grid fallback (`derive_columns_from_horizontal_segments`).
pub(crate) fn detect_booktabs_tables_from_lines(
    items: &[TextItem],
    lines: &[PdfLine],
    page: u32,
) -> Vec<Table> {
    let page_lines: Vec<&PdfLine> = lines.iter().filter(|l| l.page == page).collect();
    if page_lines.is_empty() {
        return Vec::new();
    }
    let angle_tolerance = 2.0_f32.to_radians().tan();
    let mut horizontals: Vec<(f32, f32, f32)> = Vec::new();
    let mut verticals: Vec<(f32, f32, f32)> = Vec::new();
    for line in &page_lines {
        let dx = (line.x2 - line.x1).abs();
        let dy = (line.y2 - line.y1).abs();
        let length = (dx * dx + dy * dy).sqrt();
        if length < 20.0 {
            continue;
        }
        if dx > 0.01 && dy / dx <= angle_tolerance {
            horizontals.push((
                (line.y1 + line.y2) / 2.0,
                line.x1.min(line.x2),
                line.x1.max(line.x2),
            ));
        } else if dy > 0.01 && dx / dy <= angle_tolerance {
            verticals.push((
                (line.x1 + line.x2) / 2.0,
                line.y1.min(line.y2),
                line.y1.max(line.y2),
            ));
        }
    }
    if horizontals.len() < 2 {
        return Vec::new();
    }
    let mut tables: Vec<Table> = Vec::new();
    let mut remaining_horizontals = horizontals;
    if verticals.len() < 2 {
        let segmented = build_segmented_header_tables(items, &remaining_horizontals, page);
        if !segmented.is_empty() {
            remaining_horizontals.retain(|&(y, x0, x1)| {
                !segmented.iter().any(|(_, (left, bottom, right, top))| {
                    x1 >= left - RULE_JOIN_GAP
                        && x0 <= right + RULE_JOIN_GAP
                        && y >= bottom - RULE_Y_TOLERANCE
                        && y <= top + RULE_Y_TOLERANCE
                })
            });
            tables.extend(segmented.into_iter().map(|(t, _)| t));
        }
    }
    let anchor_tables: Vec<Table> =
        detect_text_anchor_rule_tables(items, &remaining_horizontals, &verticals, lines, page)
            .into_iter()
            .map(|c| c.table)
            .collect();
    combine_non_overlapping_tables(tables, anchor_tables)
}

/// Bounding boxes of chart panels backed by a very dense vector grid.
///
/// Tables support at most 25 columns, so a panel with at least 27 distinct,
/// long vertical coordinates plus repeated horizontal rules is treated as
/// chart geometry. When the grid is enclosed by a painted panel rectangle,
/// the region expands to that rectangle so axis labels, legends, and source
/// notes remain part of the figure instead of forming a heuristic table.
pub(crate) fn detect_dense_line_chart_regions(
    lines: &[PdfLine],
    rects: &[PdfRect],
    page: u32,
) -> Vec<(f32, f32, f32, f32)> {
    const ANGLE_TOLERANCE: f32 = 0.035;
    const MIN_GRID_LINE_LENGTH: f32 = 40.0;
    const EXTENT_TOLERANCE: f32 = 6.0;

    let mut verticals = Vec::new();
    let mut horizontals = Vec::new();
    for line in lines.iter().filter(|line| line.page == page) {
        let dx = (line.x2 - line.x1).abs();
        let dy = (line.y2 - line.y1).abs();
        let length = dx.hypot(dy);
        if length < MIN_GRID_LINE_LENGTH {
            continue;
        }
        if dy > 0.01 && dx / dy <= ANGLE_TOLERANCE {
            verticals.push((
                (line.x1 + line.x2) / 2.0,
                line.y1.min(line.y2),
                line.y1.max(line.y2),
            ));
        } else if dx > 0.01 && dy / dx <= ANGLE_TOLERANCE {
            horizontals.push((
                (line.y1 + line.y2) / 2.0,
                line.x1.min(line.x2),
                line.x1.max(line.x2),
            ));
        }
    }
    if verticals.len() < DENSE_CHART_MIN_VERTICAL_EDGES || horizontals.len() < 3 {
        return Vec::new();
    }

    // Group similar vertical extents once. Neighboring buckets are consulted
    // below so coordinates that straddle a bucket boundary still form one
    // family, while each line participates in only a constant number of
    // candidates instead of being re-scanned for every vertical anchor.
    let extent_key = |value: f32| (value / EXTENT_TOLERANCE).round() as i32;
    let mut extent_buckets: HashMap<(i32, i32), Vec<VerticalRule>> = HashMap::new();
    for vertical in verticals {
        extent_buckets
            .entry((extent_key(vertical.1), extent_key(vertical.2)))
            .or_default()
            .push(vertical);
    }

    let mut grid_regions = Vec::new();
    let extent_keys: Vec<(i32, i32)> = extent_buckets.keys().copied().collect();
    for key in extent_keys {
        let anchor_family = &extent_buckets[&key];
        let anchor_bottom = anchor_family.iter().map(|vertical| vertical.1).sum::<f32>()
            / anchor_family.len() as f32;
        let anchor_top = anchor_family.iter().map(|vertical| vertical.2).sum::<f32>()
            / anchor_family.len() as f32;

        let mut family = Vec::new();
        for bottom_offset in -1..=1 {
            for top_offset in -1..=1 {
                if let Some(bucket) =
                    extent_buckets.get(&(key.0 + bottom_offset, key.1 + top_offset))
                {
                    family.extend(bucket.iter().copied().filter(|vertical| {
                        (vertical.1 - anchor_bottom).abs() <= EXTENT_TOLERANCE
                            && (vertical.2 - anchor_top).abs() <= EXTENT_TOLERANCE
                    }));
                }
            }
        }

        let xs = snap_edges(&family.iter().map(|&(x, _, _)| x).collect::<Vec<_>>(), 3.0);
        if xs.len() < DENSE_CHART_MIN_VERTICAL_EDGES {
            continue;
        }

        let grid_bottom =
            family.iter().map(|vertical| vertical.1).sum::<f32>() / family.len() as f32;
        let grid_top = family.iter().map(|vertical| vertical.2).sum::<f32>() / family.len() as f32;
        if grid_top - grid_bottom < 60.0 {
            continue;
        }

        // A horizontal rule must support the same contiguous dense run of
        // vertical coordinates. Splitting at sparse X gaps prevents a shared
        // rule from joining a chart to a neighboring ruled table. Keying by
        // the covered X-index range also lets multiple chart panels sharing
        // the same Y extents produce independent regions.
        let mut supported_spans: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        for &(y, line_left, line_right) in &horizontals {
            if y < grid_bottom - EXTENT_TOLERANCE || y > grid_top + EXTENT_TOLERANCE {
                continue;
            }
            let start = xs.partition_point(|&x| x < line_left - EXTENT_TOLERANCE);
            let end = xs.partition_point(|&x| x <= line_right + EXTENT_TOLERANCE);
            if end - start < DENSE_CHART_MIN_VERTICAL_EDGES {
                continue;
            }

            let mut gaps: Vec<f32> = xs[start..end]
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .collect();
            gaps.sort_by(f32::total_cmp);
            let dense_gap = gaps[gaps.len() / 4];
            let run_break = (dense_gap * 3.0).max(12.0);
            let locally_dense_gap_limit = (dense_gap * 1.5).max(6.0);
            let locally_dense_gaps = gaps
                .iter()
                .filter(|&&gap| gap <= locally_dense_gap_limit)
                .count();

            let mut run_start = start;
            let mut retained_dense_run = false;
            for index in start..end - 1 {
                if xs[index + 1] - xs[index] <= run_break {
                    continue;
                }
                let run_end = index + 1;
                if run_end - run_start >= DENSE_CHART_MIN_VERTICAL_EDGES
                    && xs[run_end - 1] - xs[run_start] >= 120.0
                {
                    supported_spans
                        .entry((run_start, run_end))
                        .or_default()
                        .push(y);
                    retained_dense_run = true;
                }
                run_start = run_end;
            }
            if end - run_start >= DENSE_CHART_MIN_VERTICAL_EDGES
                && xs[end - 1] - xs[run_start] >= 120.0
            {
                supported_spans.entry((run_start, end)).or_default().push(y);
                retained_dense_run = true;
            }

            // One or two wider category gaps may split an otherwise dense
            // chart into sub-threshold runs. Keep the full family only when
            // its total width remains close to the expected dense spacing;
            // a neighboring sparse table makes this ratio much larger.
            let span_width = xs[end - 1] - xs[start];
            let expected_dense_width = dense_gap * (end - start - 1) as f32;
            if !retained_dense_run
                && span_width >= 120.0
                && span_width <= expected_dense_width * 1.35
                && gaps.len().saturating_sub(locally_dense_gaps) <= 2
            {
                supported_spans.entry((start, end)).or_default().push(y);
            }
        }

        for ((start, end), ys) in supported_spans {
            if snap_edges(&ys, 3.0).len() >= 3 {
                grid_regions.push((xs[start], grid_bottom, xs[end - 1], grid_top));
            }
        }
    }

    // Prefer the smallest qualifying region when a broad rule happens to
    // cover a denser nested panel, and retain every non-overlapping panel.
    crate::sort::stable(&mut grid_regions, &mut |left, right| {
        let left_area = (left.2 - left.0) * (left.3 - left.1);
        let right_area = (right.2 - right.0) * (right.3 - right.1);
        left_area.total_cmp(&right_area)
    });
    let mut selected_regions: Vec<(f32, f32, f32, f32)> = Vec::new();
    for region in grid_regions {
        let area = (region.2 - region.0) * (region.3 - region.1);
        let duplicates_existing = selected_regions.iter().any(|existing| {
            let overlap_width = (region.2.min(existing.2) - region.0.max(existing.0)).max(0.0);
            let overlap_height = (region.3.min(existing.3) - region.1.max(existing.1)).max(0.0);
            let overlap_area = overlap_width * overlap_height;
            let existing_area = (existing.2 - existing.0) * (existing.3 - existing.1);
            overlap_area >= area.min(existing_area) * 0.8
        });
        if !duplicates_existing {
            selected_regions.push(region);
        }
    }

    let all_grid_regions = selected_regions.clone();
    let mut regions: Vec<_> = selected_regions
        .into_iter()
        .map(|grid_region| {
            let (grid_left, grid_bottom, grid_right, grid_top) = grid_region;
            let enclosing_panel = rects
                .iter()
                .filter(|rect| rect.page == page)
                .filter_map(|rect| {
                    let (left, width) = if rect.width < 0.0 {
                        (rect.x + rect.width, -rect.width)
                    } else {
                        (rect.x, rect.width)
                    };
                    let (bottom, height) = if rect.height < 0.0 {
                        (rect.y + rect.height, -rect.height)
                    } else {
                        (rect.y, rect.height)
                    };
                    let right = left + width;
                    let top = bottom + height;
                    let enclosed_grids: Vec<_> = all_grid_regions
                        .iter()
                        .filter(|&&(other_left, other_bottom, other_right, other_top)| {
                            left <= other_left + EXTENT_TOLERANCE
                                && right >= other_right - EXTENT_TOLERANCE
                                && bottom <= other_bottom + EXTENT_TOLERANCE
                                && top >= other_top - EXTENT_TOLERANCE
                        })
                        .copied()
                        .collect();
                    if enclosed_grids.len() > DENSE_CHART_MAX_SHARED_PANEL_GRIDS
                        || enclosed_grids.iter().any(|&other| {
                            other != grid_region
                                && !dense_chart_grids_are_co_located(grid_region, other)
                        })
                    {
                        return None;
                    }
                    let enclosed_grid_bounds =
                        enclosed_grids.into_iter().reduce(|bounds, other| {
                            (
                                bounds.0.min(other.0),
                                bounds.1.min(other.1),
                                bounds.2.max(other.2),
                                bounds.3.max(other.3),
                            )
                        })?;
                    let enclosed_width = enclosed_grid_bounds.2 - enclosed_grid_bounds.0;
                    let enclosed_height = enclosed_grid_bounds.3 - enclosed_grid_bounds.1;
                    (left <= grid_left + EXTENT_TOLERANCE
                        && right >= grid_right - EXTENT_TOLERANCE
                        && bottom <= grid_bottom + EXTENT_TOLERANCE
                        && top >= grid_top - EXTENT_TOLERANCE
                        && width <= enclosed_width * 2.0
                        && height <= enclosed_height * 4.0
                        && !(left < 5.0 && bottom < 5.0))
                        .then_some(((left, bottom, right, top), width * height))
                })
                .min_by(|left, right| left.1.total_cmp(&right.1))
                .map(|(region, _)| region);

            enclosing_panel.unwrap_or((
                grid_left - DENSE_CHART_LABEL_PAD,
                grid_bottom - DENSE_CHART_LABEL_PAD,
                grid_right + DENSE_CHART_LABEL_PAD,
                grid_top + DENSE_CHART_LABEL_PAD,
            ))
        })
        .collect();
    crate::sort::stable(&mut regions, &mut |left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    regions.dedup_by(|left, right| {
        (left.0 - right.0).abs() <= EXTENT_TOLERANCE
            && (left.1 - right.1).abs() <= EXTENT_TOLERANCE
            && (left.2 - right.2).abs() <= EXTENT_TOLERANCE
            && (left.3 - right.3).abs() <= EXTENT_TOLERANCE
    });
    regions
}

/// Detect only tables whose cell grid is backed by explicit vector geometry.
///
/// Region-level TSR callers need physical cell boundaries for crop bboxes, so
/// text-anchor columns inferred from sparse rules are deliberately excluded.
pub(crate) fn detect_vector_grid_tables_from_lines(
    items: &[TextItem],
    lines: &[PdfLine],
    page: u32,
) -> Vec<Table> {
    detect_tables_from_lines_inner(items, lines, page, false, false)
}

fn detect_tables_from_lines_inner(
    items: &[TextItem],
    lines: &[PdfLine],
    page: u32,
    allow_text_anchors: bool,
    allow_alternatives: bool,
) -> Vec<Table> {
    // Filter lines for this page
    let page_lines: Vec<&PdfLine> = lines.iter().filter(|l| l.page == page).collect();
    if page_lines.is_empty() {
        return Vec::new();
    }

    // Classify lines as horizontal or vertical (within 2° of axis)
    let mut horizontals: Vec<(f32, f32, f32)> = Vec::new(); // (y, x_min, x_max)
    let mut verticals: Vec<(f32, f32, f32)> = Vec::new(); // (x, y_min, y_max)

    let angle_tolerance = 2.0_f32.to_radians().tan(); // ~0.035

    for line in &page_lines {
        let dx = (line.x2 - line.x1).abs();
        let dy = (line.y2 - line.y1).abs();
        let length = (dx * dx + dy * dy).sqrt();

        // Skip very short lines (decorations, tick marks)
        if length < 20.0 {
            continue;
        }

        if dx > 0.01 && dy / dx <= angle_tolerance {
            // Horizontal line
            let y = (line.y1 + line.y2) / 2.0;
            let x_min = line.x1.min(line.x2);
            let x_max = line.x1.max(line.x2);
            horizontals.push((y, x_min, x_max));
        } else if dy > 0.01 && dx / dy <= angle_tolerance {
            // Vertical line
            let x = (line.x1 + line.x2) / 2.0;
            let y_min = line.y1.min(line.y2);
            let y_max = line.y1.max(line.y2);
            verticals.push((x, y_min, y_max));
        }
        // Diagonal lines are ignored
    }

    if horizontals.len() < 2 {
        return Vec::new();
    }
    // markitai: a header boxed by two rules of the same segments names its
    // columns outright; such a table owns its band, and the page's other
    // rules are read without it (no booktabs reading of the same band, which
    // takes each wrapped line of a cell for a row).
    if allow_alternatives && verticals.len() < 2 {
        let segmented = build_segmented_header_tables(items, &horizontals, page);
        if !segmented.is_empty() {
            let remaining_lines: Vec<PdfLine> = lines
                .iter()
                .filter(|line| {
                    let (y0, y1) = (line.y1.min(line.y2), line.y1.max(line.y2));
                    let (x0, x1) = (line.x1.min(line.x2), line.x1.max(line.x2));
                    !segmented.iter().any(|(_, (left, bottom, right, top))| {
                        x1 >= left - RULE_JOIN_GAP
                            && x0 <= right + RULE_JOIN_GAP
                            && y1 >= bottom - RULE_Y_TOLERANCE
                            && y0 <= top + RULE_Y_TOLERANCE
                    })
                })
                .cloned()
                .collect();
            let rest = detect_tables_from_lines_inner(
                items,
                &remaining_lines,
                page,
                allow_text_anchors,
                allow_alternatives,
            );
            let tables = segmented.into_iter().map(|(table, _)| table).collect();
            return combine_non_overlapping_tables(tables, rest);
        }
    }
    let mut alternatives = Vec::new();
    let mut independent_segment_tables = Vec::new();
    if allow_alternatives {
        if let Some(table) = build_dense_row_anchor_table(items, &horizontals, &verticals, page) {
            alternatives.push(table);
        }
        alternatives.extend(build_open_edge_grid_tables(
            items,
            &horizontals,
            &verticals,
            page,
        ));
        if verticals.len() < 2 {
            independent_segment_tables =
                build_independent_segment_grid_tables(items, &horizontals, page);
            alternatives.extend(independent_segment_tables.iter().cloned());
        }
    }
    // Booktabs and response-form tables commonly draw horizontal rules only.
    // Their rules describe table bands, not row/cell boundaries, so infer
    // columns from the first text row and rows from text baselines before the
    // legacy endpoint-grid path has a chance to collapse adjacent tables.
    if allow_text_anchors {
        let text_anchor_tables =
            detect_text_anchor_rule_tables(items, &horizontals, &verticals, lines, page);
        if !text_anchor_tables.is_empty() {
            // Sparse-rule and physical-grid tables can coexist on one page.
            // Remove only the graphics belonging to the accepted sparse
            // regions, then let the geometry-only path recover independent
            // tables without allowing an overlapping lower-quality grid to
            // replace the anchor-derived result.
            let remaining_lines: Vec<PdfLine> = lines
                .iter()
                .filter(|line| {
                    !text_anchor_tables
                        .iter()
                        .any(|table| line_overlaps_text_anchor_band(line, table))
                })
                .cloned()
                .collect();
            let anchor_tables: Vec<Table> = text_anchor_tables
                .into_iter()
                .map(|candidate| candidate.table)
                .collect();
            // Re-evaluate geometry and dense/open-edge alternatives on the
            // remaining page, but do not recurse into sparse text anchors.
            // Keep a geometry-only result as a fallback: an inferred header
            // can otherwise reach into an adjacent accepted anchor band and
            // replace a valid physical grid with an overlapping hypothesis.
            let vector_tables =
                detect_tables_from_lines_inner(items, &remaining_lines, page, false, false);
            let mut inferred_tables =
                detect_tables_from_lines_inner(items, &remaining_lines, page, false, true);
            inferred_tables.retain(|table| {
                !anchor_tables
                    .iter()
                    .any(|anchor| tables_share_items(table, anchor))
            });
            let remaining_tables = combine_non_overlapping_tables(inferred_tables, vector_tables);
            alternatives
                .retain(|alternative| !overlaps_multiple_tables(alternative, &anchor_tables));
            // A page-wide alternative that consumes two already-independent
            // sparse tables is a synthetic merge, not a stronger hypothesis.
            // Alternatives may still replace one overlapping anchor or add an
            // independent table elsewhere on the page.
            let mut competing_tables = anchor_tables;
            competing_tables.extend(alternatives);
            let selected_tables = select_non_overlapping_hypotheses(competing_tables);
            return combine_non_overlapping_tables(selected_tables, remaining_tables);
        }
    }
    if horizontals.len() < 3 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // If no/very-few vertical lines are drawn, try to derive column edges
    // from the x-endpoints of the horizontal-rule segments. Catalog and
    // archival-finding-aid layouts commonly draw each row's horizontal
    // rule as N segments (one per cell), with no vertical dividers at
    // all — the segment break points encode the column boundaries.
    let implicit_col_edges: Option<Vec<f32>> = if verticals.len() < 2 {
        derive_columns_from_horizontal_segments(&horizontals)
    } else {
        None
    };
    if verticals.len() < 2 && implicit_col_edges.is_none() {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }
    let cols_from_segments = implicit_col_edges.is_some();

    log::debug!(
        "detect_lines p{}: {} horiz, {} vert lines (of {} total on page){}",
        page,
        horizontals.len(),
        verticals.len(),
        page_lines.len(),
        if cols_from_segments {
            " — columns from horizontal segments"
        } else {
            ""
        }
    );

    // Snap Y-values of horizontal lines → row edges
    let h_ys: Vec<f32> = horizontals.iter().map(|(y, _, _)| *y).collect();
    let mut row_edges = snap_edges(&h_ys, 3.0);
    // markitai: a rule above or below every drawn column border (another
    // table's header rule under a ruled grid) bounds no row of this grid:
    // the band it would add has no column separators, and the text in it
    // belongs to what follows.
    if !cols_from_segments && !verticals.is_empty() {
        let reach_low = verticals
            .iter()
            .map(|(_, y_min, _)| *y_min)
            .fold(f32::MAX, f32::min);
        let reach_high = verticals
            .iter()
            .map(|(_, _, y_max)| *y_max)
            .fold(f32::MIN, f32::max);
        let within: Vec<f32> = row_edges
            .iter()
            .copied()
            .filter(|y| *y >= reach_low - 3.0 && *y <= reach_high + 3.0)
            .collect();
        if within.len() >= 3 && within.len() < row_edges.len() {
            log::debug!(
                "detect_lines p{}: {} row edges beyond the column borders' reach dropped",
                page,
                row_edges.len() - within.len()
            );
            row_edges = within;
        }
    }

    // Column edges from drawn verticals when present, else from the
    // horizontal-segment endpoints derived above.
    let col_edges = if let Some(c) = implicit_col_edges {
        c
    } else {
        let v_xs: Vec<f32> = verticals.iter().map(|(x, _, _)| *x).collect();
        snap_edges(&v_xs, 3.0)
    };

    log::debug!(
        "detect_lines p{}: {} row edges, {} col edges after snap",
        page,
        row_edges.len(),
        col_edges.len()
    );

    // Require at least 2 columns (3 col edges) and 2 rows (3 row edges).
    // A single column of horizontal lines is just separator rules, not a table.
    if row_edges.len() < 3 || col_edges.len() < 3 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // Cap grid size: >20 columns is almost certainly a diagram, not a table
    if col_edges.len() > 21 || row_edges.len() > 80 {
        log::debug!(
            "detect_lines p{}: rejected — too many edges ({}x{})",
            page,
            row_edges.len(),
            col_edges.len()
        );
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    let table_x_min = col_edges.first().copied().unwrap_or(0.0);
    let table_x_max = col_edges.last().copied().unwrap_or(0.0);
    let table_width = table_x_max - table_x_min;
    if table_width < 50.0 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    let table_y_min = row_edges.first().copied().unwrap_or(0.0);
    let table_y_max = row_edges.last().copied().unwrap_or(0.0);
    let table_height = (table_y_max - table_y_min).abs();
    if table_height < 20.0 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // Reject page-spanning frames: a decorative outer border has just 4
    // edges (top/bottom/left/right). Real full-page tables — common in
    // governmental ledgers, financial reports, etc. — span the same A4 /
    // Letter dimensions but have many internal row/column rules. Only
    // reject when the line set looks like a bare frame, not a grid.
    // Standard pages are ~595×842 (A4) or ~612×792 (Letter).
    if table_width > 500.0 && table_height > 700.0 && horizontals.len() <= 4 && verticals.len() <= 4
    {
        log::debug!(
            "detect_lines p{}: rejected — page-spanning frame ({:.0}×{:.0}, {} h + {} v)",
            page,
            table_width,
            table_height,
            horizontals.len(),
            verticals.len()
        );
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // Validate horizontal lines: at least 3 should span a meaningful width.
    // Full-width spanning (>50%) is ideal, but tables with partial horizontal
    // rules (column-level separators) are also valid if there are enough.
    let spanning_h = horizontals
        .iter()
        .filter(|(_, x_min, x_max)| (x_max - x_min) > table_width * 0.5)
        .count();
    let partial_h = horizontals
        .iter()
        .filter(|(_, x_min, x_max)| (x_max - x_min) > table_width * 0.15)
        .count();
    if spanning_h < 3 && partial_h < 6 {
        log::debug!(
            "detect_lines p{}: rejected — {} spanning + {} partial H lines",
            page,
            spanning_h,
            partial_h
        );
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // Validate vertical lines: at least 2 should span a meaningful height.
    // Full spanning (>30%) is ideal, but accept many shorter lines (>10%)
    // for tables with partial column separators. Skipped entirely when
    // columns came from horizontal-segment endpoints — there are no
    // vertical lines to validate against, and the segment-endpoint
    // consistency check in `derive_columns_from_horizontal_segments`
    // is the equivalent guard.
    let spanning_v = if cols_from_segments {
        0
    } else {
        let s = verticals
            .iter()
            .filter(|(_, y_min, y_max)| (y_max - y_min) > table_height * 0.3)
            .count();
        let p = verticals
            .iter()
            .filter(|(_, y_min, y_max)| (y_max - y_min) > table_height * 0.10)
            .count();
        if s < 2 && p < 4 {
            log::debug!(
                "detect_lines p{}: rejected — {} spanning + {} partial V lines",
                page,
                s,
                p
            );
            return select_table_hypothesis(Vec::new(), alternatives, page);
        }
        s
    };

    // Row edges need to be in descending order (top of page = higher Y first)
    let mut row_edges_desc = row_edges;
    crate::sort::f32_descending(&mut row_edges_desc);

    log::debug!(
        "detect_lines p{}: {} row_edges, {} col_edges, table=({:.0},{:.0})-({:.0},{:.0}), spanning_h={}, spanning_v={}",
        page, row_edges_desc.len(), col_edges.len(),
        table_x_min, table_y_min, table_x_max, table_y_max,
        spanning_h, spanning_v
    );

    // Assign items to grid
    let (cells, item_indices) = assign_items_to_grid(items, &col_edges, &row_edges_desc, page);

    // Require at least 2 non-empty rows
    let non_empty_rows = cells
        .iter()
        .filter(|row| row.iter().any(|cell| !cell.is_empty()))
        .count();
    if non_empty_rows < 2 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // Content density: at least 15% of cells should have content
    let num_cols_grid = cells.first().map_or(0, |r| r.len());
    let total_cells = cells.len() * num_cols_grid;
    if total_cells > 0 {
        let filled_cells = cells
            .iter()
            .flat_map(|row| row.iter())
            .filter(|cell| !cell.is_empty())
            .count();
        let density = filled_cells as f32 / total_cells as f32;
        if density < 0.15 {
            return select_table_hypothesis(Vec::new(), alternatives, page);
        }
    }

    // Require that at least 2 distinct columns have content.
    // Charts/diagrams have text concentrated on axes (1 column);
    // real tables spread data across multiple columns.
    let cols_with_content = (0..num_cols_grid)
        .filter(|&c| {
            cells
                .iter()
                .any(|row| row.get(c).is_some_and(|cell| !cell.is_empty()))
        })
        .count();
    if cols_with_content < 2 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    // The grid must capture a meaningful portion of the page's text items.
    // Chart/graph grids on textbook pages capture scattered labels but miss
    // the bulk of the page content (explanatory text, problem statements).
    let page_item_count = items.iter().filter(|item| item.page == page).count();
    if page_item_count > 0 {
        let capture_ratio = item_indices.len() as f32 / page_item_count as f32;
        // If the grid captures less than 20% of items, it's not a real table
        if capture_ratio < 0.20 {
            return select_table_hypothesis(Vec::new(), alternatives, page);
        }
    }

    // Reject grids with very uniform row spacing — likely chart gridlines.
    // Real tables have variable row heights; chart Y-axes have equal spacing.
    if row_edges_desc.len() >= 5 {
        let spacings: Vec<f32> = row_edges_desc
            .windows(2)
            .map(|w| (w[0] - w[1]).abs())
            .collect();
        let mean_spacing = spacings.iter().sum::<f32>() / spacings.len() as f32;
        if mean_spacing > 0.1 {
            let variance = spacings
                .iter()
                .map(|s| (s - mean_spacing).powi(2))
                .sum::<f32>()
                / spacings.len() as f32;
            let cv = variance.sqrt() / mean_spacing;
            // CV < 0.02 means nearly identical spacing — likely chart grid.
            // Spreadsheet-exported tables often have uniform rows (CV 0.03-0.05),
            // so we use a tighter threshold to avoid false negatives.
            if cv < 0.02 {
                return select_table_hypothesis(Vec::new(), alternatives, page);
            }
        }
    }

    let num_cols = col_edges.len() - 1;
    let num_rows = row_edges_desc.len() - 1;

    if num_rows < 2 || num_cols < 2 {
        return select_table_hypothesis(Vec::new(), alternatives, page);
    }

    log::debug!(
        "detect_lines p{}: ACCEPTED {}x{} grid, {} items captured of {} on page, non_empty_rows={}, cols_with_content={}",
        page, num_rows, num_cols, item_indices.len(), page_item_count, non_empty_rows, cols_with_content
    );

    let legacy_table = Table::new(
        col_edges,
        row_edges_desc[..num_rows].to_vec(),
        cells,
        item_indices,
    );
    let legacy_tables = if overlaps_multiple_tables(&legacy_table, &independent_segment_tables) {
        log::debug!(
            "detect_lines p{}: rejected page-wide grid spanning multiple independent segment grids",
            page
        );
        Vec::new()
    } else {
        vec![legacy_table]
    };

    select_table_hypothesis(legacy_tables, alternatives, page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ItemType;

    fn make_item(text: &str, x: f32, y: f32, page: u32) -> TextItem {
        TextItem {
            text: text.into(),
            x,
            y,
            width: 30.0,
            height: 10.0,
            font: "F1".into(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: 10.0,
            page,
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

    fn make_hline(y: f32, x1: f32, x2: f32, page: u32) -> PdfLine {
        PdfLine {
            x1,
            y1: y,
            x2,
            y2: y,
            page,
        }
    }

    fn make_vline(x: f32, y1: f32, y2: f32, page: u32) -> PdfLine {
        PdfLine {
            x1: x,
            y1,
            x2: x,
            y2,
            page,
        }
    }

    /// markitai: a ruled grid followed on its page by a table with only a
    /// header rule (wider than the grid) stays a grid of its own rows: the
    /// later table's header is not appended to it as a row.
    #[test]
    fn a_rule_below_the_column_borders_adds_no_row_to_a_grid() {
        let columns = [208.0, 251.7, 277.0, 302.4, 327.7, 353.0, 387.3];
        let mut lines: Vec<PdfLine> = columns
            .iter()
            .map(|&x| make_vline(x, 667.9, 745.9, 1))
            .collect();
        lines.extend(
            // A taller header row: evenly spaced rules read as a chart.
            [667.9, 685.9, 703.9, 721.9, 745.9]
                .iter()
                .map(|&y| make_hline(y, 208.0, 387.3, 1)),
        );
        // The next table's header rule, below the grid and wider than it.
        lines.push(make_hline(601.9, 176.4, 418.9, 1));
        let mut items = Vec::new();
        for (y, row) in [
            (729.9, ["Region", "Q1", "Q2", "Q3", "Q4", "Total"]),
            (708.9, ["North", "1", "2", "3", "4", "10"]),
            (690.9, ["South", "1", "2", "3", "4", "10"]),
            (672.9, ["East", "1", "2", "3", "4", "10"]),
        ] {
            for (x, text) in [214.0, 257.7, 283.0, 308.4, 333.7, 359.0].iter().zip(row) {
                let mut item = make_item(text, *x, y, 1);
                item.width = 12.0;
                items.push(item);
            }
        }
        for (x, text) in [
            (182.4, "Item"),
            (258.3, "Owner"),
            (299.7, "Due date"),
            (362.9, "Status"),
        ] {
            items.push(make_item(text, x, 606.9, 1));
        }
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 4);
        assert_eq!(tables[0].cells[3][0], "East");
        assert!(
            !tables[0]
                .cells
                .iter()
                .flatten()
                .any(|cell| cell.contains("Owner")),
            "{:?}",
            tables[0].cells
        );
    }

    #[test]
    fn dense_vector_grid_expands_to_enclosing_chart_panel() {
        let mut lines: Vec<PdfLine> = (0..30)
            .map(|column| make_vline(100.0 + column as f32 * 8.0, 400.0, 550.0, 1))
            .collect();
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 100.0, 332.0, 1)));
        let rects = vec![PdfRect {
            x: 80.0,
            y: 350.0,
            width: 280.0,
            height: 240.0,
            page: 1,
        }];

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &rects, 1),
            vec![(80.0, 350.0, 360.0, 590.0)]
        );
    }

    #[test]
    fn frameless_dense_vector_grid_includes_label_padding() {
        let mut lines: Vec<PdfLine> = (0..30)
            .map(|column| make_vline(100.0 + column as f32 * 8.0, 400.0, 550.0, 1))
            .collect();
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 100.0, 332.0, 1)));

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &[], 1),
            vec![(80.0, 380.0, 352.0, 570.0)]
        );
    }

    #[test]
    fn multiple_dense_vector_panels_are_retained() {
        let mut lines = Vec::new();
        for panel_left in [60.0, 380.0] {
            lines.extend(
                (0..30).map(|column| make_vline(panel_left + column as f32 * 8.0, 400.0, 550.0, 1)),
            );
            lines.extend((0..6).map(|row| {
                make_hline(400.0 + row as f32 * 30.0, panel_left, panel_left + 232.0, 1)
            }));
        }

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &[], 1),
            vec![(40.0, 380.0, 312.0, 570.0), (360.0, 380.0, 632.0, 570.0),]
        );
    }

    #[test]
    fn multiple_dense_vector_panels_use_shared_enclosing_panel() {
        let mut lines = Vec::new();
        for panel_left in [60.0, 380.0] {
            lines.extend(
                (0..30).map(|column| make_vline(panel_left + column as f32 * 8.0, 400.0, 550.0, 1)),
            );
            lines.extend((0..6).map(|row| {
                make_hline(400.0 + row as f32 * 30.0, panel_left, panel_left + 232.0, 1)
            }));
        }
        let rects = vec![PdfRect {
            x: 40.0,
            y: 350.0,
            width: 592.0,
            height: 240.0,
            page: 1,
        }];

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &rects, 1),
            vec![(40.0, 350.0, 632.0, 590.0)]
        );
    }

    #[test]
    fn shared_rules_do_not_join_dense_chart_to_adjacent_table() {
        let mut lines: Vec<PdfLine> = (0..30)
            .map(|column| make_vline(60.0 + column as f32 * 8.0, 400.0, 550.0, 1))
            .collect();

        lines.extend(
            [330.0, 390.0, 450.0, 510.0, 570.0, 630.0]
                .into_iter()
                .map(|x| make_vline(x, 400.0, 550.0, 1)),
        );
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 60.0, 630.0, 1)));

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &[], 1),
            vec![(40.0, 380.0, 312.0, 570.0)]
        );
    }

    #[test]
    fn uneven_dense_spacing_keeps_the_complete_chart_region() {
        let mut xs: Vec<f32> = (0..15).map(|column| 60.0 + column as f32 * 8.0).collect();
        xs.extend((0..15).map(|column| 212.0 + column as f32 * 8.0));
        let mut lines: Vec<PdfLine> = xs.iter().map(|&x| make_vline(x, 400.0, 550.0, 1)).collect();
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 60.0, 324.0, 1)));

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &[], 1),
            vec![(40.0, 380.0, 344.0, 570.0)]
        );
    }

    #[test]
    fn subthreshold_dense_run_does_not_absorb_adjacent_sparse_grid() {
        let mut xs: Vec<f32> = (0..21).map(|column| 60.0 + column as f32 * 8.0).collect();
        xs.extend((0..6).map(|column| 248.0 + column as f32 * 18.0));
        let mut lines: Vec<PdfLine> = xs.iter().map(|&x| make_vline(x, 400.0, 550.0, 1)).collect();
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 60.0, 338.0, 1)));

        assert!(detect_dense_line_chart_regions(&lines, &[], 1).is_empty());
    }

    #[test]
    fn broad_frame_does_not_merge_distant_dense_grids() {
        let mut lines = Vec::new();
        for panel_left in [60.0, 700.0] {
            lines.extend(
                (0..30).map(|column| make_vline(panel_left + column as f32 * 8.0, 400.0, 550.0, 1)),
            );
            lines.extend((0..6).map(|row| {
                make_hline(400.0 + row as f32 * 30.0, panel_left, panel_left + 232.0, 1)
            }));
        }
        let rects = vec![PdfRect {
            x: 40.0,
            y: 350.0,
            width: 912.0,
            height: 240.0,
            page: 1,
        }];

        assert_eq!(
            detect_dense_line_chart_regions(&lines, &rects, 1),
            vec![(40.0, 380.0, 312.0, 570.0), (680.0, 380.0, 952.0, 570.0)]
        );
    }

    #[test]
    fn supported_width_vector_table_is_not_a_dense_chart() {
        let mut lines: Vec<PdfLine> = (0..26)
            .map(|column| make_vline(100.0 + column as f32 * 10.0, 400.0, 550.0, 1))
            .collect();
        lines.extend((0..6).map(|row| make_hline(400.0 + row as f32 * 30.0, 100.0, 350.0, 1)));

        assert!(detect_dense_line_chart_regions(&lines, &[], 1).is_empty());
    }

    #[test]
    fn test_basic_grid_detection() {
        // 3x2 grid with horizontal lines at y=500, 480, 460 and vertical at x=100, 200, 300
        let lines = vec![
            make_hline(500.0, 100.0, 300.0, 1),
            make_hline(480.0, 100.0, 300.0, 1),
            make_hline(460.0, 100.0, 300.0, 1),
            make_vline(100.0, 460.0, 500.0, 1),
            make_vline(200.0, 460.0, 500.0, 1),
            make_vline(300.0, 460.0, 500.0, 1),
        ];

        let items = vec![
            make_item("Col A", 110.0, 490.0, 1),
            make_item("Col B", 210.0, 490.0, 1),
            make_item("val 1", 110.0, 470.0, 1),
            make_item("val 2", 210.0, 470.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 2); // 2 data rows
        assert_eq!(tables[0].cells[0].len(), 2); // 2 columns
    }

    #[test]
    fn test_short_lines_ignored() {
        // Lines shorter than 20pt should be ignored
        let lines = vec![
            make_hline(500.0, 100.0, 110.0, 1), // 10pt - too short
            make_hline(480.0, 100.0, 115.0, 1), // 15pt - too short
            make_hline(460.0, 100.0, 112.0, 1), // 12pt - too short
        ];

        let items = vec![make_item("text", 105.0, 490.0, 1)];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_wrong_page_ignored() {
        let lines = vec![
            make_hline(500.0, 100.0, 300.0, 2),
            make_hline(480.0, 100.0, 300.0, 2),
            make_hline(460.0, 100.0, 300.0, 2),
            make_vline(100.0, 460.0, 500.0, 2),
            make_vline(200.0, 460.0, 500.0, 2),
            make_vline(300.0, 460.0, 500.0, 2),
        ];

        let items = vec![make_item("text", 110.0, 490.0, 1)];

        // Request page 1, but lines are on page 2
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_empty_grid_rejected() {
        // Grid with no text items inside
        let lines = vec![
            make_hline(500.0, 100.0, 300.0, 1),
            make_hline(480.0, 100.0, 300.0, 1),
            make_hline(460.0, 100.0, 300.0, 1),
            make_vline(100.0, 460.0, 500.0, 1),
            make_vline(200.0, 460.0, 500.0, 1),
            make_vline(300.0, 460.0, 500.0, 1),
        ];

        let items: Vec<TextItem> = Vec::new();

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_horizontal_rules_not_table() {
        // Only horizontal lines with no verticals — separator rules, not a table
        let lines = vec![
            make_hline(500.0, 100.0, 500.0, 1),
            make_hline(480.0, 100.0, 500.0, 1),
            make_hline(460.0, 100.0, 500.0, 1),
            make_hline(440.0, 100.0, 500.0, 1),
        ];

        let items = vec![
            make_item("text1", 110.0, 490.0, 1),
            make_item("text2", 110.0, 470.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_two_rule_response_form_uses_header_anchors() {
        let lines = vec![
            make_hline(500.0, 80.0, 300.0, 1),
            make_hline(400.0, 80.0, 300.0, 1),
        ];
        let mut items = vec![
            make_item("Prompt", 100.0, 485.0, 1),
            make_item("Response", 200.0, 485.0, 1),
        ];
        for (index, y) in [470.0, 455.0, 440.0, 425.0, 410.0].into_iter().enumerate() {
            items.push(make_item(&format!("item {index}"), 100.0, y, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 6);
        assert_eq!(tables[0].cells[0], vec!["Prompt", "Response"]);
        assert!(tables[0].cells[1..].iter().all(|row| row[1].is_empty()));
    }

    #[test]
    fn test_booktabs_table_uses_text_anchors_for_columns() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(440.0, 80.0, 420.0, 1),
        ];
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 3);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
        assert_eq!(tables[0].cells[2], vec!["Beta", "89.7", "9"]);
    }

    #[test]
    fn test_long_booktabs_table_uses_short_cell_evidence() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(280.0, 80.0, 420.0, 1),
        ];
        let mut items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
        ];
        for index in 0..10 {
            let y = 465.0 - index as f32 * 16.0;
            items.push(make_item(&format!("M{index}"), 100.0, y, 1));
            items.push(make_item(&format!("{}%", 90 + index), 220.0, y, 1));
            items.push(make_item(&format!("{}ms", 5 + index), 340.0, y, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 11);
        assert_eq!(tables[0].cells[10], vec!["M9", "99%", "14ms"]);
    }

    #[test]
    fn test_booktabs_table_with_outer_borders_uses_text_anchors() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(440.0, 80.0, 420.0, 1),
            make_vline(80.0, 440.0, 500.0, 1),
            make_vline(420.0, 440.0, 500.0, 1),
        ];
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
    }

    #[test]
    fn test_booktabs_table_ignores_unrelated_vertical_strokes() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(440.0, 80.0, 420.0, 1),
            make_vline(30.0, 80.0, 140.0, 1),
            make_vline(550.0, 700.0, 780.0, 1),
        ];
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
    }

    #[test]
    fn test_booktabs_table_ignores_short_interior_vertical_mark() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(440.0, 80.0, 420.0, 1),
            make_vline(80.0, 440.0, 500.0, 1),
            make_vline(420.0, 440.0, 500.0, 1),
            make_vline(220.0, 455.0, 480.0, 1),
        ];
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
    }

    #[test]
    fn test_many_short_vertical_marks_reject_text_anchor_candidate() {
        let horizontals = vec![
            (500.0, 80.0, 420.0),
            (480.0, 80.0, 420.0),
            (440.0, 80.0, 420.0),
        ];
        let verticals: Vec<VerticalRule> = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
            .into_iter()
            .map(|x| (x, 455.0, 480.0))
            .collect();
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        assert!(
            detect_text_anchor_rule_tables(&items, &horizontals, &verticals, &[], 1).is_empty()
        );
    }

    #[test]
    fn test_dense_line_art_rejects_text_anchor_candidate() {
        let horizontals = vec![
            (500.0, 80.0, 420.0),
            (480.0, 80.0, 420.0),
            (440.0, 80.0, 420.0),
        ];
        let path_lines: Vec<PdfLine> = (0..200)
            .map(|index| PdfLine {
                x1: 90.0 + index as f32,
                y1: 445.0,
                x2: 100.0 + index as f32,
                y2: 495.0,
                page: 1,
            })
            .collect();
        let items = vec![
            make_item("Model", 100.0, 490.0, 1),
            make_item("Accuracy", 220.0, 490.0, 1),
            make_item("Latency", 340.0, 490.0, 1),
            make_item("Alpha", 100.0, 465.0, 1),
            make_item("91.2", 220.0, 465.0, 1),
            make_item("12", 340.0, 465.0, 1),
            make_item("Beta", 100.0, 450.0, 1),
            make_item("89.7", 220.0, 450.0, 1),
            make_item("9", 340.0, 450.0, 1),
        ];

        assert!(
            detect_text_anchor_rule_tables(&items, &horizontals, &[], &path_lines, 1).is_empty()
        );
    }

    #[test]
    fn test_sparse_rule_and_vector_grid_tables_coexist() {
        let lines = vec![
            make_hline(700.0, 60.0, 360.0, 1),
            make_hline(680.0, 60.0, 360.0, 1),
            make_hline(640.0, 60.0, 360.0, 1),
            make_hline(500.0, 400.0, 600.0, 1),
            make_hline(480.0, 400.0, 600.0, 1),
            make_hline(460.0, 400.0, 600.0, 1),
            make_vline(400.0, 460.0, 500.0, 1),
            make_vline(500.0, 460.0, 500.0, 1),
            make_vline(600.0, 460.0, 500.0, 1),
        ];
        let items = vec![
            make_item("Model", 80.0, 690.0, 1),
            make_item("Accuracy", 180.0, 690.0, 1),
            make_item("Latency", 280.0, 690.0, 1),
            make_item("Alpha", 80.0, 665.0, 1),
            make_item("91.2", 180.0, 665.0, 1),
            make_item("12", 280.0, 665.0, 1),
            make_item("Beta", 80.0, 650.0, 1),
            make_item("89.7", 180.0, 650.0, 1),
            make_item("9", 280.0, 650.0, 1),
            make_item("Grid A", 410.0, 490.0, 1),
            make_item("Grid B", 510.0, 490.0, 1),
            make_item("one", 410.0, 470.0, 1),
            make_item("two", 510.0, 470.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
        assert_eq!(tables[1].cells[0], vec!["Grid A", "Grid B"]);
        assert_eq!(tables[1].cells[1], vec!["one", "two"]);
    }

    #[test]
    fn test_captionless_stacked_booktabs_tables_split_at_empty_rule_gap() {
        let lines = vec![
            make_hline(700.0, 60.0, 360.0, 1),
            make_hline(680.0, 60.0, 360.0, 1),
            make_hline(640.0, 60.0, 360.0, 1),
            make_hline(500.0, 60.0, 360.0, 1),
            make_hline(480.0, 60.0, 360.0, 1),
            make_hline(440.0, 60.0, 360.0, 1),
        ];
        let items = vec![
            make_item("Model", 80.0, 690.0, 1),
            make_item("Accuracy", 180.0, 690.0, 1),
            make_item("Latency", 280.0, 690.0, 1),
            make_item("Alpha", 80.0, 665.0, 1),
            make_item("91.2", 180.0, 665.0, 1),
            make_item("12", 280.0, 665.0, 1),
            make_item("Beta", 80.0, 650.0, 1),
            make_item("89.7", 180.0, 650.0, 1),
            make_item("9", 280.0, 650.0, 1),
            make_item("Region", 80.0, 490.0, 1),
            make_item("Revenue", 180.0, 490.0, 1),
            make_item("Growth", 280.0, 490.0, 1),
            make_item("North", 80.0, 465.0, 1),
            make_item("120", 180.0, 465.0, 1),
            make_item("8%", 280.0, 465.0, 1),
            make_item("South", 80.0, 450.0, 1),
            make_item("105", 180.0, 450.0, 1),
            make_item("6%", 280.0, 450.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
        assert_eq!(tables[1].cells[0], vec!["Region", "Revenue", "Growth"]);
    }

    #[test]
    fn test_sparse_rule_mask_stops_at_rule_band_before_vector_table() {
        let lines = vec![
            make_hline(700.0, 60.0, 360.0, 1),
            make_hline(680.0, 60.0, 360.0, 1),
            make_hline(640.0, 60.0, 360.0, 1),
            // The vector table starts only 10pt below the sparse table's
            // bottom rule. Baseline-derived 20pt padding used to consume its
            // top edge and verticals.
            make_hline(630.0, 60.0, 260.0, 1),
            make_hline(610.0, 60.0, 260.0, 1),
            make_hline(590.0, 60.0, 260.0, 1),
            make_vline(60.0, 590.0, 630.0, 1),
            make_vline(160.0, 590.0, 630.0, 1),
            make_vline(260.0, 590.0, 630.0, 1),
        ];
        let items = vec![
            make_item("Model", 80.0, 690.0, 1),
            make_item("Accuracy", 180.0, 690.0, 1),
            make_item("Latency", 280.0, 690.0, 1),
            make_item("Alpha", 80.0, 665.0, 1),
            make_item("91.2", 180.0, 665.0, 1),
            make_item("12", 280.0, 665.0, 1),
            make_item("Beta", 80.0, 650.0, 1),
            make_item("89.7", 180.0, 650.0, 1),
            make_item("9", 280.0, 650.0, 1),
            make_item("Grid A", 70.0, 620.0, 1),
            make_item("Grid B", 170.0, 620.0, 1),
            make_item("one", 70.0, 600.0, 1),
            make_item("two", 170.0, 600.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
        assert_eq!(tables[1].cells[0], vec!["Grid A", "Grid B"]);
    }

    #[test]
    fn test_numeric_data_row_is_not_used_as_booktabs_header() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(440.0, 80.0, 420.0, 1),
        ];
        let items = vec![
            make_item("Multifamily", 100.0, 490.0, 1),
            make_item("0.187", 200.0, 490.0, 1),
            make_item("0.771", 280.0, 490.0, 1),
            make_item("0.068", 360.0, 490.0, 1),
            make_item("Industrial", 100.0, 460.0, 1),
            make_item("-0.221", 200.0, 460.0, 1),
            make_item("0.748", 280.0, 460.0, 1),
            make_item("-0.307", 360.0, 460.0, 1),
        ];

        assert!(detect_tables_from_lines(&items, &lines, 1).is_empty());
    }

    #[test]
    fn test_header_missing_stub_column_defers_to_legacy_detector() {
        let lines = vec![
            make_hline(500.0, 60.0, 500.0, 1),
            make_hline(480.0, 60.0, 500.0, 1),
            make_hline(440.0, 60.0, 500.0, 1),
        ];
        let items = vec![
            make_item("Year 0", 140.0, 490.0, 1),
            make_item("Year 1", 220.0, 490.0, 1),
            make_item("Year 2", 300.0, 490.0, 1),
            make_item("Year 3", 380.0, 490.0, 1),
            make_item("NOI", 80.0, 460.0, 1),
            make_item("100", 140.0, 460.0, 1),
            make_item("103", 220.0, 460.0, 1),
            make_item("106", 300.0, 460.0, 1),
            make_item("109", 380.0, 460.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_dense_row_rules_defer_to_other_table_detectors() {
        let lines = [500.0, 480.0, 455.0, 435.0, 410.0]
            .into_iter()
            .map(|y| make_hline(y, 60.0, 500.0, 1))
            .collect::<Vec<_>>();
        let mut items = Vec::new();
        for (row, y) in [490.0, 470.0, 445.0, 422.0].into_iter().enumerate() {
            items.push(make_item(&format!("label {row}"), 80.0, y, 1));
            items.push(make_item(&format!("value {row}"), 240.0, y, 1));
            items.push(make_item(&format!("note {row}"), 400.0, y, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_sparse_rules_do_not_turn_two_column_prose_into_table() {
        let lines = vec![
            make_hline(500.0, 60.0, 540.0, 1),
            make_hline(350.0, 60.0, 540.0, 1),
            make_hline(200.0, 60.0, 540.0, 1),
        ];
        let mut items = Vec::new();
        for (index, y) in (0..12).map(|index| (index, 485.0 - index as f32 * 20.0)) {
            items.push(make_item(
                &format!("left paragraph line {index}"),
                80.0,
                y,
                1,
            ));
            items.push(make_item(
                &format!("right paragraph line {index}"),
                310.0,
                y,
                1,
            ));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_sparse_rules_do_not_wrap_narrow_text_region() {
        let lines = vec![
            make_hline(500.0, 60.0, 540.0, 1),
            make_hline(350.0, 60.0, 540.0, 1),
            make_hline(200.0, 60.0, 540.0, 1),
        ];
        let mut items = Vec::new();
        for (index, y) in (0..12).map(|index| (index, 485.0 - index as f32 * 20.0)) {
            items.push(make_item(
                &format!("left narrative line {index}"),
                80.0,
                y,
                1,
            ));
            items.push(make_item(
                &format!("middle narrative line {index}"),
                240.0,
                y,
                1,
            ));
            items.push(make_item(
                &format!("right narrative line {index}"),
                400.0,
                y,
                1,
            ));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_stacked_machine_tokens_form_single_value_cell() {
        let lines = vec![
            make_hline(500.0, 80.0, 420.0, 1),
            make_hline(480.0, 80.0, 420.0, 1),
            make_hline(400.0, 80.0, 420.0, 1),
        ];
        let items = vec![
            make_item("Filtered Task Name", 100.0, 490.0, 1),
            make_item("task_228", 100.0, 470.0, 1),
            make_item("arc:1.0.0", 100.0, 455.0, 1),
            make_item("task_229", 100.0, 440.0, 1),
            make_item("gsm8k:1.0.0", 100.0, 425.0, 1),
            make_item("drop:2.0.0", 100.0, 410.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 1);
        assert_eq!(tables[0].cells[0][0], "Filtered Task Name");
        assert_eq!(
            tables[0].cells[0][1],
            "task_228 arc:1.0.0 task_229 gsm8k:1.0.0 drop:2.0.0"
        );
    }

    #[test]
    fn test_horizontal_segments_only_implicit_columns_accepted() {
        // Catalog/finding-aid pattern: each row's horizontal rule is
        // drawn as 3 segments at consistent x-endpoints (50, 127, 485,
        // 562), with no vertical lines anywhere. The segment break
        // points must be inferred as column edges.
        let mut lines = Vec::new();
        // Slightly uneven row spacing so the chart-gridline rejector
        // (CV < 0.02) doesn't fire.
        let row_ys = [80.0_f32, 145.0, 215.0, 280.0, 350.0, 415.0, 485.0];
        for &y in &row_ys {
            lines.push(make_hline(y, 50.0, 127.0, 1));
            lines.push(make_hline(y, 127.0, 485.0, 1));
            lines.push(make_hline(y, 485.0, 562.0, 1));
        }
        // Populate every cell so capture / density checks pass.
        let mut items = Vec::new();
        for w in row_ys.windows(2) {
            let row_y = (w[0] + w[1]) / 2.0;
            items.push(make_item("id", 80.0, row_y, 1));
            items.push(make_item("description here", 200.0, row_y, 1));
            items.push(make_item("date", 510.0, row_y, 1));
        }
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(
            tables.len(),
            1,
            "horizontal-segment-only grid should be accepted"
        );
        let t = &tables[0];
        assert!(
            t.cells.len() >= 4,
            "expected ≥4 rows, got {}",
            t.cells.len()
        );
        assert_eq!(t.cells[0].len(), 3, "expected 3 columns");
    }

    #[test]
    fn test_stacked_horizontal_segment_grids_are_scoped_independently() {
        let table_specs = [
            (
                [700.0, 675.0, 570.0],
                [60.0, 145.0, 250.0, 360.0],
                [687.0, 660.0, 640.0, 620.0, 600.0, 580.0],
                "upper",
            ),
            (
                [450.0, 425.0, 315.0],
                [80.0, 190.0, 320.0, 500.0],
                [437.0, 410.0, 390.0, 370.0, 350.0, 325.0],
                "lower",
            ),
        ];
        let mut lines = Vec::new();
        let mut items = Vec::new();
        for (row_edges, col_edges, text_rows, label) in table_specs {
            for y in row_edges {
                for pair in col_edges.windows(2) {
                    lines.push(make_hline(y, pair[0], pair[1], 1));
                }
            }
            for (row, y) in text_rows.into_iter().enumerate() {
                for (column, x_pair) in col_edges.windows(2).enumerate() {
                    let x = (x_pair[0] + x_pair[1]) / 2.0;
                    items.push(make_item(&format!("{label}-{row}-{column}"), x, y, 1));
                }
            }
        }
        // A scoped table must compete against text in its own rule band, not
        // unrelated prose elsewhere on a dense page.
        for index in 0..160 {
            items.push(make_item(
                &format!("outside prose {index}"),
                550.0,
                790.0 - index as f32 * 4.0,
                1,
            ));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells.len(), 6);
        assert_eq!(tables[0].cells[0].len(), 3);
        assert_eq!(tables[0].cells[0][0], "upper-0-0");
        assert_eq!(tables[1].cells.len(), 6);
        assert_eq!(tables[1].cells[0].len(), 3);
        assert_eq!(tables[1].cells[0][0], "lower-0-0");
    }

    #[test]
    fn test_one_segment_grid_plus_decorative_rules_does_not_enable_split_recovery() {
        let row_edges = [700.0, 665.0, 615.0, 570.0];
        let col_edges = [60.0, 145.0, 250.0, 360.0];
        let mut horizontals = Vec::new();
        for y in row_edges {
            for pair in col_edges.windows(2) {
                horizontals.push((y, pair[0], pair[1]));
            }
        }
        horizontals.extend([
            (450.0, 40.0, 220.0),
            (410.0, 55.0, 260.0),
            (365.0, 75.0, 300.0),
        ]);
        let mut items = Vec::new();
        for (row, y_pair) in row_edges.windows(2).enumerate() {
            let y = (y_pair[0] + y_pair[1]) / 2.0;
            for (column, x_pair) in col_edges.windows(2).enumerate() {
                let x = (x_pair[0] + x_pair[1]) / 2.0;
                items.push(make_item(&format!("cell-{row}-{column}"), x, y, 1));
            }
        }

        assert!(build_independent_segment_grid_tables(&items, &horizontals, 1).is_empty());
    }

    #[test]
    fn test_side_by_side_segment_grids_do_not_enable_stacked_recovery() {
        let row_edges = [700.0, 665.0, 615.0, 570.0];
        let table_columns = [[60.0, 110.0, 160.0], [180.0, 230.0, 280.0]];
        let mut horizontals = Vec::new();
        let mut items = Vec::new();
        for col_edges in table_columns {
            for &y in &row_edges {
                for pair in col_edges.windows(2) {
                    horizontals.push((y, pair[0], pair[1]));
                }
            }
            for (row, y_pair) in row_edges.windows(2).enumerate() {
                let y = (y_pair[0] + y_pair[1]) / 2.0;
                for (column, x_pair) in col_edges.windows(2).enumerate() {
                    let x = (x_pair[0] + x_pair[1]) / 2.0;
                    items.push(make_item(&format!("cell-{row}-{column}"), x, y, 1));
                }
            }
        }
        for index in 0..60 {
            items.push(make_item(
                &format!("outside prose {index}"),
                350.0,
                790.0 - index as f32 * 4.0,
                1,
            ));
        }

        assert!(build_independent_segment_grid_tables(&items, &horizontals, 1).is_empty());
    }

    #[test]
    fn test_single_column_continuations_do_not_refine_physical_rows() {
        let columns = vec![60.0, 160.0, 260.0, 360.0];
        let rules = vec![
            (500.0, 60.0, 360.0),
            (475.0, 60.0, 360.0),
            (350.0, 60.0, 360.0),
        ];
        let mut items = vec![
            make_item("Description", 80.0, 487.0, 1),
            make_item("Amount", 180.0, 487.0, 1),
            make_item("Status", 280.0, 487.0, 1),
        ];
        for (index, y) in [460.0, 440.0, 420.0, 400.0, 380.0].into_iter().enumerate() {
            items.push(make_item(&format!("wrapped line {index}"), 80.0, y, 1));
        }
        let physical = Table::new(
            columns,
            vec![500.0, 475.0],
            vec![
                vec!["Description".into(), "Amount".into(), "Status".into()],
                vec!["wrapped body".into(), String::new(), String::new()],
            ],
            (0..items.len()).collect(),
        );

        assert!(refine_segment_grid_text_rows(&items, &rules, 1, &physical).is_none());
    }

    #[test]
    fn text_row_refinement_skips_items_outside_column_bands() {
        let columns = vec![60.0, 160.0, 260.0];
        let rules = vec![(500.0, 60.0, 260.0), (400.0, 60.0, 260.0)];
        let mut items = vec![make_item("margin note", 30.0, 480.0, 1)];
        for (row, y) in [480.0, 460.0, 440.0].into_iter().enumerate() {
            items.push(make_item(&format!("label-{row}"), 80.0, y, 1));
            items.push(make_item(&format!("value-{row}"), 180.0, y, 1));
        }
        let physical = Table::new(
            columns,
            vec![500.0],
            vec![vec!["label".into(), "value".into()]],
            Vec::new(),
        );

        let refined = refine_segment_grid_text_rows(&items, &rules, 1, &physical)
            .expect("an out-of-band item must not abort otherwise valid refinement");
        assert_eq!(refined.cells.len(), 3);
        assert_eq!(refined.cells[0], ["label-0", "value-0"]);
        assert!(!refined.item_indices.contains(&0));
    }

    #[test]
    fn text_row_refinement_joins_rtl_fragments_in_reading_order() {
        let columns = vec![60.0, 160.0, 260.0];
        let rules = vec![(500.0, 60.0, 260.0), (400.0, 60.0, 260.0)];
        let mut items = Vec::new();
        for y in [480.0, 460.0, 440.0] {
            items.push(make_item("שתיים", 80.0, y, 1));
            items.push(make_item("אחד", 120.0, y, 1));
            items.push(make_item("1", 180.0, y, 1));
        }
        let physical = Table::new(
            columns,
            vec![500.0],
            vec![vec!["header".into(), "value".into()]],
            Vec::new(),
        );

        let refined = refine_segment_grid_text_rows(&items, &rules, 1, &physical)
            .expect("repeated RTL rows should refine");
        assert_eq!(refined.cells[0][0], "אחד שתיים");
    }

    #[test]
    fn test_horizontal_segments_with_inconsistent_endpoints_rejected() {
        // Decorative rules of varying widths shouldn't be detected as a
        // table — each line has its own x-endpoints, no consistent
        // column boundary survives the 50%-of-rows threshold.
        let lines = vec![
            make_hline(100.0, 50.0, 150.0, 1),
            make_hline(200.0, 50.0, 220.0, 1),
            make_hline(300.0, 50.0, 310.0, 1),
            make_hline(400.0, 50.0, 470.0, 1),
        ];
        let items = vec![
            make_item("decorative", 100.0, 150.0, 1),
            make_item("text", 100.0, 250.0, 1),
        ];
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(
            tables.is_empty(),
            "varying-width decorative rules should not be detected"
        );
    }

    #[test]
    fn test_page_spanning_bare_frame_rejected() {
        // Just an outer A4-sized rectangle: 2 horizontals + 2 verticals.
        // No internal structure → decorative border, not a table.
        let lines = vec![
            make_hline(20.0, 20.0, 575.0, 1),  // top
            make_hline(820.0, 20.0, 575.0, 1), // bottom
            make_vline(20.0, 20.0, 820.0, 1),  // left
            make_vline(575.0, 20.0, 820.0, 1), // right
        ];
        let items = vec![
            make_item("title", 100.0, 100.0, 1),
            make_item("body", 100.0, 200.0, 1),
        ];
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(
            tables.is_empty(),
            "Page-sized 4-edge frame should be rejected as decoration"
        );
    }

    #[test]
    fn test_page_spanning_grid_with_internal_lines_accepted() {
        // Full-page table (governmental-ledger pattern): A4-sized grid
        // that previously hit the "page-spanning frame" early reject
        // before downstream validation could even look at it.
        // Verticals span the full table height so we isolate the
        // frame-vs-grid decision under test.
        let mut lines = Vec::new();
        // 13 horizontal rules: header + 12 row separators
        let h_ys = [
            22.5, 37.9, 95.5, 144.5, 184.9, 233.9, 291.7, 340.7, 415.8, 499.6, 574.7, 623.7, 698.8,
        ];
        for &y in &h_ys {
            lines.push(make_hline(y, 22.6, 566.6, 1));
        }
        // 7 column dividers spanning full table height.
        let v_xs = [22.6, 66.3, 116.3, 186.6, 263.1, 493.5, 566.5];
        for &x in &v_xs {
            lines.push(make_vline(x, 22.5, 698.8, 1));
        }
        // Populate every cell so the capture-ratio + density checks pass.
        let mut items = Vec::new();
        for r in 0..(h_ys.len() - 1) {
            let row_y = (h_ys[r] + h_ys[r + 1]) / 2.0;
            for c in 0..(v_xs.len() - 1) {
                let col_x = (v_xs[c] + v_xs[c + 1]) / 2.0;
                items.push(make_item("x", col_x, row_y, 1));
            }
        }
        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(
            tables.len(),
            1,
            "Full-page table with internal grid should be accepted"
        );
        let t = &tables[0];
        assert!(
            t.cells.len() >= 6,
            "expected ≥6 rows, got {}",
            t.cells.len()
        );
        assert!(
            t.cells[0].len() >= 3,
            "expected ≥3 columns, got {}",
            t.cells[0].len()
        );
    }

    #[test]
    fn test_dense_row_hypothesis_beats_partial_segment_grid() {
        let lines = vec![
            make_hline(520.0, 80.0, 520.0, 1),
            make_hline(490.0, 160.0, 310.0, 1),
            make_hline(490.0, 320.0, 520.0, 1),
            make_hline(475.0, 80.0, 150.0, 1),
            make_hline(475.0, 160.0, 310.0, 1),
            make_hline(475.0, 320.0, 520.0, 1),
            make_hline(420.0, 80.0, 520.0, 1),
        ];
        let xs = [90.0, 160.0, 225.0, 290.0, 355.0, 420.0, 485.0];
        let mut items = vec![
            make_item("Training Datasets", 290.0, 510.0, 1),
            make_item("Properties", xs[0], 500.0, 1),
            make_item("Instruction", xs[2], 500.0, 1),
            make_item("Alignment", xs[5], 500.0, 1),
        ];
        for (column, x) in xs.into_iter().enumerate() {
            items.push(make_item(&format!("dataset {column}"), x, 485.0, 1));
            items.push(make_item(&format!("{}K", column + 1), x, 460.0, 1));
            items.push(make_item(&format!("{}00", column + 1), x, 440.0, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 5);
        assert_eq!(tables[0].cells[0].len(), 7);
        assert_eq!(tables[0].cells[3][0], "1K");
        assert_eq!(tables[0].cells[3][6], "7K");
    }

    #[test]
    fn test_dense_row_hypothesis_requires_numeric_body_evidence() {
        let lines = vec![
            make_hline(520.0, 80.0, 520.0, 1),
            make_hline(490.0, 80.0, 520.0, 1),
            make_hline(460.0, 80.0, 520.0, 1),
            make_hline(420.0, 80.0, 520.0, 1),
        ];
        let mut items = Vec::new();
        for (row, y) in [505.0, 475.0, 440.0].into_iter().enumerate() {
            for (column, x) in [90.0, 200.0, 310.0, 420.0].into_iter().enumerate() {
                let label = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"][row + column];
                items.push(make_item(label, x, y, 1));
            }
        }

        assert!(build_dense_row_anchor_table(
            &items,
            &lines
                .iter()
                .map(|line| (line.y1, line.x1, line.x2))
                .collect::<Vec<_>>(),
            &[],
            1
        )
        .is_none());
    }

    #[test]
    fn test_dense_row_hypothesis_does_not_join_stacked_charts() {
        let mut lines = Vec::new();
        for y in [700.0, 680.0, 660.0, 640.0, 500.0, 480.0, 460.0, 440.0] {
            lines.push(make_hline(y, 80.0, 520.0, 1));
        }
        let mut items = Vec::new();
        for (row, y) in [690.0, 670.0, 650.0, 490.0, 470.0, 450.0]
            .into_iter()
            .enumerate()
        {
            for (column, x) in [90.0, 200.0, 310.0, 420.0].into_iter().enumerate() {
                items.push(make_item(&format!("{}", row * 10 + column), x, y, 1));
            }
        }

        assert!(build_dense_row_anchor_table(
            &items,
            &lines
                .iter()
                .map(|line| (line.y1, line.x1, line.x2))
                .collect::<Vec<_>>(),
            &[],
            1
        )
        .is_none());
    }

    #[test]
    fn test_dense_row_hypothesis_rejects_uniform_chart_run() {
        let lines: Vec<PdfLine> = [520.0, 500.0, 480.0, 460.0, 440.0]
            .into_iter()
            .map(|y| make_hline(y, 80.0, 520.0, 1))
            .collect();
        let mut items = Vec::new();
        for (row, y) in [510.0, 490.0, 470.0, 450.0].into_iter().enumerate() {
            for (column, x) in [90.0, 200.0, 310.0, 420.0].into_iter().enumerate() {
                items.push(make_item(&format!("{}", row * 10 + column), x, y, 1));
            }
        }

        assert!(build_dense_row_anchor_table(
            &items,
            &lines
                .iter()
                .map(|line| (line.y1, line.x1, line.x2))
                .collect::<Vec<_>>(),
            &[],
            1
        )
        .is_none());
    }

    #[test]
    fn test_fragmented_row_counts_distinct_anchor_columns() {
        let items = vec![
            make_item("left", 100.0, 500.0, 1),
            make_item("fragment", 133.0, 500.0, 1),
            make_item("right", 300.0, 500.0, 1),
            make_item("tail", 333.0, 500.0, 1),
        ];
        let row: Vec<(usize, &TextItem)> = items.iter().enumerate().collect();

        assert_eq!(logical_row_anchors(&row), vec![100.0, 300.0]);
        assert_eq!(
            matched_anchor_column_count(&row, &[100.0, 200.0, 300.0, 400.0]),
            2
        );
    }

    #[test]
    fn test_dense_row_hypothesis_ignores_verticals_outside_its_band() {
        let lines = vec![
            make_hline(520.0, 80.0, 520.0, 1),
            make_hline(490.0, 160.0, 310.0, 1),
            make_hline(490.0, 320.0, 520.0, 1),
            make_hline(475.0, 80.0, 150.0, 1),
            make_hline(475.0, 160.0, 310.0, 1),
            make_hline(475.0, 320.0, 520.0, 1),
            make_hline(420.0, 80.0, 520.0, 1),
            make_vline(30.0, 600.0, 680.0, 1),
            make_vline(580.0, 250.0, 330.0, 1),
        ];
        let xs = [90.0, 160.0, 225.0, 290.0, 355.0, 420.0, 485.0];
        let mut items = vec![
            make_item("Training Datasets", 290.0, 510.0, 1),
            make_item("Properties", xs[0], 500.0, 1),
            make_item("Instruction", xs[2], 500.0, 1),
            make_item("Alignment", xs[5], 500.0, 1),
        ];
        for (column, x) in xs.into_iter().enumerate() {
            items.push(make_item(&format!("dataset {column}"), x, 485.0, 1));
            items.push(make_item(&format!("{}K", column + 1), x, 460.0, 1));
            items.push(make_item(&format!("{}00", column + 1), x, 440.0, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0].len(), 7);
    }

    #[test]
    fn test_sparse_table_does_not_hide_remaining_dense_hypothesis() {
        let lines = vec![
            make_hline(700.0, 60.0, 360.0, 1),
            make_hline(680.0, 60.0, 360.0, 1),
            make_hline(640.0, 60.0, 360.0, 1),
            make_hline(520.0, 80.0, 520.0, 1),
            make_hline(490.0, 160.0, 310.0, 1),
            make_hline(490.0, 320.0, 520.0, 1),
            make_hline(475.0, 80.0, 150.0, 1),
            make_hline(475.0, 160.0, 310.0, 1),
            make_hline(475.0, 320.0, 520.0, 1),
            make_hline(420.0, 80.0, 520.0, 1),
        ];
        let mut items = vec![
            make_item("Model", 80.0, 690.0, 1),
            make_item("Accuracy", 180.0, 690.0, 1),
            make_item("Latency", 280.0, 690.0, 1),
            make_item("Alpha", 80.0, 665.0, 1),
            make_item("91.2", 180.0, 665.0, 1),
            make_item("12", 280.0, 665.0, 1),
            make_item("Beta", 80.0, 650.0, 1),
            make_item("89.7", 180.0, 650.0, 1),
            make_item("9", 280.0, 650.0, 1),
            make_item("Training Datasets", 290.0, 510.0, 1),
            make_item("Properties", 90.0, 500.0, 1),
            make_item("Instruction", 225.0, 500.0, 1),
            make_item("Alignment", 420.0, 500.0, 1),
        ];
        let xs = [90.0, 160.0, 225.0, 290.0, 355.0, 420.0, 485.0];
        for (column, x) in xs.into_iter().enumerate() {
            items.push(make_item(&format!("dataset {column}"), x, 485.0, 1));
            items.push(make_item(&format!("{}K", column + 1), x, 460.0, 1));
            items.push(make_item(&format!("{}00", column + 1), x, 440.0, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells[0], vec!["Model", "Accuracy", "Latency"]);
        assert_eq!(tables[1].cells[0].len(), 7);
    }

    #[test]
    fn test_three_column_open_edge_preempts_text_anchor_and_keeps_first_header() {
        let lines = vec![
            make_hline(360.0, 30.0, 930.0, 1),
            make_hline(275.0, 30.0, 930.0, 1),
            make_hline(170.0, 30.0, 930.0, 1),
            make_vline(330.0, 168.0, 362.0, 1),
            make_vline(630.0, 168.0, 362.0, 1),
        ];
        let items = vec![
            make_item("Category", 60.0, 375.0, 1),
            make_item("Metric", 360.0, 375.0, 1),
            make_item("Value", 660.0, 375.0, 1),
            make_item("Pack", 60.0, 320.0, 1),
            make_item("OCR body", 360.0, 320.0, 1),
            make_item("42", 660.0, 320.0, 1),
            make_item("Application", 60.0, 220.0, 1),
            make_item("Search", 360.0, 220.0, 1),
            make_item("84", 660.0, 220.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 3);
        assert_eq!(tables[0].cells[0], vec!["Category", "Metric", "Value"]);
        assert_eq!(tables[0].cells[1], vec!["Pack", "OCR body", "42"]);
    }

    #[test]
    fn test_two_column_open_edge_uses_single_interior_divider() {
        let lines = vec![
            make_hline(360.0, 30.0, 630.0, 1),
            make_hline(275.0, 30.0, 630.0, 1),
            make_hline(170.0, 30.0, 630.0, 1),
            make_vline(330.0, 168.0, 362.0, 1),
        ];
        let items = vec![
            make_item("Category", 60.0, 375.0, 1),
            make_item("Value", 360.0, 375.0, 1),
            make_item("Pack", 60.0, 320.0, 1),
            make_item("42", 360.0, 320.0, 1),
            make_item("Application", 60.0, 220.0, 1),
            make_item("84", 360.0, 220.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0], vec!["Category", "Value"]);
        assert_eq!(tables[0].cells[1], vec!["Pack", "42"]);
    }

    #[test]
    fn test_multiple_open_edge_bands_on_one_page_are_preserved() {
        let lines = vec![
            make_hline(700.0, 30.0, 630.0, 1),
            make_hline(615.0, 30.0, 630.0, 1),
            make_hline(510.0, 30.0, 630.0, 1),
            make_vline(330.0, 508.0, 702.0, 1),
            make_hline(360.0, 80.0, 780.0, 1),
            make_hline(275.0, 80.0, 780.0, 1),
            make_hline(170.0, 80.0, 780.0, 1),
            make_vline(430.0, 168.0, 362.0, 1),
        ];
        let items = vec![
            make_item("Category", 60.0, 715.0, 1),
            make_item("Value", 360.0, 715.0, 1),
            make_item("Pack", 60.0, 660.0, 1),
            make_item("42", 360.0, 660.0, 1),
            make_item("Application", 60.0, 560.0, 1),
            make_item("84", 360.0, 560.0, 1),
            make_item("Region", 110.0, 375.0, 1),
            make_item("Count", 460.0, 375.0, 1),
            make_item("North", 110.0, 320.0, 1),
            make_item("12", 460.0, 320.0, 1),
            make_item("South", 110.0, 220.0, 1),
            make_item("18", 460.0, 220.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].cells[0], vec!["Category", "Value"]);
        assert_eq!(tables[1].cells[0], vec!["Region", "Count"]);
    }

    #[test]
    fn test_open_edge_grid_merges_multi_line_headers_by_column() {
        let lines = vec![
            make_hline(360.0, 30.0, 930.0, 1),
            make_hline(275.0, 30.0, 930.0, 1),
            make_hline(170.0, 30.0, 930.0, 1),
            make_vline(330.0, 168.0, 362.0, 1),
            make_vline(630.0, 168.0, 362.0, 1),
        ];
        let items = vec![
            make_item("Content", 60.0, 390.0, 1),
            make_item("Quality", 360.0, 390.0, 1),
            make_item("Result", 660.0, 390.0, 1),
            make_item("Category", 60.0, 375.0, 1),
            make_item("Metric", 360.0, 375.0, 1),
            make_item("Value", 660.0, 375.0, 1),
            make_item("Pack", 60.0, 320.0, 1),
            make_item("OCR body", 360.0, 320.0, 1),
            make_item("42", 660.0, 320.0, 1),
            make_item("Application", 60.0, 220.0, 1),
            make_item("Search", 360.0, 220.0, 1),
            make_item("84", 660.0, 220.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(
            tables[0].cells[0],
            vec!["Content Category", "Quality Metric", "Result Value"]
        );
        assert_eq!(tables[0].item_indices.len(), items.len());
    }

    #[test]
    fn test_populated_open_edge_header_requires_unambiguous_rule_band() {
        let horizontals = vec![
            (360.0, 30.0, 930.0),
            (275.0, 30.0, 930.0),
            (170.0, 30.0, 930.0),
            (250.0, 200.0, 700.0),
        ];
        let verticals = vec![(330.0, 168.0, 362.0), (630.0, 168.0, 362.0)];
        let items = vec![
            make_item("Category", 60.0, 375.0, 1),
            make_item("Metric", 360.0, 375.0, 1),
            make_item("Value", 660.0, 375.0, 1),
            make_item("Pack", 60.0, 320.0, 1),
            make_item("OCR body", 360.0, 320.0, 1),
            make_item("42", 660.0, 320.0, 1),
            make_item("Application", 60.0, 220.0, 1),
            make_item("Search", 360.0, 220.0, 1),
            make_item("84", 660.0, 220.0, 1),
        ];

        assert!(build_open_edge_grid_tables(&items, &horizontals, &verticals, 1).is_empty());
    }

    #[test]
    fn test_table_evidence_score_saturates_for_sparse_candidates() {
        let table = Table::new(
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![4.0, 3.0, 2.0, 1.0],
            vec![vec![String::new(); 4]; 4],
            Vec::new(),
        );

        assert_eq!(table_evidence_score(&table), 0);
    }

    #[test]
    fn test_page_wide_alternative_cannot_merge_independent_anchor_tables() {
        let make_table = |indices: Vec<usize>| {
            Table::new(
                vec![0.0, 100.0, 200.0],
                vec![200.0, 100.0],
                vec![vec!["a".into(), "b".into()]],
                indices,
            )
        };
        let anchors = vec![make_table(vec![0, 1]), make_table(vec![2, 3])];

        assert!(overlaps_multiple_tables(
            &make_table(vec![0, 1, 2, 3]),
            &anchors
        ));
        assert!(!overlaps_multiple_tables(&make_table(vec![0, 1]), &anchors));
    }

    #[test]
    fn test_open_edge_grid_adds_outer_bounds_and_header() {
        let lines = vec![
            make_hline(360.0, 30.0, 930.0, 1),
            make_hline(275.0, 30.0, 930.0, 1),
            make_hline(170.0, 30.0, 930.0, 1),
            make_vline(125.0, 168.0, 362.0, 1),
            make_vline(385.0, 168.0, 362.0, 1),
            make_vline(655.0, 168.0, 362.0, 1),
            make_vline(45.0, 425.0, 500.0, 1),
        ];
        let mut items = vec![
            make_item("OCR", 240.0, 375.0, 1),
            make_item("Recommendation", 465.0, 375.0, 1),
            make_item("Semantic search", 735.0, 375.0, 1),
        ];
        for (text, x) in [
            ("Pack", 60.0),
            ("OCR body", 145.0),
            ("Rec body", 405.0),
            ("Search body", 675.0),
        ] {
            items.push(make_item(text, x, 320.0, 1));
        }
        for (text, x) in [
            ("Application", 50.0),
            ("OCR use", 145.0),
            ("Rec use", 405.0),
            ("Search use", 675.0),
        ] {
            items.push(make_item(text, x, 220.0, 1));
        }

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells.len(), 3);
        assert_eq!(
            tables[0].cells[0],
            vec!["", "OCR", "Recommendation", "Semantic search"]
        );
        assert_eq!(tables[0].cells[1][0], "Pack");
        assert_eq!(tables[0].cells[2][3], "Search use");
    }

    #[test]
    fn test_single_column_rejected() {
        // Only 2 col edges (1 column) — not a table even with verticals
        let lines = vec![
            make_hline(500.0, 100.0, 200.0, 1),
            make_hline(480.0, 100.0, 200.0, 1),
            make_hline(460.0, 100.0, 200.0, 1),
            make_vline(100.0, 460.0, 500.0, 1),
            make_vline(200.0, 460.0, 500.0, 1),
        ];

        let items = vec![
            make_item("a", 110.0, 490.0, 1),
            make_item("b", 110.0, 470.0, 1),
        ];

        let tables = detect_tables_from_lines(&items, &lines, 1);
        assert!(
            tables.is_empty(),
            "Single-column grid should not be a table"
        );
    }

    #[test]
    fn test_booktabs_cmidrule_header_and_superscript_folding() {
        // 3-rule LaTeX booktabs table with a `\cmidrule` sub-rule inside the
        // header and raised superscript footnote markers (`SE^a`, `p-Value^b`).
        let lines = vec![
            make_hline(700.0, 50.0, 450.0, 1),  // \toprule
            make_hline(682.0, 210.0, 445.0, 1), // \cmidrule
            make_hline(660.0, 50.0, 450.0, 1),  // \midrule
            make_hline(590.0, 50.0, 450.0, 1),  // \bottomrule
        ];
        let mut sup_a = make_item("a", 232.0, 672.0, 1);
        sup_a.font_size = 6.0;
        sup_a.width = 5.0;
        sup_a.baseline_shift = 4.0;
        let mut sup_b = make_item("b", 399.0, 672.0, 1);
        sup_b.font_size = 6.0;
        sup_b.width = 5.0;
        sup_b.baseline_shift = 4.0;

        let items = vec![
            make_item("Model", 60.0, 688.0, 1),
            make_item("Test Metrics", 290.0, 688.0, 1),
            make_item("SE", 215.0, 668.0, 1),
            sup_a,
            make_item("t-ratio", 300.0, 668.0, 1),
            make_item("p-Value", 380.0, 668.0, 1),
            sup_b,
            make_item("Baseline", 60.0, 645.0, 1),
            make_item("0.18", 215.0, 645.0, 1),
            make_item("-13.7", 300.0, 645.0, 1),
            make_item("0.001", 380.0, 645.0, 1),
            make_item("Proposed", 60.0, 628.0, 1),
            make_item("0.11", 215.0, 628.0, 1),
            make_item("17.4", 300.0, 628.0, 1),
            make_item("0.000", 380.0, 628.0, 1),
            make_item("Ablation", 60.0, 611.0, 1),
            make_item("0.24", 215.0, 611.0, 1),
            make_item("8.5", 300.0, 611.0, 1),
            make_item("0.002", 380.0, 611.0, 1),
        ];

        let tables = detect_booktabs_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].cells[0].len(), 4);
        assert_eq!(tables[0].cells[1][1], "SE<sup>a</sup>");
        assert_eq!(tables[0].cells[1][3], "p-Value<sup>b</sup>");
        assert_eq!(
            tables[0].cells[2],
            vec!["Baseline", "0.18", "-13.7", "0.001"]
        );
    }

    #[test]
    fn test_booktabs_preserves_columns_across_spanning_subheading_and_equation() {
        let lines = vec![
            make_hline(700.0, 45.0, 450.0, 1),
            make_hline(680.0, 45.0, 450.0, 1),
            make_hline(560.0, 45.0, 450.0, 1),
        ];
        let mut eq = make_item("E(x) = -2.5(pH) + 0.2(t) + 41.8", 55.0, 666.0, 1);
        eq.width = 290.0;
        let mut eq_rhs = make_item("+ e", 355.0, 666.0, 1);
        eq_rhs.width = 25.0;
        let mut sub = make_item("BLOCK-RELATED", 48.0, 652.0, 1);
        sub.width = 85.0;
        let mut items = vec![
            make_item("Contrast", 48.0, 688.0, 1),
            make_item("Area", 120.0, 688.0, 1),
            make_item("SE", 260.0, 688.0, 1),
            make_item("p-Value", 360.0, 688.0, 1),
            eq,
            eq_rhs,
            sub,
        ];
        for (i, (c, a, s, p)) in [
            ("L-R", "Cuneus", "0.18", "0.001"),
            ("R-L", "Lingual", "0.23", "0.002"),
            ("L-R", "Fusiform", "0.12", "0.000"),
            ("R-L", "Calcarine", "0.15", "0.004"),
            ("L-R", "Precuneus", "0.19", "0.003"),
        ]
        .into_iter()
        .enumerate()
        {
            let y = 636.0 - i as f32 * 14.0;
            items.push(make_item(c, 48.0, y, 1));
            items.push(make_item(a, 120.0, y, 1));
            items.push(make_item(s, 260.0, y, 1));
            items.push(make_item(p, 360.0, y, 1));
        }

        let tables = detect_booktabs_tables_from_lines(&items, &lines, 1);
        assert_eq!(tables.len(), 1);
        assert_eq!(
            tables[0].cells[0],
            vec!["Contrast", "Area", "SE", "p-Value"]
        );
        assert_eq!(
            tables[0].cells.last().unwrap(),
            &vec!["L-R", "Precuneus", "0.19", "0.003"]
        );
    }

    #[test]
    fn test_booktabs_splits_roman_numeral_table_captions() {
        assert!(numbered_table_caption("TABLE I"));
        assert!(numbered_table_caption("TABLE II AVERAGE PERFORMANCE"));
        assert!(numbered_table_caption("Table 3. Continued."));
        assert!(!numbered_table_caption("Table of contents"));
    }

    #[test]
    fn test_booktabs_rejects_two_column_ruled_prose_and_vertical_grids() {
        // Two-column running prose bracketed by 3 horizontal rules must be rejected.
        let lines = vec![
            make_hline(700.0, 40.0, 540.0, 1),
            make_hline(680.0, 40.0, 540.0, 1),
            make_hline(560.0, 40.0, 540.0, 1),
        ];
        let mut items = vec![
            make_item("Introduction and background notes", 45.0, 688.0, 1),
            make_item("Related work and discussion notes", 300.0, 688.0, 1),
        ];
        let left_lines = [
            "The experimental apparatus was assembled in",
            "the laboratory during the spring season and",
            "calibrated carefully against reference gauges",
            "before any final measurements were collected",
        ];
        let right_lines = [
            "Previous investigations reported comparable",
            "trends across multiple geographic basins yet",
            "left open the question of long-term drift in",
            "the primary calibration sensors used below",
        ];
        for (i, (l, r)) in left_lines.iter().zip(right_lines.iter()).enumerate() {
            let y = 664.0 - i as f32 * 14.0;
            let mut li = make_item(l, 45.0, y, 1);
            li.width = 220.0;
            let mut ri = make_item(r, 300.0, y, 1);
            ri.width = 220.0;
            items.push(li);
            items.push(ri);
        }
        assert!(detect_booktabs_tables_from_lines(&items, &lines, 1).is_empty());

        // A table with >= 3 vertical dividers is a physical grid, not booktabs.
        let grid_lines = vec![
            make_hline(700.0, 50.0, 350.0, 1),
            make_hline(680.0, 50.0, 350.0, 1),
            make_hline(620.0, 50.0, 350.0, 1),
            make_vline(50.0, 620.0, 700.0, 1),
            make_vline(200.0, 620.0, 700.0, 1),
            make_vline(350.0, 620.0, 700.0, 1),
        ];
        let grid_items = vec![
            make_item("Reagents", 60.0, 688.0, 1),
            make_item("Equipment", 210.0, 688.0, 1),
            make_item("DNA tube", 60.0, 662.0, 1),
            make_item("Rack", 210.0, 662.0, 1),
            make_item("Buffer", 60.0, 646.0, 1),
            make_item("Pipet", 210.0, 646.0, 1),
        ];
        // Booktabs-only path defers because band_x_count == 3.
        assert!(detect_booktabs_tables_from_lines(&grid_items, &grid_lines, 1).is_empty());
        // Full line detector recovers the physical 2x2 boxed grid cleanly.
        let full = detect_tables_from_lines(&grid_items, &grid_lines, 1);
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].cells.len(), 2);
    }

    #[test]
    fn test_segmented_envelope_index_matches_naive_and_scales_subquadratically() {
        // Exact equivalence on boundary, corner, negative, and non-matching spans.
        let single_spans = vec![
            (50.0, 450.0),
            (57.9, 457.9),
            (42.0, 442.0),
            (100.0, 200.0),
            (100.0, 200.0),
            (-20.0, 120.0),
            (7.5, 107.5),
            (0.0, 100.0),
            (16.0, 116.0),
        ];
        let index = SingleSpanIndex::build(single_spans.iter().copied());
        let queries = [
            (50.0, 450.0),
            (58.0, 458.0),
            (58.01, 458.0),
            (42.0, 450.0),
            (50.0, 442.0),
            (50.0, 458.0),
            (41.9, 442.0),
            (8.0, 108.0),
            (8.01, 108.01),
            (-12.0, 128.0),
            (-11.9, 128.0),
            (200.0, 300.0),
            (f32::NAN, 100.0),
        ];
        for (q0, q1) in queries {
            let naive = single_spans.iter().any(|&(sx0, sx1)| {
                (sx0 - q0).abs() <= RULE_SPAN_TOLERANCE && (sx1 - q1).abs() <= RULE_SPAN_TOLERANCE
            });
            assert_eq!(
                index.has_match(q0, q1),
                naive,
                "mismatch for query ({q0}, {q1})"
            );
        }

        // Adversarial O(N^2) trigger: N single rules at [0, 100] + N segmented
        // pairs at [200, 245] + [255, 300] at distinct Y coordinates, plus one
        // matching segmented pair at [0, 45] + [55, 100].
        let n = 4000usize;
        let mut rules = Vec::with_capacity(n * 3 + 2);
        for i in 0..n {
            let y_single = 100_000.0 - i as f32 * 10.0;
            rules.push((y_single, 0.0, 100.0));
            let y_seg = 50_000.0 - i as f32 * 10.0;
            rules.push((y_seg, 200.0, 245.0));
            rules.push((y_seg, 255.0, 300.0));
        }
        rules.push((100.0, 0.0, 45.0));
        rules.push((100.0, 55.0, 100.0));
        let merged = logical_rules_with_segmented_envelopes(&rules);
        // The matching pair at y=100 collapses into (100.0, 0.0, 100.0); the N
        // non-matching segmented pairs stay unmerged.
        assert_eq!(merged.len(), n * 3 + 1);
        assert!(merged
            .iter()
            .any(|&(y, x0, x1)| (y - 100.0).abs() < 0.01 && x0 == 0.0 && x1 == 100.0));
        // `group_rules_by_span` also stays fast on N distinct spans.
        let distinct: Vec<HorizontalRule> = (0..n)
            .map(|i| {
                (
                    100_000.0 - i as f32 * 10.0,
                    i as f32 * 25.0,
                    i as f32 * 25.0 + 100.0,
                )
            })
            .collect();
        let grouped = group_rules_by_span(&distinct);
        assert_eq!(grouped.len(), n);
    }
}
