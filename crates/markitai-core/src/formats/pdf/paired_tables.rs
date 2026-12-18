//! Recover a pair of parallel tables when the ordinary reader took
//! the gutter as an empty column and flattened several rows per cell.
//! Require repeated headings and centred, fully occupied numeric columns.
//! Infer each side's extent separately: the row counts need not match.

use super::{Grid, TextItem};

type Row<'a> = Vec<&'a TextItem>;

pub(super) fn grids(items: &[TextItem]) -> Option<[Grid; 2]> {
    if !(24..=4096).contains(&items.len()) {
        return None;
    }
    let mut sorted: Vec<_> = items.iter().collect();
    sorted.sort_by(|a, b| b.y.total_cmp(&a.y));
    let rows: Vec<_> = sorted
        .chunk_by(|a, b| (a.y - b.y).abs() < 0.75)
        .map(|row| {
            let mut row = row.to_vec();
            row.sort_by(|a, b| a.x.total_cmp(&b.x));
            row
        })
        .collect();
    for (i, heading) in rows.iter().enumerate() {
        let n = heading.len();
        if !(6..=48).contains(&n) || n % 2 != 0 {
            continue;
        }
        let (left, right) = heading.split_at(n / 2);
        let em = left[0].font_size;
        let shift = right[0].x - left[0].x;
        let end = left.last()?;
        let gap = right[0].x - end.x - end.width;
        if gap < em
            || !(3.0..=72.0).contains(&em)
            || !left.iter().zip(right).all(|(a, b)| {
                a.text == b.text && (b.x - a.x - shift).abs() < 1. && (a.width - b.width).abs() < 1.
            })
        {
            continue;
        }
        let split = right[0].x - gap / 2.;
        if let Some(a) = grid(left, &rows[i + 1..], split, true, em)
            && let Some(b) = grid(right, &rows[i + 1..], split, false, em)
            && a.xs.last()? + em < b.xs[0]
        {
            return Some([a, b]);
        }
    }
    None
}

fn grid(header: &[&TextItem], rows: &[Row<'_>], split: f32, left: bool, em: f32) -> Option<Grid> {
    let mut spans = Vec::new();
    for part in header.chunk_by(|a, b| b.x - a.x - a.width < em * 0.5) {
        let last = part.last()?;
        spans.push((part[0].x, last.x + last.width));
    }
    if !(3..=12).contains(&spans.len()) {
        return None;
    }
    let anchors: Vec<_> = spans.iter().map(|(x, end)| (x + end) * 0.5).collect();
    let mut previous = header[0].y;
    let mut ys = vec![previous + em];
    for row in rows {
        let i = row.partition_point(|t| t.x < split);
        let cells = if left { &row[..i] } else { &row[i..] };
        if cells.len() != anchors.len() {
            break;
        }
        let y = cells[0].y;
        if !(em..=em * 2.).contains(&(previous - y))
            || !cells
                .iter()
                .zip(&anchors)
                .all(|(t, c)| (t.x + t.width * 0.5 - c).abs() < em * 0.25)
            || !cells[1..].iter().all(|t| {
                t.text.chars().any(|c| c.is_ascii_digit())
                    && t.text
                        .chars()
                        .all(|c| c.is_ascii_digit() || ".,−-+% ".contains(c))
            })
        {
            break;
        }
        for ((start, end), cell) in spans.iter_mut().zip(cells) {
            *start = start.min(cell.x);
            *end = end.max(cell.x + cell.width);
        }
        ys.push((previous + y + em) * 0.5);
        previous = y;
    }
    if !(4..=128).contains(&ys.len()) {
        return None;
    }
    ys.push(previous);
    ys.reverse();
    let mut xs = vec![spans[0].0];
    for columns in spans.windows(2) {
        if columns[1].0 - columns[0].1 < em * 0.4 {
            return None;
        }
        xs.push((columns[0].1 + columns[1].0) * 0.5);
    }
    xs.push(spans.last()?.1);
    Some(Grid { xs, ys })
}
