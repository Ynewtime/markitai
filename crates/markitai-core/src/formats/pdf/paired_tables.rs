//! Reconstruct numeric tables only with strong column and row evidence.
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
    Some(Grid {
        xs,
        ys,
        group_xs: Vec::new(),
    })
}

/// Group headings over repeated numeric columns can hide all gutters but
/// one. Recover them only if every data line corroborates the same centres
/// and every group has the same sequence of subheadings. The label column
/// can contain section dividers and names with subscripts.
pub(super) fn grouped(
    band: &super::HorizontalBand,
    items: &mut Vec<TextItem>,
) -> Option<super::Table> {
    use super::{item_runs, line_y, markdown_cell};
    if band.ys.len() < 3 || !band.verticals.is_empty() {
        return None;
    }
    let top = *band.ys.last()?;
    let bottom = band.ys[0];
    let rule = band.ys[band.ys.len() - 2];
    let inside =
        |t: &TextItem| t.x >= band.left - 1. && t.x < band.right && t.y > bottom && t.y < top;
    let mut selected = items.iter().filter(|t| inside(t)).collect::<Vec<_>>();
    if !(20..=4096).contains(&selected.len())
        || selected.iter().any(|t| {
            t.x + t.width > band.right + 2.
                || t.text.trim().is_empty()
                || t.text.contains('|')
                || !matches!(t.item_type, super::ItemType::Text)
        })
    {
        return None;
    }
    selected.sort_by(|a, b| line_y(b).total_cmp(&line_y(a)));
    let em = selected[0].font_size;
    if !(3.0..=48.).contains(&em) || top - rule < em * 2. {
        return None;
    }
    let row_at = |row: &[&TextItem]| {
        let mut runs = row.iter().map(|t| (*t).clone()).collect::<Vec<_>>();
        runs.sort_by(|a, b| a.x.total_cmp(&b.x));
        runs
    };
    let (heads, body) = selected.split_at(selected.partition_point(|t| line_y(t) >= rule));
    let mut levels = heads
        .chunk_by(|a, b| (line_y(a) - line_y(b)).abs() < em * 0.2)
        .map(row_at);
    let group = levels.next()?;
    let fixed = levels.next()?;
    let sub = levels.next()?;
    if levels.next().is_some()
        || group.len() < 2
        || fixed.is_empty()
        || sub.len() + fixed.len() > 32
        || sub.len() < group.len() * 2
        || !sub.len().is_multiple_of(group.len())
    {
        return None;
    }
    let mid = |item: &TextItem| item.x + item.width * 0.5;
    let per = sub.len() / group.len();
    let mut header = fixed
        .iter()
        .map(|t| markdown_cell(&item_runs(std::slice::from_ref(t))))
        .collect::<Vec<_>>();
    for (name, segment) in group.iter().zip(sub.chunks(per)) {
        if (mid(name) - (mid(segment.first()?) + mid(segment.last()?)) * 0.5).abs() > em * 0.6
            || !segment.iter().zip(&sub).all(|(x, y)| x.text == y.text)
        {
            return None;
        }
        for t in segment {
            header.push(format!("{} · {}", name.text.trim(), t.text.trim()));
        }
    }
    let centres = fixed.iter().chain(&sub).map(mid).collect::<Vec<_>>();
    if centres.windows(2).any(|w| w[1] - w[0] < em) {
        return None;
    }
    let mut xs = vec![
        band.left,
        fixed[1..].first().unwrap_or(&sub[0]).x - em * 0.25,
    ];
    xs.extend(centres[1..].windows(2).map(|w| (w[0] + w[1]) * 0.5));
    xs.push(band.right);
    let mut rows = vec![header.clone()];
    let mut data = 0;
    let mut divider = false;
    for mut row in body
        .chunk_by(|a, b| (line_y(a) - line_y(b)).abs() <= em * 0.22)
        .map(row_at)
    {
        if let [span] = row.as_slice()
            && (span.is_italic || span.is_bold)
            && span.x < band.left + em
            && !divider
        {
            rows.push(vec![markdown_cell(&item_runs(&row))]);
            divider = true;
            continue;
        }
        let count = row.len().checked_sub(centres.len() - 1)?;
        if !(1..=3).contains(&count)
            || row[0].x > band.left + em
            || row[..count].iter().any(|t| t.x + t.width > xs[1] + 1.)
        {
            return None;
        }
        let mut values = Vec::new();
        let y = row[0].y;
        for item in &mut row[1..count] {
            if (0.1..0.25).contains(&((y - item.y) / em))
                && item.font_size < em * 0.85
                && item.baseline_shift == 0.
            {
                item.baseline_shift = item.y - y;
            }
        }
        values.push(markdown_cell(&item_runs(&row[..count])));
        for (item, x) in row[count..].iter().zip(&centres[1..]) {
            let v = item.text.trim();
            if (mid(item) - x).abs() > em * 0.35
                || !v.bytes().any(|b| b.is_ascii_digit())
                || !v
                    .chars()
                    .all(|c| c.is_ascii_digit() || "−+-,.%".contains(c))
            {
                return None;
            }
            values.push(markdown_cell(&item_runs(std::slice::from_ref(item))));
        }
        rows.push(values);
        divider = false;
        data += 1;
    }
    if divider || data < 3 || rows.len() * centres.len() > 4096 {
        return None;
    }
    let markdown = super::pipe_table(&rows);
    items.retain(|item| !inside(item));
    Some(super::Table {
        top,
        bottom,
        markdown,
        xs,
        header,
        header_styled: true,
        first_row_height: top - rule,
    })
}

/// In a table near a margin, a reader can mistake separated runs of
/// digits for folios. Several decimal points survive on the same label.
/// Require the complete header, every row label and every decimal point
/// to agree with an independent set of centred runs. Reject partial
/// matches and conflicting digits instead of guessing missing values.
pub(in super::super) fn decimal_rows(md: &mut String, items: &[TextItem]) {
    if !md.contains("*..")
        || !md.contains("*.*")
        || md.len() > 256 * 1024
        || items.len() > 4096
        || md.contains("\x60\x60\x60")
        || md.contains("~~~")
    {
        return;
    }
    let parts: Vec<_> = md.split("\n\n").collect();
    let Some(i) = parts.iter().position(|s| s.contains("*..")) else {
        return;
    };
    if i == 0 || i + 1 >= parts.len() {
        return;
    }
    let header = parts[i - 1];
    let count = parts[i..]
        .iter()
        .take_while(|s| s.contains("*..") || s.contains("*.*"))
        .count();
    if !(2..=24).contains(&count)
        || header.len() > 512
        || header.contains(['|', '[', '*', '\n', '\x60', '<', '>'])
    {
        return;
    }
    let mut candidates = items.iter().filter(|t| {
        matches!(t.item_type, super::ItemType::Text)
            && !t.text.trim().is_empty()
            && header.starts_with(&t.text)
            && t.text.chars().any(char::is_alphabetic)
    });
    let Some(first) = candidates.next() else {
        return;
    };
    if candidates.next().is_some() || !super::valid(first) {
        return;
    }
    let em = first.font_size;
    let mut runs = items
        .iter()
        .filter(|t| {
            matches!(t.item_type, super::ItemType::Text)
                && (t.font_size - em).abs() < 0.25
                && t.y <= first.y + 0.35
                && t.y >= first.y - (count + 1) as f32 * em * 2.5
                && t.x >= first.x - 1.
                && !t.text.trim().is_empty()
        })
        .collect::<Vec<_>>();
    runs.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
    let mut baselines = runs.chunk_by(|a, b| (a.y - b.y).abs() < 0.45).map(|r| {
        let mut line = r.to_vec();
        line.sort_by(|a, b| a.x.total_cmp(&b.x));
        line
    });
    let Some(head) = baselines.next() else {
        return;
    };
    let mut names = Vec::new();
    for t in head {
        if !super::valid(t) || !t.text.chars().any(char::is_alphabetic) {
            return;
        }
        names.push(t);
        if names.len() > 17 {
            return;
        }
        if names
            .iter()
            .map(|q| q.text.trim())
            .collect::<Vec<_>>()
            .join(" ")
            == header
        {
            break;
        }
    }
    let headings = names
        .iter()
        .map(|q| q.text.trim().to_owned())
        .collect::<Vec<_>>();
    if names.len() < 3 || headings.join(" ") != header {
        return;
    }
    let mid = |t: &TextItem| t.x + t.width * 0.5;
    let mut rows = vec![headings];
    let mut last = first.y;
    for &block in &parts[i..i + count] {
        let Some(line) = baselines.next() else {
            return;
        };
        let Some(data) = line.get(..1 + 3 * (names.len() - 1)) else {
            return;
        };
        let key = data[0];
        let Some(rest) = block.strip_prefix(key.text.trim()) else {
            return;
        };
        if key.text.contains(['|', '[', '*', '\n', '\x60', '<', '>'])
            || !key.text.chars().any(char::is_alphabetic)
            || (mid(key) - mid(first)).abs() > em * 0.4
            || !(0.85..=2.5).contains(&((last - key.y) / em))
            || !data
                .iter()
                .all(|t| super::valid(t) && t.baseline_shift == 0.)
        {
            return;
        }
        last = key.y;
        let mut cells = vec![key.text.trim().to_owned()];
        let shown = rest.replace('*', "");
        if !shown.starts_with('.') {
            return;
        }
        let mut tails = shown[1..].split('.');
        for (triple, name) in data[1..].as_chunks::<3>().0.iter().zip(&names[1..]) {
            let Some(tail) = tails.next() else {
                return;
            };
            let left = triple[0];
            let right = triple[2];
            if triple[1].text != "."
                || ((left.x + right.x + right.width) * 0.5 - mid(name)).abs() > em * 0.35
                || !right.text.ends_with(tail)
                || ![left, right]
                    .iter()
                    .all(|t| t.text.bytes().all(|b| b.is_ascii_digit()))
                || triple
                    .windows(2)
                    .any(|w| (w[0].x + w[0].width - w[1].x).abs() > 0.4)
            {
                return;
            }
            cells.push(format!("{}.{}", left.text, right.text));
        }
        if tails.next().is_some() {
            return;
        }
        rows.push(cells);
    }
    let start = parts[..i - 1].iter().map(|p| p.len() + 2).sum::<usize>();
    let end = start
        + parts[i - 1..i + count]
            .iter()
            .map(|p| p.len() + 2)
            .sum::<usize>()
        - 2;
    md.replace_range(start..end, &super::pipe_table(&rows));
}
