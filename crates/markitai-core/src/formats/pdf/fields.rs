//! A compact aligned field block above the document title. The generic
//! reader sometimes makes a table only out of the final two rows.
use super::{ItemType, Line, TextItem, lines, links, markdown_cell, pipe_table, runs};
use pulldown_cmark::{Event, Options, Parser, Tag};

/// Keep the exact visible strings, including punctuation, and all existing links.
fn visible(text: &str) -> Option<(String, Vec<String>)> {
    let mut out = String::new();
    let mut urls = Vec::new();
    for event in Parser::new_ext(text, Options::ENABLE_TABLES) {
        match event {
            Event::Text(t) => out.extend(t.chars().filter(|c| !c.is_whitespace())),
            Event::Start(Tag::Link { dest_url, .. }) => urls.push(dest_url.into_string()),
            Event::Start(
                Tag::Image { .. } | Tag::CodeBlock(_) | Tag::List(_) | Tag::BlockQuote(_),
            )
            | Event::Html(_)
            | Event::InlineHtml(_)
            | Event::Code(_) => return None,
            _ => {}
        }
    }
    Some((out, urls))
}

fn cell(line: &Line, items: &[TextItem]) -> String {
    markdown_cell(&runs(&Line {
        y: line.y,
        size: line.size,
        items: items.to_vec(),
    }))
}

fn label(line: &Line, left: f32, right: f32, em: f32) -> bool {
    let [key, value, ..] = &line.items[..] else {
        return false;
    };
    key.text.trim_end().ends_with([':', '：'])
        && (key.x - left).abs() < em * 0.35
        && (value.x - right).abs() < em * 0.35
        && value.x - key.x - key.width >= em * 0.65
        && key.text.chars().count() <= 40
}

fn field_table(items: &[TextItem], title: &str) -> Option<String> {
    let mut body: Vec<TextItem> = items
        .iter()
        .filter(|it| matches!(it.item_type, ItemType::Text) && !it.text.trim().is_empty())
        .cloned()
        .collect();
    links::apply(&mut body, &links::LinkBox::collect(items));
    let rows = lines(body);
    let first = rows.first()?;
    let em = first.size;
    let left = first.items.first()?.x;
    let right = first.items.get(1)?.x;
    if !(em > 0. && right - left > em * 2.) {
        return None;
    }
    let count = rows
        .iter()
        .take(25)
        .take_while(|l| label(l, left, right, em))
        .count();
    if !(3..=24).contains(&count) {
        return None;
    }
    let mut fields = Vec::new();
    for line in &rows[..count - 1] {
        fields.push(vec![
            cell(line, &line.items[..1]),
            cell(line, &line.items[1..]),
        ]);
    }
    // Separate values on the final line can each have a line of their own
    // underneath. Match those by position, not by their ordinal in that line.
    let last = &rows[count - 1];
    let mut values = vec![cell(last, &last.items[..1])];
    let mut columns = Vec::new();
    let mut from = 1;
    for ix in 2..=last.items.len() {
        let prior = &last.items[ix - 1];
        if ix == last.items.len() || last.items[ix].x - prior.x - prior.width > em {
            values.push(cell(last, &last.items[from..ix]));
            columns.push(last.items[from].x);
            from = ix;
        }
    }
    if columns.len() > 12 {
        return None;
    }
    let mut end = count;
    let mut below = vec![String::new(); values.len()];
    let next = rows.get(end)?;
    if (next.size - em).abs() < em * 0.25 && last.y - next.y < em * 2. {
        for it in &next.items {
            let n = columns.iter().position(|x| (x - it.x).abs() < em * 0.45)? + 1;
            if !below[n].is_empty() {
                return None;
            }
            below[n] = cell(next, std::slice::from_ref(it));
        }
        end += 1;
        // One last column can wrap as a pair below a wide row.
        if let [upper, lower, ..] = &rows[end..]
            && let [a] = &upper.items[..]
            && let [b] = &lower.items[..]
            && columns.len() >= 2
            && a.x < right
            && a.x >= left - em
            && (a.x - b.x).abs() < em * 0.35
            && upper.y - lower.y < em * 2.
            && (upper.size - em).abs() < em * 0.25
            && (lower.size - em).abs() < em * 0.25
        {
            values.push(cell(upper, &upper.items));
            below.push(cell(lower, &lower.items));
            end += 2;
        }
    }
    let next = rows.get(end)?;
    if next.size < em * 1.2 || rows[end - 1].y - next.y < em * 1.6 {
        return None;
    }
    let start = visible(&cell(next, &next.items))?.0;
    if start.is_empty() || !visible(title)?.0.starts_with(&start) {
        return None;
    }
    fields.push(values);
    if end > count {
        fields.push(below);
    }
    Some(pipe_table(&fields))
}

pub(in super::super) fn restore(markdown: &mut String, items: &[TextItem]) {
    // Bound the extra work and leave ordinary prose alone.
    if items.len() > 8192
        || markdown
            .lines()
            .take(8)
            .filter(|s| s.contains([':', '：']))
            .take(3)
            .count()
            < 3
    {
        return;
    }
    let Some((offset, title)) = markdown
        .match_indices("\n\n")
        .take(26)
        .find_map(|(pos, _)| {
            let title = markdown[pos + 2..].lines().next()?;
            (pos < 8192
                && (title.starts_with("# ") || title.starts_with("**") && title.ends_with("**")))
            .then_some((pos, title))
        })
    else {
        return;
    };
    let Some(mut table) = field_table(items, title) else {
        return;
    };
    let Some((original, urls)) = visible(&markdown[..offset]) else {
        return;
    };
    let Some((replacement, links)) = visible(&table) else {
        return;
    };
    if original != replacement || !urls.iter().all(|u| links.contains(u)) {
        return;
    }
    if let Some(plain) = title.strip_prefix("**").and_then(|s| s.strip_suffix("**"))
        && !plain.contains("**")
        && !plain.is_empty()
        && !markdown.lines().any(|l| l.starts_with("# "))
    {
        table.push_str("\n\n# ");
        table.push_str(plain);
        markdown.replace_range(..offset + 2 + title.len(), &table);
    } else {
        markdown.replace_range(..offset, &table);
    }
}
