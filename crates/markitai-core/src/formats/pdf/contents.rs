//! A page-number column can look like a borderless data table. Match the
//! visible rows to bookmarks first. Never emit text from PDF metadata.
use super::{Line, Outline, heading_key, item_runs, markdown};
use std::ops::Range;

struct Row {
    page: u32,
    depth: usize,
    printed: Option<String>,
    label: String,
    link: Option<String>,
}

fn row(line: &Line, outline: &Outline) -> Option<Row> {
    let items = &line.items;
    let last = items.last()?;
    // A printed page number must be a separate column, not the last
    // word of a section title. Some publications omit page numbers.
    let printed = if items.len() > 1
        && last.text.trim().parse::<u32>().is_ok()
        && last.x - items[items.len() - 2].x - items[items.len() - 2].width > line.size * 2.
    {
        Some(last.text.trim())
    } else {
        None
    };
    if items.iter().all(|i| i.fixed_pitch == Some(true))
        || items.iter().map(|i| i.text.len()).sum::<usize>() > 2048
    {
        return None;
    }
    let title = &items[..items.len() - usize::from(printed.is_some())];
    let key = heading_key(title.iter().flat_map(|i| i.text.chars()));
    let &(page, depth) = outline.destinations.get(&key)?;
    if page == 0 || page < last.page || printed.is_some_and(|p| p.parse::<u32>().ok() != Some(page))
    {
        return None;
    }
    let mut parts = item_runs(title);
    let mut link = None;

    for run in &mut parts {
        if let Some(href) = &run.link {
            if !href.starts_with("#pdf-") {
                return None;
            }
            if run.text.chars().any(char::is_alphabetic) || link.is_none() {
                link = Some(href.to_string());
            }
        }
        run.link = None;
        if !run.style.code {
            run.text = run.text.replace(char::is_whitespace, " ");
        }
    }
    if printed.is_none() && link.is_none() {
        return None;
    }
    let label = markdown(&parts);
    if label.trim().is_empty() {
        return None;
    }
    let label = label.split_whitespace().collect::<Vec<_>>().join(" ");
    Some(Row {
        page,
        depth,
        printed: printed.map(String::from),
        label,
        link,
    })
}

/// Render a coherent run only. Both the title and any page number must
/// agree with the outline. Link rectangles for the number and title often
/// use two different names for the same destination.
pub(super) fn block(lines: &[Line], outline: &Outline) -> Option<(Range<usize>, String)> {
    if lines.len() < 3 || outline.destinations.len() < 3 {
        return None;
    }
    let mut group = Vec::<Row>::new();
    let mut end = 0;
    for (index, line) in lines.iter().enumerate() {
        let next = row(line, outline);
        if next.as_ref().is_none_or(|r| {
            group
                .last()
                .is_some_and(|p| p.page > r.page || p.printed.is_some() != r.printed.is_some())
        }) {
            if group.len() >= 3 {
                break;
            }
            group.clear();
        }
        if let Some(r) = next {
            group.push(r);
            end = index + 1;
        }
    }
    if group.len() < 3 {
        return None;
    }
    let root = group.iter().map(|r| r.depth).min()?;
    let mut md = String::new();
    let mut limit = 0;
    for entry in &group {
        if !md.is_empty() {
            md.push('\n');
        }
        let indent = (entry.depth - root).min(limit);
        limit = (indent + 1).min(5);
        md.push_str(&"  ".repeat(indent));
        md.push_str("- ");
        let text = &entry.label;
        if let Some(href) = &entry.link {
            md.push_str(&format!("[{text}]({href})"));
        } else {
            md.push_str(text);
        }
        if let Some(value) = &entry.printed {
            md.push_str(" — ");
            md.push_str(value);
        }
    }
    Some((end - group.len()..end, md))
}
