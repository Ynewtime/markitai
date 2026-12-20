//! Reinstate an annotated address on an otherwise plain fallback page.
//! An annotation alone is insufficient. It needs lettering in its rectangle
//! and an unambiguous span of the printed page in the emitted Markdown.
use super::{ItemType, LinkBox, TextItem};
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};
use std::collections::BTreeMap;
use std::ops::Range;

const MAX_PAGE: usize = 256 * 1024;
const MAX_LINKS: usize = 512;
const MATCH_BUDGET: usize = 16 * 1024 * 1024;

/// Skip extra positioned extraction on pages that have only comments,
/// form widgets or local destinations. Inspection is bounded separately
/// from the page reader's own annotation walk.
pub(in super::super::super) fn has_web_link(
    doc: &lopdf::Document,
    id: lopdf::ObjectId,
    left: &mut usize,
) -> bool {
    let Some(links) = doc
        .get_dictionary(id)
        .ok()
        .and_then(|p| p.get(b"Annots").ok())
        .and_then(|obj| super::resolve_obj(doc, obj))
        .and_then(|obj| obj.as_array().ok())
    else {
        return false;
    };
    if links.len() > MAX_LINKS || links.len() > *left {
        return false;
    }
    *left -= links.len();
    links.iter().any(|a| {
        let Some(annot) = super::resolve_obj(doc, a).and_then(|obj| obj.as_dict().ok()) else {
            return false;
        };
        if !annot
            .get(b"Subtype")
            .is_ok_and(|v| v.as_name().is_ok_and(|n| n == b"Link"))
            || annot
                .get(b"F")
                .ok()
                .and_then(|f| f.as_i64().ok())
                .is_some_and(|f| f & 35 != 0)
        {
            return false;
        }
        annot
            .get(b"A")
            .ok()
            .and_then(|a| super::resolve_obj(doc, a))
            .and_then(|a| a.as_dict().ok())
            .and_then(|a| a.get(b"URI").ok())
            .and_then(|u| super::resolve_obj(doc, u))
            .and_then(|u| u.as_str().ok())
            .is_some_and(|u| {
                u.len() <= 2048 && (u.starts_with(b"http://") || u.starts_with(b"https://"))
            })
    })
}

// Each candidate must lie within one literal part of one Markdown block.
// A URL set in typewriter text may be its own code span or block.
struct Part {
    span: Range<usize>,
    code: bool,
    compact: String,
    bytes: Vec<usize>,
}

impl Part {
    fn new(md: &str, span: Range<usize>, code: bool) -> Self {
        let mut compact = String::new();
        let mut bytes = Vec::new();
        if !code {
            for (i, c) in md[span.clone()].char_indices() {
                if !c.is_whitespace() {
                    compact.push(c);
                    bytes.extend(i..i + c.len_utf8());
                }
            }
        }
        Self {
            span,
            code,
            compact,
            bytes,
        }
    }
}

fn parts<'a>(md: &'a str, prefixes: &mut Vec<(Range<usize>, &'a str)>) -> Vec<Part> {
    let mut out = Vec::new();
    let mut skip: usize = 0;
    let mut fence = None;
    for (event, span) in Parser::new_ext(md, Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH)
        .into_offset_iter()
    {
        match event {
            Event::Start(Tag::Link { .. }) => {
                if skip == 0
                    && let Some((prefix, href)) = md[span.clone()]
                        .strip_prefix('[')
                        .and_then(|s| s.strip_suffix(')'))
                        .and_then(|s| s.split_once("]("))
                    && prefix == href
                    && prefix.starts_with("http")
                {
                    prefixes.push((span, prefix));
                }
                skip += 1;
            }
            Event::Start(Tag::Image { .. } | Tag::HtmlBlock) => skip += 1,
            Event::End(TagEnd::Link | TagEnd::Image | TagEnd::HtmlBlock) => {
                skip = skip.saturating_sub(1)
            }
            Event::Start(Tag::CodeBlock(_)) if skip == 0 => fence = Some(span),
            Event::End(TagEnd::CodeBlock) => {
                if let Some(span) = fence.take() {
                    out.push(Part::new(md, span, true));
                }
            }
            Event::Code(_) if skip == 0 => out.push(Part::new(md, span, true)),
            Event::Text(_) if skip == 0 && fence.is_none() => out.push(Part::new(md, span, false)),
            _ => {}
        }
    }
    out
}

fn compact(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

fn in_box(items: &[TextItem], link: &LinkBox) -> String {
    let mut covered: Vec<_> = items
        .iter()
        .filter(|i| {
            matches!(i.item_type, ItemType::Text)
                && !matches!(i.render_mode, Some(3 | 7))
                && i.height > 0.
                && i.width > 0.
                && link.on_line(i)
                && link.overlap(i) > 0.
        })
        .collect();
    covered.sort_by(|a, b| a.x.total_cmp(&b.x));
    let mut label = String::new();
    for item in covered {
        let xs = super::positions(item);
        for (n, c) in item.text.chars().enumerate() {
            let x = (xs[n] + xs[n + 1]) * 0.5;
            if x >= link.x0 - 0.5 && x <= link.x1 + 0.5 {
                label.push(c);
            }
        }
    }
    label.trim().to_owned()
}

fn address(url: &str) -> &str {
    let bare = url.split_once("://").map_or(url, |(_, rest)| rest);
    bare.strip_prefix("www.")
        .unwrap_or(bare)
        .trim_end_matches('/')
}

fn letter(c: char) -> bool {
    c.is_alphabetic() || c.is_ascii_digit()
}

fn superscript(c: char) -> bool {
    matches!(c, '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹')
}

type Edit = (Range<usize>, String);

/// A reader may have linked only the first half of a long URL (often
/// the host), setting the wrapped suffix as a separate monospace run.
/// Consume it only if the visible characters spell the annotated target.
fn rejoin(md: &str, prefixes: &[(Range<usize>, &str)], target: &str) -> Option<Edit> {
    let mut matched = None;
    for (span, prefix) in prefixes {
        let Some(rest) = target.strip_prefix(*prefix) else {
            continue;
        };
        if rest.len() < 3 {
            continue;
        }
        let tail = &md[span.end..];
        let first = tail.trim_start_matches([' ', '\t']);
        let first = first.strip_prefix('\u{60}').unwrap_or(first);
        let before = tail.len() - first.len();
        let mut end = span.end;
        let mut tick = tail[..before].ends_with('\u{60}');
        let mut chars = rest.chars();
        let mut want = chars.next();
        for (pos, c) in first.char_indices().take(2048) {
            if c == '\u{60}' && !tick {
                tick = true;
                continue;
            }
            if c == ' ' || c == '\t' {
                continue;
            }
            if Some(c) != want {
                break;
            }
            want = chars.next();
            if want.is_none() {
                end = span.end + before + pos + c.len_utf8();
                break;
            }
        }
        if end == span.end {
            continue;
        }
        if tick {
            if !md[end..].starts_with('\u{60}') {
                continue;
            }
            end += 1;
        }
        if md[end..].starts_with(|c| letter(c) || matches!(c, '/' | '?' | '#' | '_' | '-' | '=')) {
            continue;
        }
        if matched.is_some() {
            return None;
        }
        matched = Some((span.start..end, format!("[{target}]({target})")));
    }
    matched
}

/// A whole URL set in a typewriter face. Never break a multiline
/// listing or a fenced example with a language identifier.
fn bare_code(raw: &str) -> Option<&str> {
    let code = raw.trim();
    let bare = if let Some(rest) = code.strip_prefix("```\n") {
        rest.strip_suffix("\n```")?
    } else {
        code.strip_prefix('`')?.strip_suffix('`')?
    };
    let bare = bare.trim();
    let wrapped = bare.starts_with(superscript) && bare.lines().count() == 2;
    (!bare.contains(['\r', '`']) && (wrapped || !bare.contains('\n'))).then_some(bare)
}

fn locate(md: &str, regions: &[Part], label: &str, target: &str, count: usize) -> Vec<Edit> {
    let label = label.trim().trim_start_matches(superscript);
    if label
        .chars()
        .filter(|c| c.is_alphanumeric())
        .take(4)
        .count()
        < 4
        || label.contains(['[', ']', '\n', '\r', '\0', '\u{60}'])
    {
        return vec![];
    }
    let url = address(label).eq_ignore_ascii_case(address(target));
    let needle = compact(label);
    let mut found = Vec::new();
    for part in regions {
        let raw = &md[part.span.clone()];
        if part.code {
            if !url || found.len() > count {
                continue;
            }
            let Some(bare) = bare_code(raw) else {
                continue;
            };
            let printed = bare.trim_start_matches(superscript);
            let prefix = &bare[..bare.len() - printed.len()];
            let shown = compact(printed);
            if !(shown.starts_with("http://") || shown.starts_with("https://")) || shown != label {
                continue;
            }
            let tail = raw.trim_end().len();
            found.push((
                part.span.start..part.span.start + tail,
                format!("{prefix}[{shown}]({target})"),
            ));
            continue;
        }
        let origin = &part.compact;
        for (at, _) in origin.match_indices(&needle) {
            if found.len() > count {
                return vec![];
            }
            let mut start = part.span.start + part.bytes[at];
            let mut end = part.span.start + part.bytes[at + needle.len() - 1] + 1;
            if md[..start].ends_with(|c| letter(c) || c == '\\')
                || md[end..].starts_with(|c| letter(c) || c == '/')
                || (md[end..].starts_with('.') && md[end + 1..].starts_with(letter))
            {
                continue;
            }
            let text = &md[start..end];
            if text.contains(['[', ']', '\u{60}', '|', '<', '>']) {
                continue;
            }
            if md[..start].ends_with("<u>") && md[end..].starts_with("</u>") {
                start -= 3;
                end += 4;
            }
            let shown = if url { needle.as_str() } else { text };
            found.push((start..end, format!("[{shown}]({target})")));
        }
    }
    if found.len() == 1 || found.len() == count {
        found
    } else {
        vec![]
    }
}

pub(in super::super::super) fn restore(md: &mut String, items: &[TextItem]) {
    if md.is_empty() || md.len() > MAX_PAGE || items.len() > 16384 {
        return;
    }
    let mut links = 0;
    let mut bytes = 0usize;
    for item in items {
        if let ItemType::Link(uri) = &item.item_type {
            links += 1;
            if uri.len() > 2048 || links > MAX_LINKS {
                return;
            }
        }
        bytes = bytes.saturating_add(item.text.len());
    }
    if links == 0 || bytes.saturating_mul(links) > MATCH_BUDGET {
        return;
    }
    let mut boxes = LinkBox::collect(items);
    if boxes.is_empty() || boxes.len().saturating_mul(md.len()) > MATCH_BUDGET {
        return;
    }
    boxes.retain(|b| {
        b.target.as_deref().is_some_and(|u| {
            u.len() <= 2048
                && !u.contains(['|', '[', ']', '`'])
                && (u.starts_with("http://") || u.starts_with("https://"))
                && !md.contains(&format!("]({u})"))
                && !md.contains(&format!("<{u}>"))
        })
    });
    if boxes.is_empty() || items.len().saturating_mul(boxes.len()) > 1_000_000 {
        return;
    }
    let mut prefixes = Vec::new();
    let regions = parts(md, &mut prefixes);
    let mut groups = BTreeMap::<&str, Vec<String>>::new();
    for b in &boxes {
        let label = in_box(items, b);
        if !label.is_empty()
            && label.len() <= 2048
            && !label.contains(['\n', '\r', '\0', '<', '>', '[', ']', '`', '|'])
        {
            groups
                .entry(b.target.as_deref().unwrap())
                .or_default()
                .push(label);
        }
    }
    let mut possible = Vec::new();
    for (target, mut labels) in groups {
        // OCR-free floating annotations can have a misplaced border.
        // Permit an exact, uniquely printed URL rejoin anyway: its
        // visible host, path and query must all agree, byte for byte.
        if let Some(edit) = rejoin(md, &prefixes, target) {
            possible.push(edit);
            continue;
        }
        let mut count = 1;
        if labels.len().is_multiple_of(2) {
            let half = labels.len() / 2;
            if labels[..half] == labels[half..] {
                labels.truncate(half);
                count = 2;
            }
        }
        let full = compact(&labels.concat());
        let shown = full.trim_start_matches(superscript);
        let url = shown.contains("://")
            || address(shown).eq_ignore_ascii_case(address(target))
            || shown.starts_with("www.")
            || shown.contains('/') && shown.contains('.');
        let mut names = vec![target.to_string()];
        // The same destination may be annotated twice, on a phrase and
        // on a short address in parentheses. Match whole addresses, never
        // a fragment of a wrapped annotation in the surrounding prose.
        let mut underlined_edit: Option<Range<usize>> = None;
        if let [.., a, end] = labels.as_slice()
            && a.ends_with('/')
            && !end.contains(char::is_whitespace)
            && a.len() > 4
            && a.contains('.')
            && a.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"./-".contains(&c))
            && end.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
            && address(a).split('/').next().is_some_and(|host| {
                host.eq_ignore_ascii_case(address(target).split('/').next().unwrap_or(""))
            })
        {
            let text = format!("<u>{a}</u> <u>{end}</u>");
            if md.matches(&text).count() == 1
                && let Some(start) = md.find(&text)
                && regions.iter().any(|p| !p.code && p.span.start == start + 3)
                && regions
                    .iter()
                    .any(|p| !p.code && p.span.end + 4 == start + text.len())
            {
                let range = start..start + text.len();
                underlined_edit = Some(range.clone());
                possible.push((range, format!("[{a}{end}]({target})")));
            }
        }
        if url {
            if let Some(alias) = labels
                .iter()
                .find(|a| address(a).eq_ignore_ascii_case(address(target)))
            {
                names.push(alias.to_owned());
            }
            names.push(shown.to_owned());
        } else {
            let trimmed = full.trim_end_matches([',', '.', ')', ';']);
            if trimmed.len() != full.len() && target.rsplit('/').next() == Some(trimmed) {
                names.push(trimmed.to_owned());
            }
            names.push(full.clone());
            if labels.iter().any(|l| l.ends_with('-')) {
                let mut joined = String::new();
                for (i, l) in labels.iter().enumerate() {
                    joined.push_str(if i + 1 < labels.len() {
                        l.trim_end_matches('-')
                    } else {
                        l
                    });
                }
                names.push(compact(&joined));
            }
            if let Some((_, tail)) = target.rsplit_once('/')
                && tail.starts_with(&full)
                && tail.len() == full.len() + 1
                && full.len() >= 6
                && tail.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                names.push(tail.to_owned());
            }
        }
        for name in names {
            let mut edits = locate(md, &regions, &name, target, count);
            if let Some(ref u) = underlined_edit {
                edits.retain(|(r, _)| r.end <= u.start || r.start >= u.end);
            }
            if !edits.is_empty() {
                possible.extend(edits);
                break;
            }
        }
    }
    possible.sort_by(|(a, _), (b, _)| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
    let mut last = 0;
    let mut max_end = 0;
    let mut out = String::new();
    for (n, (r, repl)) in possible.iter().enumerate() {
        let overlaps_prev = r.start < max_end;
        let overlaps_next = possible
            .get(n + 1)
            .is_some_and(|(next, _)| next.start < r.end);
        max_end = max_end.max(r.end);
        if r.start < last || overlaps_prev || overlaps_next {
            continue;
        }
        out.push_str(&md[last..r.start]);
        out.push_str(repl);
        last = r.end;
    }
    if last > 0 {
        out.push_str(&md[last..]);
        *md = out;
    }
}
