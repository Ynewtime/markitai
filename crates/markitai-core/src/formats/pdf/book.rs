//! Apply printed section levels and certified running lines even when a
//! grid or an illustration required retaining the original reading order.
use super::{Faces, Layout, Line, TextItem, folio_id, heading_key};

/// A typeset number and a short title, in a shared display face with
/// a full em between them. Body lists and decimal figures stay prose.
pub(super) fn numbered(line: &Line, faces: &Faces) -> Option<usize> {
    if !faces.outline.pages.is_empty()
        || !(2..=12).contains(&line.items.len())
        || line.size < faces.body * 0.94
        || line.size > faces.body * 1.45
    {
        return None;
    }
    let number = &line.items[0];
    let first = &line.items[1];
    let gap = (first.x - number.x - number.width) / line.size;
    if !(0.73..=1.7).contains(&gap)
        || number.font.is_empty()
        || faces.body_font.as_ref() == Some(&number.font)
        || !first.text.trim_start().starts_with(char::is_uppercase)
        || !line.items.iter().all(|i| {
            i.font == number.font
                && !i.is_italic
                && i.fixed_pitch != Some(true)
                && (i.font_size - line.size).abs() < 0.5
                && i.baseline_shift == 0.
                && !i.is_underline
        })
    {
        return None;
    }
    let digits = |s: &str| (1..=2).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    let mut nums = number.text.trim().split('.');
    let top = nums.next()?;
    if !(digits(top) || top.len() == 1 && top.as_bytes()[0].is_ascii_uppercase()) {
        return None;
    }
    let mut level = 2;
    for n in nums {
        if level == 6 || !digits(n) {
            return None;
        }
        level += 1;
    }
    if level == 2 && line.size < faces.body * 1.04 && !number.is_bold {
        return None;
    }
    Some(level)
}

fn name(line: &str) -> Option<&str> {
    let text = line.trim_start_matches('#').trim_start();
    let text = text.trim_matches('*');
    let text = text
        .strip_prefix("<u>")
        .and_then(|t| t.strip_suffix("</u>"))
        .unwrap_or(text);
    (text.len() <= 512
        && !text.is_empty()
        && !text.contains(['|', '<', '>', '[', ']', '*', '~', '`']))
    .then_some(text)
}

fn heading(s: &str) -> Option<(&str, &str)> {
    let (hash, body) = s.split_once(' ')?;
    ((1..=6).contains(&hash.len()) && hash.bytes().all(|b| b == b'#')).then_some((hash, body))
}

/// The underlying reader can emit a footer as several blocks in
/// alternating orders. Remove only a complete match of a geometrically
/// verified repeat at the trailing edge of the page, never body headings.
fn strip_tail(md: &mut String, items: &[&TextItem], page: u32) {
    let count = items.len();
    if !(2..=12).contains(&count) {
        return;
    }
    let page_text = page.to_string();
    let mut tokens: Vec<_> = items
        .iter()
        .filter_map(|i| (i.text.trim().parse::<u32>() != Ok(page)).then_some(i.text.trim()))
        .collect();
    if tokens.is_empty() || tokens.iter().any(|s| s.is_empty() || s.len() > 192) {
        return;
    }
    let mut remove = Vec::new();
    let mut end = md.trim_end().len();
    for line in md.trim_end().rsplit('\n').take(24) {
        let start = end - line.len();
        if line.trim().is_empty() {
            end = start.saturating_sub(1);
            continue;
        }
        let mut shown = line.trim_start_matches('#').trim_start();
        let mut matched = false;
        let mut standalone_page = false;
        if !shown.is_empty() && !shown.contains(['|', '<', '>', '[', ']', '`']) {
            if shown.trim_matches('*').trim() == page_text {
                standalone_page = true;
            } else {
                let mut rest = tokens.clone();
                while !shown.is_empty() {
                    shown = shown.trim_start_matches('*').trim_start();
                    if shown.is_empty() {
                        break;
                    }
                    if let Some(after) = shown.strip_prefix(&page_text)
                        && (after.is_empty() || after.starts_with([' ', '*']))
                    {
                        shown = after.trim_start_matches('*').trim_start();
                        continue;
                    }
                    let Some(i) = rest.iter().position(|t| {
                        shown
                            .strip_prefix(t)
                            .is_some_and(|after| after.is_empty() || after.starts_with([' ', '*']))
                    }) else {
                        break;
                    };
                    shown = shown[rest.swap_remove(i).len()..]
                        .trim_start_matches('*')
                        .trim_start();
                }
                if shown.is_empty() && rest.len() < tokens.len() {
                    tokens = rest;
                    remove.push(start..end);
                    matched = true;
                    if tokens.is_empty() {
                        break;
                    }
                }
            }
        }
        if !matched && !standalone_page {
            break;
        }
        end = start.saturating_sub(1);
    }
    if tokens.is_empty() {
        for span in remove {
            md.replace_range(span, "");
        }
        md.truncate(md.trim_end().len());
    }
}
/// Some illustrated or annotated pages stay with the first reader,
/// outside the layout pass. Learn the imprint from the facing numbered
/// margins that were positively identified elsewhere in this book.
pub(super) fn repeated_imprints(
    pages: &super::BTreeMap<u32, Vec<TextItem>>,
    faces: &Faces,
    frame: super::Frame,
) -> Vec<String> {
    let mut hits = super::BTreeMap::new();
    for (&n, page) in pages {
        for t in page {
            if !faces.side_folios.contains(&folio_id(t)) || t.y > frame.height * 0.08 {
                continue;
            }
            let text = t.text.trim();
            if !(8..=96).contains(&text.len())
                || !text.chars().any(char::is_alphabetic)
                || !text.chars().any(|c| c.is_ascii_digit())
                || text.contains(['[', ']', '*', '#', '|', '<', '>'])
            {
                continue;
            }
            let left = t.x < frame.width * 0.15;
            let right = t.x + t.width > frame.width * 0.85;
            if left == right {
                continue;
            }
            let e = hits.entry(text).or_insert((0, 0, false, false));
            if n != e.0 {
                e.1 += 1;
            }
            e.0 = n;
            e.2 |= left;
            e.3 |= right;
        }
    }
    hits.into_iter()
        .filter(|(_, (_, n, left, right))| *n >= 3 && *left && *right)
        .map(|(s, _)| s.to_owned())
        .take(8)
        .collect()
}

/// Keep only small bits of margin evidence on pages for which the
/// complete layout is not trusted. A stand-alone line in the middle
/// needs both the page number and the exact label at the opposite edge.
pub(in super::super) fn outer_label(page: u32, items: &[TextItem]) -> Option<String> {
    let candidates = || {
        items.iter().filter(|t| {
            t.y >= 0.
                && t.y < 72.
                && (1.0..=20.0).contains(&t.font_size)
                && t.rotation == 0.
                && matches!(t.item_type, super::ItemType::Text)
                && t.text.len() <= 96
        })
    };
    let mut nums = candidates().filter(|t| t.text.trim().parse::<u32>() == Ok(page));
    let n = nums.next()?;
    if nums.next().is_some() {
        return None;
    }
    let edge = candidates()
        .filter(|t| (t.y - n.y).abs() < 1. && (t.x - n.x).abs() > 200.)
        .max_by(|a, b| (a.x - n.x).abs().total_cmp(&(b.x - n.x).abs()))?;
    let label = edge.text.trim();
    (label.len() >= 8
        && label.chars().any(char::is_alphabetic)
        && label.chars().any(|c| c.is_ascii_digit()))
    .then(|| label.to_owned())
}

/// Remove a complete final block only when the imprint is present.
/// Other words must give the bookmarked chapter active on this page.
/// A detached title without an imprint is never enough.
fn trailing_imprint(md: &mut String, outline: &super::Outline, page: u32, physical: Option<&str>) {
    if page <= 1 || !outline.imprints.iter().any(|s| md.contains(s)) {
        return;
    }
    let mut end = md.trim_end().len();
    let lines: Vec<_> = md
        .trim_end()
        .rsplit('\n')
        .map(|l| {
            let pos = end - l.len();
            end = pos.saturating_sub(1);
            (pos, l)
        })
        .filter(|(_, l)| !l.is_empty())
        .take(4)
        .collect();
    let chapter = outline.pages.range(..=page).rev().find_map(|(_, entries)| {
        entries.keys().find_map(|s| {
            let rest = s.strip_prefix("Chapter")?;
            let n = rest.find(|c: char| !c.is_ascii_digit())?;
            if n > 0 && n <= 3 {
                Some((&s[..7 + n], &rest[n..]))
            } else {
                None
            }
        })
    });
    let mut best = None;
    let mut joined = String::new();
    for (k, &(pos, line)) in lines.iter().enumerate() {
        if line.len() > 384 || line.contains(['|', '<', '>', '[', ']', '\u{60}', '~', '\\']) {
            break;
        }
        let block = line.trim_start_matches('#').trim_start().replace('*', "");
        if block.is_empty() {
            break;
        }
        joined.insert_str(0, &format!("{block} "));
        for label in &outline.imprints {
            let Some((before, after)) = joined.split_once(label) else {
                continue;
            };
            if !before.is_empty() && !before.ends_with(' ') || !after.starts_with(' ') {
                continue;
            }
            let rest = heading_key(before.chars().chain(after.chars()));
            let standalone = rest.is_empty()
                && (physical == Some(label.as_str()) || line.starts_with(['#', '*']))
                && !outline
                    .destinations
                    .contains_key(&heading_key(label.chars()));
            let valid = standalone
                || chapter.is_some_and(|(number, title)| {
                    let complete =
                        rest == format!("{number}{title}") || rest == format!("{title}{number}");
                    complete
                        || k == 0
                            && (rest == number
                                || rest == title
                                || physical == Some(label.as_str())
                                    && rest.strip_prefix(number).is_some_and(|s| {
                                        s.len() >= 16
                                            && title
                                                .strip_prefix(s)
                                                .is_some_and(|suffix| suffix.len() <= 16)
                                    }))
                });
            if valid {
                best = Some(pos);
            }
        }
    }
    if let Some(at) = best
        && !md[..at].trim().is_empty()
    {
        md.truncate(md[..at].trim_end().len());
    } else if let Some(label) = outline.imprints.iter().find(|s| md.contains(s.as_str())) {
        let label = label.as_str();
        let on_edge = physical == Some(label);
        let mut hits = md.match_indices(label);
        let Some((index, _)) = hits.next() else {
            return;
        };
        if hits.next().is_some() {
            return;
        }
        let from = md[..index].rfind('\n').map_or(0, |v| v + 1);
        let to = index + md[index..].find('\n').unwrap_or(md.len() - index);
        let line = &md[from..to];
        if on_edge
            && heading(line).is_some()
            && name(line) == Some(label)
            && !outline
                .destinations
                .contains_key(&heading_key(label.chars()))
        {
            md.replace_range(from..to, "");
            return;
        }
        let Some((number, title)) = chapter else {
            return;
        };
        if let Some((before, after)) = line.split_once(label) {
            let rest = heading_key(before.chars().chain(after.chars()).filter(|c| *c != '*'));
            if rest.starts_with(number)
                && rest.len() > number.len() + 4
                && !line.contains(['|', '[', '<', '`'])
            {
                let tail = md[to..].trim_start();
                let one = tail.lines().next().unwrap_or("");
                let target = format!("{number}{title}");
                if on_edge && rest == target {
                    md.replace_range(from..to, "");
                    return;
                }
                if !one.is_empty()
                    && one.len() < 96
                    && (on_edge || tail[one.len()..].trim_start().starts_with('|'))
                    && rest + &heading_key(one.chars()) == target
                {
                    md.replace_range(from..md.len() - tail.len() + one.len(), "");
                    return;
                }
            }
        }
        // The first reader can put opposite ends of one footer after
        // the two columns. Keep both if either is ambiguous, or if this
        // is a page on which the chapter itself starts.
        if !on_edge
            || outline.pages.get(&page).is_some_and(|e| {
                e.contains_key(&format!("{number}{title}")) || e.contains_key(title)
            })
        {
            return;
        }
        let mut imprints = Vec::new();
        let mut titles = Vec::new();
        let mut pos = 0;
        for line in md.split_inclusive('\n') {
            let span = pos..pos + line.len();
            pos = span.end;
            let Some((_, body)) = heading(line.trim_end()) else {
                continue;
            };
            if let Some(text) = name(body) {
                let k = heading_key(text.chars());
                if k == title {
                    titles.push(span);
                } else if outline.imprints.iter().any(|id| {
                    text.strip_prefix(id)
                        .is_some_and(|tail| heading_key(tail.chars()) == number)
                }) {
                    imprints.push(span);
                }
            }
        }
        if let ([first], [second]) = (imprints.as_slice(), titles.as_slice())
            && second.start > first.end
        {
            md.replace_range(second.clone(), "");
            md.replace_range(first.clone(), "");
        }
    }
}

/// An index entry can be appended to a question in a bookmark. Use
/// only its depth and only for a separately typeset question already
/// present as a heading on this page.
fn question_level(
    titles: &std::collections::BTreeMap<String, usize>,
    key: &str,
    items: &[TextItem],
    body: f32,
) -> Option<usize> {
    if !key.ends_with(['?', '？'])
        || key.chars().take(6).count() < 6
        || key.len() > 512
        || items.len() > 2048
    {
        return None;
    }
    let mut labels = titles
        .range(key.to_owned()..)
        .take_while(|(s, _)| s.starts_with(key));
    let (label, &level) = labels.next()?;
    if labels.next().is_some() || level < 2 || !label[key.len()..].starts_with(char::is_uppercase) {
        return None;
    }
    items
        .iter()
        .any(|i| {
            i.is_bold
                && i.font_size > body * 1.2
                && i.text.len() <= 1024
                && super::valid(i)
                && heading_key(i.text.chars()) == key
        })
        .then_some(level)
}

impl Layout {
    pub(in super::super) fn numbered_targets(&self, items: &[TextItem], md: &mut String) {
        if self.faces.outline.pages.is_empty() && !md.contains("```") && !md.contains("~~~") {
            section_prefixes(items, &self.faces, md);
        }
    }
    pub(in super::super) fn publication<'a>(
        &self,
        number: u32,
        md: &mut String,
        physical: Option<&str>,
        positioned: impl FnOnce() -> Option<(super::Frame, std::borrow::Cow<'a, [TextItem]>)>,
    ) {
        let outline = &self.faces.outline;
        if md.len() > 512 * 1024 || md.contains("```") || md.contains("~~~") {
            return;
        }
        if !outline.sidebar {
            if let Some(page) = self.pages.get(&number) {
                self.numbered_targets(page, md);
            }
            return;
        }
        let sections = outline.pages.get(&number);
        if let Some(entries) = sections {
            coalesce(
                md,
                entries,
                self.pages.get(&number).map_or(&[], Vec::as_slice),
            );
        }
        if number > 1
            && let Some(page) = self.pages.get(&number)
        {
            let feet: Vec<_> = page
                .iter()
                .filter(|i| self.faces.side_folios.contains(&folio_id(i)))
                .collect();
            // Combine the printed chapter number and its title first.
            // Otherwise its name alone could match a detached footer.
            strip_tail(md, &feet, number);
        }
        trailing_imprint(md, outline, number, physical);
        if let Some(items) = self.pages.get(&number) {
            super::links::underlined(md, items, outline);
        }
        list_lines(md);
        let evidence = if number > 1
            && md.len() <= 64 * 1024
            && (!md.contains('|')
                || md.contains(" • ")
                || md.contains("** *")
                || md.contains("**\n\n*"))
        {
            positioned()
        } else {
            None
        };
        if let Some((frame, items)) = &evidence {
            super::book_flow::restore(md, items, *frame);
        }
        let mut out = String::with_capacity(md.len());
        for line in md.split('\n') {
            if line.is_empty() && out.ends_with('\n') {
                continue;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            if let Some(titles) = sections
                && let Some(printed) = name(line)
                && (heading(line).is_some() || line.starts_with("**"))
                && let Some(level) = {
                    let key = heading_key(printed.chars());
                    titles.get(&key).copied().or_else(|| {
                        question_level(titles, &key, &evidence.as_ref()?.1, self.faces.body)
                    })
                }
            {
                out.push_str(&"#".repeat((level + 1).min(6)));
                out.push(' ');
                out.push_str(printed);
                continue;
            }
            if number > 1 && line.starts_with("# ") {
                out.push('#');
            }
            out.push_str(line);
        }
        *md = out;
    }
}

/// A page with an unsupported table still has usable positioned
/// headings. A complete printed prefix and a unique paragraph start are
/// both required. Never move words across a code block or table.
fn section_prefixes(page: &[TextItem], faces: &Faces, md: &mut String) {
    use super::ItemType;
    if md.len() > 512 * 1024
        || page.len() > 4096
        || !page.iter().any(|i| {
            let n = i.text.trim();
            n.len() <= 8 && n.contains('.') && n.ends_with(|c: char| c.is_ascii_digit())
        })
    {
        return;
    }
    let mut titles = std::collections::BTreeMap::new();
    let items: Vec<_> = page
        .iter()
        .filter(|i| matches!(i.item_type, ItemType::Text) && !i.text.trim().is_empty())
        .cloned()
        .collect();
    for line in super::lines(items) {
        for i in 0..line.items.len() {
            let number = &line.items[i];
            let prefix = number.text.trim();
            if !prefix.contains('.')
                || prefix.len() > 8
                || !prefix.ends_with(|c: char| c.is_ascii_digit())
            {
                continue;
            }
            let mut end = i + 1;
            let mut title = String::new();
            while end < line.items.len() && end - i < 12 {
                let prev = &line.items[end - 1];
                let next = &line.items[end];
                let gap = next.x - (prev.x + prev.width);
                let max_gap = if end == i + 1 {
                    number.font_size.max(8.0) * 1.75
                } else {
                    number.font_size.max(8.0) * 1.5
                };
                if gap > max_gap
                    || next.font != number.font
                    || (next.font_size - number.font_size).abs() >= 0.5
                    || next.is_italic
                    || next.fixed_pitch == Some(true)
                    || next.baseline_shift != 0.
                    || next.is_underline
                {
                    break;
                }
                let piece = next.text.trim();
                if piece.is_empty() || piece.contains(['<', '>', '|', '[', ']', '*', '`']) {
                    break;
                }
                if !title.is_empty() && gap > number.font_size * 0.1 {
                    title.push(' ');
                }
                title.push_str(piece);
                if title.len() > 160 {
                    title.clear();
                    break;
                }
                end += 1;
            }
            if title.is_empty() {
                continue;
            }
            let check = Line {
                y: line.y,
                size: number.font_size,
                items: line.items[i..end].to_vec(),
            };
            if let Some(level) = numbered(&check, faces) {
                let printed = format!("{prefix} {title}");
                if titles.len() >= 64 {
                    return;
                }
                titles.insert(printed, level);
            }
        }
    }
    if titles.is_empty() {
        return;
    }
    titles.retain(|key, _| md.matches(key.as_str()).take(2).count() == 1);
    let mut out = String::with_capacity(md.len());
    let mut fence: Option<(u8, usize)> = None;
    let mut at_paragraph_start = true;
    for line in md.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some((fc, flen)) = fence {
            out.push_str(line);
            let run = trimmed.bytes().take_while(|&b| b == fc).count();
            if run >= flen && trimmed[run..].trim().is_empty() {
                fence = None;
            }
            at_paragraph_start = false;
            continue;
        }
        if let Some(&fc) = trimmed.as_bytes().first()
            && (fc == b'`' || fc == b'~')
        {
            let run = trimmed.bytes().take_while(|&b| b == fc).count();
            if run >= 3 {
                fence = Some((fc, run));
                out.push_str(line);
                at_paragraph_start = false;
                continue;
            }
        }
        if line.trim().is_empty() {
            out.push_str(line);
            at_paragraph_start = true;
            continue;
        }
        if at_paragraph_start
            && let Some((key, level)) = titles.iter().find(|(k, _)| {
                line.strip_prefix(*k)
                    .is_some_and(|s| s.is_empty() || s.starts_with(char::is_whitespace))
            })
        {
            out.push_str(&"#".repeat(*level));
            out.push(' ');
            out.push_str(key);
            let rest = &line[key.len()..];
            if let Some(tail) = rest.strip_prefix(' ') {
                out.push_str("\n\n");
                out.push_str(tail);
            } else {
                out.push_str(rest);
            }
        } else {
            out.push_str(line);
        }
        at_paragraph_start = false;
    }
    *md = out;
}

/// When a diagram prevents column reconstruction the reader may put
/// a few lines of the neighbouring column between two halves of a
/// section heading. Require the exact page, the entire title and only
/// printed heading fragments. Intervening body text stays in order.
fn coalesce(
    md: &mut String,
    titles: &std::collections::BTreeMap<String, usize>,
    items: &[TextItem],
) {
    if titles.is_empty() {
        return;
    }
    let mut lines: Vec<_> = md.lines().map(std::borrow::Cow::Borrowed).collect();
    for i in 0..lines.len() {
        let Some(printed) = name(&lines[i]) else {
            continue;
        };
        let ordinal = printed.strip_suffix('.').is_some_and(|n| {
            !n.is_empty() && n.len() <= 3 && n.bytes().all(|d| d.is_ascii_digit())
        });
        if !ordinal && !lines[i].starts_with('#') {
            continue;
        }
        let mut combined = printed.to_string();
        let mut key = heading_key(printed.chars());
        if titles.contains_key(&key) {
            continue;
        }
        let mut used = vec![i];
        for (j, l) in lines.iter().enumerate().skip(i + 1).take(12) {
            if l.starts_with('|') || combined.len() > 256 {
                break;
            }
            if heading(l).is_none() {
                continue;
            }
            let Some(fragment) = name(l) else {
                break;
            };
            combined.push(' ');
            combined.push_str(fragment);
            key.push_str(&heading_key(fragment.chars()));
            used.push(j);
            if titles.contains_key(&key) {
                break;
            }
        }
        if used.len() > 1
            && let Some(level) = titles.get(&key)
        {
            lines[i] = format!("{} {combined}", "#".repeat((level + 1).min(6))).into();
            for k in used.into_iter().skip(1) {
                lines[k] = "".into();
            }
        }
    }
    // An underlined index or section title may be followed by a short
    // note on that same baseline. Use the visible display run as evidence.
    for line in &mut lines {
        if let Some((_, body)) = heading(line)
            && let Some(marked) = body.strip_prefix("<u>")
            && let Some((first, rest)) = marked.split_once(' ')
        {
            let word = first.trim_end_matches("</u>");
            if let Some(level) = titles.get(&heading_key(word.chars()))
                && items.iter().any(|i| i.text.trim() == word)
                && (first.ends_with("</u>") || rest.ends_with("</u>"))
            {
                let tail = if first.ends_with("</u>") {
                    rest
                } else {
                    rest.trim_end_matches("</u>")
                };
                *line = format!("{} {word}\n\n{tail}", "#".repeat((level + 1).min(6))).into();
            }
        }
    }
    *md = lines
        .into_iter()
        .fold(String::with_capacity(md.len()), |mut s, line| {
            if s.is_empty() || !line.is_empty() || !s.ends_with('\n') {
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(&line);
            }
            s
        });
}

/// Only a sequence of consecutive ordinals is evidence for restoring an
/// escaped marker. Do not turn standalone section numbers into lists.
fn list_lines(md: &mut String) {
    fn number(s: &str) -> Option<(u16, bool)> {
        let (label, tail) = s.split_once(". ")?;
        if tail.trim().is_empty() || label.len() > 4 {
            return None;
        }
        let digits = label.trim_end_matches('\\');
        if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some((digits.parse().ok()?, label.ends_with('\\')))
    }
    if !md.contains("\\. ") {
        return;
    }
    let mut out = String::with_capacity(md.len());
    let mut seq = 0;
    let mut blocks = md.lines().filter(|l| !l.is_empty()).peekable();
    for line in md.lines() {
        if line.is_empty() {
            out.push('\n');
            continue;
        }
        blocks.next();
        if let Some((n, escaped)) = number(line) {
            let next = blocks.peek().and_then(|s| number(s)).map(|(next, _)| next);
            let continues = seq > 0 && n == seq + 1;
            if continues || next == Some(n + 1) {
                if continues && out.ends_with("\n\n") {
                    out.pop();
                }
                if escaped {
                    out.push_str(&line.replacen("\\. ", ". ", 1));
                } else {
                    out.push_str(line);
                }
                seq = n;
                out.push('\n');
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
        seq = 0;
    }
    if !md.ends_with('\n') {
        out.pop();
    }
    *md = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imprints_require_evidence_and_do_not_erase_prose_or_bookmarks() {
        let mut outline = super::super::Outline::default();
        let label = "Manual 130 (2020)";
        outline.add(3, "Chapter 2 Benefits", 1);
        outline.imprints.push(label.into());
        for suffix in [
            "Chapter 2 Benefits Manual 130 (2020)",
            "**Manual 130 (2020)** Chapter 2\n\n### Benefits",
            "Manual 130 (2020)",
        ] {
            let mut md = format!("Paragraph\n\n{suffix}");
            trailing_imprint(&mut md, &outline, 5, Some(label));
            assert_eq!(md, "Paragraph");
        }
        for (page, text, proof) in [
            (1, "Book\n\n## Manual 130 (2020)", Some(label)),
            (5, "Paragraph\n\nManual 130 (2020)", None),
            (5, "Paragraph\n\nSee Manual 130 (2020)", Some(label)),
            (
                5,
                "Paragraph\n\nChapter 2 Conditions Manual 130 (2020)",
                Some(label),
            ),
            (5, "Paragraph\n\n|Benefits|Manual 130 (2020)|", Some(label)),
        ] {
            let mut md = text.to_owned();
            trailing_imprint(&mut md, &outline, page, proof);
            assert_eq!(md, text);
        }
        outline.add(5, label, 2);
        let text = "Paragraph\n\n## Manual 130 (2020)";
        let mut md = text.to_owned();
        trailing_imprint(&mut md, &outline, 5, Some(label));
        assert_eq!(md, text);
    }

    #[test]
    fn simple_sequences_preserve_numbering_and_isolated_escapes() {
        let mut md =
            String::from("1\\. Alone\n\nA sentence\n\n1\\. One\n\n2. Two\n3. Three\n\nBody");
        list_lines(&mut md);
        assert_eq!(
            md,
            "1\\. Alone\n\nA sentence\n\n1. One\n2. Two\n3. Three\n\nBody"
        );
    }

    #[test]
    fn only_matching_section_fragments_move_together() {
        let titles = std::collections::BTreeMap::from([("3.NightService".into(), 1)]);
        let mut md =
            "**3.**\n\nNote in column two\n\n# Night\n\nAnother note\n\n## Service\n\nText"
                .to_owned();
        coalesce(&mut md, &titles, &[]);
        assert_eq!(
            md,
            "## 3. Night Service\n\nNote in column two\n\nAnother note\n\nText"
        );
        let mut mismatch = String::from("**3.**\n\n# Night\n\n# Shift");
        let before = mismatch.clone();
        coalesce(&mut mismatch, &titles, &[]);
        assert_eq!(mismatch, before);
    }

    #[test]
    fn index_suffix_cannot_add_text_or_promote_ambiguous_questions() {
        use super::super::structure_tests::run;
        let mut titles =
            std::collections::BTreeMap::from([("WhoMayJoin?Indexentry".to_owned(), 2)]);
        let mut items = [run("Who May Join?", 50., 680., 120., 17., "BodyBold")];
        assert_eq!(question_level(&titles, "WhoMayJoin?", &items, 11.), Some(2));
        items[0].is_bold = false;
        assert_eq!(question_level(&titles, "WhoMayJoin?", &items, 11.), None);
        items[0].is_bold = true;
        titles.insert("WhoMayJoin?Other".to_owned(), 3);
        assert_eq!(question_level(&titles, "WhoMayJoin?", &items, 11.), None);
    }

    #[test]
    fn section_prefixes_keep_multi_run_headings_intact_and_skip_mid_paragraph_lines() {
        use super::super::structure_tests::run;
        let faces = Faces {
            body: 10.0,
            body_font: Some("Body".into()),
            ..Faces::default()
        };
        let mut num = run("2.1", 50., 700., 18., 12., "HeadBold");
        let mut w1 = run("System", 80., 700., 40., 12., "HeadBold");
        let mut w2 = run("Architecture", 125., 700., 70., 12., "HeadBold");
        num.is_bold = true;
        w1.is_bold = true;
        w2.is_bold = true;
        let page = vec![num, w1, w2];

        let mut md = String::from("2.1 System Architecture\n\nBody text.\n");
        section_prefixes(&page, &faces, &mut md);
        assert_eq!(md, "### 2.1 System Architecture\n\nBody text.\n");

        // Mid-paragraph wrapped line must not be turned into an ATX heading.
        let mut mid = String::from("As explained in section\n2.1 System Architecture below.\n");
        let orig = mid.clone();
        section_prefixes(&page, &faces, &mut mid);
        assert_eq!(mid, orig);
    }

    #[test]
    fn strip_tail_does_not_climb_past_body_to_delete_top_chapter_headings() {
        use super::super::structure_tests::run;
        let p = run("10", 50., 30., 12., 9., "Body");
        let c = run("Chapter 2", 70., 30., 45., 9., "Body");
        let t = run("Travel", 120., 30., 30., 9., "Body");
        let pub_item = run("Publication 463", 450., 30., 70., 9., "Body");
        let items = [&p, &c, &t, &pub_item];

        // Footer contains merged page number + chapter + travel, followed by Publication 463.
        let mut md = String::from(
            "## Chapter 2\n\n### Travel\n\nBody paragraph about expenses.\n\n10 Chapter 2 Travel\n\nPublication 463",
        );
        strip_tail(&mut md, &items, 10);
        assert_eq!(
            md,
            "## Chapter 2\n\n### Travel\n\nBody paragraph about expenses."
        );

        // If the footer line isn't matched at the bottom, top headings must never be stripped.
        let mut unmatched = String::from(
            "## Chapter 2\n\n### Travel\n\nBody paragraph about expenses.\n\nUnrelated tail\n\nPublication 463",
        );
        let before = unmatched.clone();
        strip_tail(&mut unmatched, &items, 10);
        assert_eq!(unmatched, before);
    }
}
