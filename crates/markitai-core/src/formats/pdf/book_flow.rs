//! Check reading order and list boundaries against the printed page.
//! Only used for books with a consistent sidebar and chapter outline.
use super::{Frame, ItemType, TextItem, valid};

pub(super) fn restore(md: &mut String, items: &[TextItem], frame: Frame) {
    if items.len() > 2_048 || items.iter().map(|i| i.text.len()).sum::<usize>() > 128 * 1024 {
        return;
    }
    let labels = if md.contains("** *") || md.contains("**\n\n*") {
        margin_labels(items, frame.width)
    } else {
        Vec::new()
    };
    // Tables normally veto the rewrite. A floating table may be
    // displacing a margin note, so check its complete text in that case.
    if (!md.contains('|') || !labels.is_empty())
        && let Some(reordered) = column_order(md, items, frame, 1.5).or_else(|| {
            // The bold margin mark can have a slightly different baseline.
            if labels.is_empty() {
                None
            } else {
                column_order(md, items, frame, 0.)
            }
        })
    {
        *md = reordered;
    }
    separate_bullets(md, items);
    if !labels.is_empty() {
        margin_notes(md, &labels);
    }
}

/// A one-word margin label may interrupt the sentence beside it.
fn margin_labels(items: &[TextItem], width: f32) -> Vec<(&str, String)> {
    let mut labels = Vec::new();
    for t in items
        .iter()
        .filter(|x| {
            x.is_bold
                && !x.is_italic
                && valid(x)
                && matches!(x.item_type, ItemType::Text)
                && x.text.len() <= 8
        })
        .take(64)
    {
        let label = t.text.trim();
        if label != "!"
            && (!(2..=6).contains(&label.len()) || !label.bytes().all(|b| b.is_ascii_uppercase()))
        {
            continue;
        }
        let right = t.x + t.width;
        let nearby = |x: &TextItem| {
            x.is_italic
                && valid(x)
                && (x.y - t.y).abs() < t.font_size * 0.5
                && x.x > right + 1.
                && x.x < right + 2. * t.font_size
        };
        if !items.iter().any(nearby) {
            continue;
        }
        let mut body = items
            .iter()
            .filter(|x| {
                !std::ptr::eq(*x, t)
                    && x.x >= t.x - t.font_size * 1.5
                    && x.x < right + width * 0.4
                    && matches!(x.item_type, ItemType::Text)
                    && valid(x)
                    && (x.y - t.y).abs() <= 14. * t.font_size
            })
            .collect::<Vec<_>>();
        body.sort_by(|a, b| b.y.total_cmp(&a.y).then_with(|| a.x.total_cmp(&b.x)));
        let key = body
            .iter()
            .flat_map(|i| i.text.chars())
            .filter(|c| c.is_alphanumeric())
            .collect();
        labels.push((label, key));
    }
    labels
}

fn printed_note(text: &str, source: &str) -> Option<String> {
    let joined = text.replace("* *", " ");
    let mut visible = String::new();
    for event in pulldown_cmark::Parser::new(&joined) {
        if let pulldown_cmark::Event::Text(t) = event {
            visible.extend(t.chars().filter(|c| c.is_alphanumeric()));
        }
    }
    if visible.len() >= 12 && source.contains(&visible) {
        return Some(joined);
    }
    let mut pieces = Vec::new();
    for span in text.strip_prefix('*')?.strip_suffix('*')?.split("* *") {
        if pieces.len() >= 24 {
            return None;
        }
        let mut key = String::new();
        for event in pulldown_cmark::Parser::new(span) {
            if let pulldown_cmark::Event::Text(t) = event {
                key.extend(t.chars().filter(|c| c.is_alphanumeric()));
            }
        }
        if key.len() < 4 {
            return None;
        }
        let pos = source.find(&key)?;
        if source[pos + key.len()..].contains(&key) {
            return None;
        }
        pieces.push((pos, key.len(), span));
    }
    pieces.sort_unstable_by_key(|p| p.0);
    if !pieces.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0) {
        return None;
    }
    Some(format!(
        "*{}*",
        pieces.iter().map(|p| p.2).collect::<Vec<_>>().join(" ")
    ))
}

fn margin_notes(md: &mut String, labels: &[(&str, String)]) {
    // Retain the actual label and both italic fragments. Only a pair
    // of complete italic spans broken by the mark is a note.
    let mut edits = Vec::new();
    for (pos, _) in md.match_indices("**").take(128) {
        let Some((label, tail)) = md[pos + 2..].split_once("**") else {
            break;
        };
        if label.len() > 6 || !tail.starts_with(char::is_whitespace) {
            continue;
        }
        let prefix = md[..pos].trim_end();
        let last = prefix.rsplit('\n').next().unwrap_or("");
        let (left, split) = if last.starts_with('*') {
            (last, false)
        } else if let Some((_, body)) = last.rsplit_once(". *") {
            (&last[last.len() - body.len() - 1..], true)
        } else {
            continue;
        };
        let right = tail.trim_start().split('\n').next().unwrap_or("");
        let italic = |s: &str| s.starts_with('*') && !s.contains("**") && !s.contains(['|', '`']);
        if !italic(left) || !left.ends_with('*') || !italic(right) {
            continue;
        }
        let start = prefix.len() - left.len() - usize::from(split);
        let mut end = md.len() - tail.trim_start().len() + right.len();
        let both = format!("{left} {right}");
        if let Some((mut note, source)) = labels
            .iter()
            .filter(|l| l.0 == label)
            .find_map(|l| printed_note(&both, &l.1).map(|note| (note, &l.1)))
        {
            // Some readers start new blocks at the inset beside the
            // icon and again at the full column width. Only extend the
            // callout while the printed text matches contiguously.
            for _ in 0..8 {
                let tail = md[end..].trim_start();
                let more = tail.lines().next().unwrap_or("");
                if !note.ends_with('*')
                    || !italic(more)
                    || !more.ends_with('*')
                    || note.len() + more.len() > 8192
                {
                    break;
                }
                let Some(combined) = printed_note(&format!("{note} {more}"), source) else {
                    break;
                };
                note = combined;
                end = md.len() - tail.len() + more.len();
            }
            let gap = if split { "\n\n" } else { "" };
            edits.push((start..end, format!("{gap}> **{label}** {note}")));
        }
    }
    if edits.windows(2).all(|w| w[0].0.end <= w[1].0.start) {
        for (range, v) in edits.into_iter().rev() {
            md.replace_range(range, &v);
        }
    }
}
/// A reader can fold several independently printed list entries into
/// one line. Require the bullet to stand alone on the left of the label
/// in the PDF, not just the presence of that character in prose.
fn separate_bullets(md: &mut String, items: &[TextItem]) {
    if !md.contains(" • ") {
        return;
    }
    let text = |t: &&TextItem| matches!(t.item_type, ItemType::Text) && valid(t);
    let mut markers = Vec::new();
    for bullet in items
        .iter()
        .filter(text)
        .filter(|i| i.text.trim() == "•")
        .take(150)
    {
        let gap = bullet.font_size * 3.;
        let nearest = items
            .iter()
            .filter(text)
            .filter(|i| {
                !std::ptr::eq(*i, bullet)
                    && !i.text.trim().is_empty()
                    && (i.y - bullet.y).abs() < 2.25
                    && i.x < bullet.x + gap
                    && i.x + i.width > bullet.x - bullet.font_size * 1.25
            })
            .min_by(|a, b| a.x.total_cmp(&b.x));
        if let Some(body) = nearest
            && body.x > bullet.x
        {
            let key: String = body
                .text
                .chars()
                .filter(|c| c.is_alphanumeric())
                .take(12)
                .collect();
            if !key.is_empty() {
                markers.push((bullet.x, bullet.y, key));
            }
        }
    }
    markers.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut output = String::with_capacity(md.len());
    for original in md.split_inclusive('\n') {
        let Some(list) = original
            .strip_prefix("- ")
            .filter(|s| s.contains(" • ") && !s.contains(['|', '`']))
        else {
            output.push_str(original);
            continue;
        };
        let mut row = None;
        let aligned = list.split(" • ").all(|fragment| {
            let mut part = String::new();
            for event in pulldown_cmark::Parser::new(fragment) {
                if let pulldown_cmark::Event::Text(value) = event {
                    part.extend(value.chars().filter(|c| c.is_alphanumeric()).take(12));
                    if part.len() >= 12 {
                        break;
                    }
                }
            }
            if part.is_empty() {
                return false;
            }
            row = markers.iter().find(|(x, y, prefix)| {
                row.is_none_or(|(a, b, _): &(f32, f32, String)| (a - x).abs() < 2. && b - y > 3.)
                    && (part.starts_with(prefix) || prefix.starts_with(&part))
            });
            row.is_some()
        });
        if aligned {
            output.push_str(&original.replace(" • ", "\n- "));
        } else {
            output.push_str(original);
        }
    }
    *md = output;
}
/// Some readers put the top of the right column before the end of the
/// left. Treat the two printed streams as witnesses only. In particular,
/// never put a positioned glyph back into sanitized Markdown.
fn column_order(md: &str, items: &[TextItem], frame: Frame, tolerance: f32) -> Option<String> {
    use pulldown_cmark::{Event, Parser};

    if items.len() < 24 {
        return None;
    }
    let middle = frame.width / 2.;
    let mut sides = [Vec::new(), Vec::new()];
    for item in items {
        if !matches!(item.item_type, ItemType::Text) || item.y < frame.height * 0.05 {
            continue;
        }
        if !valid(item) {
            return None;
        }
        let side = if item.x + item.width <= middle - 3. {
            0
        } else if item.x >= middle + 3. {
            1
        } else {
            return None;
        };
        sides[side].push(item);
    }
    let mut source = [String::new(), String::new()];
    for (col, runs) in source.iter_mut().zip(&mut sides) {
        if runs.len() < 12 {
            return None;
        }
        // Group tiny baseline differences before comparing horizontal positions.
        runs.sort_by(|a, b| b.y.total_cmp(&a.y));
        let mut rows = runs.as_mut_slice();
        while let Some(first) = rows.first() {
            let height = first.y;
            let end = rows.partition_point(|item| height - item.y <= tolerance);
            let (row, rest) = rows.split_at_mut(end);
            row.sort_by(|a, b| a.x.total_cmp(&b.x));
            rows = rest;
        }
        if runs.first()?.y - runs.last()?.y < frame.height * 0.42 {
            return None;
        }
        for item in runs {
            col.extend(item.text.chars().filter(|c| c.is_alphabetic()));
        }
        if col.len() < 160 {
            return None;
        }
    }
    let mut remaining = [source[0].as_str(), source[1].as_str()];
    let mut columns = [Vec::new(), Vec::new()];
    let mut inverted = false;
    let mut key = String::new();
    // Keep a floating table atomic, even if it interrupts a paragraph
    // in the other column. Do not move table rows or alter any cells.
    let mut lines = Vec::new();
    for group in md.split("\n\n") {
        if group.contains('|') {
            if group.lines().count() < 4
                || !group
                    .lines()
                    .all(|s| s.starts_with('|') && s.ends_with('|'))
            {
                return None;
            }
            lines.push(group);
        } else {
            lines.extend(group.lines());
        }
        lines.push("");
    }
    for (line, block) in lines.into_iter().enumerate() {
        if block.is_empty() {
            continue;
        }
        key.clear();
        if block.contains(['[', ']', '<', '&']) {
            for event in Parser::new(block) {
                if let Event::Text(text) | Event::Code(text) = event {
                    key.extend(text.chars().filter(|c| c.is_alphabetic()));
                }
            }
        } else {
            key.extend(block.chars().filter(|c| c.is_alphabetic()));
        }
        // Omit style, numbering and punctuation from the comparison only.
        // Ambiguous prefixes, missing content and cross-column blocks veto
        // the entire rewrite, including any changes to list boundaries.
        if key.chars().take(3).count() < 3 {
            return None;
        }
        let matches = |tail: &str| {
            if tail.starts_with(&key) {
                return true;
            }
            if !block.starts_with('|') {
                return false;
            }
            // A header cell may wrap above its neighbor. Check all
            // header letters, then the entire table body in order.
            let head = block.lines().next().unwrap_or_default();
            if head.contains(['[', '<', '&']) {
                return false;
            }
            let mut expected: Vec<char> = head.chars().filter(|c| c.is_alphabetic()).collect();
            let count = expected.iter().map(|c| c.len_utf8()).sum::<usize>();
            let (Some(tail_body), Some(key_body)) = (tail.get(count..key.len()), key.get(count..))
            else {
                return false;
            };
            if count < 8 || key.len() < count + 32 || tail_body != key_body {
                return false;
            }
            let Some(prefix) = tail.get(..count) else {
                return false;
            };
            let mut actual: Vec<_> = prefix.chars().collect();
            expected.sort_unstable();
            actual.sort_unstable();
            actual == expected
        };
        let side = match remaining.map(matches) {
            [true, false] => 0,
            [false, true] => 1,
            _ => return None,
        };
        remaining[side] = &remaining[side][key.len()..];
        inverted |= side == 0 && !columns[1].is_empty();
        columns[side].push((line, block));
    }
    if !inverted || remaining.iter().any(|s| !s.is_empty()) {
        return None;
    }
    let mut output = String::with_capacity(md.len());
    let mut last: Option<(usize, &str)> = None;
    for (side, seq) in columns.into_iter().enumerate() {
        for (i, (number, line)) in seq.into_iter().enumerate() {
            if let Some((prev, text)) = last {
                let plain = text.trim_start_matches('*');
                let next = if side == 1
                    && i == 0
                    && super::column_continuation(plain.strip_prefix("- ").unwrap_or(plain), line)
                {
                    " "
                } else if number == prev + 1
                    || (side == 1 && i == 0 && super::column_list_continuation(text, line))
                {
                    "\n"
                } else {
                    "\n\n"
                };
                output.push_str(next);
            }
            output.push_str(line);
            last = Some((number, line));
        }
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::super::structure_tests::run;
    use super::*;

    fn frame() -> Frame {
        Frame {
            x: 0.,
            y: 0.,
            width: 600.,
            height: 800.,
        }
    }

    fn columns() -> (Vec<TextItem>, Vec<String>, Vec<String>) {
        let mut items = Vec::new();
        let mut make = |x: f32, side: &str| {
            (0..12)
                .map(|n| {
                    let t = format!("{side} {} has a separate sentence.", char::from(b'A' + n));
                    items.push(run(&t, x, 740. - 45. * f32::from(n), 224., 11., "Body"));
                    t
                })
                .collect::<Vec<_>>()
        };
        let a = make(42., "Left");
        let b = make(321., "Right");
        (items, a, b)
    }

    #[test]
    fn reorder_only_completely_matched_columns() {
        let (mut items, a, b) = columns();
        // Right ran ahead of the last three left paragraphs.
        let mut blocks = [&a[..9], &b, &a[9..]].concat();
        blocks[0] = blocks[0].replace("Left", "[Left](https://example.org/reading)");
        let input = blocks.join("\n\n");
        let expected = [&blocks[..9], &blocks[21..], &blocks[9..21]]
            .concat()
            .join("\n\n");
        let mut md = input.clone();
        restore(&mut md, &items, frame());
        assert_eq!(md, expected);
        assert!(column_order(&md, &items, frame(), 1.5).is_none());
        assert!(column_order(&input.replace("Left B", "Lost"), &items, frame(), 1.5).is_none());
        items[0].width = 284.;
        assert!(column_order(&input, &items, frame(), 1.5).is_none());
        items[0].width = 224.;
        items[0].text = b[0].clone();
        assert!(
            column_order(&input.replacen(&blocks[0], &b[0], 1), &items, frame(), 1.5).is_none()
        );
    }

    #[test]
    fn join_a_split_sentence_and_keep_a_table_intact() {
        let (mut items, mut a, mut b) = columns();
        a[11] = "This is a long example with words that continue across".into();
        b[0] = "the center of the printed page.".into();
        items[11].text = a[11].clone();
        items[12].text = b[0].clone();
        let grid = "|Position|Description|\n|---|---|\n|north|ridges on the mountain|\n|south|paths by the lake|";
        items[15].text =
            "Position Description north ridges on the mountain south paths by the lake".into();
        b[3] = grid.to_owned();
        let input = [&a[..8], &b, &a[8..]].concat().join("\n\n");
        let output = column_order(&input, &items, frame(), 1.5).unwrap();
        assert_eq!(output, format!("{} {}", a.join("\n\n"), b.join("\n\n")));
        assert!(column_order(&input.replace("north", "other"), &items, frame(), 1.5).is_none());
    }

    #[test]
    fn check_both_note_fragments_beside_the_label() {
        let label = run("TIP", 50., 700., 16., 10., "BodyBold");
        let mut body = run(
            "Save your records before filing.",
            76.,
            700.,
            145.,
            10.,
            "Body",
        );
        body.is_italic = true;
        let mut md = "*Save your records* **TIP** *before filing.*".to_owned();
        let original = md.clone();
        restore(&mut md, std::slice::from_ref(&label), frame());
        assert_eq!(md, original);
        let mut wrong = md.replace("records", "documents");
        let before = wrong.clone();
        restore(&mut wrong, &[label.clone(), body.clone()], frame());
        assert_eq!(wrong, before);
        restore(&mut md, &[label, body], frame());
        assert_eq!(md, "> **TIP** *Save your records before filing.*");
        let mut more =
            "*Save your* **TIP** *records*\n\n*before filing.*\n\n*Other matter.*".to_owned();
        margin_notes(&mut more, &[("TIP", "Saveyourrecordsbeforefiling".into())]);
        assert_eq!(
            more,
            "> **TIP** *Save your records before filing.*\n\n*Other matter.*"
        );
        assert_eq!(
            printed_note("*extra words* *main text*", "maintextextrawords").as_deref(),
            Some("*main text extra words*")
        );
        assert!(printed_note("*extra words* *main text*", "maintextmaintextextrawords").is_none());
    }

    #[test]
    fn bullets_require_separate_aligned_markers() {
        let mut items = Vec::new();
        for (y, t) in [(700., "First item"), (680., "Second item")] {
            items.push(run("•", 60., y, 5., 10., "Body"));
            items.push(run(t, 72., y, 71., 10., "Body"));
        }
        let mut input = "- First item • Second item\n\n| First item • Second item |\n".to_string();
        let mut one_line = input.clone();
        restore(&mut input, &items, frame());
        assert_eq!(
            input,
            "- First item\n- Second item\n\n| First item • Second item |\n"
        );
        let original = one_line.clone();
        items[2].y = 700.;
        items[3].y = 700.;
        restore(&mut one_line, &items, frame());
        assert_eq!(one_line, original);
    }

    #[test]
    fn reordered_columns_keep_split_bullet_list_tight() {
        let (mut items, mut a, mut b) = columns();
        a[11] = "- Reimburses you for actual lodging expenses.".into();
        b[0] = "- Pays the hotel directly for your lodging.".into();
        items[11].text = "• Reimburses you for actual lodging expenses.".into();
        items[12].text = "• Pays the hotel directly for your lodging.".into();
        let input = [&a[..8], &b, &a[8..]].concat().join("\n\n");
        let output = column_order(&input, &items, frame(), 1.5).unwrap();
        assert!(
            output.contains(
                "- Reimburses you for actual lodging expenses.\n- Pays the hotel directly for your lodging."
            ),
            "{output}"
        );
    }

    #[test]
    fn column_order_does_not_panic_on_html_entity_header_with_multibyte_body() {
        let (mut items, a, b) = columns();
        // Pipe table with an HTML entity in header and multibyte UTF-8 text in body.
        let table = "| Alpha &amp; Beta | Gamma |\n|---|---|\n| résumé café naïve résumé café naïve | résumé café naïve résumé |\n| über façade über façade | über façade |";
        items[0].text = "Alpha Beta Gamma".into();
        let input = format!(
            "{table}\n\n{}",
            [&a[..8], &b, &a[8..]].concat().join("\n\n")
        );
        // Must never panic on non-char-boundary or out-of-bounds slicing.
        let _ = column_order(&input, &items, frame(), 1.5);
    }
}
