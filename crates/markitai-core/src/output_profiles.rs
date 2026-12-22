//! Output profiles transform references and metadata after conversion finishes.

use crate::VERSION;
use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, SecondsFormat, TimeZone, Utc};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

mod css;
mod image_references;
pub(crate) use image_references::{
    html_image_references, image_references, replace_image_alts, rewrite_html_image_targets,
    rewrite_image_targets, rewrite_image_uri_targets,
};

pub(crate) fn apply(markdown: &mut String, metadata: &mut Map<String, Value>, cfg: &Value) {
    match cfg.pointer("/output/profile").and_then(Value::as_str) {
        Some("rag") => *markdown = transform(markdown, true, false, true, Replacements::None),
        Some("obsidian") => {
            let wiki = cfg.pointer("/output/wikilinks").and_then(Value::as_bool) == Some(true);
            *markdown = transform(markdown, true, wiki, false, Replacements::None);
        }
        Some("okf") => okf(metadata),
        _ => (),
    }
}

/// Remove only standalone PDF page and slide-number comments, preserving
/// literal examples, unrelated comments and all document content, along with
/// the blank lines that only separated a removed marker. Run after LLM page
/// alignment and profiles (RAG has already rewritten its page provenance).
pub(crate) fn remove_page_markers(source: &str) -> String {
    without_markers(source, &[])
}

/// For the PDF reader's own text, a removed page comment may interrupt a
/// single block. Enhanced documents and slides keep their paragraph breaks.
pub(crate) fn without_markers(source: &str, pages: &[crate::PageSource]) -> String {
    let mut output = String::with_capacity(source.len());
    let mut context = LiteralContext::default();
    let (_, body) = crate::output::split_frontmatter(source);
    let mut cursor = source.len() - body.len();
    output.push_str(&source[..cursor]);
    let start = output.len();
    let at_break = |output: &str| {
        output.len() == start || output.ends_with("\n\n") || output.ends_with("\n\r\n")
    };
    let (mut removed, mut skip_blank) = (false, false);
    let mut previous_page = None;
    let mut across_page = false;
    let mut continued_contents = None;
    let mut pending_ordered_next: Option<(String, u32, char)> = None;
    while let Some((line, literal)) = next_content(source, &mut cursor, &mut context) {
        if !literal
            && let Some(number) = line
                .trim()
                .strip_prefix("<!-- Slide number:")
                .or_else(|| line.trim().strip_prefix("<!-- Page number:"))
                .and_then(|rest| rest.strip_suffix("-->"))
                .map(str::trim)
            && number.bytes().all(|byte| byte.is_ascii_digit())
            && number.bytes().any(|byte| byte != b'0')
        {
            removed = true;
            continued_contents = None;
            pending_ordered_next = None;
            let page = number.parse::<usize>().ok().filter(|&n| {
                line.starts_with("<!-- Page number:")
                    && pages
                        .binary_search_by_key(&n, |p| p.page)
                        .is_ok_and(|i| pages[i].source == "text")
            });
            // A slide, an OCR page, a gap in a selection or a blank page is
            // not evidence that two adjacent blocks belong together.
            across_page = !skip_blank && page.is_some_and(|n| previous_page == Some(n - 1));
            previous_page = page;
            skip_blank = at_break(&output);
        } else if !(skip_blank && !literal && line.trim().is_empty()) {
            // If the previous line was prose stitched onto an ordered list item
            // across a page break, and the next block on this page is the
            // consecutive ordered list item (e.g. `1. ...` -> `2. ...`), drop
            // the single blank line between them so the list remains tight.
            if !literal
                && line.trim().is_empty()
                && let Some((ref exp_indent, exp_num, exp_delim)) = pending_ordered_next
            {
                let next_non_blank = source[cursor..].lines().find(|l| !l.trim().is_empty());
                if next_non_blank.is_some_and(|next_line| {
                    ordered_marker(next_line).is_some_and(|(ind, m, d)| {
                        ind == exp_indent.as_str() && m == exp_num && d == exp_delim
                    })
                }) {
                    pending_ordered_next = None;
                    continue;
                }
                pending_ordered_next = None;
            } else if !line.trim().is_empty() {
                pending_ordered_next = None;
            }
            let mut line = line;
            if across_page && skip_blank && !literal {
                continued_contents = output
                    .trim_end()
                    .lines()
                    .next_back()
                    .and_then(contents_depth)
                    .filter(|_| contents_depth(line).is_some());
                if continued_contents.is_some() {
                    let end = output.trim_end().len();
                    let crlf = output.ends_with("\r\n");
                    output.truncate(end);
                    output.push_str(if crlf { "\r\n" } else { "\n" });
                } else {
                    pending_ordered_next = join_pdf_break(&mut output, line, &source[cursor..]);
                }
            }
            // Each marked page has to form a valid list on its own. Once
            // the break goes away, a subsection can rejoin its parent.
            if let Some(previous) = continued_contents {
                // Four-space indentation in this uninterrupted list denotes
                // a nested row. A blank or a fence ends that list.
                if let Some(depth) = contents_depth(line) {
                    let depth = depth.min(previous + 1);
                    output.push_str(&"  ".repeat(depth));
                    line = line.trim_start();
                    continued_contents = Some(depth);
                } else {
                    continued_contents = None;
                }
            }
            across_page = false;
            skip_blank = false;
            output.push_str(line);
        }
    }
    if removed && output.len() > start {
        let kept = output.trim_end().len().max(start);
        let newline = if output[kept..].contains("\r\n") {
            "\r\n"
        } else {
            "\n"
        };
        if output.len() > kept && kept > start {
            output.truncate(kept);
            output.push_str(newline);
        }
    }
    output
}

/// A linked contents entry with a printed folio and a section number.
/// Do not infer depth from arbitrary prose or renumber an ordered list.
fn contents_depth(line: &str) -> Option<usize> {
    let line = line.trim().strip_prefix("- [")?;
    let (label, tail) = line.rsplit_once("](#")?;
    let (_, folio) = tail.rsplit_once(") — ")?;
    folio.parse::<u32>().ok()?;
    let number = label.split_once(' ')?.0.strip_suffix('.')?;
    let mut parts = number.split('.');
    let first = parts.next()?;
    if first.parse::<u32>().is_err()
        && !(first.len() == 1 && first.as_bytes()[0].is_ascii_uppercase())
    {
        return None;
    }
    let mut depth = 0;
    for part in parts {
        part.parse::<u32>().ok()?;
        depth += 1;
        if depth > 5 {
            return None;
        }
    }
    Some(depth)
}

fn ordered_marker(line: &str) -> Option<(&str, u32, char)> {
    let indent_len = line.len() - line.trim_start_matches(' ').len();
    let indent = &line[..indent_len];
    let rest = &line[indent_len..];
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=3).contains(&digits) {
        return None;
    }
    let after = &rest[digits..];
    let delim = after.as_bytes().first().copied()?;
    if !matches!(delim, b'.' | b')') || !after[1..].starts_with(' ') {
        return None;
    }
    Some((indent, rest[..digits].parse().ok()?, delim as char))
}

fn split_reference(last: &str, next: &str) -> bool {
    let last = last.trim_end();
    let next = next.trim();
    if !last.starts_with(|c: char| c.is_ascii_uppercase())
        || !last.ends_with('.')
        || last.len() < 30
    {
        return false;
    }
    // Completed entries usually end with page numbers (`305–343.`) or a
    // short publisher name (`Author.`, `Press.`).
    let last_word = last.trim_end_matches('.').rsplit(' ').next().unwrap_or("");
    if last_word.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    // Author-year header near the start of the entry: `Surname, I. (YYYY).`
    let head = &last[..last.floor_char_boundary(140.min(last.len()))];
    let has_author_year = head.split_once('(').is_some_and(|(author, rest)| {
        author.contains(',')
            && rest.split_once(')').is_some_and(|(year, _)| {
                year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit())
            })
    });
    if !has_author_year {
        return false;
    }
    // Continuation opens with an italicized publication title (`*Title...*`)
    // carrying volume/issue/page numbers rather than a figure/table caption.
    let Some(after_star) = next.strip_prefix('*') else {
        return false;
    };
    if after_star.starts_with(['*', ' ']) {
        return false;
    }
    let lower_start =
        after_star[..after_star.floor_char_boundary(10.min(after_star.len()))].to_ascii_lowercase();
    if lower_start.starts_with("figure")
        || lower_start.starts_with("table")
        || lower_start.starts_with("note")
        || lower_start.starts_with("source")
    {
        return false;
    }
    after_star.contains('*') && next.ends_with('.') && next.bytes().any(|b| b.is_ascii_digit())
}

fn join_pdf_break(output: &mut String, next: &str, rest: &str) -> Option<(String, u32, char)> {
    let before = output.trim_end_matches(['\r', '\n']);
    let mut lines = before.lines().rev();
    let last = lines.next()?;
    let newline = if output.ends_with("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let last_indent = last.len() - last.trim_start_matches(' ').len();
    let next_indent = next.len() - next.trim_start_matches(' ').len();
    if last_indent == next_indent
        && last[last_indent..].starts_with("- ")
        && next[next_indent..].starts_with("- ")
    {
        let marker = &last[..last_indent + 2];
        if lines.next().is_some_and(|s| s.starts_with(marker)) || rest.starts_with(marker) {
            // The same marker on both sides and a tight list on at least one.
            output.truncate(before.len());
            output.push_str(newline);
            return None;
        }
    }
    if let (Some((ind1, n, d1)), Some((ind2, m, d2))) = (ordered_marker(last), ordered_marker(next))
        && ind1 == ind2
        && d1 == d2
        && m == n + 1
    {
        // Consecutive ordered-list items split only by a PDF page break.
        output.truncate(before.len());
        output.push_str(newline);
        return None;
    }
    // A citation or a quoted phrase can begin the paragraph even when the
    // page ends halfway through a Han word. Require substantial prose on
    // both sides and keep captions, headings and hard breaks separate.
    let starts_prose =
        |s: &str| s.starts_with(crate::markdown::han) || s.starts_with(['「', '『', '“', '（']);
    let prose = |s: &str| {
        !s.strip_prefix(['图', '圖', '表'])
            .is_some_and(|rest| rest.trim_start().starts_with(|c: char| c.is_ascii_digit()))
            && s.chars()
                .filter(|&c| crate::markdown::han(c))
                .take(10)
                .count()
                == 10
    };
    let author_year = || {
        last.starts_with(|c: char| c.is_ascii_alphabetic())
            && last.split_once('（').is_some_and(|(author, rest)| {
                author.len() <= 80
                    && rest.split_once('）').is_some_and(|(year, _)| {
                        year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit())
                    })
            })
    };
    let numbered = || {
        last.split_once("\\. ")
            .or_else(|| last.split_once(". "))
            .is_some_and(|(n, s)| {
                (1..=3).contains(&n.len())
                    && n.bytes().all(|b| b.is_ascii_digit())
                    && starts_prose(s)
            })
    };
    if (last.ends_with(crate::markdown::han) || last.ends_with('，'))
        && (starts_prose(last) || author_year() || numbered())
        && starts_prose(next)
        && prose(last)
        && prose(next)
        && (last.contains(['，', '。', '；', '？', '！'])
            || next.contains(['，', '。', '；', '？', '！']))
    {
        let next_expected = ordered_marker(last).map(|(ind, n, d)| (ind.to_owned(), n + 1, d));
        output.truncate(before.len());
        return next_expected;
    }
    if split_reference(last, next) {
        output.truncate(before.len());
        output.push(' ');
    }
    None
}

/// Replace a complete asset destination, retaining link titles and wiki aliases.
/// An empty replacement removes the reference (a filtered image).
/// Literal code and unrelated paths remain untouched.
pub(crate) fn rewrite_asset_target(markdown: &str, previous: &str, next: &str) -> String {
    transform(
        markdown,
        false,
        false,
        false,
        Replacements::Single(previous, next),
    )
}

/// Rewrite original destinations through one map, without visiting inserted text.
/// Keys are decoded paths; percent-encoded references are decoded exactly once.
pub(crate) fn rewrite_asset_references(
    source: &str,
    replacements: &HashMap<String, String>,
) -> String {
    if replacements.is_empty() {
        return source.to_owned();
    }
    if replacements.len() == 1 {
        let (previous, next) = replacements.iter().next().unwrap();
        return rewrite_asset_target(source, previous, next);
    }
    transform(
        source,
        false,
        false,
        false,
        Replacements::Many(replacements),
    )
}

#[derive(Clone, Copy)]
enum Replacements<'a> {
    None,
    Single(&'a str, &'a str),
    Many(&'a HashMap<String, String>),
}

#[derive(Clone, Copy)]
enum TargetSyntax {
    Markdown,
    Html,
    Wiki,
}

impl TargetSyntax {
    fn decode(self, value: &str) -> String {
        match self {
            Self::Markdown => unescape(value),
            Self::Html => html_unescape(value),
            Self::Wiki => value.to_owned(),
        }
    }

    fn suffix_start(self, value: &str) -> usize {
        let mut index = 0;
        while index < value.len() {
            let rest = &value[index..];
            let character = rest.chars().next().unwrap();
            if matches!(character, '#' | '?') {
                return index;
            }
            if matches!(self, Self::Markdown) && character == '\\' {
                if let Some(next) = rest[1..].chars().next() {
                    if matches!(next, '#' | '?') {
                        return index;
                    }
                    index += 1 + next.len_utf8();
                    continue;
                }
            } else if matches!(self, Self::Html)
                && character == '&'
                && let Some((consumed, chars)) = html_entity(rest)
            {
                if matches!(chars[0], '#' | '?') {
                    return index;
                }
                index += consumed;
                continue;
            }
            index += character.len_utf8();
        }
        value.len()
    }
}

/// Keep URI syntax separate from a filesystem name. A suffix is still in its
/// original Markdown/HTML/wiki spelling and must not be percent-decoded again.
#[derive(Clone, Copy)]
struct TargetRewrite<'map, 'source> {
    path: &'map str,
    suffix: &'source str,
}

impl TargetRewrite<'_, '_> {
    fn markdown(self, angle: bool) -> String {
        let mut result = destination(self.path, angle);
        result.push_str(self.suffix);
        result
    }

    fn html(self) -> String {
        let mut result = html_escape(&html_file_path(self.path));
        // This span came from the same parsed attribute and retains its entity
        // escaping and percent escapes. Escaping it again changes URI data.
        result.push_str(self.suffix);
        result
    }

    fn wiki(self) -> String {
        let mut result = uri_file_path(self.path, true);
        result.push_str(self.suffix);
        result
    }
}

fn uri_file_path(value: &str, wiki: bool) -> String {
    let mut result = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '%' => result.push_str("%25"),
            '#' => result.push_str("%23"),
            '?' => result.push_str("%3F"),
            character
                if wiki
                    && (matches!(character, '|' | '[' | ']') || character.is_ascii_control()) =>
            {
                use std::fmt::Write;
                write!(result, "%{:02X}", character as u32).unwrap();
            }
            character => result.push(character),
        }
    }
    result
}

fn html_file_path(value: &str) -> String {
    let mut result = String::with_capacity(value.len());
    for (index, character) in value.char_indices() {
        if character.is_ascii_control()
            || character == '\\'
            || character == ' ' && (index == 0 || index + 1 == value.len())
        {
            use std::fmt::Write;
            write!(result, "%{:02X}", character as u32).unwrap();
        } else {
            match character {
                '%' => result.push_str("%25"),
                '#' => result.push_str("%23"),
                '?' => result.push_str("%3F"),
                character => result.push(character),
            }
        }
    }
    result
}

impl<'a> Replacements<'a> {
    fn get(self, path: &str) -> Option<&'a str> {
        match self {
            Self::None => None,
            Self::Single(previous, next) => (previous == path).then_some(next),
            Self::Many(paths) => paths.get(path).map(String::as_str),
        }
        .filter(|next| *next != path)
    }

    fn removes(self) -> bool {
        match self {
            Self::None => false,
            Self::Single(_, next) => next.is_empty(),
            Self::Many(paths) => paths.values().any(String::is_empty),
        }
    }

    fn decoded<'source>(
        self,
        target: &'source str,
        syntax: TargetSyntax,
    ) -> Option<TargetRewrite<'a, 'source>> {
        if matches!(self, Self::None) {
            None
        } else {
            let split = syntax.suffix_start(target);
            self.get(&unquote(&syntax.decode(&target[..split])))
                .map(|path| TargetRewrite {
                    path,
                    suffix: &target[split..],
                })
        }
    }
}

#[cfg(test)]
fn has_image_references(markdown: &str) -> bool {
    !image_references(markdown).is_empty()
}

// Only ASCII punctuation can open a protected span or a reference.
// A run of ordinary bytes ends on a character boundary, including in
// non-ASCII text. Backslashes must be visited before the following byte.
fn plain_prefix<const LINKS: bool>(text: &str) -> usize {
    text.bytes()
        .position(|b| matches!(b, b'\\' | b'`' | b'<') || LINKS && matches!(b, b'!' | b'['))
        .unwrap_or(text.len())
}

// Keep multiline HTML tags together without allocating or treating Markdown
// fences and literal examples as HTML attributes.
fn next_content<'a>(
    source: &'a str,
    cursor: &mut usize,
    context: &mut LiteralContext,
) -> Option<(&'a str, bool)> {
    let start = *cursor;
    if start == source.len() {
        return None;
    }
    let end_of_line = |offset: usize| {
        source[offset..]
            .find('\n')
            .map_or(source.len(), |end| offset + end + 1)
    };
    let mut end = end_of_line(start);
    let literal = context.markdown_literal(&source[start..end]);
    if !literal {
        let mut index = start;
        while index < end {
            index += plain_prefix::<false>(&source[index..end]);
            if index == end {
                break;
            }
            let tail = &source[index..end];
            if let Some(rest) = tail.strip_prefix('\\') {
                index += 1 + rest.chars().next().map_or(0, char::len_utf8);
            } else if let Some(length) =
                code_span_end(&source[index..]).or_else(|| html_literal_end(&source[index..]))
            {
                index += length;
                if index > end {
                    end = end_of_line(index);
                }
            } else if let Some(reference) = html_reference(&source[index..]) {
                index += reference.tag_end;
                if index > end {
                    end = end_of_line(index);
                }
            } else if let Some(length) = html_tag_end(&source[index..]) {
                index += length;
                if index > end {
                    end = end_of_line(index);
                }
            } else {
                index += tail.chars().next().unwrap().len_utf8();
            }
        }
    }
    *cursor = end;
    Some((&source[start..end], literal))
}

struct Definition<'a> {
    label: String,
    target: &'a str,
    start: usize,
    end: usize,
    angle: bool,
}

fn label(value: &str) -> String {
    unescape(value)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn closing_bracket(text: &str, start: usize) -> Option<usize> {
    let mut depth = 1;
    let mut index = start;
    while index < text.len() {
        let ch = text[index..].chars().next()?;
        if ch == '\\' {
            index += 1;
            index += text[index..].chars().next()?.len_utf8();
            continue;
        }
        if ch == '[' {
            depth += 1;
        }
        if ch == ']' {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
        index += ch.len_utf8();
    }
    None
}

fn definition(line: &str) -> Option<Definition<'_>> {
    let mut index = line.len() - line.trim_start_matches([' ', '\t', '>']).len();
    if !line[index..].starts_with('[') {
        return None;
    }
    let label_start = index + 1;
    index = closing_bracket(line, label_start)?;
    let name = label(&line[label_start..index]);
    if name.is_empty() || !line[index..].starts_with("]:") {
        return None;
    }
    index += 2;
    while line[index..].starts_with([' ', '\t']) {
        index += 1;
    }
    let angle = line[index..].starts_with('<');
    if angle {
        index += 1;
    }
    let start = index;
    let mut depth = 0;
    while index < line.len() {
        let ch = line[index..].chars().next()?;
        if ch == '\\' {
            index += 1;
            index += line[index..].chars().next()?.len_utf8();
            continue;
        }
        if angle && ch == '>' || !angle && ch.is_whitespace() {
            break;
        }
        if ch == '\n' || ch == '\r' {
            return None;
        }
        if !angle && ch == '(' {
            depth += 1;
        }
        if !angle && ch == ')' {
            if depth == 0 {
                return None;
            }
            depth -= 1;
        }
        index += ch.len_utf8();
    }
    if index == start || depth != 0 || angle && !line[index..].starts_with('>') {
        return None;
    }
    let remainder = line[index + usize::from(angle)..].trim();
    if !remainder.is_empty() {
        let opening = remainder.chars().next()?;
        let closing = match opening {
            '\'' => '\'',
            '"' => '"',
            '(' => ')',
            _ => return None,
        };
        if remainder.len() < 2 || !remainder.ends_with(closing) {
            return None;
        }
    }
    Some(Definition {
        label: name,
        target: &line[start..index],
        start,
        end: index,
        angle,
    })
}

/// Precompute matching `[` -> `]` byte offsets in strictly O(n) time so
/// unmatched or deeply nested brackets never cause quadratic rescanning.
pub(super) fn bracket_matches(text: &str) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    let mut stack: Vec<usize> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() => {
                i += 1;
                i += text[i..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            b'[' => stack.push(i),
            b']' => {
                if let Some(open) = stack.pop() {
                    map.insert(open, i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    map
}

fn reference_use_mapped<'a>(
    text: &'a str,
    base_offset: usize,
    brackets: Option<&HashMap<usize, usize>>,
) -> Option<(String, &'a str, usize, bool)> {
    let (image, start) = if text.starts_with("![") {
        (true, 2)
    } else if text.starts_with('[') {
        (false, 1)
    } else {
        return None;
    };
    let close = match brackets {
        Some(map) => map
            .get(&(base_offset + start - 1))
            .copied()?
            .checked_sub(base_offset)?,
        None => closing_bracket(text, start)?,
    };
    let alt = &text[start..close];
    let mut end = close + 1;
    if text[end..].starts_with('(') {
        return None;
    }
    let name = if text[end..].starts_with('[') {
        let close = match brackets {
            Some(map) => map
                .get(&(base_offset + end))
                .copied()?
                .checked_sub(base_offset)?,
            None => closing_bracket(text, end + 1)?,
        };
        let explicit = &text[end + 1..close];
        end = close + 1;
        if explicit.is_empty() { alt } else { explicit }
    } else {
        alt
    };
    Some((label(name), alt, end, image))
}

fn code_span_end(text: &str) -> Option<usize> {
    let mut unmatched = 0u64;
    code_span_end_tracked(text, &mut unmatched)
}

fn code_span_end_tracked(text: &str, unmatched: &mut u64) -> Option<usize> {
    if !text.starts_with('`') {
        return None;
    }
    let width = text.bytes().take_while(|byte| *byte == b'`').count();
    if width <= 64 && (*unmatched & (1u64 << (width - 1))) != 0 {
        return Some(width);
    }
    let mut index = width;
    while index < text.len() {
        if text[index..].starts_with('`') {
            let closing = text[index..]
                .bytes()
                .take_while(|byte| *byte == b'`')
                .count();
            index += closing;
            if closing == width {
                return Some(index);
            }
        } else if text[index..].starts_with('\n')
            && text[index + 1..]
                .split('\n')
                .next()
                .is_some_and(|line| line.trim_matches([' ', '\t', '\r']).is_empty())
        {
            // A code span ends with its paragraph.
            break;
        } else {
            index += text[index..].chars().next()?.len_utf8();
        }
    }
    // Without a closing run of the same width the backticks are literal text
    // (CommonMark), not the start of code running to the end of the document:
    // `` A lone `tick `` must not hide the pictures after it.
    if width <= 64 {
        *unmatched |= 1u64 << (width - 1);
    }
    Some(width)
}

fn html_literal_end(text: &str) -> Option<usize> {
    if text.starts_with("<!--") {
        return Some(text.find("-->").map_or(text.len(), |end| end + 3));
    }
    if !text.starts_with('<') {
        return None;
    }
    if let Some(style) = style_block(text) {
        return Some(style.end);
    }
    let opening = html_reference(text)?;
    if ["pre", "code", "script"]
        .iter()
        .any(|tag| opening.name.eq_ignore_ascii_case(tag))
    {
        return Some(
            html_closing(text, opening.tag_end, opening.name).map_or(text.len(), |(_, end)| end),
        );
    }
    None
}

fn html_closing(text: &str, start: usize, tag: &str) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let prefix = format!("</{tag}");
    let mut index = start;
    while index + prefix.len() < bytes.len() {
        if bytes[index..index + prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
            && bytes
                .get(index + prefix.len())
                .is_some_and(|byte| html_space(*byte as char) || b"/>".contains(byte))
        {
            return html_tag_end(&text[index..]).map(|length| (index, index + length));
        }
        index += 1;
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HtmlAttributeKind {
    Src,
    Href,
    Poster,
    Srcset,
    Style,
    CssType,
    Alt,
}

struct HtmlAttribute {
    kind: HtmlAttributeKind,
    active: bool,
    start: usize,
    end: usize,
    value: std::ops::Range<usize>,
}

struct HtmlReference<'a> {
    name: &'a str,
    attributes: Vec<HtmlAttribute>,
    tag_end: usize,
}

impl HtmlReference<'_> {
    fn image_attribute(&self, kind: HtmlAttributeKind) -> bool {
        (self.name.eq_ignore_ascii_case("img") && kind == HtmlAttributeKind::Src)
            || kind == HtmlAttributeKind::Srcset
            || kind == HtmlAttributeKind::Poster
    }
}

fn html_space(character: char) -> bool {
    matches!(character, '\t' | '\n' | '\u{c}' | '\r' | ' ')
}

fn html_reference(text: &str) -> Option<HtmlReference<'_>> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'<') {
        return None;
    }
    let mut index = 1;
    if !bytes.get(index).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    while bytes
        .get(index)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || b"-:_".contains(byte))
    {
        index += 1;
    }
    let name = &text[1..index];
    let kinds: &[(&str, HtmlAttributeKind)] =
        if name.eq_ignore_ascii_case("img") || name.eq_ignore_ascii_case("source") {
            &[
                ("src", HtmlAttributeKind::Src),
                ("srcset", HtmlAttributeKind::Srcset),
                ("alt", HtmlAttributeKind::Alt),
            ]
        } else if name.eq_ignore_ascii_case("video") {
            &[
                ("src", HtmlAttributeKind::Src),
                ("poster", HtmlAttributeKind::Poster),
            ]
        } else if name.eq_ignore_ascii_case("audio") || name.eq_ignore_ascii_case("track") {
            &[("src", HtmlAttributeKind::Src)]
        } else if name.eq_ignore_ascii_case("a") {
            &[("href", HtmlAttributeKind::Href)]
        } else {
            &[]
        };
    if !bytes
        .get(index)
        .is_some_and(|byte| html_space(*byte as char) || b"/>".contains(byte))
    {
        return None;
    }
    let mut attributes: Vec<HtmlAttribute> = Vec::new();
    let mut seen = 0u8;
    while index < bytes.len() {
        while bytes
            .get(index)
            .is_some_and(|byte| html_space(*byte as char))
        {
            index += 1;
        }
        if text[index..].starts_with("/>") {
            index += 1;
        }
        if bytes.get(index) == Some(&b'>') {
            return Some(HtmlReference {
                name,
                attributes,
                tag_end: index + 1,
            });
        }
        let name_start = index;
        while bytes
            .get(index)
            .is_some_and(|byte| !html_space(*byte as char) && !b"=<>/\"'".contains(byte))
        {
            index += 1;
        }
        if index == name_start {
            return None;
        }
        let attribute_name = &text[name_start..index];
        while bytes
            .get(index)
            .is_some_and(|byte| html_space(*byte as char))
        {
            index += 1;
        }
        let mut value = index..index;
        if bytes.get(index) == Some(&b'=') {
            index += 1;
            while bytes
                .get(index)
                .is_some_and(|byte| html_space(*byte as char))
            {
                index += 1;
            }
            let quote = bytes
                .get(index)
                .copied()
                .filter(|byte| matches!(byte, b'\'' | b'"'));
            if quote.is_some() {
                index += 1;
            }
            let start = index;
            while let Some(byte) = bytes.get(index) {
                if quote == Some(*byte)
                    || quote.is_none() && (html_space(*byte as char) || *byte == b'>')
                {
                    break;
                }
                index += 1;
            }
            value = start..index;
            if quote.is_some() {
                if bytes.get(index).copied() != quote {
                    return None;
                }
                index += 1;
            }
        }
        let kind = if attribute_name.eq_ignore_ascii_case("style") {
            Some(HtmlAttributeKind::Style)
        } else if name.eq_ignore_ascii_case("style") && attribute_name.eq_ignore_ascii_case("type")
        {
            Some(HtmlAttributeKind::CssType)
        } else {
            kinds
                .iter()
                .find(|(wanted, _)| wanted.eq_ignore_ascii_case(attribute_name))
                .map(|(_, kind)| *kind)
        };
        if let Some(kind) = kind {
            let bit = 1u8 << (kind as u8);
            let active = seen & bit == 0;
            seen |= bit;
            attributes.push(HtmlAttribute {
                kind,
                active,
                start: name_start,
                end: index,
                value,
            });
        }
    }
    None
}

fn html_tag_end(text: &str) -> Option<usize> {
    let after = text.strip_prefix('<')?;
    let after = after.strip_prefix('/').unwrap_or(after);
    if !after
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic)
    {
        return None;
    }
    let mut quote = None;
    for (index, byte) in text.bytes().enumerate().skip(1) {
        match (quote, byte) {
            (Some(opening), closing) if opening == closing => quote = None,
            (None, b'\'' | b'"') => quote = Some(byte),
            (None, b'>') => return Some(index + 1),
            (None, b'<') => return None,
            _ => (),
        }
    }
    None
}

struct StyleBlock<'a> {
    opening: HtmlReference<'a>,
    body: std::ops::Range<usize>,
    end: usize,
    css: bool,
}

fn style_block(text: &str) -> Option<StyleBlock<'_>> {
    if !text
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("<style"))
    {
        return None;
    }
    let opening = html_reference(text)?;
    if !opening.name.eq_ignore_ascii_case("style") {
        return None;
    }
    let css = opening
        .attributes
        .iter()
        .find(|attribute| attribute.active && attribute.kind == HtmlAttributeKind::CssType)
        .is_none_or(|attribute| {
            let value = html_unescape(&text[attribute.value.clone()]);
            value.is_empty() || value.eq_ignore_ascii_case("text/css")
        });
    let start = opening.tag_end;
    if let Some((body_end, end)) = html_closing(text, start, "style") {
        return Some(StyleBlock {
            opening,
            body: start..body_end,
            end,
            css,
        });
    }
    Some(StyleBlock {
        opening,
        body: start..text.len(),
        end: text.len(),
        css,
    })
}

fn rewrite_css(
    source: &str,
    replacement: Replacements<'_>,
    visible: bool,
    attribute: bool,
) -> Option<String> {
    let decoded = if attribute {
        DecodedHtml::new(source)
    } else {
        DecodedHtml {
            text: Cow::Borrowed(source),
            offsets: None,
        }
    };
    let edits = css::edits(&decoded.text, replacement, visible, !attribute);
    if edits.is_empty() {
        return None;
    }
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    for edit in edits {
        let start = decoded.raw_offset(edit.range.start);
        let end = decoded.raw_offset(edit.range.end);
        result.push_str(&source[cursor..start]);
        if attribute {
            result.push_str(&html_escape(&edit.value));
        } else {
            result.push_str(&edit.value);
        }
        cursor = end;
    }
    result.push_str(&source[cursor..]);
    Some(result)
}

/// Decode one HTML character reference in attribute context. The shared HTML
/// table bounds named lookup; a malformed ampersand never scans the whole tail.
pub(crate) fn html_entity(value: &str) -> Option<(usize, [char; 2])> {
    let rest = value.strip_prefix('&')?;
    if let Some(numeric) = rest.strip_prefix('#') {
        let (digits, radix, prefix) = if let Some(hex) = numeric.strip_prefix(['x', 'X']) {
            (hex, 16, 3)
        } else {
            (numeric, 10, 2)
        };
        let mut number = 0u32;
        let mut count = 0;
        for character in digits.chars() {
            let Some(digit) = character.to_digit(radix) else {
                break;
            };
            number = number.saturating_mul(radix).saturating_add(digit);
            count += character.len_utf8();
        }
        if count == 0 {
            return None;
        }
        let end = prefix + count;
        let consumed = end + usize::from(value.as_bytes().get(end) == Some(&b';'));
        let character = if number == 0 {
            '\u{fffd}'
        } else {
            char::from_u32(number).unwrap_or('\u{fffd}')
        };
        let character = if (0x80..=0x9f).contains(&number) {
            markup5ever::data::C1_REPLACEMENTS[(number - 0x80) as usize].unwrap_or(character)
        } else {
            character
        };
        return Some((consumed, [character, '\0']));
    }
    let mut matched = None;
    for (index, character) in rest.char_indices() {
        if !character.is_ascii_alphanumeric() && character != ';' {
            break;
        }
        let end = index + character.len_utf8();
        let Some(&(first, second)) = markup5ever::data::NAMED_ENTITIES.get(&rest[..end]) else {
            break;
        };
        if first != 0 {
            matched = Some((end, first, second));
        }
    }
    let (end, first, second) = matched?;
    if !rest[..end].ends_with(';')
        && rest
            .as_bytes()
            .get(end)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'=')
    {
        return None;
    }
    Some((end + 1, [char::from_u32(first)?, char::from_u32(second)?]))
}

/// Attribute decoding can introduce srcset separators. Keep offsets into the
/// original spelling so replacing a URL leaves entities and descriptors intact.
struct DecodedHtml<'a> {
    text: Cow<'a, str>,
    offsets: Option<Vec<(usize, usize)>>,
}

impl<'a> DecodedHtml<'a> {
    fn new(source: &'a str) -> Self {
        Self::decode(source, true)
    }

    fn decode(source: &'a str, track_offsets: bool) -> Self {
        if !source.contains(['&', '\r', '\0']) {
            return Self {
                text: Cow::Borrowed(source),
                offsets: None,
            };
        }
        let mut text = String::with_capacity(source.len());
        let mut offsets = track_offsets.then(Vec::new);
        let mut index = 0;
        while index < source.len() {
            let rest = &source[index..];
            let character = rest.chars().next().unwrap();
            let (consumed, characters) = html_entity(rest).unwrap_or_else(|| {
                if character == '\r' {
                    (if rest.starts_with("\r\n") { 2 } else { 1 }, ['\n', '\0'])
                } else {
                    (
                        character.len_utf8(),
                        [
                            if character == '\0' {
                                '\u{fffd}'
                            } else {
                                character
                            },
                            '\0',
                        ],
                    )
                }
            });
            let start = text.len();
            for character in characters
                .into_iter()
                .filter(|character| *character != '\0')
            {
                text.push(character);
            }
            index += consumed;
            // Record only length changes. Srcset token boundaries cannot split
            // an entity's multiple code points: none of those expansions contain
            // ASCII whitespace or comma. Ordinary bytes need no offset table.
            if text.len() - start != consumed
                && let Some(offsets) = &mut offsets
            {
                offsets.push((text.len(), index));
            }
        }
        Self {
            text: Cow::Owned(text),
            offsets,
        }
    }

    fn raw_offset(&self, index: usize) -> usize {
        let Some(offsets) = &self.offsets else {
            return index;
        };
        let count = offsets.partition_point(|(decoded, _)| *decoded <= index);
        if count == 0 {
            index
        } else {
            let (decoded, raw) = offsets[count - 1];
            raw + (index - decoded)
        }
    }
}

fn html_unescape(value: &str) -> String {
    DecodedHtml::decode(value, false).text.into_owned()
}

struct SrcsetCandidate {
    url: std::ops::Range<usize>,
    end: usize,
    valid: bool,
}

/// Follow the HTML srcset token boundaries, including commas within URLs and
/// parentheses within descriptors. Invalid candidates retain their source text.
fn srcset_candidates(value: &str) -> impl Iterator<Item = SrcsetCandidate> + '_ {
    let bytes = value.as_bytes();
    let mut index = 0;
    std::iter::from_fn(move || {
        while bytes
            .get(index)
            .is_some_and(|byte| html_space(*byte as char) || *byte == b',')
        {
            index += 1;
        }
        if index == bytes.len() {
            return None;
        }
        let start = index;
        while bytes
            .get(index)
            .is_some_and(|byte| !html_space(*byte as char))
        {
            index += 1;
        }
        let mut end = index;
        let mut descriptors = [""; 3];
        let mut descriptor_count = 0;
        if bytes.get(end.wrapping_sub(1)) == Some(&b',') {
            while end > start && bytes[end - 1] == b',' {
                end -= 1;
            }
        } else {
            let mut descriptor_start = index;
            let mut in_parens = false;
            while index < bytes.len() {
                let byte = bytes[index];
                if !in_parens && (html_space(byte as char) || byte == b',') {
                    if descriptor_start < index && descriptor_count < descriptors.len() {
                        descriptors[descriptor_count] = &value[descriptor_start..index];
                        descriptor_count += 1;
                    }
                    index += 1;
                    descriptor_start = index;
                    if byte == b',' {
                        break;
                    }
                    continue;
                }
                if byte == b'(' {
                    in_parens = true;
                }
                if byte == b')' {
                    in_parens = false;
                }
                index += 1;
            }
            if descriptor_start < index
                && bytes.get(index - 1) != Some(&b',')
                && descriptor_count < descriptors.len()
            {
                descriptors[descriptor_count] = &value[descriptor_start..index];
                descriptor_count += 1;
            }
        }
        Some(SrcsetCandidate {
            url: start..end,
            end: index,
            valid: end > start && srcset_descriptors_valid(&descriptors[..descriptor_count]),
        })
    })
}

fn srcset_descriptors_valid(descriptors: &[&str]) -> bool {
    let (mut width, mut density, mut height) = (false, false, false);
    for descriptor in descriptors {
        let Some((suffix, number)) = descriptor
            .chars()
            .next_back()
            .map(|last| (last, &descriptor[..descriptor.len() - last.len_utf8()]))
        else {
            return false;
        };
        let positive_integer = || {
            !number.is_empty()
                && number.bytes().all(|byte| byte.is_ascii_digit())
                && number.bytes().any(|byte| byte != b'0')
        };
        match suffix {
            'w' if !width && !density && positive_integer() => width = true,
            'h' if !height && !density && positive_integer() => height = true,
            'x' if !width && !density && !height && valid_density(number) => density = true,
            _ => return false,
        }
    }
    !height || width
}

fn valid_density(value: &str) -> bool {
    // HTML's floating point grammar excludes leading '+', trailing '.', NaN,
    // and infinity even though Rust's float parser accepts some of them.
    let bytes = value.as_bytes();
    let mut index = usize::from(bytes.first() == Some(&b'-'));
    let start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    let integer = index > start;
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let fraction = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == fraction {
            return false;
        }
    } else if !integer {
        return false;
    }
    if bytes
        .get(index)
        .is_some_and(|byte| matches!(byte, b'e' | b'E'))
    {
        index += 1;
        if bytes
            .get(index)
            .is_some_and(|byte| matches!(byte, b'+' | b'-'))
        {
            index += 1;
        }
        let exponent = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == exponent {
            return false;
        }
    }
    index == bytes.len() && value.parse::<f64>().is_ok_and(|number| number >= 0.0)
}

fn srcset_destination(target: TargetRewrite<'_, '_>) -> String {
    let mut path = String::new();
    for character in html_file_path(target.path).chars() {
        if character.is_ascii_whitespace() || character == ',' {
            use std::fmt::Write;
            write!(path, "%{:02X}", character as u32).unwrap();
        } else {
            path.push(character);
        }
    }
    let mut result = html_escape(&path);
    result.push_str(target.suffix);
    result
}

enum AttributeEdit {
    Keep,
    Value(String),
    Remove,
}

fn html_target_edit(
    target: &str,
    replacement: Replacements<'_>,
    visible: bool,
    srcset: bool,
) -> AttributeEdit {
    if target.is_empty() {
        return AttributeEdit::Keep;
    }
    let render = |next: TargetRewrite<'_, '_>| {
        if next.path.is_empty() {
            AttributeEdit::Remove
        } else {
            AttributeEdit::Value(if srcset {
                srcset_destination(next)
            } else {
                next.html()
            })
        }
    };
    if let Some(next) = replacement.decoded(target, TargetSyntax::Html) {
        return render(next);
    }
    if visible {
        let split = TargetSyntax::Html.suffix_start(target);
        if let Some(path) = visible_target(&html_unescape(&target[..split])) {
            // A profile changes only the prefix of an existing URI; its percent
            // escapes already represent URI data, unlike a replacement filename.
            let mut next = html_escape(&path);
            next.push_str(&target[split..]);
            return AttributeEdit::Value(next);
        }
    }
    AttributeEdit::Keep
}

fn srcset_edit(
    target: &str,
    replacement: Replacements<'_>,
    visible: bool,
) -> (AttributeEdit, bool) {
    let decoded = DecodedHtml::new(target);
    let candidates = srcset_candidates(&decoded.text);
    let mut output = String::new();
    let mut cursor = 0;
    let mut changed = false;
    let mut surviving = false;
    let mut retained_invalid = false;
    for candidate in candidates {
        if !candidate.valid {
            retained_invalid = true;
            continue;
        }
        let start = decoded.raw_offset(candidate.url.start);
        let end = decoded.raw_offset(candidate.url.end);
        match html_target_edit(&target[start..end], replacement, visible, true) {
            AttributeEdit::Keep => surviving = true,
            AttributeEdit::Value(next) => {
                output.push_str(&target[cursor..start]);
                output.push_str(&next);
                cursor = end;
                changed = true;
                surviving = true;
            }
            AttributeEdit::Remove => {
                output.push_str(&target[cursor..start]);
                cursor = decoded.raw_offset(candidate.end);
                changed = true;
            }
        }
    }
    if !changed {
        (AttributeEdit::Keep, surviving)
    } else if !surviving && !retained_invalid {
        (AttributeEdit::Remove, false)
    } else {
        output.push_str(&target[cursor..]);
        (AttributeEdit::Value(output), surviving)
    }
}

fn rewrite_html_reference(
    source: &str,
    reference: &HtmlReference<'_>,
    replacement: Replacements<'_>,
    visible: bool,
) -> String {
    let mut edits = Vec::new();
    let mut removed = Vec::new();
    let mut surviving_image = false;
    for attribute in &reference.attributes {
        if !attribute.active {
            continue;
        }
        let target = &source[attribute.value.clone()];
        let (edit, surviving) = if attribute.kind == HtmlAttributeKind::Style {
            (
                rewrite_css(target, replacement, visible, true)
                    .map_or(AttributeEdit::Keep, AttributeEdit::Value),
                false,
            )
        } else if matches!(
            attribute.kind,
            HtmlAttributeKind::CssType | HtmlAttributeKind::Alt
        ) {
            (AttributeEdit::Keep, false)
        } else if attribute.kind == HtmlAttributeKind::Srcset {
            srcset_edit(target, replacement, visible)
        } else {
            let edit = html_target_edit(target, replacement, visible, false);
            let surviving = !matches!(edit, AttributeEdit::Remove)
                && !html_unescape(target).trim_matches(html_space).is_empty();
            (edit, surviving)
        };
        surviving_image |= reference.image_attribute(attribute.kind) && surviving;
        if matches!(edit, AttributeEdit::Remove) {
            removed.push(attribute.kind);
        }
        edits.push((attribute, edit));
    }
    if reference.name.eq_ignore_ascii_case("img") && !removed.is_empty() && !surviving_image {
        return String::new();
    }
    let mut result = String::with_capacity(reference.tag_end);
    let mut cursor = 0;
    for attribute in &reference.attributes {
        // Removing only the effective attribute would activate a later duplicate.
        // Remove its duplicate spellings as well; remapping leaves them untouched.
        if removed.contains(&attribute.kind) {
            result.push_str(&source[cursor..attribute.start]);
            cursor = attribute.end;
        } else if attribute.active
            && let Some((_, AttributeEdit::Value(next))) = edits
                .iter()
                .find(|(candidate, _)| candidate.start == attribute.start)
        {
            result.push_str(&source[cursor..attribute.value.start]);
            result.push_str(next);
            cursor = attribute.value.end;
        }
    }
    result.push_str(&source[cursor..reference.tag_end]);
    result
}

fn html_escape(value: &str) -> String {
    value
        .chars()
        .map(|ch| match ch {
            '&' => "&amp;".into(),
            '"' => "&quot;".into(),
            '\'' => "&#39;".into(),
            '<' => "&lt;".into(),
            '>' => "&gt;".into(),
            ch if ch.is_ascii_whitespace() || ch == '`' || ch == '=' => format!("&#{};", ch as u32),
            ch => ch.to_string(),
        })
        .collect()
}

fn destination(value: &str, angle: bool) -> String {
    let mut result = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '%' => result.push_str("%25"),
            '#' => result.push_str("%23"),
            '?' => result.push_str("%3F"),
            character
                if character.is_ascii_whitespace()
                    || matches!(character, '<' | '>' | '\\')
                    || !angle && matches!(character, '(' | ')' | '[' | ']' | '"' | '\'') =>
            {
                use std::fmt::Write;
                write!(result, "%{:02X}", character as u32).unwrap();
            }
            character => result.push(character),
        }
    }
    result
}

fn okf(metadata: &mut Map<String, Value>) {
    metadata.entry("type").or_insert_with(|| json!("Document"));
    if let Some(source) = metadata.remove("source") {
        metadata.entry("resource").or_insert(source);
    }
    let mut generated = json!({"by": format!("markitai/{VERSION}")});
    if let Some(value) = metadata.remove("markitai_processed")
        && let Some(timestamp) = value.as_str().and_then(utc_timestamp)
    {
        generated["at"] = timestamp.into();
    }
    // Existing unknown fields keep their values, matching the public mapping.
    // This also makes repeated profile application stable.
    metadata.entry("generated").or_insert(generated);
}

fn utc_timestamp(value: &str) -> Option<String> {
    let aware = DateTime::parse_from_rfc3339(value).ok().or_else(|| {
        ["%Y-%m-%d %H:%M:%S%.f%:z", "%Y-%m-%dT%H:%M:%S%.f%z"]
            .into_iter()
            .find_map(|format| DateTime::parse_from_str(value, format).ok())
    });
    if let Some(aware) = aware {
        return Some(
            aware
                .with_timezone(&Utc)
                .to_rfc3339_opts(SecondsFormat::Secs, true),
        );
    }
    let naive = ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f"]
        .into_iter()
        .find_map(|format| NaiveDateTime::parse_from_str(value, format).ok())
        .or_else(|| {
            NaiveDate::parse_from_str(value, "%Y-%m-%d")
                .ok()?
                .and_hms_opt(0, 0, 0)
        })?;
    let local = Local.from_local_datetime(&naive).earliest()?;
    Some(
        local
            .with_timezone(&Utc)
            .to_rfc3339_opts(SecondsFormat::Secs, true),
    )
}

#[derive(Default)]
struct LiteralContext {
    fence: Option<(u8, usize)>,
    html: Option<&'static str>,
}

impl LiteralContext {
    /// Opening and closing fence lines themselves are literal too.
    fn literal(&mut self, line: &str) -> bool {
        self.literal_with_html(line, true)
    }

    fn markdown_literal(&mut self, line: &str) -> bool {
        self.literal_with_html(line, false)
    }

    fn literal_with_html(&mut self, line: &str, protect_html_lines: bool) -> bool {
        let mut content = line.trim_start_matches([' ', '\t']);
        while let Some(rest) = content.strip_prefix('>') {
            content = rest.trim_start_matches(' ');
        }
        if protect_html_lines && let Some(tag) = self.html {
            if content.to_ascii_lowercase().contains(&format!("</{tag}>")) {
                self.html = None;
            }
            return true;
        }
        if protect_html_lines && self.fence.is_none() {
            let lower = content.to_ascii_lowercase();
            for tag in ["pre", "code", "script", "style"] {
                if lower.starts_with(&format!("<{tag}")) {
                    if !lower.contains(&format!("</{tag}>")) {
                        self.html = Some(tag);
                    }
                    return true;
                }
            }
        }
        let bytes = content.as_bytes();
        if let Some(&marker @ (b'`' | b'~')) = bytes.first() {
            let width = bytes.iter().take_while(|&&byte| byte == marker).count();
            let remaining = &content[width..];
            if let Some((opening, minimum)) = self.fence {
                if marker == opening && width >= minimum && remaining.trim().is_empty() {
                    self.fence = None;
                }
                return true;
            }
            if width >= 3 && (marker != b'`' || !remaining.contains('`')) {
                self.fence = Some((marker, width));
                return true;
            }
        }
        self.fence.is_some() || line.starts_with("    ") || line.starts_with('\t')
    }
}

fn yaml_quote_end(text: &str, start: usize, quote: u8) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    while let Some(&byte) = bytes.get(index) {
        if quote == b'"' && byte == b'\\' {
            index += 2;
        } else if byte == quote {
            if quote == b'\'' && bytes.get(index + 1) == Some(&quote) {
                index += 2;
            } else {
                return Some(index + 1);
            }
        } else {
            index += 1;
        }
    }
    None
}

fn yaml_colon(text: &str, start: usize, flow: bool) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    while let Some(&byte) = bytes.get(index) {
        match byte {
            b'\'' | b'"' => index = yaml_quote_end(text, index + 1, byte)?,
            b':' if flow || bytes.get(index + 1).is_none_or(u8::is_ascii_whitespace) => {
                return Some(index);
            }
            b'[' | b'{' | b']' | b'}' | b',' if flow => return None,
            b'#' if index == start || bytes[index - 1].is_ascii_whitespace() => return None,
            _ => index += 1,
        }
    }
    None
}

fn quoted_path(path: &str) -> String {
    let mut encoded = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"/._~-".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            use std::fmt::Write;
            write!(encoded, "%{byte:02X}").unwrap();
        }
    }
    encoded
}

fn yaml_flow_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0;
    let mut index = start;
    while let Some(&byte) = bytes.get(index) {
        match byte {
            b'\'' | b'"' => {
                index = yaml_quote_end(text, index + 1, byte)?;
                continue;
            }
            b'#' if index == start || bytes[index - 1].is_ascii_whitespace() => {
                index += text[index..].find('\n')?;
            }
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(index + 1);
                }
            }
            _ => (),
        }
        index += 1;
    }
    None
}

fn yaml_value_start(text: &str, mut index: usize) -> usize {
    let bytes = text.as_bytes();
    loop {
        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
            index += 1;
        }
        if !matches!(bytes.get(index), Some(b'!' | b'&')) {
            return index;
        }
        if text[index..].starts_with("!<") {
            let Some(end) = text[index..].find('>') else {
                return text.len();
            };
            index += end + 1;
        } else {
            while bytes
                .get(index)
                .is_some_and(|byte| !byte.is_ascii_whitespace())
            {
                index += 1;
            }
        }
    }
}

// Keep the source spelling around each scalar, including keys, comments and
// quoting. Block scalars and multiline prose are deliberately not path fields.
fn yaml_value_edits(
    text: &str,
    mut index: usize,
    flow: bool,
    replacement: Replacements<'_>,
    edits: &mut Vec<(usize, usize, String)>,
    depth: usize,
) -> usize {
    let bytes = text.as_bytes();
    index = yaml_value_start(text, index);
    if depth >= 64 {
        return text.len();
    }
    let start = index;
    let Some(&opening) = bytes.get(index) else {
        return index;
    };
    if opening == b'[' || opening == b'{' {
        let closing = if opening == b'[' { b']' } else { b'}' };
        index += 1;
        loop {
            while bytes
                .get(index)
                .is_some_and(|byte| byte.is_ascii_whitespace() || *byte == b',')
            {
                index += 1;
            }
            if bytes.get(index) == Some(&b'#') {
                if let Some(end) = text[index..].find('\n') {
                    index += end + 1;
                    continue;
                }
                return text.len();
            }
            if bytes.get(index) == Some(&closing) {
                return index + 1;
            }
            if opening == b'{' {
                let Some(colon) = yaml_colon(text, index, true) else {
                    return text.len();
                };
                index = colon + 1;
            }
            let end = yaml_value_edits(text, index, true, replacement, edits, depth + 1);
            if end <= index || end == text.len() {
                return text.len();
            }
            index = end;
        }
    }
    if matches!(opening, b'|' | b'>' | b'!' | b'&' | b'*' | b'#') {
        return text.len();
    }
    let quoted = matches!(opening, b'\'' | b'"');
    let end = if quoted {
        let Some(end) = yaml_quote_end(text, index + 1, opening) else {
            return text.len();
        };
        end
    } else {
        while let Some(&byte) = bytes.get(index) {
            if flow && matches!(byte, b',' | b']' | b'}')
                || byte == b'#' && (index == start || bytes[index - 1].is_ascii_whitespace())
            {
                break;
            }
            index += 1;
        }
        start + text[start..index].trim_end().len()
    };
    let token = &text[start..end];
    let value = if quoted {
        yaml_serde::from_str::<String>(token).ok()
    } else {
        Some(token.to_owned())
    };
    if let Some(value) = value {
        let decoded = unquote(&value);
        if let Some(next) = replacement.get(&decoded) {
            let next = if decoded == value {
                next.to_owned()
            } else {
                quoted_path(next)
            };
            let rendered = match opening {
                b'\'' => format!("'{}'", next.replace('\'', "''")),
                b'"' => serde_json::to_string(&next).unwrap(),
                _ if (!flow || !next.contains([',', '[', ']', '{', '}']))
                    && yaml_serde::from_str::<String>(&next).is_ok_and(|value| value == next) =>
                {
                    next
                }
                _ => serde_json::to_string(&next).unwrap(),
            };
            edits.push((start, end, rendered));
        }
    }
    end
}

fn frontmatter_prefix(source: &str, replacement: Replacements<'_>) -> Option<(String, usize)> {
    if matches!(replacement, Replacements::None) {
        return None;
    }
    let first = source.split_inclusive('\n').next()?;
    if first.trim_end_matches(['\r', '\n']) != "---" {
        return None;
    }
    let mut end = first.len();
    let mut closing = None;
    for line in source[first.len()..].split_inclusive('\n') {
        if matches!(line.trim_end_matches(['\r', '\n']), "---" | "...") {
            closing = Some((end, end + line.len()));
            break;
        }
        end += line.len();
    }
    let (content_end, prefix_end) = closing?;
    let content = &source[first.len()..content_end];
    if !matches!(
        yaml_serde::from_str::<yaml_serde::Value>(content),
        Ok(yaml_serde::Value::Mapping(_))
    ) {
        return Some((source[..prefix_end].to_owned(), prefix_end));
    }
    let mut output = first.to_owned();
    let mut block_indent = None;
    let mut multiline_quote = None;
    let mut cursor = 0;
    while cursor < content.len() {
        let line_start = cursor;
        cursor += content[cursor..]
            .find('\n')
            .map_or(content.len() - cursor, |end| end + 1);
        let mut line = &content[line_start..cursor];
        let indent = line.len() - line.trim_start_matches(' ').len();
        if let Some(quote) = multiline_quote {
            if yaml_quote_end(line, 0, quote).is_some() {
                multiline_quote = None;
            }
            output.push_str(line);
            continue;
        }
        if let Some(previous) = block_indent {
            if line.trim().is_empty() || indent > previous {
                output.push_str(line);
                continue;
            }
            block_indent = None;
        }
        let mut start = indent;
        let sequence = line[start..].starts_with("- ");
        while line[start..].starts_with("- ") {
            start += 2;
        }
        let value_start = if line[start..].starts_with(['[', '{']) {
            Some(start)
        } else {
            yaml_colon(line, start, false)
                .map(|colon| colon + 1)
                .or(sequence.then_some(start))
        };
        let Some(start) = value_start else {
            output.push_str(line);
            continue;
        };
        let start = yaml_value_start(line, start);
        if !line[start..].trim().is_empty()
            && !line[start..].starts_with(['\'', '"', '[', '{', '|', '>'])
            && content[cursor..]
                .lines()
                .find(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
                .is_some_and(|next| next.len() - next.trim_start_matches(' ').len() > indent)
        {
            block_indent = Some(indent);
            output.push_str(line);
            continue;
        }
        if line[start..].starts_with(['[', '{'])
            && let Some(end) = yaml_flow_end(&content[line_start..], start)
            && end > line.len()
        {
            let tail = &content[line_start + end..];
            cursor = line_start + end + tail.find('\n').map_or(tail.len(), |end| end + 1);
            line = &content[line_start..cursor];
        }
        match line.as_bytes().get(start).copied() {
            Some(b'|' | b'>') => block_indent = Some(indent),
            Some(quote @ (b'\'' | b'"')) if yaml_quote_end(line, start + 1, quote).is_none() => {
                multiline_quote = Some(quote);
            }
            _ => (),
        }
        let mut edits = Vec::new();
        yaml_value_edits(line, start, false, replacement, &mut edits, 0);
        let mut copied = 0;
        for (start, end, next) in edits {
            output.push_str(&line[copied..start]);
            output.push_str(&next);
            copied = end;
        }
        output.push_str(&line[copied..]);
    }
    output.push_str(&source[content_end..prefix_end]);
    Some((output, prefix_end))
}

fn transform(
    source: &str,
    visible: bool,
    wiki: bool,
    rag: bool,
    replacement: Replacements<'_>,
) -> String {
    let mut context = LiteralContext::default();
    let mut output = String::with_capacity(source.len());
    let mut removed = HashSet::new();
    if replacement.removes() {
        let mut context = LiteralContext::default();
        let mut cursor = 0;
        let mut seen = HashSet::new();
        while let Some((line, literal)) = next_content(source, &mut cursor, &mut context) {
            if !literal
                && let Some(definition) = definition(line)
                && seen.insert(definition.label.clone())
                && replacement
                    .decoded(definition.target, TargetSyntax::Markdown)
                    .is_some_and(|next| next.path.is_empty())
            {
                removed.insert(definition.label);
            }
        }
    }
    let mut cursor = 0;
    if let Some((prefix, end)) = frontmatter_prefix(source, replacement) {
        output.push_str(&prefix);
        cursor = end;
    }
    while let Some((line, literal)) = next_content(source, &mut cursor, &mut context) {
        if literal {
            output.push_str(line);
        } else if let Some(definition) = definition(line) {
            if removed.contains(&definition.label) {
                if line.ends_with('\n') {
                    output.push('\n');
                }
                continue;
            }
            let next = replacement
                .decoded(definition.target, TargetSyntax::Markdown)
                .map(|next| next.markdown(definition.angle))
                .or_else(|| visible.then(|| visible_target(definition.target)).flatten());
            if let Some(next) = next {
                output.push_str(&line[..definition.start]);
                output.push_str(&next);
                output.push_str(&line[definition.end..]);
            } else {
                output.push_str(line);
            }
        } else {
            output.push_str(&inline(line, visible, wiki, rag, replacement, &removed));
        }
    }
    output
}

struct Reference<'a> {
    alt: &'a str,
    target: &'a str,
    target_start: usize,
    target_end: usize,
    end: usize,
    image: bool,
    has_title: bool,
}

fn reference_mapped<'a>(
    text: &'a str,
    base_offset: usize,
    brackets: Option<&HashMap<usize, usize>>,
) -> Option<Reference<'a>> {
    let (image, start) = if text.starts_with("![") {
        (true, 2)
    } else if text.starts_with('[') {
        (false, 1)
    } else {
        return None;
    };
    let mut index = match brackets {
        Some(map) => map
            .get(&(base_offset + start - 1))
            .copied()?
            .checked_sub(base_offset)?,
        None => closing_bracket(text, start)?,
    };
    if !text[index..].starts_with("](") {
        return None;
    }
    let alt = &text[start..index];
    index += 2;
    while text[index..].starts_with([' ', '\t']) {
        index += 1;
    }
    let angle = text[index..].starts_with('<');
    if angle {
        index += 1;
    }
    let target_start = index;
    let mut parens = 0;
    while index < text.len() {
        let ch = text[index..].chars().next()?;
        if ch == '\\' {
            let after = index + 1;
            if let Some(next) = text[after..].chars().next()
                && (next.is_ascii_punctuation() || next.is_whitespace())
            {
                index = after + next.len_utf8();
                continue;
            }
        }
        if angle && ch == '>' || !angle && parens == 0 && (ch == ')' || ch.is_whitespace()) {
            break;
        }
        if !angle && ch == '(' {
            parens += 1;
        }
        if !angle && ch == ')' {
            if parens == 0 {
                break;
            }
            parens -= 1;
        }
        if ch == '\n' {
            return None;
        }
        index += ch.len_utf8();
    }
    let target_end = index;
    if angle {
        if !text[index..].starts_with('>') {
            return None;
        }
        index += 1;
    }
    let suffix_start = index;
    let mut quote = None;
    while index < text.len() {
        let ch = text[index..].chars().next()?;
        if ch == '\\' {
            index += 1;
            if let Some(next) = text[index..].chars().next() {
                index += next.len_utf8();
            }
            continue;
        }
        if let Some(opening) = quote {
            if ch == opening {
                quote = None;
            }
        } else if matches!(ch, '\'' | '"') {
            quote = Some(ch);
        } else if ch == ')' {
            return Some(Reference {
                alt,
                target: &text[target_start..target_end],
                target_start,
                target_end,
                end: index + 1,
                image,
                has_title: !text[suffix_start..index].trim().is_empty(),
            });
        } else if !ch.is_whitespace() {
            return None;
        }
        if ch == '\n' {
            return None;
        }
        index += ch.len_utf8();
    }
    None
}

fn unescape(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    let mut chars = value.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\'
            && chars
                .peek()
                .is_some_and(|ch| matches!(ch, '[' | ']' | '\\' | '(' | ')' | ' '))
        {
            output.push(chars.next().unwrap());
        } else {
            output.push(ch);
        }
    }
    output
}

fn unquote(value: &str) -> String {
    let mut output = Vec::with_capacity(value.len());
    let bytes = value.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let a = (bytes[i + 1] as char).to_digit(16);
            let b = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (a, b) {
                output.push((a * 16 + b) as u8);
                i += 3;
                continue;
            }
        }
        output.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&output).into_owned()
}

fn visible_target(target: &str) -> Option<String> {
    target
        .strip_prefix(".markitai/assets/")
        .map(|name| format!("assets/{name}"))
        .or_else(|| {
            target
                .strip_prefix(".markitai/assets\\")
                .map(|name| format!("assets\\{name}"))
        })
}

fn inline(
    line: &str,
    visible: bool,
    wiki: bool,
    rag: bool,
    replacement: Replacements<'_>,
    removed: &HashSet<String>,
) -> String {
    inline_nested(line, visible, wiki, rag, replacement, removed, 0)
}

fn inline_nested(
    line: &str,
    visible: bool,
    wiki: bool,
    rag: bool,
    replacement: Replacements<'_>,
    removed: &HashSet<String>,
    depth: usize,
) -> String {
    if depth >= 64 {
        return line.to_owned();
    }
    let brackets = (line.len() > 256 && memchr::memchr(b'[', line.as_bytes()).is_some())
        .then(|| bracket_matches(line));
    let mut cached_wiki_close: Option<usize> = None;
    let mut no_wiki_close = false;
    let mut unmatched_ticks = 0u64;
    let mut output = String::with_capacity(line.len());
    let mut index = 0;
    while index < line.len() {
        let end = index + plain_prefix::<true>(&line[index..]);
        if line[index..end].contains("\n\n") {
            unmatched_ticks = 0;
        }
        output.push_str(&line[index..end]);
        if end == line.len() {
            break;
        }
        index = end;
        let tail = &line[index..];
        if let Some(rest) = tail.strip_prefix('\\') {
            let amount = 1 + rest.chars().next().map(char::len_utf8).unwrap_or(0);
            output.push_str(&tail[..amount]);
            index += amount;
            continue;
        }
        if let Some(end) = code_span_end_tracked(tail, &mut unmatched_ticks) {
            output.push_str(&tail[..end]);
            index += end;
            continue;
        }
        if let Some(style) = style_block(tail) {
            output.push_str(&rewrite_html_reference(
                tail,
                &style.opening,
                replacement,
                visible,
            ));
            let body = &tail[style.body.clone()];
            if style.css {
                output.push_str(
                    &rewrite_css(body, replacement, visible, false)
                        .unwrap_or_else(|| body.to_owned()),
                );
            } else {
                output.push_str(body);
            }
            output.push_str(&tail[style.body.end..style.end]);
            index += style.end;
            continue;
        }
        if let Some(end) = html_literal_end(tail) {
            // The delimiters of an incomplete comment may overlap.
            // Only a full pair can enclose a page marker.
            if rag
                && let Some(comment) = tail[..end]
                    .strip_prefix("<!--")
                    .and_then(|s| s.strip_suffix("-->"))
                && let Some(number) = comment.trim().strip_prefix("Page number:").map(str::trim)
                && !number.is_empty()
                && number.bytes().all(|byte| byte.is_ascii_digit())
            {
                output.push_str(&format!("<!-- page: {number} -->"));
                index += end;
                continue;
            }
            if let Some(opening) = html_reference(tail) {
                output.push_str(&rewrite_html_reference(
                    tail,
                    &opening,
                    replacement,
                    visible,
                ));
                output.push_str(&tail[opening.tag_end..end]);
            } else {
                output.push_str(&tail[..end]);
            }
            index += end;
            continue;
        }
        if let Some(reference) = html_reference(tail) {
            output.push_str(&rewrite_html_reference(
                tail,
                &reference,
                replacement,
                visible,
            ));
            index += reference.tag_end;
            continue;
        }
        if let Some(end) = html_tag_end(tail) {
            output.push_str(&tail[..end]);
            index += end;
            continue;
        }
        if !no_wiki_close
            && let Some((rest, opening, image)) = tail
                .strip_prefix("![[")
                .map(|rest| (rest, "![[", true))
                .or_else(|| tail.strip_prefix("[[").map(|rest| (rest, "[[", false)))
        {
            let body_start = index + opening.len();
            let close_abs = if let Some(c) = cached_wiki_close.filter(|&c| c >= body_start) {
                Some(c)
            } else {
                match rest.find("]]") {
                    Some(end) => {
                        cached_wiki_close = Some(body_start + end);
                        Some(body_start + end)
                    }
                    None => {
                        no_wiki_close = true;
                        None
                    }
                }
            };
            if let Some(close_abs) = close_abs {
                let end = close_abs - body_start;
                let body = &rest[..end];
                let (target, alias) = body
                    .split_once('|')
                    .map_or((body, None), |(a, b)| (a, Some(b)));
                let replaced = replacement.decoded(target, TargetSyntax::Wiki);
                if replaced.is_some_and(|next| next.path.is_empty()) {
                    if !image {
                        output.push_str(alias.unwrap_or(target));
                    }
                    index += end + opening.len() + 2;
                    continue;
                }
                let new = replaced
                    .map(TargetRewrite::wiki)
                    .or_else(|| visible.then(|| visible_target(target)).flatten())
                    .unwrap_or_else(|| target.to_owned());
                output.push_str(&format!(
                    "{opening}{new}{}]]",
                    alias.map(|value| format!("|{value}")).unwrap_or_default()
                ));
                index += end + opening.len() + 2;
                continue;
            }
        }
        if !removed.is_empty()
            && let Some((name, alt, end, image)) =
                reference_use_mapped(tail, index, brackets.as_ref())
            && removed.contains(&name)
        {
            if !image {
                output.push_str(alt);
            }
            index += end;
            continue;
        }
        if let Some(reference) = reference_mapped(tail, index, brackets.as_ref()) {
            let replaced = replacement.decoded(reference.target, TargetSyntax::Markdown);
            if replaced.is_some_and(|next| next.path.is_empty()) {
                if !reference.image {
                    output.push_str(reference.alt);
                }
                index += reference.end;
                continue;
            }
            let target = replaced
                .map(|next| {
                    next.markdown(
                        reference.target_start > 0
                            && tail.as_bytes()[reference.target_start - 1] == b'<',
                    )
                })
                .or_else(|| visible.then(|| visible_target(reference.target)).flatten())
                .unwrap_or_else(|| reference.target.to_owned());
            if wiki && reference.image && target.starts_with("assets/") && !reference.has_title {
                let decoded = unquote(&unescape(&target))
                    .replace('|', "%7C")
                    .replace(']', "%5D");
                let alt = unescape(reference.alt);
                let alt = alt.trim();
                output.push_str(&format!(
                    "![[{decoded}{}]]",
                    if alt.is_empty() {
                        String::new()
                    } else {
                        format!("|{alt}")
                    }
                ));
            } else {
                if !reference.image && reference.alt.contains("![") {
                    output.push('[');
                    output.push_str(&inline_nested(
                        reference.alt,
                        visible,
                        wiki,
                        rag,
                        replacement,
                        removed,
                        depth + 1,
                    ));
                    output.push_str(&tail[1 + reference.alt.len()..reference.target_start]);
                } else {
                    output.push_str(&tail[..reference.target_start]);
                }
                output.push_str(&target);
                output.push_str(&tail[reference.target_end..reference.end]);
            }
            index += reference.end;
            continue;
        }
        let ch = tail.chars().next().unwrap();
        output.push(ch);
        index += ch.len_utf8();
    }
    output
}

/// Report inconsistent pipe-table columns without changing the table itself.
pub(crate) fn table_warnings(markdown: &str) -> Vec<String> {
    let mut context = LiteralContext::default();
    let mut warnings = Vec::new();
    let mut start = None;
    let mut width = 0;
    let mut mismatch = Vec::new();
    let flush = |start: &mut Option<usize>,
                 width: usize,
                 mismatch: &mut Vec<(usize, usize)>,
                 warnings: &mut Vec<String>| {
        if let Some(start) = start.take()
            && !mismatch.is_empty()
        {
            let detail = mismatch
                .iter()
                .take(3)
                .map(|(line, cells)| format!("line {line}: {cells}"))
                .collect::<Vec<_>>()
                .join(", ");
            warnings.push(format!("pipe table at line {start} has {width} header column(s) but inconsistent row(s) ({detail})"));
        }
        mismatch.clear();
    };
    for (index, line) in markdown.lines().enumerate() {
        if context.literal(line) || !line.trim_start().starts_with('|') {
            flush(&mut start, width, &mut mismatch, &mut warnings);
            continue;
        }
        let cells = table_cells(line);
        let count = cells.len();
        let delimiter = cells.iter().all(|cell| {
            let cell = cell.trim().trim_matches(':');
            !cell.is_empty() && cell.bytes().all(|byte| byte == b'-')
        });
        if start.is_none() {
            start = Some(index + 1);
            width = count;
        } else if width != count && !delimiter {
            mismatch.push((index + 1, count));
        }
    }
    flush(&mut start, width, &mut mismatch, &mut warnings);
    warnings
}

fn table_cells(line: &str) -> Vec<String> {
    let line = line.trim().strip_prefix('|').unwrap_or(line.trim());
    let line = line.strip_suffix('|').unwrap_or(line);
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut escaped = false;
    for ch in line.chars() {
        if ch == '|' && !escaped {
            cells.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
        if ch == '\\' {
            escaped = !escaped;
        } else {
            escaped = false;
        }
    }
    cells.push(current);
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rag_retains_short_comments_and_keeps_scanning() {
        let cfg = json!({"output":{"profile":"rag"}});
        let mut source = "先<!-->中<!--->后 <!----> <!-- Page number: 4 -->".to_string();
        apply(&mut source, &mut Map::new(), &cfg);
        assert_eq!(source, "先<!-->中<!--->后 <!----> <!-- page: 4 -->");
    }

    #[test]
    fn printed_contents_can_continue_in_the_middle_of_a_subsection() {
        let mut pages: Vec<_> = (1..=2)
            .map(|page| crate::PageSource {
                page,
                source: "text".into(),
                reason: String::new(),
            })
            .collect();
        let input = "<!-- Page number: 1 -->\n\n- [1. A](#1-a) — 3\n  - [1.1. B](#11-b) — 4\n\n<!-- Page number: 2 -->\n\n- [1.1.1. C](#111-c) — 4\n- [1.2. D](#12-d) — 5\n\nIntro";
        let joined = without_markers(input, &pages);
        assert!(
            joined.contains("4\n    - [1.1.1. C](#111-c) — 4\n  - [1.2. D]"),
            "{joined}"
        );
        pages[1].source = "ocr".into();
        assert!(without_markers(input, &pages).contains("4\n\n- [1.1.1. C]"));
        assert!(contents_depth("- [1.1. Adapt](https://example.org) — 5").is_none());
    }

    #[test]
    fn native_pdf_page_breaks_need_continuity_and_a_matching_block() {
        let mut pages: Vec<_> = (1..=3)
            .map(|page| crate::PageSource {
                page,
                source: "text".into(),
                reason: String::new(),
            })
            .collect();
        let first = "<!-- Page number: 1 -->\n\n";
        let second = "<!-- Page number: 2 -->\n\n";
        let third = "<!-- Page number: 3 -->\n\n";
        for (left, right) in [
            (
                "Lin（2001）分析了學生如何解決實際問題",
                "（見附錄），並說明學生的解題方法。",
            ),
            (
                "「問題解決」是這一教學單元的重點，",
                "「合作」則是學生共同訂立的學習目標。",
            ),
            (
                "1\\. 本章討論學生如何理解教師所提的問",
                "題，並說明他們如何應用知識。",
            ),
        ] {
            let text = format!("{first}{left}\n\n{second}{right}\n");
            assert_eq!(without_markers(&text, &pages), format!("{left}{right}\n"));
        }
        for (left, right) in [
            ("- A", "- B"),
            (
                "Anderson, L. (Café) introduced an alternative approach.",
                "*Journal of Examples, 42*, 1–2.",
            ),
            (
                "Research, evaluation (研究方法) and related work.",
                "Second page starts here.",
            ),
            ("- A\n- B", "    - literal"),
            ("- A\n- B", "### Heading\n\n- C"),
            ("- A\n- B", "<!-- note -->\n\n- C"),
            ("截然不同的兩段正文之間。", "保留原來的分段以及標點。"),
            ("前一段有明確的強制換行  ", "保留原來的分段以及標點。"),
            ("短標籤", "保留原來的分段以及標點。"),
            (
                "Section 1 這一段是跨欄顯示的圖表標題",
                "下一部分是另外一段獨立的正文。",
            ),
            (
                "图 6: 简化后的词频与模型估计概率的因果关系图",
                "基于词频统计的模型估计概率方法。",
            ),
            ("表一展示这份报告的各项细节", "下一部分关于数值的各项说明"),
            (
                "這一段有標點，但末行沒有結束",
                "表 1：下一頁的數據標題和樣本說明",
            ),
        ] {
            let text = format!("{first}{left}\n\n{second}{right}\n");
            assert_eq!(
                without_markers(&text, &pages),
                format!("{left}\n\n{right}\n")
            );
        }
        let separate = "- A\n- B\n\n- C\n";
        for turn in [
            third.to_string(),
            format!("{second}{third}"),
            "<!-- Slide number: 2 -->\n\n".into(),
        ] {
            let text = format!("{first}- A\n- B\n\n{turn}- C\n");
            assert_eq!(without_markers(&text, &pages), separate);
        }
        let text = format!("{first}- A\n- B\n\n{second}- C\n");
        assert_eq!(
            without_markers(&text.replace('\n', "\r\n"), &pages),
            "- A\r\n- B\r\n- C\r\n"
        );
        assert_eq!(without_markers(&text[first.len()..], &pages), separate);
        let literal = format!("```md\n{text}```\n");
        assert_eq!(without_markers(&literal, &pages), literal);
        pages[1].source = "ocr".into();
        assert_eq!(without_markers(&text, &pages), separate);
    }

    #[test]
    fn page_markers_are_optional_without_erasing_literal_examples_or_other_comments() {
        let literals = "```html\n<!-- Slide number: 8 -->\n<!-- Page number: 8 -->\n```\n\n    <!-- Slide number: 9 -->\n\n`example\n<!-- Page number: 10 -->\nend`\n\n<pre>\n<!-- Slide number: 11 -->\n</pre>\n\n<!-- Hidden slide -->\n<!-- Page number: not-a-number -->\n<!-- Slide number: 0 -->\n<!-- Slide number: 12 --> trailing text\n";
        let source = format!(
            "<!-- Slide number: 1 -->\n# Title\n\n<!-- Slide number: 2 -->\n\n{literals}<!-- Slide number: 3 -->"
        );
        let expected = format!("# Title\n\n{literals}");
        assert_eq!(remove_page_markers(&source), expected);
        assert_eq!(remove_page_markers(&expected), expected);
        // PDF pages: no blank-line residue at the start, between pages or at the end.
        assert_eq!(
            remove_page_markers(
                "<!-- Page number: 1 -->\n\nFirst\n\n<!-- Page number: 2 -->\n\n<!-- Page number: 3 -->\n\nLast\n\n<!-- Page number: 4 -->\n"
            ),
            "First\n\nLast\n"
        );
        assert_eq!(
            remove_page_markers("Text without markers\n\n\n"),
            "Text without markers\n\n\n"
        );
        assert_eq!(
            remove_page_markers(
                "<!-- Slide number: 1 -->\r\n\r\nBody\r\n\r\n<!-- Page number: 2 -->\r\n"
            ),
            "Body\r\n"
        );
        let yaml = "---\ntitle: |\n  <!-- Slide number: 1 -->\n---\n";
        assert_eq!(
            remove_page_markers(&format!("{yaml}<!-- Page number: 2 -->\n\nBody")),
            format!("{yaml}Body")
        );
    }

    fn paths(entries: &[(&str, &str)]) -> HashMap<String, String> {
        entries
            .iter()
            .map(|(from, to)| ((*from).into(), (*to).into()))
            .collect()
    }

    #[test]
    fn html_media_attributes_rewrite_together_without_rewriting_other_attributes() {
        let mapping = paths(&[
            ("assets/a.png", "assets/b.png"),
            ("assets/b.png", "assets/c.png"),
        ]);
        let source = "<IMG SRC='assets/a.png?v=1&amp;x=2#f' srcset=\"assets/a.png 1x, assets/b.png 2x\" data-src='assets/a.png'>\n<source src='assets/a.png' srcset='assets/b.png 640w'>\n<video src='assets/a.png' poster='assets/b.png'></video><audio src=assets/a.png></audio><track src='assets/a.png'><a href='assets/b.png'>link</a>";
        let expected = "<IMG SRC='assets/b.png?v=1&amp;x=2#f' srcset=\"assets/b.png 1x, assets/c.png 2x\" data-src='assets/a.png'>\n<source src='assets/b.png' srcset='assets/c.png 640w'>\n<video src='assets/b.png' poster='assets/c.png'></video><audio src=assets/b.png></audio><track src='assets/b.png'><a href='assets/c.png'>link</a>";
        assert_eq!(rewrite_asset_references(source, &mapping), expected);
    }

    #[test]
    fn srcset_commas_are_url_data_until_the_html_candidate_boundary() {
        let mapping = paths(&[
            ("assets/a,b.png", "assets/new,copy.png"),
            ("assets/b.png", "assets/new.png"),
        ]);
        let source = "<img srcset='data:image/svg+xml,%3Csvg%3E,%3C/svg%3E 1x, assets/a,b.png 2x, https://example.test/a,b.png 3x, assets/b.png, assets/a,b.png'>";
        let expected = "<img srcset='data:image/svg+xml,%3Csvg%3E,%3C/svg%3E 1x, assets/new%2Ccopy.png 2x, https://example.test/a,b.png 3x, assets/new.png, assets/new%2Ccopy.png'>";
        assert_eq!(rewrite_asset_references(source, &mapping), expected);
        // No intervening whitespace means this is one URL, not two candidates.
        let one_url = "<source srcset='assets/b.png,assets/b.png'>";
        assert_eq!(rewrite_asset_references(one_url, &mapping), one_url);
    }

    #[test]
    fn srcset_entities_create_boundaries_but_percent_data_and_suffixes_stay_distinct() {
        let mapping = paths(&[
            ("assets/a#b.png", "assets/new#?.png"),
            ("assets/a&num;b.png", "assets/literal.png"),
            ("assets/a,b.png", "assets/comma.png"),
        ]);
        let source = "<img srcset='assets/a%23b.png&#35;v?x=1&amp;y=2&#32;1x&#44; assets/a&amp;num;b.png&Tab;2x, assets/a&comma;b.png 3x'>";
        let expected = "<img srcset='assets/new%23%3F.png&#35;v?x=1&amp;y=2&#32;1x&#44; assets/literal.png&Tab;2x, assets/comma.png 3x'>";
        assert_eq!(rewrite_asset_references(source, &mapping), expected);
        assert_eq!(
            rewrite_asset_target(
                "<img srcset='assets/a%2520b.png 1x'>",
                "assets/a%20b.png",
                "assets/p%20q.png"
            ),
            "<img srcset='assets/p%2520q.png 1x'>"
        );
    }

    #[test]
    fn replacement_names_are_safe_in_unquoted_media_and_srcset_attributes() {
        let source = "<img srcset=assets/a.png><video src=assets/a.png></video>";
        let result = rewrite_asset_target(source, "assets/a.png", "assets/a b,%.png");
        assert_eq!(
            result,
            "<img srcset=assets/a%20b%2C%25.png><video src=assets/a&#32;b,%25.png></video>"
        );
        let document = scraper::Html::parse_fragment(&result);
        let selector = scraper::Selector::parse("img,video").unwrap();
        let attributes: Vec<_> = document
            .select(&selector)
            .map(|element| {
                (
                    element.value().name(),
                    element.value().attrs().collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(
            attributes,
            vec![
                ("img", vec![("srcset", "assets/a%20b%2C%25.png")]),
                ("video", vec![("src", "assets/a b,%25.png")])
            ]
        );
    }

    #[test]
    fn html_replacement_filenames_keep_url_significant_controls_and_backslashes() {
        let result = rewrite_asset_target(
            "<video src='assets/a.png' poster='assets/a.png'><img srcset='assets/a.png 1x'>",
            "assets/a.png",
            "assets/a\\b\tc\nd\re.png ",
        );
        assert_eq!(
            result,
            "<video src='assets/a%5Cb%09c%0Ad%0De.png%20' poster='assets/a%5Cb%09c%0Ad%0De.png%20'><img srcset='assets/a%5Cb%09c%0Ad%0De.png%20 1x'>"
        );
        let parsed = url::Url::parse("file:///tmp/out/")
            .unwrap()
            .join("assets/a%5Cb%09c%0Ad%0De.png%20")
            .unwrap();
        assert_eq!(unquote(parsed.path()), "/tmp/out/assets/a\\b\tc\nd\re.png ");
    }

    #[test]
    fn srcset_invalid_descriptors_remain_literal_and_valid_ones_remap() {
        for descriptor in [
            "", "1x", "0x", "-0x", ".5x", "1e+2x", "20w", "20w 30h", "30h 20w",
        ] {
            let source = format!("<img srcset='assets/a.png {descriptor}'>");
            let expected = format!("<img srcset='assets/b.png {descriptor}'>");
            assert_eq!(
                rewrite_asset_target(&source, "assets/a.png", "assets/b.png"),
                expected,
                "{descriptor}"
            );
            assert!(has_image_references(&source), "{descriptor}");
        }
        for descriptor in [
            "+1x",
            "NaNx",
            "infx",
            "1.x",
            "-1x",
            "0w",
            "1x 2x",
            "1w 1x",
            "2h",
            "1.5w",
            "future(a,b)",
        ] {
            let source = format!("<img srcset='assets/a.png {descriptor}'>");
            assert_eq!(
                rewrite_asset_target(&source, "assets/a.png", "assets/b.png"),
                source,
                "{descriptor}"
            );
            assert!(!has_image_references(&source), "{descriptor}");
        }
        assert_eq!(
            rewrite_asset_target(
                "<img srcset='assets/a.png future(a,b), assets/a.png 2x'>",
                "assets/a.png",
                "assets/b.png"
            ),
            "<img srcset='assets/a.png future(a,b), assets/b.png 2x'>"
        );
    }

    #[test]
    fn first_html_attribute_wins_even_when_bare_empty_or_differently_cased() {
        for source in [
            "<img src SRC='assets/a.png'>",
            "<img src='' src='assets/a.png'>",
            "<img SRCSET srcset='assets/a.png 1x'>",
            "<video poster='' POSTER='assets/a.png'></video>",
        ] {
            assert_eq!(
                rewrite_asset_target(source, "assets/a.png", "assets/b.png"),
                source
            );
            assert!(!has_image_references(source), "{source}");
        }
        assert_eq!(
            rewrite_asset_target(
                "<img src='assets/a.png' SRC='assets/a.png' srcset='assets/a.png 2x'>",
                "assets/a.png",
                "assets/b.png"
            ),
            "<img src='assets/b.png' SRC='assets/a.png' srcset='assets/b.png 2x'>"
        );
    }

    #[test]
    fn filtering_one_html_source_keeps_other_candidates_and_media_elements() {
        assert_eq!(
            rewrite_asset_target(
                "<img src='assets/a.png' srcset='assets/a.png 1x, assets/b.png 2x'>",
                "assets/a.png",
                ""
            ),
            "<img  srcset=' assets/b.png 2x'>"
        );
        assert_eq!(
            rewrite_asset_target(
                "<img src='assets/b.png' srcset='assets/a.png 1x, assets/a.png 2x'>",
                "assets/a.png",
                ""
            ),
            "<img src='assets/b.png' >"
        );
        assert_eq!(
            rewrite_asset_target(
                "<img src='assets/a.png' srcset='assets/a.png 2x'>",
                "assets/a.png",
                ""
            ),
            ""
        );
        let result = rewrite_asset_target(
            "<video src='assets/a.png' SRC='assets/resurrect.mp4' poster='assets/b.png' controls></video><source srcset='assets/a.png 1x'><track src='assets/a.png' label='keep'>",
            "assets/a.png",
            "",
        );
        assert_eq!(
            result,
            "<video   poster='assets/b.png' controls></video><source ><track  label='keep'>"
        );
        assert!(has_image_references(&result));
    }

    #[test]
    fn image_enrichment_distinguishes_posters_and_srcset_from_audio_video_and_tracks() {
        for source in [
            "<audio src='assets/a.png'>",
            "<video src='assets/a.png'>",
            "<source src='assets/a.png'>",
            "<track src='assets/a.png'>",
            "<img data-src='assets/a.png'>",
        ] {
            assert!(!has_image_references(source), "{source}");
        }
        for source in [
            "<video poster='assets/a.png'>",
            "<source srcset='assets/a.png 2x'>",
            "<img srcset='assets/a.png'>",
        ] {
            assert!(has_image_references(source), "{source}");
        }
        assert!(has_image_references("<img srcset='assets/a.png\u{b}1x'>"));
    }

    #[test]
    fn media_rewriting_keeps_code_comments_frontmatter_and_unrelated_attributes() {
        let source = "---\nexample: |\n  <img srcset='assets/a.png 1x'>\nquoted: \"<video src='assets/a.png'>\"\n---\n`<source srcset='assets/a.png 1x'>`\n```html\n<img srcset='assets/a.png 1x'>\n```\n    <audio src='assets/a.png'>\n<!-- <img srcset='assets/a.png 1x'> -->\n<pre><video poster='assets/a.png'></pre>\n<script>\"<img srcset='assets/a.png 1x'>\"</script>\n<style>body { background: url(assets/a.png); }</style>\n<div title=\"<img srcset='assets/a.png 1x'>\" style='background:url(assets/a.png)'></div>\n";
        assert_eq!(
            rewrite_asset_target(source, "assets/a.png", "assets/b.png"),
            source
                .replace(
                    "background: url(assets/a.png)",
                    "background: url(assets/b.png)"
                )
                .replace(
                    "style='background:url(assets/a.png)'",
                    "style='background:url(assets/b.png)'"
                )
        );
        let source = "<StYlE>url(assets/a.png)</sTyLe><img srcset='assets/a.png 1x'>";
        assert_eq!(
            rewrite_asset_target(source, "assets/a.png", "assets/b.png"),
            "<StYlE>url(assets/a.png)</sTyLe><img srcset='assets/b.png 1x'>"
        );
        let source =
            "<CoDe>\n<img srcset='assets/a.png 1x'>\n</cOdE><source srcset='assets/a.png 2x'>";
        assert_eq!(
            rewrite_asset_target(source, "assets/a.png", "assets/b.png"),
            "<CoDe>\n<img srcset='assets/a.png 1x'>\n</cOdE><source srcset='assets/b.png 2x'>"
        );
        assert!(has_image_references(source));
    }

    #[test]
    fn media_identity_and_visible_profiles_preserve_existing_uri_spelling() {
        let source = "<img srcset='assets/%61.png?x=1&amp;y=2#f 1x'><source src=assets/%61.png>";
        assert_eq!(
            rewrite_asset_references(source, &paths(&[("assets/a.png", "assets/a.png")])),
            source
        );
        let source = "<img srcset='.markitai/assets/a%20b.png 1x, .markitai/assets/a%2520b.png 2x'><video src='.markitai/assets/a%23b.png?v=%20&amp;a=1'>";
        assert_eq!(
            profile(source, "rag", false),
            "<img srcset='assets/a%20b.png 1x, assets/a%2520b.png 2x'><video src='assets/a%23b.png?v=%20&amp;a=1'>"
        );
    }

    #[test]
    fn html_character_references_match_attribute_context_without_redecoding() {
        for source in [
            "a&amp;num;b",
            "a&amp=1",
            "a&amp!",
            "a&#35b",
            "a&#x80;",
            "a&fjlig;b",
            "a&NotEqualTilde;b",
            "a&#0;b",
            "a&#xD800;b",
            "a&#9999999999999999999999;b",
            "a\r\nb",
        ] {
            let html = scraper::Html::parse_fragment(&format!("<img src='{source}'>"));
            let selector = scraper::Selector::parse("img").unwrap();
            let decoded = html
                .select(&selector)
                .next()
                .unwrap()
                .value()
                .attr("src")
                .unwrap();
            assert_eq!(html_unescape(source), decoded, "{source}");
        }
    }

    #[test]
    fn bulk_references_use_original_destinations_and_keep_titles_aliases_and_prose() {
        let replacements = paths(&[
            ("assets/a.png", "assets/b.png"),
            ("assets/b.png", "assets/c.png"),
        ]);
        let input = "![a](assets/a.png \"assets/a.png\") [b](assets/b.png)\n![ref][picture]\n[picture]: <assets/a.png> 'Keep title'\n![[assets/a.png|Alias]] [[assets/b.png|Download]]\n<img src='assets/a.png' alt='assets/a.png'> <a href=\"assets/b.png\">assets/a.png</a>\nPlain assets/a.png; ![long](assets/a.png.extra)\n";
        let expected = "![a](assets/b.png \"assets/a.png\") [b](assets/c.png)\n![ref][picture]\n[picture]: <assets/b.png> 'Keep title'\n![[assets/b.png|Alias]] [[assets/c.png|Download]]\n<img src='assets/b.png' alt='assets/a.png'> <a href=\"assets/c.png\">assets/a.png</a>\nPlain assets/a.png; ![long](assets/a.png.extra)\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
    }

    #[test]
    fn encoded_destinations_decode_once_and_matching_is_case_sensitive() {
        let replacements = paths(&[
            ("assets/a b.png", "assets/空 格.png"),
            ("assets/a%20b.png", "assets/literal-percent.png"),
            ("assets/a&b.png", "assets/entity.png"),
        ]);
        let input = "![](<assets/a b.png>) ![](assets/a%20b.png) ![](assets/a%2520b.png) ![](assets/A%20b.png)\n![[assets/a%20b.png|保留]]\n<img src='assets/a&amp;b.png'>\n";
        let result = rewrite_asset_references(input, &replacements);
        assert_eq!(
            result,
            "![](<assets/空%20格.png>) ![](assets/空%20格.png) ![](assets/literal-percent.png) ![](assets/A%20b.png)\n![[assets/空 格.png|保留]]\n<img src='assets/entity.png'>\n"
        );
    }

    #[test]
    fn frontmatter_paths_rewrite_without_reserializing_keys_comments_or_examples() {
        let replacements = paths(&[
            ("assets/a.png", "assets/b.png"),
            ("assets/b.png", "assets/c.png"),
            ("assets/a b.png", "assets/新 图.png"),
        ]);
        let input = "---\r\nscreenshot: assets/a.png # keep\r\nquoted: 'assets/a.png'\r\nencoded: \"assets/a%20b.png\"\r\nassets/a.png: unchanged\r\ncaption: \"Use assets/a.png here\"\r\nnested:\r\n  image: assets/b.png\r\nimages:\r\n  - assets/a.png\r\nflow: [assets/a.png, {image: 'assets/b.png'}]\r\nmulti: [assets/a.png, # keep comment\r\n  assets/b.png]\r\n---\r\nscreenshot: assets/a.png\r\n";
        let expected = "---\r\nscreenshot: assets/b.png # keep\r\nquoted: 'assets/b.png'\r\nencoded: \"assets/%E6%96%B0%20%E5%9B%BE.png\"\r\nassets/a.png: unchanged\r\ncaption: \"Use assets/a.png here\"\r\nnested:\r\n  image: assets/c.png\r\nimages:\r\n  - assets/b.png\r\nflow: [assets/b.png, {image: 'assets/c.png'}]\r\nmulti: [assets/b.png, # keep comment\r\n  assets/c.png]\r\n---\r\nscreenshot: assets/a.png\r\n";
        let result = rewrite_asset_references(input, &replacements);
        assert_eq!(result, expected);
        let yaml = result
            .strip_prefix("---\r\n")
            .unwrap()
            .split_once("\r\n---")
            .unwrap()
            .0;
        let parsed: Value = yaml_serde::from_str(yaml).unwrap();
        assert_eq!(parsed["screenshot"], "assets/b.png");
    }

    #[test]
    fn yaml_literals_and_multiline_prose_remain_byte_exact() {
        let input = "---\nliteral: |\n  image: assets/a.png\n  ![](assets/a.png)\nfolded: >-\n  assets/a.png\nanchored: &example |\n  image: assets/a.png\nquoted: \"first line\n  image: assets/a.png\n  final line\"\nplain: first line\n  assets/a.png\ncontinued: assets/a.png\n  is an example\nactual: assets/a.png\n---\n";
        let expected = input.replacen("actual: assets/a.png", "actual: assets/b.png", 1);
        assert_eq!(
            rewrite_asset_references(input, &paths(&[("assets/a.png", "assets/b.png")])),
            expected
        );
        let malformed = "---\nimage: [assets/a.png\n---\n![](assets/a.png)\n";
        assert_eq!(
            rewrite_asset_references(malformed, &paths(&[("assets/a.png", "assets/b.png")])),
            "---\nimage: [assets/a.png\n---\n![](assets/b.png)\n"
        );
    }

    #[test]
    fn unchanged_mappings_preserve_encoded_and_escaped_destination_spelling() {
        let input = "---\nimage: 'assets/a%2epng' # spelling\n---\n![](<assets/a%2epng>) ![](assets/a\\(b\\).png)\n[ref]: assets/a%2epng \"title\"\n![[assets/a%2epng|Alias]]\n<img src='assets/a&#38;b.png'>\n";
        let replacements = paths(&[
            ("assets/a.png", "assets/a.png"),
            ("assets/a(b).png", "assets/a(b).png"),
            ("assets/a&b.png", "assets/a&b.png"),
        ]);
        assert_eq!(rewrite_asset_references(input, &replacements), input);
    }

    #[test]
    fn replacement_percent_names_remain_distinct_from_space_names_in_each_syntax() {
        let replacements = paths(&[
            ("assets/percent.png", "assets/a%20b.png"),
            ("assets/space.png", "assets/a b.png"),
            ("assets/a%20b.png", "assets/a%20b.png"),
            ("assets/a b.png", "assets/a b.png"),
        ]);
        let input = "![](assets/percent.png) ![](assets/space.png)\n[percent]: <assets/percent.png>\n![[assets/percent.png|Percent]] [[assets/space.png|Space]]\n<img src='assets/percent.png'> <a href='assets/space.png'>Space</a>\n![](assets/%61%2520b.png) ![](assets/a%20b.png)\n";
        let expected = "![](assets/a%2520b.png) ![](assets/a%20b.png)\n[percent]: <assets/a%2520b.png>\n![[assets/a%2520b.png|Percent]] [[assets/a b.png|Space]]\n<img src='assets/a%2520b.png'> <a href='assets/a&#32;b.png'>Space</a>\n![](assets/%61%2520b.png) ![](assets/a%20b.png)\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
        assert_eq!(
            profile(
                "![](.markitai/assets/a%20b.png) <img src='.markitai/assets/a%20b.png'>",
                "rag",
                false
            ),
            "![](assets/a%20b.png) <img src='assets/a%20b.png'>"
        );
    }

    #[test]
    fn uri_suffixes_survive_bulk_collisions_without_chained_mapping() {
        let replacements = paths(&[
            ("assets/a.svg", "assets/b.svg"),
            ("assets/b.svg", "assets/c.svg"),
        ]);
        let input = "![crop](assets/a.svg?size=2%20x#view \"Keep title\") [next](assets/b.svg#page=2)\n[ref]: <assets/a.svg#view> 'Title'\n![[assets/a.svg#view|Alias]] [[assets/b.svg?dl=1#top|File]]\n<img src='assets/a.svg?x=1&amp;y=%23keep#v' alt='assets/a.svg'> <a href=\"assets/b.svg#top\">Download</a>\n![](assets/a.svg.extra#view)\n`![](assets/a.svg#view)`\n";
        let expected = "![crop](assets/b.svg?size=2%20x#view \"Keep title\") [next](assets/c.svg#page=2)\n[ref]: <assets/b.svg#view> 'Title'\n![[assets/b.svg#view|Alias]] [[assets/c.svg?dl=1#top|File]]\n<img src='assets/b.svg?x=1&amp;y=%23keep#v' alt='assets/a.svg'> <a href=\"assets/c.svg#top\">Download</a>\n![](assets/a.svg.extra#view)\n`![](assets/a.svg#view)`\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
    }

    #[test]
    fn literal_uri_marker_filenames_are_encoded_before_original_suffixes() {
        let replacements = paths(&[("assets/a#b?.png", "assets/c#d?%.png")]);
        let input = "![](<assets/a%23b%3F.png?raw=%2523#view>)\n[ref]: assets/a%23b%3F.png#part \"Title\"\n![[assets/a%23b%3F.png#view|Alias]]\n<img src='assets/a%23b%3F.png?x=%26&amp;y=2#v'>\n";
        let expected = "![](<assets/c%23d%3F%25.png?raw=%2523#view>)\n[ref]: assets/c%23d%3F%25.png#part \"Title\"\n![[assets/c%23d%3F%25.png#view|Alias]]\n<img src='assets/c%23d%3F%25.png?x=%26&amp;y=2#v'>\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
        assert_eq!(
            rewrite_asset_target(input, "assets/a#b?.png", "assets/c#d?%.png"),
            expected
        );
    }

    #[test]
    fn encoded_filename_markers_are_distinct_from_uri_delimiters() {
        let replacements = paths(&[
            ("assets/a.png", "assets/base.png"),
            ("assets/a.png#view", "assets/literal#view"),
            ("assets/a.png?query", "assets/literal?query"),
            ("assets/a.png%23view", "assets/percent%23view"),
        ]);
        let input = "![](assets/a.png#view) ![](assets/a.png%23view) ![](assets/a.png?query) ![](assets/a.png%3Fquery) ![](assets/a.png%2523view)\n";
        let expected = "![](assets/base.png#view) ![](assets/literal%23view) ![](assets/base.png?query) ![](assets/literal%3Fquery) ![](assets/percent%2523view)\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
    }

    #[test]
    fn syntax_escaped_uri_separators_keep_original_suffix_bytes() {
        let replacements = paths(&[("assets/a&b.png", "assets/c&d#?.png")]);
        let input = "<img src='assets/a&amp;b.png&#35;view?x=%23'>\n<a href=\"assets/a&#38;b.png&#0000000000000000063;x=1&amp;y=2#v\">x</a>\n<img src='assets/a&amp;b.png&quest;x=1&num;view'>\n![](assets/a&b.png\\#view) ![](assets/a&b.png\\?x=%3F#v)\n";
        let expected = "<img src='assets/c&amp;d%23%3F.png&#35;view?x=%23'>\n<a href=\"assets/c&amp;d%23%3F.png&#0000000000000000063;x=1&amp;y=2#v\">x</a>\n<img src='assets/c&amp;d%23%3F.png&quest;x=1&num;view'>\n![](assets/c&d%23%3F.png\\#view) ![](assets/c&d%23%3F.png\\?x=%3F#v)\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
    }

    #[test]
    fn uri_identity_mappings_and_raw_frontmatter_filepaths_keep_their_semantics() {
        let identity = "---\nimage: 'assets/a#b?.png'\n---\n![](assets/a%23b%3f.png?x=%2523#v) ![[assets/a%23b%3F.png#part|Alias]]\n<img src='assets/a%23b%3f.png&#35;v?x=1&#38;y=2'>\n";
        assert_eq!(
            rewrite_asset_references(identity, &paths(&[("assets/a#b?.png", "assets/a#b?.png")])),
            identity
        );
        let input = "---\nraw: 'assets/a#b?.png' # literal filesystem name\nencoded: \"assets/a%23b%3F.png\"\nunrelated: 'assets/a.png#view'\n---\n![](assets/a%23b%3F.png#view)\n";
        let replacements = paths(&[
            ("assets/a#b?.png", "assets/c#d?%.png"),
            ("assets/a.png", "assets/base.png"),
        ]);
        let expected = "---\nraw: 'assets/c#d?%.png' # literal filesystem name\nencoded: \"assets/c%23d%3F%25.png\"\nunrelated: 'assets/a.png#view'\n---\n![](assets/c%23d%3F%25.png#view)\n";
        assert_eq!(rewrite_asset_references(input, &replacements), expected);
    }

    #[test]
    fn removal_of_suffixed_links_uses_the_file_part_in_all_reference_forms() {
        let input = "![photo][ref] [download][ref]\n[ref]: assets/a.png#view \"Title\"\n![direct](assets/a.png?size=2) ![[assets/a.png#view|Photo]]\n<img src='assets/a.png?x=1&amp;y=2'> <a href='assets/a.png#v'>link</a>\n![](assets/a%23b.png#view)\n";
        let replacements = paths(&[("assets/a.png", "")]);
        let result = rewrite_asset_references(input, &replacements);
        assert_eq!(result, rewrite_asset_target(input, "assets/a.png", ""));
        assert_eq!(
            result,
            " download\n\n \n <a >link</a>\n![](assets/a%23b.png#view)\n"
        );
    }

    #[test]
    fn multiline_literals_and_unrelated_html_attributes_are_not_destinations() {
        let literals = "```md\n![](assets/a.png)\n```\n    ![](assets/a.png)\n`code starts\n![](assets/a.png)\nends`\n<!-- comment\n![](assets/a.png)\n[id]: assets/a.png\n-->\n<div title=\"![example](assets/a.png)\"\n data-text='![[assets/a.png]]'>literal</div>\n<code>\n![](assets/a.png)\n</code>\n";
        let input = format!("{literals}![](assets/a.png)\n");
        let replacements = paths(&[("assets/a.png", "assets/b.png")]);
        assert_eq!(
            rewrite_asset_references(&input, &replacements),
            format!("{literals}![](assets/b.png)\n")
        );
        assert_eq!(
            rewrite_asset_target(&input, "assets/a.png", "assets/b.png"),
            rewrite_asset_references(&input, &replacements)
        );
    }

    #[test]
    fn bulk_removals_keep_reference_labels_and_single_target_contract() {
        let input = "![photo][id] [download][id]\n[id]: assets/a.png \"Title\"\n<img src='assets/a.png'> <a href='assets/a.png'>Download</a>\n![[assets/a.png|Photo]] [[assets/a.png|Alias]]\n`![literal](assets/a.png)`\n";
        let replacements = paths(&[("assets/a.png", "")]);
        let result = rewrite_asset_references(input, &replacements);
        assert_eq!(result, rewrite_asset_target(input, "assets/a.png", ""));
        assert!(result.contains(" download\n\n"));
        assert!(result.contains("<a >Download</a>"));
        assert!(result.contains(" Alias\n"));
        assert!(result.contains("`![literal](assets/a.png)`"));
    }

    #[test]
    fn large_mapping_does_not_cascade_or_substitute_path_prefixes() {
        let mut replacements = HashMap::new();
        let mut input = String::new();
        let mut expected = String::new();
        for index in 0..1024 {
            replacements.insert(
                format!("assets/{index}.png"),
                format!("assets/{}.png", index + 1),
            );
            input.push_str(&format!(
                "![](assets/{index}.png) ![](assets/{index}.png.extra)\n"
            ));
            expected.push_str(&format!(
                "![](assets/{}.png) ![](assets/{index}.png.extra)\n",
                index + 1
            ));
        }
        assert_eq!(rewrite_asset_references(&input, &replacements), expected);
        assert_eq!(rewrite_asset_references(&input, &HashMap::new()), input);
    }

    #[test]
    fn multiline_html_attributes_remain_complete_and_literals_stay_unchanged() {
        let input = "Before <img\n src=\".markitai/assets/a.png\"\n alt=\"title\"> after\n<a\n href='.markitai/assets/a.png'>download</a>\n";
        let rewritten = rewrite_asset_target(input, ".markitai/assets/a.png", "assets/hash.png");
        assert_eq!(rewritten.matches("assets/hash.png").count(), 2);
        assert!(!rewritten.contains(".markitai"));
        assert!(has_image_references(input));
        let literal = "```html\n<img\n src=\".markitai/assets/a.png\">\n```\n`<img`\n";
        assert_eq!(
            rewrite_asset_target(literal, ".markitai/assets/a.png", "assets/hash.png"),
            literal
        );
        assert!(!has_image_references(literal));
    }

    #[test]
    fn reference_definitions_keep_titles_and_match_complete_decoded_targets() {
        let input = "![one][image]\n![image][]\n![image]\n[image]: <.markitai/assets/a%20b.png> \"A title\"\n[other]: .markitai/assets/a%20b.png.extra 'Keep'\n";
        let result = rewrite_asset_target(
            input,
            ".markitai/assets/a b.png",
            ".markitai/assets/new name.png",
        );
        assert!(result.contains("[image]: <.markitai/assets/new%20name.png> \"A title\""));
        assert!(result.contains("[other]: .markitai/assets/a%20b.png.extra 'Keep'"));
        let visible = profile(&result, "rag", false);
        assert!(visible.contains("[image]: <assets/new%20name.png> \"A title\""));
        assert!(has_image_references(&visible));
    }

    #[test]
    fn html_asset_attributes_preserve_other_attributes_and_escape_replacements() {
        let input = "<IMG class='photo' SRC=\".markitai/assets/a&amp;b.png\" data-src='unchanged' title='tip'> <a href='.markitai/assets/a&amp;b.png'>Download</a> <img src='.markitai/assets/a&amp;b.png.extra'>";
        let result = rewrite_asset_target(
            input,
            ".markitai/assets/a&b.png",
            ".markitai/assets/new & name.png",
        );
        assert!(result.contains("SRC=\".markitai/assets/new&#32;&amp;&#32;name.png\""));
        assert!(result.contains("data-src='unchanged' title='tip'"));
        assert!(result.contains("href='.markitai/assets/new&#32;&amp;&#32;name.png'"));
        assert!(result.contains("src='.markitai/assets/a&amp;b.png.extra'"));
        assert!(has_image_references(&result));
        assert!(!has_image_references(
            "<img data-src='not-loaded.png'> <a href='image.png'>link</a>"
        ));
    }

    #[test]
    fn filtered_reference_images_disappear_but_download_text_and_literals_remain() {
        let input = "![one][id] ![id][] ![id] [download][id]\n[id]: assets/a.png \"Title\"\n<img src='assets/a.png'> <a href='assets/a.png' class='download'>Download</a>\n`![id]`\n";
        let result = rewrite_asset_target(input, "assets/a.png", "");
        assert!(!result.contains("[one]"));
        assert!(!result.contains("[id]:"));
        assert!(result.contains("download"));
        assert!(!result.contains("<img"));
        assert!(!result.contains("href="));
        assert!(result.contains("class='download'>Download</a>"));
        assert!(result.contains("`![id]`"));
        assert!(!has_image_references(&result));
    }

    /// A backtick without a closing one (a Word paragraph's lone `` ` ``, or
    /// the second of an escaped pair) is text: the pictures after it are
    /// still published under their final names.
    #[test]
    fn an_unclosed_backtick_does_not_hide_later_pictures() {
        let replacements = paths(&[("assets/a.png", "assets/b.jpg")]);
        for prefix in [
            "A lone `backtick here\n\n",
            "A \\`pair` here\n\n",
            "One `` run and a ` single\n\n",
            "Opened `here\n\nclosed` there\n\n",
        ] {
            let input = format!("{prefix}![](assets/a.png)\n");
            assert_eq!(
                rewrite_asset_references(&input, &replacements),
                format!("{prefix}![](assets/b.jpg)\n"),
                "{prefix:?}"
            );
            assert!(has_image_references(&input), "{prefix:?}");
        }
        // A span still runs over the lines of its paragraph.
        let literal = "`code\n![](assets/a.png)\nends` ![](assets/a.png)\n";
        assert_eq!(
            rewrite_asset_references(literal, &replacements),
            "`code\n![](assets/a.png)\nends` ![](assets/b.jpg)\n"
        );
    }

    #[test]
    fn image_detection_and_rewrites_ignore_literal_code_and_comments() {
        let literals = "```md\n![example](assets/a.png)\n[id]: assets/a.png\n<img src='assets/a.png'>\n```\n    ![indented](assets/a.png)\n`<img src='assets/a.png'>` and `![example](assets/a.png)`\n<pre>![pre](assets/a.png)</pre>\nText <code><img src='assets/a.png'></code>\n<!-- ![comment](assets/a.png) -->\n";
        assert!(!has_image_references(literals));
        assert_eq!(
            rewrite_asset_target(literals, "assets/a.png", "assets/hash.png"),
            literals
        );
        for actual in [
            "![actual](assets/a.png)",
            "![[assets/a.png|Caption]]",
            "<img src='assets/a.png'>",
            "![id]\n[id]: assets/a.png",
            "[![photo](assets/a.png)](https://example.test)",
        ] {
            assert!(
                has_image_references(&format!("{literals}\n{actual}")),
                "{actual}"
            );
        }
        assert!(!has_image_references("![unresolved]"));
        assert!(!has_image_references("\\![escaped](assets/a.png)"));
        assert!(!has_image_references("[unused]: assets/a.png"));
    }

    #[test]
    fn written_enhanced_markdown_keeps_reference_and_html_assets_resolvable() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::config::normalize(&json!({"output":{"profile":"rag"}})).unwrap();
        let mut result = crate::ConversionOutput {
            markdown: "![base](.markitai/assets/image.png)".into(),
            llm_markdown: Some("![photo][img]\n\n[img]: .markitai/assets/image.png \"Original\"\n<img src=\".markitai/assets/image.png\">\n<a href=\".markitai/assets/image.png\">Original</a>\n".into()),
            ..Default::default()
        };
        crate::output::apply_profiles(&mut result, &cfg);
        crate::output::write_document_mode(
            dir.path(),
            "scan.png",
            &mut result,
            &[crate::Asset {
                name: "image.png".into(),
                bytes: b"fixture-image-bytes".to_vec(),
            }],
            crate::output::Screenshots::New(&[]),
            &cfg,
            crate::output::WritePolicy {
                publication: None,
                prepared: None,
            },
        )
        .unwrap();
        let filename = result.assets[0].file_name().unwrap().to_str().unwrap();
        let written = std::fs::read_to_string(result.llm_output_path.unwrap()).unwrap();
        assert_eq!(written.matches(&format!("assets/{filename}")).count(), 3);
        assert!(!written.contains("assets/image.png"));
        assert!(result.assets[0].is_file());
    }

    fn profile(source: &str, name: &str, wiki: bool) -> String {
        let mut source = source.to_owned();
        apply(
            &mut source,
            &mut Map::new(),
            &json!({"output":{"profile":name,"wikilinks":wiki}}),
        );
        source
    }

    #[test]
    fn rag_rewrites_only_asset_destinations_and_page_markers() {
        let input = "![A](.markitai/assets/image.png)\n[Download](.markitai/assets/manual.pdf)\nPlain .markitai/assets/path and https://example.invalid/.markitai/assets/a.png\n<!-- Page number: 012 -->\n";
        let output = profile(input, "rag", false);
        assert!(output.contains("![A](assets/image.png)"));
        assert!(output.contains("[Download](assets/manual.pdf)"));
        assert!(output.contains("Plain .markitai/assets/path"));
        assert!(output.contains("https://example.invalid/.markitai/assets/a.png"));
        assert!(output.contains("<!-- page: 012 -->"));
        assert_eq!(profile(&output, "rag", false), output);
    }

    #[test]
    fn obsidian_preserves_alt_unquotes_unicode_and_handles_brackets() {
        let input = r#"![A \] caption](.markitai/assets/a%20b.png)
![](.markitai/assets/%E5%9B%BE%E7%89%87.png)
![text](.markitai/assets/p.png "tooltip")"#;
        let output = profile(input, "obsidian", true);
        assert!(output.contains("![[assets/a b.png|A ] caption]]"));
        assert!(output.contains("![[assets/图片.png]]"));
        // Link titles have no wiki equivalent, so retain their Markdown form.
        assert!(
            profile(
                "![alt](.markitai/assets/a.png \"tooltip\")",
                "obsidian",
                true
            )
            .contains("![alt](assets/a.png \"tooltip\")")
        );
        assert_eq!(
            profile("![Alt](.markitai/assets/a.png)", "obsidian", false),
            "![Alt](assets/a.png)"
        );
    }

    #[test]
    fn profiles_leave_literal_code_unchanged() {
        let input = "````md\n![code](.markitai/assets/a.png)\n```\n<!-- Page number: 1 -->\n````\n    ![indented](.markitai/assets/b.png)\n`![inline](.markitai/assets/c.png)`\n<pre>\n![html](.markitai/assets/d.png)\n</pre>\n![real](.markitai/assets/e.png)\n";
        let output = profile(input, "obsidian", true);
        assert!(output.contains("![code](.markitai/assets/a.png)"));
        assert!(output.contains("<!-- Page number: 1 -->"));
        assert!(output.contains("    ![indented](.markitai/assets/b.png)"));
        assert!(output.contains("`![inline](.markitai/assets/c.png)`"));
        assert!(output.contains("![html](.markitai/assets/d.png)"));
        assert!(output.contains("![[assets/e.png|real]]"));
    }

    #[test]
    fn asset_remapping_retains_titles_aliases_and_does_not_replace_prefixes() {
        let input = "![alt](assets/a.png \"title\") ![[assets/a.png|alias]] ![other](assets/a.png.extra) `![code](assets/a.png)`";
        let output = rewrite_asset_target(input, "assets/a.png", "assets/hash.png");
        assert_eq!(
            output,
            "![alt](assets/hash.png \"title\") ![[assets/hash.png|alias]] ![other](assets/a.png.extra) `![code](assets/a.png)`"
        );
        assert_eq!(
            rewrite_asset_target("![](<assets/a b.png>)", "assets/a b.png", "assets/hash.png"),
            "![](<assets/hash.png>)"
        );
    }

    #[test]
    fn linked_images_keep_the_outer_link_and_rewrite_the_image() {
        let source = "[![Alt](.markitai/assets/a.png)](https://example.invalid/gallery)";
        let visible = profile(source, "rag", false);
        assert_eq!(
            visible,
            "[![Alt](assets/a.png)](https://example.invalid/gallery)"
        );
        let hashed = rewrite_asset_target(&visible, "assets/a.png", "assets/hash.png");
        assert_eq!(
            hashed,
            "[![Alt](assets/hash.png)](https://example.invalid/gallery)"
        );
        assert_eq!(
            profile(source, "obsidian", true),
            "[![[assets/a.png|Alt]]](https://example.invalid/gallery)"
        );
    }

    #[test]
    fn okf_maps_metadata_to_utc_seconds_and_is_idempotent() {
        let mut metadata=json!({"title":"Doc","source":"sample.pdf","description":"A doc","tags":["a","b"],"markitai_processed":"2026-08-25T09:42:09.460+08:00","fetch_strategy":"static"}).as_object().unwrap().clone();
        let cfg = json!({"output":{"profile":"okf"}});
        let mut body = "# Content\n".to_owned();
        apply(&mut body, &mut metadata, &cfg);
        assert_eq!(metadata["type"], "Document");
        assert_eq!(metadata["resource"], "sample.pdf");
        assert_eq!(metadata["generated"]["at"], "2026-08-25T01:42:09Z");
        assert_eq!(metadata["generated"]["by"], format!("markitai/{VERSION}"));
        assert_eq!(metadata["fetch_strategy"], "static");
        assert!(!metadata.contains_key("source"));
        assert!(!metadata.contains_key("markitai_processed"));
        let once = metadata.clone();
        apply(&mut body, &mut metadata, &cfg);
        assert_eq!(metadata, once);
        assert_eq!(body, "# Content\n");
        let mut invalid = json!({"markitai_processed":"not-a-date"})
            .as_object()
            .unwrap()
            .clone();
        apply(&mut body, &mut invalid, &cfg);
        assert!(invalid["generated"].get("at").is_none());
    }

    #[test]
    fn rag_table_warnings_ignore_fences_and_escaped_pipes() {
        let source = "| A | B |\n| --- | --- |\n| a\\|b | c |\n| 1 | 2 | 3 |\n\n````md\n| A |\n```\n| B | C |\n````\n";
        let warnings = table_warnings(source);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("line 1"));
        assert!(warnings[0].contains("line 4: 3"));
    }

    #[test]
    fn without_markers_joins_split_ordered_lists_and_references_across_pages() {
        let pages = vec![
            crate::PageSource {
                page: 1,
                source: "text".into(),
                reason: String::new(),
            },
            crate::PageSource {
                page: 2,
                source: "text".into(),
                reason: String::new(),
            },
        ];
        // Tight ordered list split directly at a page break (`7.` -> `8.`).
        let tight = "<!-- Page number: 1 -->\n\n7. 第七項內容。\n\n<!-- Page number: 2 -->\n\n8. 第八項內容。\n";
        assert_eq!(
            without_markers(tight, &pages),
            "7. 第七項內容。\n8. 第八項內容。\n"
        );
        // Item `1.` split mid-sentence across page break, followed immediately by `2.`.
        let split_item = "<!-- Page number: 1 -->\n\n1. 建構了甚麼 ─ 建構主義要探討的最根本問題是建構了甚麼，這裏發展\n\n<!-- Page number: 2 -->\n\n表現能力與持續學習的目標。\n\n2. 建構如何進展 ─ 第二項說明。\n";
        assert_eq!(
            without_markers(split_item, &pages),
            "1. 建構了甚麼 ─ 建構主義要探討的最根本問題是建構了甚麼，這裏發展表現能力與持續學習的目標。\n2. 建構如何進展 ─ 第二項說明。\n"
        );
        // APA reference split across page break before italicized journal title.
        let split_ref = "<!-- Page number: 1 -->\n\nEmpson, S. B. (2003). Low-performing students and teaching fractions: An analysis.\n\n<!-- Page number: 2 -->\n\n*Journal for Research in Mathematics Education, 34*(4), 305–343.\n";
        assert_eq!(
            without_markers(split_ref, &pages),
            "Empson, S. B. (2003). Low-performing students and teaching fractions: An analysis. *Journal for Research in Mathematics Education, 34*(4), 305–343.\n"
        );
    }
}
