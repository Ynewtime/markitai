//! Stateful readers for lightweight markup and non-executing TeX extraction.

use crate::formats::{autolink_destination, link_destination as destination};
use crate::{Document, Error, Result};
use std::collections::HashMap;

const MAX_DEPTH: usize = 64;
const MAX_TABLE_CELLS: usize = 100_000;
const MAX_TABLE_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn extract(source: &str, extension: &str) -> Result<Document> {
    let normalized;
    let source = if source.contains('\r') {
        normalized = source.replace("\r\n", "\n").replace('\r', "\n");
        normalized.as_str()
    } else {
        source
    };
    let mut doc = Document::default();
    doc.markdown = match extension {
        "rst" => rst(source, &mut doc.warnings, 0, None),
        "org" => org(source, &mut doc.metadata, &mut doc.warnings, 0),
        "tex" | "latex" => tex(source, &mut doc.metadata, &mut doc.warnings),
        _ => {
            return Err(Error::Unsupported(format!(
                "Unsupported markup format: {extension}"
            )));
        }
    };
    doc.metadata.insert(
        "converter".into(),
        if extension == "tex" || extension == "latex" {
            "latex"
        } else {
            "markup"
        }
        .into(),
    );
    Ok(doc)
}

fn warn(warnings: &mut Vec<String>, message: impl Into<String>) {
    let message = message.into();
    if !warnings.contains(&message) {
        warnings.push(message);
    }
}

fn finish(mut value: String) -> String {
    if value.trim().is_empty() {
        return String::new();
    }
    value.truncate(value.trim_end_matches('\n').len());
    if value.starts_with('\n') {
        value.drain(..value.len() - value.trim_start_matches('\n').len());
    }
    value.push('\n');
    value
}

/// Stream lines into their final buffer. Block boundaries contribute
/// a blank line, including when the source already supplied one. Track
/// empty *entries* separately: a code fence can contain real empty lines.
struct Blocks {
    text: String,
    blank: bool,
}

impl Blocks {
    fn new(len: usize) -> Self {
        Self {
            text: String::with_capacity(len),
            blank: true,
        }
    }
    fn append(&mut self, write: impl FnOnce(&mut String)) {
        let before = self.text.len();
        if before != 0 {
            self.text.push('\n');
        }
        let start = self.text.len();
        write(&mut self.text);
        let empty = self.text.len() == start;
        if self.blank && empty {
            self.text.truncate(before);
        }
        self.blank = empty;
    }
    fn push(&mut self, s: String) {
        self.append(|out| out.push_str(&s));
    }
    fn separate(&mut self) {
        if !self.blank {
            self.text.push('\n');
            self.blank = true;
        }
    }
}

fn push_block(out: &mut Blocks, block: String) {
    if !block.trim().is_empty() {
        out.separate();
        out.push(block);
        out.separate();
    }
}

fn tick_run(text: &str) -> usize {
    let mut longest = 0;
    let mut run = 0;
    for byte in text.bytes() {
        if byte == b'`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    longest
}

fn fence(text: &str, language: &str) -> String {
    let marker = "`".repeat((tick_run(text) + 1).max(3));
    let language: String = language
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || "_+-.".contains(*c))
        .collect();
    format!("{marker}{language}\n{}\n{marker}", text.trim_matches('\n'))
}

fn fence_lines(lines: &[&str], language: &str) -> String {
    let marker =
        "`".repeat((lines.iter().map(|line| tick_run(line)).max().unwrap_or(0) + 1).max(3));
    let language: String = language
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || "_+-.".contains(*c))
        .collect();
    let mut output = format!("{marker}{language}\n");
    for line in lines {
        output.push_str(line);
        output.push('\n');
    }
    output.push_str(&marker);
    output
}

fn code(text: &str) -> String {
    let padded = text.starts_with('`')
        || text.ends_with('`')
        || (text.starts_with(' ') && text.ends_with(' '));
    let count = if text.contains('`') {
        tick_run(text) + 1
    } else {
        1
    };
    let mut out = String::with_capacity(text.len() + 2 * (count + usize::from(padded)));
    out.extend(std::iter::repeat_n('`', count));
    if padded {
        out.push(' ');
    }
    out.push_str(text);
    if padded {
        out.push(' ');
    }
    out.extend(std::iter::repeat_n('`', count));
    out
}

fn label(value: &str) -> String {
    value.replace('[', "\\[").replace(']', "\\]")
}

fn link(text: &str, target: &str) -> String {
    format!("[{}]({})", label(text), destination(target))
}

fn image(text: &str, target: &str) -> String {
    format!("!{}", link(text, target))
}

fn slug(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '-')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-")
}

fn table_within_limits(rows: &[Vec<String>], cols: usize, header_rows: usize, html: bool) -> bool {
    let Some(area) = rows.len().checked_mul(cols) else {
        return false;
    };
    if area == 0 {
        return true;
    }
    if area > MAX_TABLE_CELLS {
        return false;
    }
    let mut content_bytes = 0usize;
    for row in rows {
        for cell in row {
            let extra = if html {
                cell.bytes()
                    .filter(|&b| matches!(b, b'&' | b'<' | b'>' | b'\n'))
                    .count()
                    * 4
            } else {
                cell.bytes().filter(|&b| b == b'|').count()
                    + cell.bytes().filter(|&b| b == b'\n').count() * 4
            };
            let Some(next) = content_bytes
                .checked_add(cell.len())
                .and_then(|n| n.checked_add(extra))
            else {
                return false;
            };
            if next > MAX_TABLE_BYTES {
                return false;
            }
            content_bytes = next;
        }
    }
    let overhead = if html {
        rows.len()
            .checked_mul(10)
            .and_then(|r| area.checked_mul(9).and_then(|c| r.checked_add(c)))
            .and_then(|n| n.checked_add(64))
    } else {
        let output_rows = rows.len().saturating_add(usize::from(header_rows == 0));
        output_rows
            .checked_mul(cols.saturating_mul(3).saturating_add(3))
            .and_then(|r| r.checked_add(cols.saturating_mul(6).saturating_add(3)))
    };
    overhead
        .and_then(|o| o.checked_add(content_bytes))
        .is_some_and(|total| total <= MAX_TABLE_BYTES)
}

fn try_table(rows: &[Vec<String>], header: bool) -> Option<String> {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    if rows.is_empty() || columns == 0 {
        return Some(String::new());
    }
    if !table_within_limits(rows, columns, usize::from(header), false) {
        return None;
    }
    let mut out = String::new();
    let write_row = |out: &mut String, cells: &[String]| {
        out.push_str("| ");
        for i in 0..columns {
            if i > 0 {
                out.push_str(" | ");
            }
            if let Some(s) = cells.get(i) {
                let normalized = super::text::cell_lines(s);
                if normalized.contains('|') {
                    out.push_str(&normalized.replace('|', "\\|"));
                } else {
                    out.push_str(&normalized);
                }
            }
        }
        out.push_str(" |");
    };
    write_row(&mut out, if header { &rows[0] } else { &[] });
    out.push('\n');
    out.push_str("| ");
    for i in 0..columns {
        if i > 0 {
            out.push_str(" | ");
        }
        out.push_str("---");
    }
    out.push_str(" |");
    for cells in rows.iter().skip(usize::from(header)) {
        out.push('\n');
        write_row(&mut out, cells);
    }
    Some(out)
}

fn indent(line: &str) -> usize {
    line.bytes()
        .take_while(|&b| matches!(b, b' ' | b'\t'))
        .count()
}

fn dedent(lines: &[&str]) -> String {
    let Some(first) = lines.iter().position(|line| !line.trim().is_empty()) else {
        return String::new();
    };
    let last = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .unwrap();
    let lines = &lines[first..=last];
    let mut width = indent(lines[0]);
    let mut capacity = 0;
    for line in lines {
        capacity += line.len() + 1;
        if width > 0 && !line.trim().is_empty() {
            width = width.min(indent(line));
        }
    }
    let mut out = String::with_capacity(capacity);
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if !line.trim().is_empty() {
            out.push_str(&line[width..]);
        }
    }
    out
}

fn indented_end(lines: &[&str], start: usize, base: usize) -> usize {
    let mut end = start;
    while end < lines.len() && (lines[end].trim().is_empty() || indent(lines[end]) > base) {
        end += 1;
    }
    end
}

fn adornment(line: &str) -> Option<char> {
    let &first = line.as_bytes().first()?;
    if !first.is_ascii_punctuation() {
        return None;
    }
    let value = line.trim_end();
    (value.len() >= 3 && value.bytes().all(|byte| byte == first)).then_some(char::from(first))
}

#[derive(Default)]
struct RstRefs<'a> {
    parent: Option<&'a RstRefs<'a>>,
    expanded: std::cell::Cell<usize>,
    targets: HashMap<String, String>,
    substitutions: HashMap<String, String>,
}

// A definition in the containing document remains available inside a list,
// description or directive. Borrow the enclosing scopes instead of copying
// their maps for every method. Count repeated inserts against one budget.
const MAX_RST_EXPANSION: usize = 32 * 1024 * 1024;

impl RstRefs<'_> {
    fn has_targets(&self) -> bool {
        !self.targets.is_empty() || self.parent.is_some_and(Self::has_targets)
    }

    fn lookup(&self, key: &str, target: bool) -> Option<&str> {
        let name = reference_name(key);
        let mut scope = self;
        let mut found = None;
        loop {
            let map = if target {
                &scope.targets
            } else {
                &scope.substitutions
            };
            found = found.or_else(|| map.get(&name));
            let Some(parent) = scope.parent else {
                break;
            };
            scope = parent;
        }
        let value = found?;
        let size = scope.expanded.get().saturating_add(value.len());
        scope.expanded.set(size);
        (size <= MAX_RST_EXPANSION).then_some(value)
    }
}

fn reference_name(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Documentation roles name an object, not necessarily a linkable address.
/// Keep the entire spelling, including an explicit label or target.
fn rst_object(name: &str) -> bool {
    let name = name
        .strip_prefix("py:")
        .or_else(|| name.strip_prefix("c:"))
        .unwrap_or(name);
    matches!(
        name,
        "function"
            | "method"
            | "class"
            | "attribute"
            | "module"
            | "data"
            | "exception"
            | "macro"
            | "type"
            | "member"
            | "struct"
            | "enum"
            | "enumerator"
            | "var"
            | "classmethod"
            | "staticmethod"
    )
}

fn rst_role(text: &str) -> Option<(&str, usize)> {
    let after = text.strip_prefix(':')?;
    let prefix = after.as_bytes().iter().take(32).position(|&c| c == b'`')?;
    let name = after[..prefix].strip_suffix(':')?;
    let name = name
        .strip_prefix("py:")
        .or_else(|| name.strip_prefix("c:"))
        .unwrap_or(name);
    if !rst_object(name)
        && !matches!(
            name,
            "ref"
                | "doc"
                | "meth"
                | "func"
                | "attr"
                | "mod"
                | "exc"
                | "const"
                | "obj"
                | "code"
                | "command"
                | "file"
                | "option"
                | "envvar"
                | "literal"
        )
    {
        return None;
    }
    let body = &after[prefix + 1..];
    let end = body.find('`')?;
    (end > 0).then_some((&body[..end], prefix + end + 3))
}

fn rst_inline(text: &str, refs: &RstRefs<'_>) -> String {
    let mut out = String::with_capacity(text.len());
    rst_append(&mut out, text, refs);
    out
}

fn rst_append(out: &mut String, text: &str, refs: &RstRefs<'_>) {
    let references = refs.has_targets()
        && text.match_indices('_').any(|(pos, _)| {
            !text[pos + 1..].starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '-')
        });
    let mut code_end = 0;
    let mut pos = 0;
    while pos < text.len() {
        // Without a bare reference to recognize, plain prose can be
        // copied up to the next ASCII construct in a single slice.
        if !references {
            let n = text.as_bytes()[pos..]
                .iter()
                .position(|b| matches!(b, b'`' | b'|' | b':' | b'[' | b'<' | b'&'))
                .unwrap_or(text.len() - pos);
            out.push_str(&text[pos..pos + n]);
            pos += n;
            if pos == text.len() {
                break;
            }
        }
        let tail = &text[pos..];
        let first = tail.as_bytes()[0];
        if first == b'`'
            && let Some(rest) = tail.strip_prefix("``")
            && let Some(end) = rest.find("``")
        {
            out.push_str(&code(&rest[..end]));
            pos += end + 4;
            continue;
        }
        if first == b'`'
            && let Some(end) = tail[1..].find('`')
        {
            let body = &tail[1..end + 1];
            let after = &tail[end + 2..];
            if after.starts_with('_') {
                if let Some((text, target)) = body
                    .rsplit_once(" <")
                    .and_then(|(a, b)| b.strip_suffix('>').map(|b| (a, b)))
                {
                    out.push_str(&link(text, target));
                } else if let Some(target) = refs.lookup(body, true) {
                    out.push_str(&link(body, target));
                } else {
                    out.push_str(&tail[..end + 3]);
                }
                pos += end + 3 + usize::from(after.starts_with("__"));
                continue;
            }
            // Leave single-backtick spans untouched as well. Markdown
            // displays a backslash inside a code span literally.
            if !body.starts_with(char::is_whitespace) && pos >= code_end {
                code_end = pos + end + 2;
            }
        }
        if first == b':'
            && let Some(rest) = tail.strip_prefix(":math:`")
            && let Some(end) = rest.find('`')
        {
            out.push('$');
            out.push_str(&rest[..end]);
            out.push('$');
            pos += end + 8;
            continue;
        }
        if first == b':'
            && (pos == 0 || !text[..pos].ends_with(char::is_alphanumeric))
            && let Some((value, len)) = rst_role(tail)
        {
            out.push_str(&code(value));
            pos += len;
            continue;
        }
        if first == b'|'
            && let Some(end) = tail[1..].find('|')
            && let Some(value) = refs.lookup(&tail[1..end + 1], false)
        {
            out.push_str(value);
            pos += end + 2;
            continue;
        }
        if first == b'[' {
            let scan_end = tail[1..]
                .find(|c: char| matches!(c, ']' | '[') || c.is_whitespace())
                .map(|i| i + 1);
            if let Some(end) = scan_end
                && tail[end..].starts_with("]_")
            {
                let name = &tail[1..end];
                out.push_str(&format!("[^{name}]"));
                pos += end + 2;
                continue;
            }
        }
        let ch = tail.chars().next().unwrap();
        if references
            && ch.is_alphanumeric()
            && (pos == 0 || !text[..pos].chars().last().unwrap().is_alphanumeric())
        {
            let end = tail
                .char_indices()
                .find(|(_, c)| !c.is_alphanumeric() && !"_-".contains(*c))
                .map(|(i, _)| i)
                .unwrap_or(tail.len());
            let word = &tail[..end];
            if let Some(name) = word.strip_suffix('_')
                && let Some(target) = refs.lookup(name, true)
            {
                out.push_str(&link(name, target));
                pos += end;
                continue;
            }
            // A suffix after a hyphen or underscore may itself be a target.
            // No inline construct can start inside the alphanumeric span.
            let n = word.find(['-', '_']).unwrap_or(word.len());
            out.push_str(&word[..n]);
            pos += n;
            continue;
        }
        if matches!(ch, '<' | '&') && pos >= code_end && rst_literal_needs_escape(text, pos) {
            out.push('\\');
        }
        out.push(ch);
        pos += ch.len_utf8();
    }
}

/// Literal event names such as <<Changed>>, generic types and entity
/// names are otherwise hidden or changed by a Markdown renderer. Leave
/// autolinks, indented code and already escaped text alone.
fn rst_literal_needs_escape(text: &str, pos: usize) -> bool {
    let ch = char::from(text.as_bytes()[pos]);
    let rest = &text[pos + 1..];
    if !super::native::opens_html(ch, rest)
        || text.starts_with("    ")
        || text.starts_with('\t')
        || text.as_bytes()[..pos]
            .iter()
            .rev()
            .take_while(|&&b| b == b'\\')
            .count()
            & 1
            != 0
    {
        return false;
    }
    if ch == '&' || rest.starts_with(['!', '?']) {
        return true;
    }
    let name = rest.strip_prefix('/').unwrap_or(rest);
    let n = name
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-')
        .count();
    // A multiline role ending with <target>` also closes a code span.
    let suffix = &name[n..];
    n > 0
        && !suffix.starts_with(">`")
        && (suffix.starts_with('>')
            || suffix.starts_with("/>")
            || (suffix.starts_with(char::is_whitespace) && suffix.contains('>')))
}

fn rst(
    source: &str,
    warnings: &mut Vec<String>,
    depth: usize,
    parent: Option<&RstRefs<'_>>,
) -> String {
    if depth > MAX_DEPTH {
        warn(
            warnings,
            "RST nesting limit reached; remaining source preserved.",
        );
        return fence(source, "rst");
    }
    // Line endings have already been normalized by extract. Directives
    // recursively split their bodies, often with many short lines.
    let mut lines = Vec::with_capacity((source.len() / 64).min(4096));
    let mut start = 0;
    for end in memchr::memchr_iter(b'\n', source.as_bytes()) {
        lines.push(&source[start..end]);
        start = end + 1;
    }
    if start < source.len() {
        lines.push(&source[start..]);
    }
    let mut refs = RstRefs {
        parent,
        ..Default::default()
    };
    for (index, line) in lines.iter().enumerate() {
        if !line.starts_with('.') {
            continue;
        }
        if let Some(def) = line.strip_prefix(".. _")
            && let Some((name, target)) = def
                .split_once(": ")
                .or_else(|| def.strip_suffix(':').map(|name| (name, "")))
        {
            refs.targets.insert(
                reference_name(name.trim_matches('`')),
                if target.trim().is_empty() {
                    format!("#{}", slug(name))
                } else {
                    target.trim().into()
                },
            );
        }
        if let Some(def) = line.strip_prefix(".. |")
            && let Some((name, body)) = def.split_once("| replace::")
        {
            let end = indented_end(&lines, index + 1, 0);
            let value = std::iter::once(body.trim())
                .chain(lines[index + 1..end].iter().map(|s| s.trim()))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            // Substitutions are literal, never recursively expanded.
            refs.substitutions.insert(
                reference_name(name),
                rst_inline(&value, &RstRefs::default()),
            );
        }
    }
    let mut levels: HashMap<(char, bool), usize> = HashMap::new();
    let mut out = Blocks::new(source.len());
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if line.is_empty() {
            out.separate();
            i += 1;
            continue;
        }
        if let Some(ch) = adornment(line)
            && i + 2 < lines.len()
            && !lines[i + 1].trim().is_empty()
            && adornment(lines[i + 2]) == Some(ch)
            && lines[i + 2].trim().chars().count() >= lines[i + 1].trim().chars().count()
        {
            let next = levels.len() + 1;
            let level = *levels.entry((ch, true)).or_insert(next);
            push_block(
                &mut out,
                format!(
                    "{} {}",
                    "#".repeat(level.min(6)),
                    rst_inline(lines[i + 1].trim(), &refs)
                ),
            );
            i += 3;
            continue;
        }
        if i + 1 < lines.len()
            && let Some(ch) = adornment(lines[i + 1])
            && !line.trim().is_empty()
            && lines[i + 1].trim().chars().count() >= line.trim().chars().count()
        {
            let next = levels.len() + 1;
            let level = *levels.entry((ch, false)).or_insert(next);
            push_block(
                &mut out,
                format!(
                    "{} {}",
                    "#".repeat(level.min(6)),
                    rst_inline(line.trim(), &refs)
                ),
            );
            i += 2;
            continue;
        }
        if grid_border(line) {
            let start = i;
            while i < lines.len() && (grid_border(lines[i]) || lines[i].starts_with('|')) {
                i += 1;
            }
            match rst_grid(&lines[start..i], &refs) {
                Some(value) => push_block(&mut out, value),
                None => {
                    warn(
                        warnings,
                        "RST table with spans or irregular boundaries preserved as source.",
                    );
                    push_block(&mut out, fence(&lines[start..i].join("\n"), "rst"));
                }
            }
            continue;
        }
        if let Some(ranges) = simple_ranges(line) {
            let start = i;
            i += 1;
            let mut rows = Vec::new();
            let mut header = false;
            let mut closed = false;
            while i < lines.len() && !lines[i].trim().is_empty() {
                if simple_ranges(lines[i]).is_some() {
                    if i + 1 < lines.len()
                        && !lines[i + 1].trim().is_empty()
                        && simple_ranges(lines[i + 1]).is_none()
                        && rows.len() == 1
                    {
                        header = true;
                        i += 1;
                        continue;
                    }
                    closed = true;
                    i += 1;
                    break;
                }
                let chars: Vec<_> = lines[i].chars().collect();
                rows.push(
                    ranges
                        .iter()
                        .enumerate()
                        .map(|(column, (from, to))| {
                            let end = if column + 1 == ranges.len() {
                                chars.len()
                            } else {
                                (*to).min(chars.len())
                            };
                            if *from >= end {
                                String::new()
                            } else {
                                rst_inline(
                                    chars[*from..end].iter().collect::<String>().trim(),
                                    &refs,
                                )
                            }
                        })
                        .collect(),
                );
                i += 1;
            }
            if closed {
                if let Some(rendered) = try_table(&rows, header) {
                    push_block(&mut out, rendered);
                } else {
                    warn(
                        warnings,
                        "RST simple table exceeds table size limit; preserved as source.",
                    );
                    push_block(&mut out, fence(&lines[start..i].join("\n"), "rst"));
                }
            } else {
                warn(warnings, "Unclosed RST simple table preserved as source.");
                push_block(&mut out, fence(&lines[start..i].join("\n"), "rst"));
            }
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with(".. ") || trimmed == ".." {
            let end = indented_end(&lines, i + 1, indent(line));
            if trimmed.starts_with(".. _")
                || trimmed.starts_with(".. |") && trimmed.contains("| replace::")
            {
                i = end;
                continue;
            }
            if let Some(note) = trimmed.strip_prefix(".. [")
                && let Some((name, body)) = note.split_once(']')
            {
                let body = format!("{}\n{}", body.trim(), dedent(&lines[i + 1..end]));
                push_block(
                    &mut out,
                    format!(
                        "[^{name}]: {}",
                        rst_inline(body.trim(), &refs).replace('\n', "\n    ")
                    ),
                );
                i = end;
                continue;
            }
            if let Some((name, argument)) =
                trimmed.strip_prefix(".. ").and_then(|v| v.split_once("::"))
            {
                let name = name.trim();
                if rst_object(name)
                    || matches!(
                        name,
                        "only"
                            | "versionadded"
                            | "versionchanged"
                            | "deprecated"
                            | "versionremoved"
                            | "seealso"
                            | "availability"
                            | "rubric"
                    )
                {
                    // Keep signatures, field lists and directive options.
                    // Conditional branches are labeled and never evaluated.
                    let arg = argument.trim();
                    let heading = if name == "rubric" {
                        format!("**{}**", rst_inline(arg, &refs))
                    } else if arg.is_empty() {
                        format!("**{name}**")
                    } else if rst_object(name) || name == "only" {
                        format!("**{name}** {}", code(arg))
                    } else {
                        format!("**{name}** {}", rst_inline(arg, &refs))
                    };
                    let body = dedent(&lines[i + 1..end]);
                    let nested = rst(&body, warnings, depth + 1, Some(&refs));
                    if matches!(
                        name,
                        "versionadded"
                            | "versionchanged"
                            | "deprecated"
                            | "versionremoved"
                            | "seealso"
                            | "availability"
                    ) {
                        let mut note = format!("> {heading}");
                        if !nested.is_empty() {
                            note.push_str("\n>");
                            for line in nested.lines() {
                                note.push_str("\n> ");
                                note.push_str(line);
                            }
                        }
                        push_block(&mut out, note);
                    } else {
                        push_block(&mut out, heading);
                        push_block(&mut out, nested.trim_end().to_owned());
                    }
                    i = end;
                    continue;
                }
                let mut options: HashMap<String, String> = HashMap::new();
                let mut body_start = i + 1;
                while body_start < end {
                    let raw_opt = lines[body_start];
                    let option = raw_opt.trim();
                    if option.is_empty() {
                        break;
                    }
                    if let Some((key, value)) =
                        option.strip_prefix(':').and_then(|v| v.split_once(':'))
                        && !key.is_empty()
                        && (value.is_empty() || value.starts_with(char::is_whitespace))
                    {
                        let opt_indent = indent(raw_opt);
                        let mut val = value.trim().to_owned();
                        body_start += 1;
                        while body_start < end {
                            let next = lines[body_start];
                            let next_trimmed = next.trim();
                            if next_trimmed.is_empty()
                                || indent(next) <= opt_indent
                                || (next_trimmed.starts_with(':')
                                    && next_trimmed[1..].split_once(':').is_some_and(|(k, v)| {
                                        !k.is_empty()
                                            && (v.is_empty() || v.starts_with(char::is_whitespace))
                                    }))
                            {
                                break;
                            }
                            if !val.is_empty() {
                                val.push('\n');
                            }
                            val.push_str(next_trimmed);
                            body_start += 1;
                        }
                        options.insert(key.to_ascii_lowercase(), val);
                    } else {
                        break;
                    }
                }
                let body = dedent(&lines[body_start..end]);
                match name.trim() {
                    "code" | "code-block" | "sourcecode" => {
                        push_block(&mut out, fence(&body, argument.trim()))
                    }
                    "math" => push_block(
                        &mut out,
                        format!("$$\n{}\n$$", format!("{}\n{body}", argument.trim()).trim()),
                    ),
                    "image" | "figure" => {
                        let rendered = image(
                            options.get("alt").map(String::as_str).unwrap_or(""),
                            argument.trim(),
                        );
                        push_block(
                            &mut out,
                            if let Some(target) = options.get("target") {
                                format!("[{rendered}]({})", destination(target))
                            } else {
                                rendered
                            },
                        );
                        if !body.is_empty() {
                            let caption = rst(&body, warnings, depth + 1, Some(&refs));
                            push_block(&mut out, caption.trim_end().to_owned());
                        }
                    }
                    "table" => {
                        if options.contains_key("file") || options.contains_key("url") {
                            warn(
                                warnings,
                                "RST directive 'table' with external resource preserved without execution.",
                            );
                            push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                        } else if !body.is_empty() {
                            let title = argument.trim();
                            if !title.is_empty() {
                                push_block(&mut out, format!("*{}*", rst_inline(title, &refs)));
                            }
                            let nested = rst(&body, warnings, depth + 1, Some(&refs));
                            push_block(&mut out, nested.trim_end().to_owned());
                        } else {
                            warn(
                                warnings,
                                "RST directive 'table' preserved without execution.",
                            );
                            push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                        }
                    }
                    "list-table" => {
                        if options.contains_key("file") || options.contains_key("url") {
                            warn(
                                warnings,
                                "RST directive 'list-table' with external resource preserved without execution.",
                            );
                            push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                        } else {
                            match rst_list_table(argument.trim(), &options, &body, &refs) {
                                RstTableOutcome::Rendered(rendered) => {
                                    push_block(&mut out, rendered)
                                }
                                RstTableOutcome::LimitExceeded => {
                                    warn(
                                        warnings,
                                        "RST directive 'list-table' exceeds table size limit; preserved as source.",
                                    );
                                    push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                                }
                                RstTableOutcome::Unsupported => {
                                    warn(
                                        warnings,
                                        "RST directive 'list-table' with unsupported structure preserved as source.",
                                    );
                                    push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                                }
                            }
                        }
                    }
                    "csv-table" => {
                        if options.contains_key("file") || options.contains_key("url") {
                            warn(
                                warnings,
                                "RST directive 'csv-table' with external resource preserved without execution.",
                            );
                            push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                        } else {
                            match rst_csv_table(argument.trim(), &options, &body, &refs) {
                                RstTableOutcome::Rendered(rendered) => {
                                    push_block(&mut out, rendered)
                                }
                                RstTableOutcome::LimitExceeded => {
                                    warn(
                                        warnings,
                                        "RST directive 'csv-table' exceeds table size limit; preserved as source.",
                                    );
                                    push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                                }
                                RstTableOutcome::Unsupported => {
                                    warn(
                                        warnings,
                                        "RST directive 'csv-table' with unsupported structure preserved as source.",
                                    );
                                    push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                                }
                            }
                        }
                    }
                    "note" | "warning" | "tip" | "important" | "caution" | "admonition" => {
                        let title = if name.trim() == "admonition" {
                            argument.trim()
                        } else {
                            name.trim()
                        };
                        let content = if name.trim() == "admonition" {
                            body
                        } else {
                            format!("{}\n{body}", argument.trim()).trim().to_owned()
                        };
                        push_block(
                            &mut out,
                            format!(
                                "> **{}**\n>\n{}",
                                label(title),
                                rst(&content, warnings, depth + 1, Some(&refs))
                                    .lines()
                                    .map(|s| format!("> {s}"))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            ),
                        );
                    }
                    _ => {
                        warn(
                            warnings,
                            format!(
                                "RST directive '{}' preserved without execution.",
                                name.trim()
                            ),
                        );
                        push_block(&mut out, fence(&lines[i..end].join("\n"), "rst"));
                    }
                }
            }
            i = end;
            continue;
        }
        if line.trim_end().ends_with("::") {
            let end = indented_end(&lines, i + 1, indent(line));
            let body = dedent(&lines[i + 1..end]);
            if !body.is_empty() {
                let intro = line.trim_end().strip_suffix("::").unwrap();
                if !intro.trim().is_empty() {
                    out.push(rst_inline(&format!("{intro}:"), &refs));
                }
                push_block(&mut out, fence(&body, ""));
                i = end;
                continue;
            }
        }
        // A term with its definition indented under it, no blank line
        // between: Markdown has no definition list, so the term is a bold
        // line and the definition (itself RST) the block after it.
        if let Some(end) = definition_end(&lines, i) {
            push_block(&mut out, format!("**{}**", rst_inline(line.trim(), &refs)));
            let definition = rst(
                &dedent(&lines[i + 1..end]),
                warnings,
                depth + 1,
                Some(&refs),
            );
            push_block(&mut out, definition.trim_end().to_owned());
            i = end;
            continue;
        }
        out.append(|dest| rst_append(dest, line, &refs));
        i += 1;
    }
    if parent.is_none() && refs.expanded.get() > MAX_RST_EXPANSION {
        warn(
            warnings,
            "RST reference expansion limit reached; original source preserved.",
        );
        return fence(source, "rst");
    }
    finish(out.text)
}

/// Whether `text` opens a list item, a field, an option, a line block or a
/// quotation: an indented line below it continues it and is not a definition.
fn opens_other_construct(text: &str) -> bool {
    let mut chars = text.chars();
    let first = chars.next().unwrap_or(' ');
    let second = chars.next();
    if matches!(first, '*' | '-' | '+' | '•' | '‣' | '⁃') && second.is_none_or(char::is_whitespace)
    {
        return true;
    }
    // `-a`, `--long` and `-a FILE  description` open an option list.
    if first == '-' && second.is_some_and(|c| c == '-' || c.is_alphanumeric()) {
        return true;
    }
    if matches!(first, ':' | '|' | '>' | '.') {
        return true;
    }
    // `1.`, `a)`, `(iv)` and `#.` open an enumerated list.
    let rest = text.strip_prefix('(').unwrap_or(text);
    let token: String = rest
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '#')
        .collect();
    !token.is_empty()
        && token.chars().count() <= 9
        && rest[token.len()..].starts_with(['.', ')'])
        && rest[token.len() + 1..].starts_with(char::is_whitespace)
}

/// Where the definition of a term at line `i` ends: a line at the margin that
/// starts a block and is followed at once by a more indented line.
fn definition_end(lines: &[&str], i: usize) -> Option<usize> {
    let line = lines[i];
    let next = lines.get(i + 1)?;
    (indent(next) > 0
        && indent(line) == 0
        && !line.trim().is_empty()
        && (i == 0 || lines[i - 1].trim().is_empty())
        && !next.trim().is_empty()
        && !opens_other_construct(line.trim_end()))
    .then(|| indented_end(lines, i + 1, 0))
}

fn grid_border(line: &str) -> bool {
    let text = line.trim_end();
    text.starts_with('+')
        && text.ends_with('+')
        && text.contains(['-', '='])
        && text.chars().all(|c| "+-=".contains(c))
}

fn rst_grid(lines: &[&str], refs: &RstRefs<'_>) -> Option<String> {
    let widths: Vec<_> = lines
        .first()?
        .split('+')
        .skip(1)
        .filter(|s| !s.is_empty())
        .map(str::len)
        .collect();
    let columns = widths.len();
    let mut rows = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut header = false;
    for line in &lines[1..] {
        if grid_border(line) {
            let parts: Vec<_> = line
                .split('+')
                .skip(1)
                .filter(|s| !s.is_empty())
                .map(str::len)
                .collect();
            if parts != widths {
                return None;
            }
            if !current.is_empty() {
                rows.push(std::mem::take(&mut current));
            }
            if line.contains('=') {
                if rows.len() != 1 {
                    return None;
                }
                header = true;
            }
        } else {
            let cells: Vec<_> = line
                .strip_prefix('|')?
                .trim_end()
                .strip_suffix('|')?
                .split('|')
                .map(|s| rst_inline(s.trim(), refs))
                .collect();
            if cells.len() != columns {
                return None;
            }
            if current.is_empty() {
                current = cells;
            } else {
                for (old, new) in current.iter_mut().zip(cells) {
                    if !new.is_empty() {
                        if !old.is_empty() {
                            old.push('\n');
                        }
                        old.push_str(&new);
                    }
                }
            }
        }
    }
    if !current.is_empty() || rows.is_empty() {
        return None;
    }
    try_table(&rows, header)
}

fn simple_ranges(line: &str) -> Option<Vec<(usize, usize)>> {
    if !line.chars().all(|c| c == '=' || c == ' ') {
        return None;
    }
    let mut ranges = Vec::new();
    let mut start = None;
    for (i, ch) in line.chars().chain(std::iter::once(' ')).enumerate() {
        if ch == '=' {
            start.get_or_insert(i);
        } else if let Some(begin) = start.take() {
            if i - begin < 2 {
                return None;
            }
            ranges.push((begin, i));
        }
    }
    (ranges.len() >= 2).then_some(ranges)
}

fn rst_valid_widths(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("grid")
    {
        return true;
    }
    trimmed
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|part| !part.is_empty())
        .all(|part| part.parse::<u64>().is_ok_and(|n| n > 0))
}

fn rst_parse_table_options(
    options: &HashMap<String, String>,
    row_count: usize,
    col_count: usize,
    extra_header_rows: usize,
) -> Option<(usize, usize)> {
    if let Some(widths) = options.get("widths")
        && !rst_valid_widths(widths)
    {
        return None;
    }
    let opt_header_rows = match options.get("header-rows") {
        Some(raw) => raw.trim().parse::<usize>().ok()?,
        None => 0,
    };
    let header_rows = extra_header_rows.checked_add(opt_header_rows)?;
    if header_rows > row_count {
        return None;
    }
    let stub_columns = match options.get("stub-columns") {
        Some(raw) => raw.trim().parse::<usize>().ok()?,
        None => 0,
    };
    if stub_columns > col_count {
        return None;
    }
    Some((header_rows, stub_columns))
}

enum RstTableOutcome {
    Rendered(String),
    LimitExceeded,
    Unsupported,
}

fn format_rst_table(
    title: &str,
    rows: &[Vec<String>],
    header_rows: usize,
    stub_columns: usize,
    refs: &RstRefs<'_>,
) -> RstTableOutcome {
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if rows.is_empty() || cols == 0 {
        return RstTableOutcome::Unsupported;
    }
    let is_html = header_rows >= 2;
    if !table_within_limits(rows, cols, header_rows, is_html) {
        return RstTableOutcome::LimitExceeded;
    }
    let rendered = if is_html {
        let mut html = String::from("<table>\n<thead>\n");
        for row in &rows[..header_rows] {
            html.push_str("<tr>");
            for col in 0..cols {
                html.push_str("<th>");
                if let Some(cell) = row.get(col) {
                    push_html_table_cell(&mut html, cell);
                }
                html.push_str("</th>");
            }
            html.push_str("</tr>\n");
        }
        html.push_str("</thead>\n");
        if header_rows < rows.len() {
            html.push_str("<tbody>\n");
            for row in &rows[header_rows..] {
                html.push_str("<tr>");
                for col in 0..cols {
                    let tag = if col < stub_columns { "th" } else { "td" };
                    html.push('<');
                    html.push_str(tag);
                    html.push('>');
                    if let Some(cell) = row.get(col) {
                        push_html_table_cell(&mut html, cell);
                    }
                    html.push_str("</");
                    html.push_str(tag);
                    html.push('>');
                }
                html.push_str("</tr>\n");
            }
            html.push_str("</tbody>\n");
        }
        html.push_str("</table>");
        html
    } else {
        let Some(md) = try_table(rows, header_rows == 1) else {
            return RstTableOutcome::LimitExceeded;
        };
        md
    };
    if title.is_empty() {
        RstTableOutcome::Rendered(rendered)
    } else {
        RstTableOutcome::Rendered(format!("*{}*\n\n{rendered}", rst_inline(title, refs)))
    }
}

/// Expand leading tabs to 8-column stops for RST bullet list indentation math.
fn expand_leading_tabs(line: &str) -> String {
    let mut col = 0usize;
    let mut rest_start = 0usize;
    for (idx, ch) in line.char_indices() {
        match ch {
            ' ' => {
                col += 1;
                rest_start = idx + 1;
            }
            '\t' => {
                col += 8 - (col % 8);
                rest_start = idx + 1;
            }
            _ => break,
        }
    }
    if !line[..rest_start].contains('\t') {
        return line.to_owned();
    }
    let mut out = String::with_capacity(col + line.len() - rest_start);
    out.extend(std::iter::repeat_n(' ', col));
    out.push_str(&line[rest_start..]);
    out
}

fn is_bullet_line(line: &str, marker: Option<u8>) -> Option<u8> {
    let &first = line.as_bytes().first()?;
    if !matches!(first, b'*' | b'-' | b'+') {
        return None;
    }
    if let Some(expected) = marker
        && first != expected
    {
        return None;
    }
    match line.as_bytes().get(1) {
        None | Some(b' ' | b'\t') => Some(first),
        _ => None,
    }
}

/// Split a dedented RST bullet list into item blocks, stripping each item's
/// leading bullet marker while preserving its internal relative indentation.
fn split_rst_bullet_items(lines: &[String]) -> Option<Vec<Vec<String>>> {
    let first = lines.iter().position(|line| !line.trim().is_empty())?;
    let last = lines.iter().rposition(|line| !line.trim().is_empty())?;
    let slice = &lines[first..=last];
    let marker = is_bullet_line(&slice[0], None)?;
    let mut items: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for line in slice {
        if line.trim().is_empty() {
            current.push(String::new());
            continue;
        }
        if indent(line) == 0 {
            is_bullet_line(line, Some(marker))?;
            if !current.is_empty() {
                items.push(std::mem::take(&mut current));
            }
            // Replace the single-byte ASCII bullet with a space so all lines in
            // this item share the exact same column origin before dedenting.
            let mut stripped = String::with_capacity(line.len());
            stripped.push(' ');
            stripped.push_str(&line[1..]);
            current.push(expand_leading_tabs(&stripped));
        } else {
            current.push(line.clone());
        }
    }
    if !current.is_empty() {
        items.push(current);
    }
    let dedented = items
        .into_iter()
        .map(|chunk| {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let block = dedent(&refs);
            if block.is_empty() {
                Vec::new()
            } else {
                block.lines().map(str::to_owned).collect()
            }
        })
        .collect();
    Some(dedented)
}

fn rst_list_table(
    title: &str,
    options: &HashMap<String, String>,
    body: &str,
    refs: &RstRefs<'_>,
) -> RstTableOutcome {
    let lines: Vec<String> = body.lines().map(expand_leading_tabs).collect();
    let Some(row_blocks) = split_rst_bullet_items(&lines) else {
        return RstTableOutcome::Unsupported;
    };
    if row_blocks.is_empty() {
        return RstTableOutcome::Unsupported;
    }
    let row_count = row_blocks.len();
    if row_count > MAX_TABLE_CELLS {
        return RstTableOutcome::LimitExceeded;
    }
    let mut rows = Vec::with_capacity(row_count);
    let mut max_cols = 0usize;
    let mut raw_bytes = 0usize;
    for row_block in &row_blocks {
        let Some(cell_blocks) = split_rst_bullet_items(row_block) else {
            return RstTableOutcome::Unsupported;
        };
        if cell_blocks.is_empty() {
            return RstTableOutcome::Unsupported;
        }
        max_cols = max_cols.max(cell_blocks.len());
        if row_count
            .checked_mul(max_cols)
            .is_none_or(|area| area > MAX_TABLE_CELLS)
        {
            return RstTableOutcome::LimitExceeded;
        }
        let mut cells = Vec::with_capacity(cell_blocks.len());
        for cell_lines in cell_blocks {
            // Join wrapped lines within a paragraph with a space and separate
            // paragraphs with a newline (which `try_table()` renders as `<br>`).
            let mut paragraphs: Vec<String> = Vec::new();
            let mut current = String::new();
            for raw in cell_lines {
                let t = raw.trim();
                if t.is_empty() {
                    if !current.is_empty() {
                        paragraphs.push(std::mem::take(&mut current));
                    }
                } else {
                    if !current.is_empty() {
                        current.push(' ');
                    }
                    current.push_str(&rst_inline(t, refs));
                }
            }
            if !current.is_empty() {
                paragraphs.push(current);
            }
            let joined = paragraphs.join("\n");
            raw_bytes = raw_bytes.saturating_add(joined.len());
            if raw_bytes > MAX_TABLE_BYTES {
                return RstTableOutcome::LimitExceeded;
            }
            cells.push(joined);
        }
        rows.push(cells);
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return RstTableOutcome::Unsupported;
    }
    let Some((header_rows, stub_columns)) = rst_parse_table_options(options, rows.len(), cols, 0)
    else {
        return RstTableOutcome::Unsupported;
    };
    format_rst_table(title, &rows, header_rows, stub_columns, refs)
}

fn parse_rst_char_option(value: &str, allow_named: bool) -> Option<char> {
    let trimmed = value.trim();
    if allow_named {
        if trimmed.eq_ignore_ascii_case("tab") {
            return Some('\t');
        }
        if trimmed.eq_ignore_ascii_case("space") {
            return Some(' ');
        }
    }
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    chars.next().is_none().then_some(ch)
}

enum CsvParseError {
    Malformed,
    LimitExceeded,
}

#[derive(Clone, Copy)]
struct CsvDialect {
    delim: char,
    quote: char,
    escape: Option<char>,
    keep_space: bool,
}

/// Linear-time RFC 4180 + Docutils `csv-table` parser supporting `:delim:`,
/// `:quote:`, `:escape:`, and `skipinitialspace` (`!keep_space`).
/// Enforces `MAX_TABLE_CELLS` on the padded rectangular area (`rows * max_cols`)
/// and `MAX_TABLE_BYTES` on raw cell text while parsing so ragged adversarial
/// inputs bail out before padding or formatting.
fn parse_rst_csv(
    source: &str,
    dialect: CsvDialect,
    base_rows: usize,
    base_max_cols: usize,
    raw_bytes: &mut usize,
) -> std::result::Result<(Vec<Vec<String>>, usize), CsvParseError> {
    let CsvDialect {
        delim,
        quote,
        escape,
        keep_space,
    } = dialect;
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut chars = source.chars().peekable();
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut had_field_content = false;
    let mut max_cols = base_max_cols;

    let check_area =
        |total_rows: usize, max_cols: usize| -> std::result::Result<(), CsvParseError> {
            if total_rows
                .checked_mul(max_cols)
                .is_none_or(|area| area > MAX_TABLE_CELLS)
            {
                return Err(CsvParseError::LimitExceeded);
            }
            Ok(())
        };

    while let Some(ch) = chars.next() {
        if in_quotes {
            if Some(ch) == escape {
                let next = chars.next().ok_or(CsvParseError::Malformed)?;
                field.push(next);
            } else if ch == quote {
                if chars.peek() == Some(&quote) {
                    chars.next();
                    field.push(quote);
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
            if field.len().saturating_add(*raw_bytes) > MAX_TABLE_BYTES {
                return Err(CsvParseError::LimitExceeded);
            }
            continue;
        }
        if at_field_start && !keep_space && matches!(ch, ' ' | '\t') && ch != delim {
            continue;
        }
        if at_field_start && ch == quote {
            in_quotes = true;
            at_field_start = false;
            had_field_content = true;
            continue;
        }
        if Some(ch) == escape {
            let next = chars.next().ok_or(CsvParseError::Malformed)?;
            field.push(next);
            if field.len().saturating_add(*raw_bytes) > MAX_TABLE_BYTES {
                return Err(CsvParseError::LimitExceeded);
            }
            at_field_start = false;
            had_field_content = true;
            continue;
        }
        if ch == delim {
            *raw_bytes = raw_bytes.saturating_add(field.len());
            if *raw_bytes > MAX_TABLE_BYTES {
                return Err(CsvParseError::LimitExceeded);
            }
            row.push(std::mem::take(&mut field));
            max_cols = max_cols.max(row.len() + 1);
            check_area(base_rows + rows.len() + 1, max_cols)?;
            at_field_start = true;
            had_field_content = true;
            continue;
        }
        if ch == '\n' {
            if had_field_content || !row.is_empty() {
                *raw_bytes = raw_bytes.saturating_add(field.len());
                if *raw_bytes > MAX_TABLE_BYTES {
                    return Err(CsvParseError::LimitExceeded);
                }
                row.push(std::mem::take(&mut field));
                max_cols = max_cols.max(row.len());
                rows.push(std::mem::take(&mut row));
                check_area(base_rows + rows.len(), max_cols)?;
            }
            at_field_start = true;
            had_field_content = false;
            continue;
        }
        field.push(ch);
        if field.len().saturating_add(*raw_bytes) > MAX_TABLE_BYTES {
            return Err(CsvParseError::LimitExceeded);
        }
        at_field_start = false;
        had_field_content = true;
    }
    if in_quotes {
        return Err(CsvParseError::Malformed);
    }
    if had_field_content || !row.is_empty() {
        *raw_bytes = raw_bytes.saturating_add(field.len());
        if *raw_bytes > MAX_TABLE_BYTES {
            return Err(CsvParseError::LimitExceeded);
        }
        row.push(field);
        max_cols = max_cols.max(row.len());
        rows.push(row);
        check_area(base_rows + rows.len(), max_cols)?;
    }
    Ok((rows, max_cols))
}

fn rst_csv_table(
    title: &str,
    options: &HashMap<String, String>,
    body: &str,
    refs: &RstRefs<'_>,
) -> RstTableOutcome {
    let delim = match options.get("delim") {
        Some(raw) => match parse_rst_char_option(raw, true) {
            Some(c) => c,
            None => return RstTableOutcome::Unsupported,
        },
        None => ',',
    };
    let quote = match options.get("quote") {
        Some(raw) => match parse_rst_char_option(raw, false) {
            Some(c) => c,
            None => return RstTableOutcome::Unsupported,
        },
        None => '"',
    };
    let escape = match options.get("escape") {
        Some(raw) if !raw.trim().is_empty() => match parse_rst_char_option(raw, false) {
            Some(c) => Some(c),
            None => return RstTableOutcome::Unsupported,
        },
        _ => None,
    };
    let keep_space = options.contains_key("keepspace");

    let dialect = CsvDialect {
        delim,
        quote,
        escape,
        keep_space,
    };

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut extra_header_rows = 0usize;
    let mut max_cols = 0usize;
    let mut raw_bytes = 0usize;
    if let Some(header_raw) = options.get("header") {
        let (parsed, cols) = match parse_rst_csv(header_raw, dialect, 0, 0, &mut raw_bytes) {
            Ok(v) => v,
            Err(CsvParseError::LimitExceeded) => return RstTableOutcome::LimitExceeded,
            Err(CsvParseError::Malformed) => return RstTableOutcome::Unsupported,
        };
        if parsed.is_empty() {
            return RstTableOutcome::Unsupported;
        }
        extra_header_rows = parsed.len();
        max_cols = cols;
        rows.extend(parsed);
    }
    if !body.trim().is_empty() {
        let (parsed, cols) =
            match parse_rst_csv(body, dialect, rows.len(), max_cols, &mut raw_bytes) {
                Ok(v) => v,
                Err(CsvParseError::LimitExceeded) => return RstTableOutcome::LimitExceeded,
                Err(CsvParseError::Malformed) => return RstTableOutcome::Unsupported,
            };
        max_cols = max_cols.max(cols);
        rows.extend(parsed);
    }
    if rows.is_empty() || max_cols == 0 {
        return RstTableOutcome::Unsupported;
    }
    if rows
        .len()
        .checked_mul(max_cols)
        .is_none_or(|area| area > MAX_TABLE_CELLS)
    {
        return RstTableOutcome::LimitExceeded;
    }
    let mut rendered_bytes = 0usize;
    for row in &mut rows {
        for cell in row.iter_mut() {
            *cell = rst_inline(cell.trim(), refs);
            rendered_bytes = rendered_bytes.saturating_add(cell.len());
            if rendered_bytes > MAX_TABLE_BYTES {
                return RstTableOutcome::LimitExceeded;
            }
        }
    }
    let Some((header_rows, stub_columns)) =
        rst_parse_table_options(options, rows.len(), max_cols, extra_header_rows)
    else {
        return RstTableOutcome::Unsupported;
    };
    format_rst_table(title, &rows, header_rows, stub_columns, refs)
}

fn org_inline(text: &str, depth: usize) -> String {
    if depth > MAX_DEPTH {
        return text.to_owned();
    }
    let mut out = String::new();
    let mut pos = 0;
    let mut has_math_paren = true;
    let mut has_math_bracket = true;
    let mut cached_wiki_close: Option<usize> = None;
    let mut no_wiki_close = false;
    while pos < text.len() {
        let tail = &text[pos..];
        let math = if tail.starts_with("\\(") && has_math_paren {
            Some(("\\(", "\\)", "$", true))
        } else if tail.starts_with("\\[") && has_math_bracket {
            Some(("\\[", "\\]", "$$", false))
        } else {
            None
        };
        if let Some((open, close, marker, is_paren)) = math {
            if let Some(end) = tail[open.len()..].find(close) {
                out.push_str(marker);
                out.push_str(&tail[open.len()..open.len() + end]);
                out.push_str(marker);
                pos += open.len() + end + close.len();
                continue;
            }
            if is_paren {
                has_math_paren = false;
            } else {
                has_math_bracket = false;
            }
        }
        if !no_wiki_close && let Some(rest) = tail.strip_prefix("[[") {
            let body_start = pos + 2;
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
                let raw = &rest[..end];
                let (target, description) = raw
                    .split_once("][")
                    .map(|(a, b)| (a, Some(b)))
                    .unwrap_or((raw, None));
                let target = target.strip_prefix("file:").unwrap_or(target);
                let target = if let Some(title) = target.strip_prefix('*') {
                    format!("#{}", slug(title))
                } else if let Some(id) = target.strip_prefix("id:") {
                    format!("#{id}")
                } else {
                    target.to_owned()
                };
                let extension = target
                    .split(['?', '#'])
                    .next()
                    .unwrap_or("")
                    .rsplit('.')
                    .next()
                    .unwrap_or("")
                    .to_lowercase();
                let is_image = matches!(
                    extension.as_str(),
                    "png" | "jpg" | "jpeg" | "gif" | "svg" | "webp" | "bmp" | "tiff" | "avif"
                );
                if let Some(description) = description {
                    out.push_str(&link(&org_inline(description, depth + 1), &target));
                } else if is_image {
                    out.push_str(&image("", &target));
                } else if target.starts_with("http://")
                    || target.starts_with("https://")
                    || target.starts_with("mailto:")
                {
                    out.push_str(&format!("<{}>", autolink_destination(&target)));
                } else {
                    out.push_str(&link(&target, &target));
                }
                pos += end + 4;
                continue;
            }
        }
        if let Some(rest) = tail.strip_prefix("[fn:")
            && let Some(end) = rest.find(']')
        {
            out.push_str(&format!("[^{}]", &rest[..end]));
            pos += end + 5;
            continue;
        }
        let ch = tail.chars().next().unwrap();
        if "~=*/_+".contains(ch) {
            let previous = text[..pos].chars().last();
            let opens = previous.is_none_or(|c| c.is_whitespace() || "-({'\"[".contains(c));
            if opens && let Some(end) = tail[ch.len_utf8()..].find(ch) {
                let body = &tail[ch.len_utf8()..ch.len_utf8() + end];
                let after = &tail[ch.len_utf8() + end + ch.len_utf8()..];
                let closes = after
                    .chars()
                    .next()
                    .is_none_or(|c| c.is_whitespace() || "-.,:!?;')\"}]".contains(c));
                if !body.is_empty()
                    && !body.starts_with(char::is_whitespace)
                    && !body.ends_with(char::is_whitespace)
                    && closes
                {
                    let value = match ch {
                        '~' | '=' => code(body),
                        '*' => format!("**{}**", org_inline(body, depth + 1)),
                        '/' => format!("*{}*", org_inline(body, depth + 1)),
                        '_' => format!("<u>{}</u>", org_inline(body, depth + 1)),
                        '+' => format!("~~{}~~", org_inline(body, depth + 1)),
                        _ => unreachable!(),
                    };
                    out.push_str(&value);
                    pos += end + 2 * ch.len_utf8();
                    continue;
                }
            }
        }
        out.push(ch);
        pos += ch.len_utf8();
    }
    out
}

fn is_org_headline(line: &str) -> bool {
    if !line.starts_with('*') {
        return false;
    }
    let count = line.bytes().take_while(|b| *b == b'*').count();
    line[count..].starts_with(char::is_whitespace)
}

fn is_org_tag_group(token: &str) -> bool {
    let Some(inner) = token.strip_prefix(':').and_then(|s| s.strip_suffix(':')) else {
        return false;
    };
    !inner.is_empty()
        && inner.split(':').all(|tag| {
            !tag.is_empty()
                && tag
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '@' | '#' | '%'))
        })
}

/// Strip Org headline workflow keywords (`TODO`/`DONE`), priority cookies
/// (`[#A]`), and trailing `:tag1:tag2:` groups while leaving ordinary colons
/// and empty-result headings intact.
fn clean_org_heading(raw: &str) -> &str {
    let mut text = raw.trim();
    for keyword in ["TODO", "DONE"] {
        if let Some(after) = text.strip_prefix(keyword)
            && after.starts_with(char::is_whitespace)
        {
            let rest = after.trim_start();
            if !rest.is_empty() {
                text = rest;
                break;
            }
        }
    }
    let bytes = text.as_bytes();
    if bytes.len() >= 5
        && bytes[0] == b'['
        && bytes[1] == b'#'
        && bytes[2].is_ascii_alphanumeric()
        && bytes[3] == b']'
        && text[4..].starts_with(char::is_whitespace)
    {
        let rest = text[4..].trim_start();
        if !rest.is_empty() {
            text = rest;
        }
    }
    if let Some(split_pos) = text.rfind(char::is_whitespace) {
        let tail = text[split_pos..].trim_start();
        let head = text[..split_pos].trim_end();
        if !head.is_empty() && is_org_tag_group(tail) {
            text = head;
        }
    }
    text
}

fn org(
    source: &str,
    metadata: &mut serde_json::Map<String, serde_json::Value>,
    warnings: &mut Vec<String>,
    depth: usize,
) -> String {
    if depth > MAX_DEPTH {
        warn(
            warnings,
            "Org nesting limit reached; remaining source preserved.",
        );
        return fence(source, "org");
    }
    let lines: Vec<_> = source.lines().collect();
    let mut out = Blocks::new(source.len());
    let mut no_drawer_end_until = 0usize;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();
        let upper = trimmed.to_ascii_uppercase();
        if let Some(rest) = upper.strip_prefix("#+BEGIN_") {
            let name = rest.split_whitespace().next().unwrap_or("");
            let args = trimmed.get(8 + name.len()..).unwrap_or("").trim();
            let start = i;
            let body_start = i + 1;
            i += 1;
            let mut nesting = 1;
            while i < lines.len() {
                let current = lines[i].trim().to_ascii_uppercase();
                if current == format!("#+END_{name}") {
                    nesting -= 1;
                    if nesting == 0 {
                        break;
                    }
                }
                if !matches!(name, "SRC" | "EXAMPLE" | "EXPORT" | "COMMENT")
                    && current
                        .strip_prefix(&format!("#+BEGIN_{name}"))
                        .is_some_and(|s| s.is_empty() || s.starts_with(char::is_whitespace))
                {
                    nesting += 1;
                }
                i += 1;
            }
            let body = lines[body_start..i].join("\n");
            let closed = i < lines.len();
            if closed {
                i += 1;
            } else {
                warn(
                    warnings,
                    format!("Unclosed Org {name} block; content preserved."),
                );
            }
            match name {
                "SRC" => push_block(
                    &mut out,
                    fence_lines(
                        &lines[body_start..if closed { i - 1 } else { i }],
                        args.split_whitespace().next().unwrap_or(""),
                    ),
                ),
                "EXAMPLE" => push_block(
                    &mut out,
                    fence_lines(&lines[body_start..if closed { i - 1 } else { i }], ""),
                ),
                "QUOTE" => push_block(
                    &mut out,
                    org(&body, metadata, warnings, depth + 1)
                        .lines()
                        .map(|line| format!("> {line}"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                "VERSE" => push_block(
                    &mut out,
                    body.lines()
                        .map(|line| format!("{}  ", org_inline(line, 0)))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                "COMMENT" => {}
                "EXPORT"
                    if args.eq_ignore_ascii_case("markdown")
                        || args.eq_ignore_ascii_case("md")
                        || args.eq_ignore_ascii_case("html") =>
                {
                    push_block(&mut out, body)
                }
                _ => {
                    warn(
                        warnings,
                        format!("Org {name} block preserved as source without execution."),
                    );
                    push_block(&mut out, fence(&lines[start..i].join("\n"), "org"));
                }
            }
            continue;
        }
        if trimmed.starts_with("#+")
            && let Some((key, value)) = trimmed[2..].split_once(':')
        {
            match key.to_ascii_uppercase().as_str() {
                "TITLE" => {
                    metadata.insert("title".into(), org_inline(value.trim(), 0).into());
                }
                // A local file's frontmatter holds only the title, so the
                // author and the date are also kept where the source has them.
                "AUTHOR" => {
                    metadata.insert("author".into(), value.trim().into());
                    if !value.trim().is_empty() {
                        push_block(
                            &mut out,
                            format!("**Author:** {}", org_inline(value.trim(), 0)),
                        );
                    }
                }
                "DATE" => {
                    metadata.insert("published".into(), value.trim().into());
                    if !value.trim().is_empty() {
                        push_block(
                            &mut out,
                            format!("**Date:** {}", org_inline(value.trim(), 0)),
                        );
                    }
                }
                "CAPTION" => push_block(&mut out, format!("*{}*", org_inline(value.trim(), 0))),
                "NAME" => push_block(&mut out, format!("<a id=\"{}\"></a>", slug(value.trim()))),
                _ => {
                    warn(
                        warnings,
                        format!("Org keyword '{}' preserved without evaluation.", key),
                    );
                    push_block(&mut out, code(line));
                }
            }
            i += 1;
            continue;
        }
        if trimmed.starts_with("# ") || trimmed == "#" {
            i += 1;
            continue;
        }
        if line.starts_with('*') {
            let count = line.bytes().take_while(|b| *b == b'*').count();
            if line[count..].starts_with(char::is_whitespace) {
                let heading = clean_org_heading(&line[count..]);
                out.push(format!(
                    "{} {}",
                    "#".repeat(count.min(6)),
                    org_inline(heading, 0)
                ));
                i += 1;
                continue;
            }
        }
        let trimmed_both = trimmed.trim_end();
        if (trimmed_both.eq_ignore_ascii_case(":PROPERTIES:")
            || trimmed_both.eq_ignore_ascii_case(":LOGBOOK:"))
            && i >= no_drawer_end_until
        {
            let mut j = i + 1;
            let mut closed = None;
            while j < lines.len() {
                if lines[j].trim().eq_ignore_ascii_case(":END:") {
                    closed = Some(j);
                    break;
                }
                if is_org_headline(lines[j]) {
                    break;
                }
                j += 1;
            }
            if let Some(end_idx) = closed {
                i = end_idx + 1;
                continue;
            }
            no_drawer_end_until = j;
        }
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            let start = i;
            let mut rows = Vec::new();
            let mut header = false;
            let mut invalid = false;
            while i < lines.len()
                && lines[i].trim().starts_with('|')
                && lines[i].trim().ends_with('|')
            {
                let row = lines[i].trim().trim_matches('|');
                if row.chars().all(|c| "-+: ".contains(c)) && row.contains('-') {
                    if rows.len() == 1 {
                        header = true;
                    } else if !rows.is_empty() {
                        invalid = true;
                    }
                } else {
                    rows.push(
                        row.split('|')
                            .map(|cell| org_inline(cell.trim(), 0))
                            .collect::<Vec<_>>(),
                    );
                }
                i += 1;
            }
            if invalid
                || rows
                    .iter()
                    .any(|row| row.len() != rows.first().map(Vec::len).unwrap_or(0))
            {
                warn(
                    warnings,
                    "Org table with irregular boundaries preserved as source.",
                );
                push_block(&mut out, fence(&lines[start..i].join("\n"), "org"));
            } else if let Some(rendered) = try_table(&rows, header) {
                push_block(&mut out, rendered);
            } else {
                warn(
                    warnings,
                    "Org table exceeds table size limit; preserved as source.",
                );
                push_block(&mut out, fence(&lines[start..i].join("\n"), "org"));
            }
            continue;
        }
        if let Some(note) = trimmed.strip_prefix("[fn:")
            && let Some((name, body)) = note.split_once(']')
        {
            push_block(
                &mut out,
                format!("[^{name}]: {}", org_inline(body.trim_start(), 0)),
            );
            i += 1;
            continue;
        }
        if trimmed.starts_with(": ") || trimmed == ":" {
            // Consecutive example lines are one block.
            let mut example = Vec::new();
            while i < lines.len() {
                let line = lines[i].trim_start();
                match line
                    .strip_prefix(": ")
                    .or_else(|| (line == ":").then_some(""))
                {
                    Some(body) => example.push(body),
                    None => break,
                }
                i += 1;
            }
            push_block(&mut out, fence_lines(&example, ""));
            continue;
        }
        out.push(org_inline(line, 0));
        i += 1;
    }
    finish(out.text)
}

fn skip_space(text: &str, mut pos: usize) -> usize {
    while let Some(ch) = text[pos..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        pos += ch.len_utf8();
    }
    pos
}

fn command(text: &str, pos: usize) -> (&str, usize) {
    let start = pos + 1;
    let Some(first) = text[start..].chars().next() else {
        return ("", start);
    };
    let mut end = start + first.len_utf8();
    if first.is_ascii_alphabetic() {
        while text
            .as_bytes()
            .get(end)
            .is_some_and(u8::is_ascii_alphabetic)
        {
            end += 1;
        }
        if text[end..].starts_with('*') {
            end += 1;
        }
    }
    (&text[start..end], end)
}

/// A `\verb` literal ends at the matching delimiter on its own line.
/// Braces, percent signs and environment names inside have no TeX effect.
fn verb(text: &str, pos: usize) -> Option<(&str, usize)> {
    let delimiter = text[pos..].chars().next()?;
    if delimiter.is_whitespace() {
        return None;
    }
    let start = pos + delimiter.len_utf8();
    let end = start + text[start..].find([delimiter, '\n'])?;
    text[end..]
        .starts_with(delimiter)
        .then_some((&text[start..end], end + delimiter.len_utf8()))
}

fn group(
    text: &str,
    pos: usize,
    open: u8,
    close: u8,
    comments: bool,
) -> Option<(&str, usize, bool)> {
    let start = skip_space(text, pos);
    if text.as_bytes().get(start) != Some(&open) {
        return None;
    }
    let content = start + 1;
    let mut at = content;
    let mut depth = 1;
    let mut braces = 0;
    while at < text.len() {
        // Only slice at ASCII delimiters, all of which are UTF-8 boundaries.
        let ch = text.as_bytes()[at];
        if ch == b'\\' {
            if text[at..].starts_with("\\verb") {
                let (name, end) = command(text, at);
                if matches!(name, "verb" | "verb*")
                    && let Some((_, end)) = verb(text, end)
                {
                    at = end;
                    continue;
                }
            }
            at += 1;
            if let Some(next) = text[at..].chars().next() {
                at += next.len_utf8();
            }
            continue;
        }
        if ch == b'%' && comments {
            at = text[at..]
                .find('\n')
                .map(|end| at + end + 1)
                .unwrap_or(text.len());
            continue;
        }
        if open == b'[' {
            if ch == b'{' {
                braces += 1;
            }
            if ch == b'}' && braces > 0 {
                braces -= 1;
            }
        }
        if braces == 0 {
            if ch == open {
                depth += 1;
            }
            if ch == close {
                depth -= 1;
                if depth == 0 {
                    return Some((&text[content..at], at + 1, true));
                }
            }
        }
        at += 1;
    }
    Some((&text[content..], text.len(), false))
}

fn argument(text: &str, pos: usize) -> Option<(&str, usize, bool)> {
    group(text, pos, b'{', b'}', true)
}

fn environment_end<'a>(text: &'a str, start: usize, name: &str) -> (&'a str, usize, bool) {
    if matches!(name, "verbatim" | "Verbatim" | "lstlisting" | "minted") {
        let closing = format!("\\end{{{name}}}");
        return text[start..]
            .find(&closing)
            .map(|end| (&text[start..start + end], start + end + closing.len(), true))
            .unwrap_or((&text[start..], text.len(), false));
    }
    let mut at = start;
    let mut level = 1;
    while at < text.len() {
        let ch = text.as_bytes()[at];
        if ch == b'%' {
            at = text[at..]
                .find('\n')
                .map(|n| at + n + 1)
                .unwrap_or(text.len());
            continue;
        }
        if ch == b'\\' {
            let command_start = at;
            let (cmd, next) = command(text, at);
            at = next;
            if matches!(cmd, "verb" | "verb*")
                && let Some((_, end)) = verb(text, at)
            {
                at = end;
                continue;
            }
            if let Some((value, next, _)) = argument(text, at) {
                at = next;
                if cmd == "begin" && value == name {
                    level += 1;
                }
                if cmd == "end" && value == name {
                    level -= 1;
                    if level == 0 {
                        return (&text[start..command_start], at, true);
                    }
                }
                if cmd == "begin"
                    && matches!(value, "verbatim" | "Verbatim" | "lstlisting" | "minted")
                {
                    at = environment_end(text, at, value).1;
                }
            }
            continue;
        }
        // A command, a verbatim span and a comment always start
        // with one of these two ASCII bytes, even in UTF-8 input.
        let Some(skip) = memchr::memchr2(b'\\', b'%', &text.as_bytes()[at + 1..]) else {
            break;
        };
        at += 1 + skip;
    }
    (&text[start..], text.len(), false)
}

/// Standard LaTeX declarations can be in the preamble or in the
/// document itself. Only an explicit top-level title request emits the
/// block. Do not expand macros, supply a clock date, or repeat the block.
#[derive(Default)]
struct TexTitle {
    title: String,
    author: String,
    date: String,
    shown: bool,
}

impl TexTitle {
    fn declare(&mut self, name: &str, value: &str, warnings: &mut Vec<String>) {
        if name == "date" && value.trim() == "\\today" {
            self.date.clear();
            return;
        }
        let field = match name {
            "title" => &mut self.title,
            "author" => &mut self.author,
            "date" => &mut self.date,
            _ => return,
        };
        let mut state = TexState {
            warnings,
            notes: Vec::new(),
            collect_notes: false,
            front: Self::default(),
        };
        *field = tex_fragment(value, &mut state, 0, None, 0)
            .trim()
            .to_owned();
    }

    fn emit(&mut self, out: &mut String) {
        if self.shown || self.title.is_empty() {
            return;
        }
        self.shown = true;
        if out.trim().is_empty() {
            out.clear();
        } else {
            out.push_str("\n\n");
        }
        out.push_str("# ");
        for (i, line) in self.title.lines().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(line.trim());
        }
        for value in [&self.author, &self.date] {
            if !value.is_empty() {
                out.push_str("\n\n");
                for (i, line) in value.lines().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    out.push_str(line.trim_start());
                }
            }
        }
        out.push_str("\n\n");
    }
}

fn tex(
    source: &str,
    metadata: &mut serde_json::Map<String, serde_json::Value>,
    warnings: &mut Vec<String>,
) -> String {
    let mut at = 0;
    let mut front = TexTitle::default();
    let mut body = source;
    while at < source.len() {
        let ch = source.as_bytes()[at];
        if ch == b'%' {
            at = source[at..]
                .find('\n')
                .map(|n| at + n + 1)
                .unwrap_or(source.len());
            continue;
        }
        if ch == b'\\' {
            let (name, next) = command(source, at);
            at = next;
            if matches!(name, "verb" | "verb*")
                && let Some((_, end)) = verb(source, at)
            {
                at = end;
                continue;
            }
            if let Some((_, next, _)) = group(source, at, b'[', b']', true) {
                at = next;
            }
            if let Some((value, next, _)) = argument(source, at) {
                at = next;
                if matches!(name, "title" | "author" | "date") {
                    front.declare(name, value, warnings);
                    let value = match name {
                        "title" => &front.title,
                        "author" => &front.author,
                        _ => continue,
                    };
                    if !value.is_empty() {
                        metadata.insert(name.into(), value.as_str().into());
                    }
                }
                if name == "begin" && value == "document" {
                    let (contents, _, closed) = environment_end(source, at, "document");
                    body = contents;
                    if !closed {
                        warn(
                            warnings,
                            "Unclosed TeX document environment; available body preserved.",
                        );
                    }
                    break;
                }
                if name == "begin"
                    && matches!(value, "verbatim" | "Verbatim" | "lstlisting" | "minted")
                {
                    at = environment_end(source, at, value).1;
                }
            }
            continue;
        }
        // A command, a verbatim span and a comment always start
        // with one of these two ASCII bytes, even in UTF-8 input.
        let Some(skip) = memchr::memchr2(b'\\', b'%', &source.as_bytes()[at + 1..]) else {
            break;
        };
        at += 1 + skip;
    }
    // For a fragment the following pass starts at the beginning again.
    // Never carry a later declaration back to an earlier title request.
    if body.len() == source.len() {
        front = TexTitle::default();
    }
    let mut state = TexState {
        warnings,
        notes: Vec::new(),
        collect_notes: true,
        front,
    };
    let text = render_tex_body(body, &mut state);
    if state.front.shown {
        for (name, value) in [("title", state.front.title), ("author", state.front.author)] {
            if !value.is_empty() {
                metadata.insert(name.into(), value.into());
            }
        }
    }
    finish(text)
}

/// Indent continuation paragraphs, fenced code and nested lists by
/// their actual parent's marker width. Each nested list has already
/// indented its own items relative to its first column.
fn finish_tex_item(out: &mut String, item: Option<(usize, usize)>) {
    let Some((start, width)) = item else {
        return;
    };
    let Some(offset) = out[start..].find('\n') else {
        return;
    };
    let tail = start + offset + 1;
    if tail == out.len() {
        return;
    }
    let rest = out.split_off(tail);
    let spaces = " ".repeat(width);
    for line in rest.split_inclusive('\n') {
        if !line.trim().is_empty() {
            out.push_str(&spaces);
            out.push_str(line);
        } else if line.ends_with('\n') {
            out.push('\n');
        }
    }
}

struct TexState<'a> {
    warnings: &'a mut Vec<String>,
    notes: Vec<String>,
    collect_notes: bool,
    front: TexTitle,
}

#[cfg(test)]
fn tex_render(source: &str, warnings: &mut Vec<String>) -> String {
    render_tex_body(
        source,
        &mut TexState {
            warnings,
            notes: Vec::new(),
            collect_notes: true,
            front: TexTitle::default(),
        },
    )
}

fn render_tex_body(source: &str, state: &mut TexState<'_>) -> String {
    let mut body = tex_fragment(source, state, 0, None, 0);
    for (index, note) in state.notes.iter().enumerate() {
        body.push_str(&format!("\n\n[^{}]: ", index + 1));
        for (i, line) in note.trim().lines().enumerate() {
            if i != 0 {
                body.push('\n');
                if !line.is_empty() {
                    body.push_str("    ");
                }
            }
            body.push_str(line);
        }
    }
    body
}

fn tex_fragment(
    source: &str,
    state: &mut TexState<'_>,
    depth: usize,
    list: Option<&str>,
    enum_depth: usize,
) -> String {
    if depth > MAX_DEPTH {
        warn(
            state.warnings,
            "TeX nesting limit reached; remaining source preserved.",
        );
        return fence(source, "tex");
    }
    let mut out = String::with_capacity(source.len());
    let mut pos = 0;
    let mut item_number = 1usize;
    let mut item = None;
    let counter_name = match enum_depth {
        1 => "enumi",
        2 => "enumii",
        3 => "enumiii",
        4 => "enumiv",
        _ => "",
    };
    while pos < source.len() {
        let start = pos;
        while pos < source.len()
            && !matches!(source.as_bytes()[pos], b'%' | b'$' | b'{' | b'\\' | b'~')
        {
            pos += 1;
        }
        if pos > start {
            out.push_str(&source[start..pos]);
        }
        if pos == source.len() {
            break;
        }
        let tail = &source[pos..];
        let ch = char::from(tail.as_bytes()[0]);
        if ch == '%' {
            while out.ends_with([' ', '\t']) {
                out.pop();
            }
            pos = tail.find('\n').map(|n| pos + n + 1).unwrap_or(source.len());
            if !out.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }
        if ch == '$' {
            let marker = if tail.starts_with("$$") { "$$" } else { "$" };
            let mut end = marker.len();
            let mut found = None;
            while end < tail.len() {
                if tail[end..].starts_with('\\') {
                    end += 1;
                    if let Some(next) = tail[end..].chars().next() {
                        end += next.len_utf8();
                    }
                    continue;
                }
                if tail[end..].starts_with(marker) {
                    found = Some(end + marker.len());
                    break;
                }
                end += tail[end..].chars().next().unwrap().len_utf8();
            }
            if let Some(end) = found {
                out.push_str(&tail[..end]);
                pos += end;
                continue;
            }
            warn(
                state.warnings,
                "Unclosed TeX math delimiter; source preserved.",
            );
            out.push_str(tail);
            break;
        }
        if ch == '{' {
            let (value, next, closed) = argument(source, pos).unwrap();
            if !closed {
                warn(
                    state.warnings,
                    "Unbalanced TeX braces; available content preserved.",
                );
            }
            out.push_str(&tex_fragment(value, state, depth + 1, list, enum_depth));
            pos = next;
            continue;
        }
        if ch == '~' {
            out.push(' ');
            pos += 1;
            continue;
        }
        let begin = pos;
        let (raw_name, next) = command(source, pos);
        let name = raw_name.trim_end_matches('*');
        pos = next;
        if matches!(name, "(" | "[") {
            let close = if name == "(" { "\\)" } else { "\\]" };
            if let Some(end) = source[pos..].find(close) {
                let marker = if name == "(" { "$" } else { "$$" };
                out.push_str(marker);
                out.push_str(&source[pos..pos + end]);
                out.push_str(marker);
                pos += end + close.len();
            } else {
                warn(
                    state.warnings,
                    "Unclosed TeX math delimiter; source preserved.",
                );
                out.push_str(&source[begin..]);
                break;
            }
            continue;
        }
        if matches!(name, "%" | "&" | "_" | "$" | "#" | "{" | "}") {
            out.push_str(name);
            continue;
        }
        if name == "\\" {
            out.push_str("  \n");
            // A source line ending immediately after TeX's hard
            // break is one break, not a new paragraph or a code block.
            let rest = source[pos..].trim_start_matches([' ', '\t']);
            if let Some(rest) = rest.strip_prefix('\n') {
                pos = source.len() - rest.len();
            }
            continue;
        }
        if name == "verb" {
            if let Some((literal, next)) = verb(source, pos) {
                out.push_str(&code(literal));
                pos = next;
                continue;
            }
            warn(
                state.warnings,
                "Unclosed TeX verbatim command; source preserved.",
            );
            out.push_str(&source[begin..]);
            break;
        }
        if name == "begin" {
            let Some((environment, next, closed)) = argument(source, pos) else {
                out.push_str("\\begin");
                continue;
            };
            pos = next;
            if !closed {
                warn(
                    state.warnings,
                    "Unbalanced TeX environment name; source preserved.",
                );
                out.push_str(&source[begin..]);
                break;
            }
            let mut options = "";
            if let Some((value, next, _)) = group(source, pos, b'[', b']', true) {
                options = value;
                pos = next;
            }
            let mut language = "";
            if environment == "minted"
                && let Some((value, next, _)) = argument(source, pos)
            {
                language = value;
                pos = next;
            }
            if environment == "otherlanguage"
                && let Some((_, next, _)) = argument(source, pos)
            {
                pos = next;
            }
            if environment == "lstlisting" {
                language = options
                    .split(',')
                    .find_map(|part| part.trim().strip_prefix("language="))
                    .unwrap_or("");
            }
            if matches!(
                environment,
                "tabular" | "tabular*" | "tabularx" | "longtable"
            ) {
                if matches!(environment, "tabular*" | "tabularx")
                    && let Some((_, next, _)) = argument(source, pos)
                {
                    pos = next;
                }
                if let Some((_, next, _)) = argument(source, pos) {
                    pos = next;
                }
            }
            let (body, next, closed) = environment_end(source, pos, environment);
            pos = next;
            if !closed {
                warn(
                    state.warnings,
                    format!("Unclosed TeX {environment} environment; available content preserved."),
                );
            }
            let rendered = match environment {
                "verbatim" | "Verbatim" | "lstlisting" | "minted" => fence(body, language),
                "equation" | "equation*" | "displaymath" | "math" => {
                    format!("$$\n{}\n$$", body.trim())
                }
                "align" | "align*" | "alignat" | "alignat*" | "eqnarray" | "eqnarray*"
                | "gather" | "gather*" | "multline" | "multline*" => format!(
                    "$$\n\\begin{{aligned}}\n{}\n\\end{{aligned}}\n$$",
                    body.trim()
                ),
                "itemize" | "enumerate" | "description" => tex_fragment(
                    body,
                    state,
                    depth + 1,
                    Some(environment),
                    enum_depth + usize::from(environment == "enumerate"),
                )
                .trim_matches('\n')
                .to_owned(),
                "quote" | "quotation" => tex_fragment(body, state, depth + 1, list, enum_depth)
                    .lines()
                    .map(|line| format!("> {line}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                "tabular" | "tabular*" | "tabularx" | "longtable" => {
                    let first_note = state.notes.len();
                    tex_table(body, state, depth + 1, environment == "longtable").unwrap_or_else(|| {
                        // A failed table is preserved verbatim, with its
                        // original notes. Do not append speculative ones.
                        state.notes.truncate(first_note);
                        warn(state.warnings,
                            "TeX table with spans or unsupported structure preserved as source.",
                        );
                        fence(&source[begin..pos], "tex")
                    })
                }
                "document" | "center" | "flushleft" | "flushright" | "figure" | "figure*"
                | "table" | "table*" | "minipage" | "RTL" | "LTR" | "otherlanguage" => {
                    tex_fragment(body, state, depth + 1, list, enum_depth)
                        .trim_matches('\n')
                        .to_owned()
                }
                "abstract" => format!(
                    "## Abstract\n\n{}",
                    tex_fragment(body, state, depth + 1, list, enum_depth).trim()
                ),
                "comment" => String::new(),
                _ => {
                    warn(
                        state.warnings,
                        format!("TeX environment '{environment}' preserved without execution."),
                    );
                    fence(&source[begin..pos], "tex")
                }
            };
            if !rendered.is_empty() {
                // A list inside an item follows it closely; everything else
                // is a block with a blank line on each side, so the text
                // before it cannot swallow it (a list, a displayed formula,
                // a fence, a table) and the text after it cannot join it.
                let nested_list = list.is_some()
                    && matches!(environment, "itemize" | "enumerate" | "description");
                if nested_list {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&rendered);
                    out.push('\n');
                    if source[pos..].starts_with('\n') {
                        pos += 1;
                    }
                } else {
                    if !out.is_empty() && !out.ends_with("\n\n") {
                        out.push_str(if out.ends_with('\n') { "\n" } else { "\n\n" });
                    }
                    out.push_str(&rendered);
                    out.push_str("\n\n");
                    // The blank line is written; the source's own line break
                    // after the block adds nothing.
                    pos += source[pos..].len() - source[pos..].trim_start().len();
                }
            }
            continue;
        }
        if matches!(name, "LaTeXe" | "copyright") {
            out.push_str(if name == "LaTeXe" { "LaTeX2e" } else { "©" });
            continue;
        }
        let mut optional = None;
        while let Some((value, next, _)) = group(source, pos, b'[', b']', true) {
            optional = Some(value);
            pos = next;
        }
        // A spacing directive in exported lists has no visible text.
        if name == "tightlist" && list.is_some() && !source[pos..].starts_with('{') {
            pos = skip_space(source, pos);
            continue;
        }
        // A standard \def\labelenumi{\arabic{enumi}.} and its
        // alphabetic/roman variants specify marker appearance, not
        // item text. Other definitions stay on the source-preserving path.
        if name == "def"
            && list == Some("enumerate")
            && !counter_name.is_empty()
            && source[pos..].starts_with("\\labelenum")
            && let (label, next) = command(source, pos)
            && label.strip_prefix("label") == Some(counter_name)
            && let Some((style, end, true)) = argument(source, next)
        {
            let marker = style
                .trim()
                .trim_start_matches('(')
                .trim_end_matches(['.', ')']);
            if marker.starts_with('\\')
                && let (format, start) = command(marker, 0)
                && matches!(format, "arabic" | "alph" | "Alph" | "roman" | "Roman")
                && let Some((key, last, true)) = argument(marker, start)
                && last == marker.len()
                && key == counter_name
            {
                if format != "arabic" {
                    warn(
                        state.warnings,
                        "TeX letter and Roman list labels are rendered as decimal ordinals.",
                    );
                }
                pos = skip_space(source, end);
                continue;
            }
        }
        if name == "setcounter"
            && list == Some("enumerate")
            && let Some((counter, next, true)) = argument(source, pos)
            && !counter_name.is_empty()
            && counter == counter_name
            && let Some((value, end, true)) = argument(source, next)
            && let Ok(value) = value.trim().parse::<usize>()
            && value < 999_999_999
        {
            item_number = value + 1;
            pos = skip_space(source, end);
            continue;
        }
        if name == "item" {
            finish_tex_item(&mut out, item);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            let start = out.len();
            if list == Some("enumerate") {
                out.push_str(&format!("{item_number}. "));
                item_number += 1;
            } else {
                out.push_str("- ");
            }
            item = Some((out.len(), out.len() - start));
            if let Some(title) = optional {
                out.push_str(&format!(
                    "**{}** ",
                    tex_fragment(title, state, depth + 1, None, 0)
                ));
            }
            pos = skip_space(source, pos);
            continue;
        }
        if matches!(name, "href" | "url" | "path" | "includegraphics")
            && let Some((target, next, _)) = group(source, pos, b'{', b'}', false)
        {
            pos = next;
            if name == "href" {
                if let Some((description, next, _)) = argument(source, pos) {
                    out.push_str(&link(
                        &tex_fragment(description, state, depth + 1, None, 0),
                        target,
                    ));
                    pos = next;
                } else {
                    out.push_str(&link(target, target));
                }
            } else if name == "includegraphics" {
                out.push_str(&image("", target));
            } else if name == "path" {
                out.push_str(&code(target));
            } else {
                out.push_str(&format!("<{}>", autolink_destination(target)));
            }
            continue;
        }
        let arg = argument(source, pos);
        if let Some((_, next, closed)) = arg {
            pos = next;
            if !closed {
                warn(
                    state.warnings,
                    "Unbalanced TeX braces; available content preserved.",
                );
            }
        }
        // hyperref supplies a typeset string and a PDF bookmark
        // alternative. Only the first belongs in the page text. Use
        // the bookmark if the typeset string yields no text. Leave
        // incomplete commands on the ordinary recovery path.
        if name == "texorpdfstring"
            && let Some((body, _, true)) = arg
            && let Some((bookmark, end, true)) = argument(source, pos)
        {
            let rendered = tex_fragment(body, state, depth + 1, None, 0);
            if rendered.trim().is_empty() && !bookmark.is_empty() {
                out.push_str(&tex_fragment(bookmark, state, depth + 1, None, 0));
            } else {
                out.push_str(&rendered);
            }
            pos = end;
            continue;
        }
        if name == "foreignlanguage"
            && arg.is_some_and(|(_, _, closed)| closed)
            && let Some((body, end, true)) = argument(source, pos)
        {
            out.push_str(&tex_fragment(body, state, depth + 1, None, 0));
            pos = end;
            continue;
        }
        let raw = arg.map(|(value, _, _)| value);
        match name {
            "title" | "author" | "date"
                if depth == 0 && state.collect_notes && !state.front.shown =>
            {
                if let Some((value, _, true)) = arg {
                    state.front.declare(name, value, state.warnings);
                }
            }
            "maketitle" if depth == 0 && state.collect_notes && arg.is_none() => {
                state.front.emit(&mut out);
            }
            "pagenumbering"
                if matches!(
                    raw,
                    Some("arabic" | "roman" | "Roman" | "alph" | "Alph" | "gobble")
                ) => {}
            "and" if !state.collect_notes => out.push_str("  \n"),
            "thanks" if !state.collect_notes && raw.is_some() => {
                let text = tex_fragment(raw.unwrap_or_default(), state, depth + 1, None, 0);
                out.push_str(&format!(" ({})", text.trim()));
            }
            "documentclass" | "usepackage" | "title" | "author" | "date" | "maketitle"
            | "label" | "index" | "centering" | "raggedright" | "raggedleft" | "arraybackslash"
            | "strut" | "newpage" | "clearpage" | "pagebreak" | "tableofcontents" | "hline"
            | "toprule" | "midrule" | "bottomrule" | "cline" => {}
            "chapter" | "section" | "subsection" | "subsubsection" | "paragraph"
            | "subparagraph" => {
                let level = match name {
                    "subsection" => 2,
                    "subsubsection" => 3,
                    "paragraph" => 4,
                    "subparagraph" => 5,
                    _ => 1,
                };
                let body = tex_fragment(raw.unwrap_or(""), state, depth + 1, None, 0);
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push_str("\n\n");
                }
                // Markdown headings occupy one physical line. Keep
                // blocks intact if a malformed title produced one.
                out.push_str(&"#".repeat(level));
                out.push(' ');
                let title = body.trim();
                if title.contains('\n') && !title.contains("\n\n") && !title.contains("```") {
                    for (i, part) in title.lines().enumerate() {
                        if i != 0 {
                            out.push(' ');
                        }
                        out.push_str(part.trim());
                    }
                } else {
                    out.push_str(title);
                }
                out.push_str("\n\n");
            }
            "textbf" | "emph" | "textit" | "texttt" | "underline" | "sout" | "textsc"
            | "textrm" | "textnormal" | "textsf" | "mbox" | "RL" | "LR" => {
                let body = tex_fragment(raw.unwrap_or(""), state, depth + 1, None, 0);
                out.push_str(&match name {
                    "textbf" => format!("**{body}**"),
                    "emph" | "textit" => format!("*{body}*"),
                    "texttt" => code(&body),
                    "underline" => format!("<u>{body}</u>"),
                    "sout" => format!("~~{body}~~"),
                    _ => body,
                });
            }
            "textsuperscript" | "textsubscript" if raw.is_some() => {
                let tag = if name == "textsuperscript" {
                    "sup"
                } else {
                    "sub"
                };
                let body = tex_fragment(raw.unwrap_or_default(), state, depth + 1, None, 0);
                out.push_str(&format!("<{tag}>{body}</{tag}>"));
            }
            "caption" => out.push_str(&format!(
                "\n\n*{}*\n\n",
                tex_fragment(raw.unwrap_or(""), state, depth + 1, None, 0).trim()
            )),
            "footnote"
                if arg.is_some_and(|(_, _, closed)| closed)
                    && optional.is_none()
                    && state.collect_notes =>
            {
                let index = state.notes.len();
                state.notes.push(String::new());
                let note = tex_fragment(raw.unwrap_or_default(), state, depth + 1, None, 0);
                // Without a footnote extension, a one-token first
                // line can become an ordinary reference definition.
                // Keep short notes and bare URLs readable in either mode.
                if state.notes.len() == index + 1
                    && note
                        .trim()
                        .lines()
                        .next()
                        .is_none_or(|line| line.split_whitespace().take(2).count() < 2)
                {
                    state.notes.pop();
                    if !note.trim().is_empty() {
                        out.push_str(&format!(" ({})", note.trim()));
                    }
                } else {
                    state.notes[index] = note;
                    out.push_str(&format!("[^{}]", index + 1));
                }
            }
            "footnote" => out.push_str(&format!(
                " ({})",
                tex_fragment(raw.unwrap_or(""), state, depth + 1, None, 0).trim()
            )),
            "ref" | "autoref" | "eqref" | "pageref" => {
                let key = raw.unwrap_or("");
                out.push_str(&link(key, &format!("#{}", slug(key))));
                warn(
                    state.warnings,
                    "TeX cross-references preserve labels; numbering is not evaluated.",
                );
            }
            "cite" | "citep" | "citet" => {
                out.push_str(&format!("[{}]", raw.unwrap_or("")));
                warn(
                    state.warnings,
                    "TeX citations preserve keys; bibliography resolution is not executed.",
                );
            }
            "input" | "include" | "includeonly" | "bibliography" | "bibliographystyle"
            | "addbibresource" | "newcommand" | "renewcommand" | "def" => {
                out.push_str(&code(&source[begin..pos]));
                warn(
                    state.warnings,
                    format!(
                        "TeX command '\\{name}' preserved without execution or external file access."
                    ),
                );
            }
            "TeX" => out.push_str("TeX"),
            "LaTeX" => out.push_str("LaTeX"),
            "ldots" | "dots" => out.push('…'),
            "textbackslash" => out.push('\\'),
            "textasciitilde" => out.push('~'),
            "textasciicircum" => out.push('^'),
            "," | ";" | ":" | "quad" | "qquad" | " " => out.push(' '),
            "!" | "/" => {}
            "par" => out.push_str("\n\n"),
            "'" | "`" | "^" | "\"" | "~" | "c" | "v" | "H" => {
                let body = if let Some(raw) = raw {
                    tex_fragment(raw, state, depth + 1, None, 0)
                } else if let Some(ch) = source[pos..].chars().next() {
                    pos += ch.len_utf8();
                    ch.to_string()
                } else {
                    String::new()
                };
                if body.is_empty() && matches!(name, "^" | "~") {
                    out.push_str(name);
                } else {
                    out.push_str(&body);
                    out.push(match name {
                        "'" => '\u{301}',
                        "`" => '\u{300}',
                        "^" => '\u{302}',
                        "\"" => '\u{308}',
                        "~" => '\u{303}',
                        "c" => '\u{327}',
                        "v" => '\u{30c}',
                        _ => '\u{30b}',
                    });
                }
            }
            _ => {
                warn(
                    state.warnings,
                    format!("TeX command '\\{name}' is not evaluated; its content is preserved."),
                );
                if let Some(raw) = raw {
                    out.push_str(&tex_fragment(raw, state, depth + 1, None, 0));
                } else {
                    out.push_str(&source[begin..pos]);
                }
            }
        }
    }
    finish_tex_item(&mut out, item);
    out
}

const MAX_TEX_COLSPAN: usize = 64;
const MAX_TEX_ROWSPAN: usize = 256;
const MAX_TEX_GRID_AREA: usize = MAX_TABLE_CELLS;

#[derive(Clone, PartialEq, Eq)]
struct TexCell {
    content: String,
    colspan: usize,
    rowspan: usize,
}

/// Escape an HTML table cell's rendered text, turning hard breaks (`"  \n"` or
/// blank-line paragraph breaks) into `<br>`, folding soft single-newline source
/// wraps into spaces, and preserving only safe inline tags emitted by
/// `tex_fragment` (`<sup>`, `<sub>`, `<u>`) while escaping all other `<`, `>`,
/// and `&`.
fn push_html_table_cell(out: &mut String, text: &str) {
    let mut emitted = false;
    let mut pending_sep: Option<&str> = None;
    for raw_line in text.lines() {
        let hard_break = raw_line.ends_with("  ");
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if emitted {
                pending_sep = Some("<br>");
            }
            continue;
        }
        if let Some(sep) = pending_sep.take() {
            out.push_str(sep);
        }
        let mut pos = 0;
        while pos < trimmed.len() {
            let tail = &trimmed[pos..];
            if let Some(tag) = ["<sup>", "</sup>", "<sub>", "</sub>", "<u>", "</u>", "<br>"]
                .into_iter()
                .find(|t| tail.starts_with(t))
            {
                out.push_str(tag);
                pos += tag.len();
                continue;
            }
            let ch = tail.chars().next().unwrap();
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                _ => out.push(ch),
            }
            pos += ch.len_utf8();
        }
        emitted = true;
        pending_sep = Some(if hard_break { "<br>" } else { " " });
    }
}

fn parse_tex_cell(raw: &str, state: &mut TexState<'_>, depth: usize) -> Option<TexCell> {
    let mut body = raw.trim();
    let mut colspan = 1usize;
    let mut rowspan = 1usize;
    let mut saw_multicolumn = false;
    let mut saw_multirow = false;

    // Unwrap `\multicolumn{n}{spec}{body}` and/or `\multirow[vpos]{n}[bs]{w}[vm]{body}`
    // when they wrap the entire cell (supporting either nesting order).
    for _ in 0..2 {
        let trimmed = body.trim();
        if !trimmed.starts_with('\\') {
            break;
        }
        let (cmd, after_cmd) = command(trimmed, 0);
        if cmd == "multicolumn" && !saw_multicolumn {
            let (count_str, next, true) = argument(trimmed, after_cmd)? else {
                return None;
            };
            let (_, next, true) = argument(trimmed, next)? else {
                return None;
            };
            let (inner, end, true) = argument(trimmed, next)? else {
                return None;
            };
            if !trimmed[end..].trim().is_empty() {
                return None;
            }
            let n = count_str.trim().parse::<usize>().ok()?;
            if n == 0 || n > MAX_TEX_COLSPAN {
                return None;
            }
            colspan = n;
            saw_multicolumn = true;
            body = inner;
        } else if cmd == "multirow" && !saw_multirow {
            let mut cursor = after_cmd;
            if let Some((_, next, true)) = group(trimmed, cursor, b'[', b']', true) {
                cursor = next;
            }
            let (count_str, next, true) = argument(trimmed, cursor)? else {
                return None;
            };
            cursor = next;
            if let Some((_, next, true)) = group(trimmed, cursor, b'[', b']', true) {
                cursor = next;
            }
            let (_, next, true) = argument(trimmed, cursor)? else {
                return None;
            };
            cursor = next;
            if let Some((_, next, true)) = group(trimmed, cursor, b'[', b']', true) {
                cursor = next;
            }
            let (inner, end, true) = argument(trimmed, cursor)? else {
                return None;
            };
            if !trimmed[end..].trim().is_empty() {
                return None;
            }
            let n = count_str.trim().parse::<usize>().ok()?;
            if n == 0 || n > MAX_TEX_ROWSPAN {
                return None;
            }
            rowspan = n;
            saw_multirow = true;
            body = inner;
        } else {
            break;
        }
    }

    if body.contains("\\multicolumn") || body.contains("\\multirow") {
        return None;
    }

    let content = tex_fragment(body.trim(), state, depth + 1, None, 0)
        .trim()
        .to_owned();
    Some(TexCell {
        content,
        colspan,
        rowspan,
    })
}

fn render_spanned_tex_html(rows: &[Vec<TexCell>], header_rows: usize) -> Option<String> {
    let row_count = rows.len();
    let cols = rows
        .first()?
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.colspan))?;
    let area = row_count.checked_mul(cols)?;
    if cols == 0 || area > MAX_TEX_GRID_AREA {
        return None;
    }
    let mut est_bytes = row_count
        .checked_mul(10)?
        .checked_add(area.checked_mul(9)?)?
        .checked_add(64)?;
    for row in rows {
        for cell in row {
            let extra = cell
                .content
                .bytes()
                .filter(|&b| matches!(b, b'&' | b'<' | b'>' | b'\n'))
                .count()
                * 4;
            let span_attrs =
                usize::from(cell.rowspan > 1) * 16 + usize::from(cell.colspan > 1) * 16;
            est_bytes = est_bytes
                .checked_add(cell.content.len())?
                .checked_add(extra)?
                .checked_add(span_attrs)?;
            if est_bytes > MAX_TABLE_BYTES {
                return None;
            }
        }
    }
    let mut covered = vec![false; area];
    let mut html_rows: Vec<Vec<&TexCell>> = Vec::with_capacity(row_count);

    for (r, row) in rows.iter().enumerate() {
        let mut c = 0usize;
        let mut emitted = Vec::with_capacity(row.len());
        for cell in row {
            let end_c = c.checked_add(cell.colspan)?;
            let end_r = r.checked_add(cell.rowspan)?;
            if end_c > cols || end_r > row_count {
                return None;
            }
            // In LaTeX `tabular`, rows below a `\multirow` still write empty `&`
            // placeholder cells for covered columns.
            if covered[r * cols + c] {
                if cell.rowspan != 1 || !cell.content.trim().is_empty() {
                    return None;
                }
                for cc in c..end_c {
                    if !covered[r * cols + cc] {
                        return None;
                    }
                }
                c = end_c;
                continue;
            }
            for rr in r..end_r {
                for cc in c..end_c {
                    let slot = &mut covered[rr * cols + cc];
                    if *slot {
                        return None;
                    }
                    *slot = true;
                }
            }
            emitted.push(cell);
            c = end_c;
        }
        if c != cols {
            return None;
        }
        html_rows.push(emitted);
    }

    let mut out = String::from("<table>\n");
    let write_row = |out: &mut String, cells: &[&TexCell], is_header: bool| {
        let tag = if is_header { "th" } else { "td" };
        out.push_str("<tr>");
        for cell in cells {
            out.push('<');
            out.push_str(tag);
            if cell.rowspan > 1 {
                out.push_str(&format!(" rowspan=\"{}\"", cell.rowspan));
            }
            if cell.colspan > 1 {
                out.push_str(&format!(" colspan=\"{}\"", cell.colspan));
            }
            out.push('>');
            push_html_table_cell(out, &cell.content);
            out.push_str("</");
            out.push_str(tag);
            out.push('>');
        }
        out.push_str("</tr>\n");
    };
    if header_rows > 0 {
        out.push_str("<thead>\n");
        for cells in &html_rows[..header_rows] {
            write_row(&mut out, cells, true);
        }
        out.push_str("</thead>\n");
        if header_rows < html_rows.len() {
            out.push_str("<tbody>\n");
            for cells in &html_rows[header_rows..] {
                write_row(&mut out, cells, false);
            }
            out.push_str("</tbody>\n");
        }
    } else {
        for cells in &html_rows {
            write_row(&mut out, cells, false);
        }
    }
    out.push_str("</table>");
    Some(out)
}

fn tex_table(source: &str, state: &mut TexState<'_>, depth: usize, long: bool) -> Option<String> {
    if !long && source.contains("\\begin") {
        return None;
    }
    let mut caption = None;
    let mut first_head: Option<Vec<Vec<TexCell>>> = None;
    let mut head_len: Option<usize> = None;
    let mut saw_foot = false;
    let mut saw_last_foot = false;
    let mut foot_rows: Vec<Vec<TexCell>> = Vec::new();
    let mut last_foot_rows: Vec<Vec<TexCell>> = Vec::new();
    let mut rows: Vec<Vec<TexCell>> = Vec::new();
    let mut row: Vec<TexCell> = Vec::new();
    let mut cell = String::new();
    let mut pos = 0;
    let mut braces = 0;
    let mut math = false;
    let mut header_rows = 0usize;
    while pos < source.len() {
        let tail = &source[pos..];
        let ch = tail.chars().next().unwrap();
        if ch == '%' {
            pos = tail.find('\n').map(|n| pos + n + 1).unwrap_or(source.len());
            continue;
        }
        if ch == '\\' {
            let (name, next) = command(source, pos);
            if matches!(name, "verb" | "verb*") {
                let (_, end) = verb(source, next)?;
                cell.push_str(&source[pos..end]);
                pos = end;
                continue;
            }
            if braces == 0 && !math && long {
                match name {
                    // A minipage in a rectangular cell only supplies width
                    // and alignment. Keep nested environments as source.
                    "begin" => {
                        let ("minipage", end, true) = argument(source, next)? else {
                            return None;
                        };
                        let start = group(source, end, b'[', b']', true).map_or(end, |(_, n, _)| n);
                        let (_, start, true) = argument(source, start)? else {
                            return None;
                        };
                        let (body, end, true) = environment_end(source, start, "minipage") else {
                            return None;
                        };
                        if body.contains("\\begin") {
                            return None;
                        }
                        let body = body.trim();
                        let body = if body.starts_with('\\') {
                            let (align, n) = command(body, 0);
                            if matches!(align, "centering" | "raggedright" | "raggedleft") {
                                body[n..].trim()
                            } else {
                                body
                            }
                        } else {
                            body
                        };
                        cell.push_str(body);
                        pos = end;
                        continue;
                    }
                    "caption"
                        if caption.is_none()
                            && rows.is_empty()
                            && row.is_empty()
                            && cell.trim().is_empty() =>
                    {
                        let start =
                            group(source, next, b'[', b']', true).map_or(next, |(_, n, _)| n);
                        let (text, end, true) = argument(source, start)? else {
                            return None;
                        };
                        caption = Some(
                            tex_fragment(text, state, depth + 1, None, 0)
                                .trim()
                                .to_owned(),
                        );
                        pos = end;
                        continue;
                    }
                    "noalign" => {
                        let ("", end, true) = argument(source, next)? else {
                            return None;
                        };
                        pos = end;
                        continue;
                    }
                    "endfirsthead" | "endhead" | "endfoot" | "endlastfoot" => {
                        if !cell.trim().is_empty() || !row.is_empty() {
                            return None;
                        }
                        match name {
                            "endfirsthead" if first_head.is_none() && head_len.is_none() => {
                                first_head = Some(std::mem::take(&mut rows));
                            }
                            "endhead" if head_len.is_none() => {
                                if let Some(first) = first_head.take()
                                    && first != rows
                                {
                                    return None;
                                }
                                head_len = Some(rows.len());
                                header_rows = rows.len();
                            }
                            "endfoot" if !saw_foot && first_head.is_none() => {
                                saw_foot = true;
                                let foot_start = head_len.unwrap_or(0);
                                if rows.len() < foot_start {
                                    return None;
                                }
                                foot_rows = rows.drain(foot_start..).collect();
                            }
                            "endlastfoot" if !saw_last_foot && first_head.is_none() => {
                                saw_last_foot = true;
                                let foot_start = head_len.unwrap_or(0);
                                if rows.len() < foot_start {
                                    return None;
                                }
                                last_foot_rows = rows.drain(foot_start..).collect();
                            }
                            _ => return None,
                        }
                        pos = next;
                        continue;
                    }
                    _ => {}
                }
            }
            if braces == 0 && !math && name == "label" {
                if let Some((_, end, true)) = argument(source, next) {
                    pos = end;
                    continue;
                }
                return None;
            }
            if braces == 0
                && !math
                && matches!(
                    name,
                    "hline"
                        | "toprule"
                        | "midrule"
                        | "bottomrule"
                        | "cline"
                        | "cmidrule"
                        | "addlinespace"
                )
            {
                if head_len.is_none()
                    && header_rows == 0
                    && ((name == "midrule" && !rows.is_empty())
                        || (name == "hline" && rows.len() == 1))
                {
                    header_rows = rows.len();
                }
                pos = next;
                if name == "cline"
                    && let Some((_, next, _)) = argument(source, pos)
                {
                    pos = next;
                } else if name == "cmidrule" {
                    if let Some((_, next, _)) = group(source, pos, b'(', b')', true) {
                        pos = next;
                    }
                    if let Some((_, next, _)) = group(source, pos, b'[', b']', true) {
                        pos = next;
                    }
                    if let Some((_, next, _)) = argument(source, pos) {
                        pos = next;
                    }
                } else if name == "addlinespace"
                    && let Some((_, next, _)) = group(source, pos, b'[', b']', true)
                {
                    pos = next;
                }
                continue;
            }
            if matches!(name, "\\" | "tabularnewline") && braces == 0 && !math {
                row.push(parse_tex_cell(&cell, state, depth)?);
                cell.clear();
                if row
                    .iter()
                    .any(|v| !v.content.is_empty() || v.colspan > 1 || v.rowspan > 1)
                {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
                pos = next;
                if let Some((_, next, _)) = group(source, pos, b'[', b']', true) {
                    pos = next;
                }
                continue;
            }
            cell.push_str(&source[pos..next]);
            pos = next;
            continue;
        }
        if ch == '$' {
            math = !math;
        }
        if ch == '{' {
            braces += 1;
        }
        if ch == '}' {
            braces -= 1;
        }
        if ch == '&' && braces == 0 && !math {
            row.push(parse_tex_cell(&cell, state, depth)?);
            cell.clear();
        } else {
            cell.push(ch);
        }
        pos += ch.len_utf8();
    }
    if !cell.trim().is_empty() || !row.is_empty() {
        row.push(parse_tex_cell(&cell, state, depth)?);
        rows.push(row);
    }
    if !last_foot_rows.is_empty() {
        rows.extend(last_foot_rows);
    } else if !foot_rows.is_empty() {
        rows.extend(foot_rows);
    }
    if first_head.is_some() || rows.is_empty() || header_rows > rows.len() {
        return None;
    }
    let has_spans = rows
        .iter()
        .any(|r| r.iter().any(|c| c.colspan > 1 || c.rowspan > 1));
    let rendered = if has_spans || header_rows >= 2 {
        render_spanned_tex_html(&rows, header_rows)?
    } else {
        if rows.iter().any(|r| r.len() != rows[0].len()) {
            return None;
        }
        let plain_rows: Vec<Vec<String>> = rows
            .into_iter()
            .map(|r| r.into_iter().map(|c| c.content).collect())
            .collect();
        try_table(&plain_rows, header_rows == 1)?
    };
    Some(if let Some(caption) = caption {
        format!("{caption}\n\n{rendered}")
    } else {
        rendered
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(source: &str, extension: &str) -> Document {
        extract(source, extension).unwrap()
    }

    #[test]
    fn rst_literal_tags_are_visible_and_links_and_code_stay_literal() {
        let input = r"**<<Changed>>** <Up> &copy; List<T> <https://example.org> <me@example.org> \<Old> ``<tt>`` :math:`x<y` `<u>`";
        let md = rst_inline(input, &RstRefs::default());
        assert_eq!(
            md,
            r"**<\<Changed>>** \<Up> \&copy; List\<T> <https://example.org> <me@example.org> \<Old> `<tt>` $x<y$ `<u>`"
        );
        use pulldown_cmark::{Event, Parser, Tag};
        let mut visible = String::new();
        let mut links = Vec::new();
        for event in Parser::new(&md) {
            match event {
                Event::Text(s) => visible.push_str(&s),
                Event::Start(Tag::Link { dest_url, .. }) => links.push(dest_url.to_string()),
                Event::Html(s) | Event::InlineHtml(s) => panic!("hidden text: {s}"),
                _ => {}
            }
        }
        assert!(
            visible.contains("<<Changed>> <Up> &copy; List<T>"),
            "{visible}"
        );
        assert_eq!(links, ["https://example.org", "me@example.org"]);
        assert_eq!(
            rst_inline("    <tag> &copy;", &RstRefs::default()),
            "    <tag> &copy;"
        );
    }

    #[test]
    fn markup_bulk_scans_preserve_multibyte_boundaries() {
        let source =
            "\\begin{document}\r\nπ~🔎\\textbf{测试é} 炉\\%\\verb!文}%!尾\r\n\\end{document}";
        assert_eq!(
            extract(source, "tex").unwrap().markdown,
            "π 🔎**测试é** 炉%`文}%`尾\n"
        );
        assert_eq!(dedent(&["", "  名", " ", "    Å", ""]), "名\n\n  Å");
        assert_eq!(
            finish("\n\n first \n下一行\n\n".into()),
            " first \n下一行\n"
        );
    }

    #[test]
    fn rst_api_bodies_and_nested_conditional_content_are_markdown() {
        let doc = read(
            ".. py:method:: Config.set(x)\n\n   See :meth:`other`.\n\n   .. versionadded:: 3.2\n\n   .. only:: html\n\n      .. image:: logo.png\n         :alt: Project\n\n   .. include:: local.rst",
            "rst",
        );
        assert!(doc.markdown.contains("`Config.set(x)`"));
        assert!(doc.markdown.contains("See `other`."));
        assert!(doc.markdown.contains("> **versionadded** 3.2"));
        assert!(doc.markdown.contains("**only** `html`"));
        assert!(doc.markdown.contains("![Project](logo.png)"));
        assert!(doc.markdown.contains("```rst\n.. include:: local.rst"));
        assert!(!doc.warnings.is_empty());
    }

    #[test]
    fn literal_environment_commands_cannot_truncate_the_document() {
        let doc = read(
            r"\begin{document}A \verb=\end{document}= B \verb*|%| C \end{document} omitted",
            "tex",
        );
        assert_eq!(doc.markdown.trim_end(), r"A `\end{document}` B `%` C");
    }

    #[test]
    fn longtable_deduplicates_only_identical_page_headers() {
        let source = r"\begin{longtable}[]{lr}
\caption{Inventory}\tabularnewline
\toprule\noalign{}
Name & Qty \\
\endfirsthead
Name & Qty \\
\endhead
\bottomrule\noalign{}
\endlastfoot
Lime & 15 \\
\end{longtable}";
        let doc = read(source, "tex");
        assert_eq!(
            doc.markdown.trim_end(),
            "Inventory\n\n| Name | Qty |\n| --- | --- |\n| Lime | 15 |"
        );
        let different = read(&source.replacen("Qty", "Volume", 1), "tex");
        assert!(
            different
                .markdown
                .contains(source.replacen("Qty", "Volume", 1).as_str())
        );
        assert!(!different.warnings.is_empty());
    }

    #[test]
    fn rst_inherits_definitions_and_a_role_opening_a_note_is_body_text() {
        let doc = read(
            ".. |rw| replace::\n   Read and write\n   `modes`.\n\n.. _Guide: https://example.org\n\n.. function:: open()\n\n   .. warning::\n      :c:func:`open` is not atomic.\n\n   |rw| See Guide_.",
            "rst",
        );
        assert!(
            doc.markdown.contains("> `open` is not atomic."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Read and write `modes`. See [Guide](https://example.org)")
        );
        let refs = RstRefs {
            targets: HashMap::from([("t".into(), "endpoint".into())]),
            ..Default::default()
        };
        refs.expanded.set(MAX_RST_EXPANSION - 2);
        assert_eq!(rst_inline("t_", &refs), "t_");
    }

    #[test]
    fn org_links_and_autolinks_keep_a_backslash_in_their_address() {
        let doc = read(
            "See [[https://example.invalid/a\\_b c][the site]] and [[https://example.invalid/x\\_y z]].\n",
            "org",
        );
        assert!(
            doc.markdown
                .contains("[the site](https://example.invalid/a\\\\_b%20c)"),
            "{}",
            doc.markdown
        );
        // An autolink reads no escapes.
        assert!(
            doc.markdown.contains("<https://example.invalid/x\\_y%20z>"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn org_blocks_never_share_a_line_run_with_their_neighbors() {
        // A table row after a quote line is a lazy continuation of the quote,
        // and a line after a table is one more row: blocks get blank lines.
        let doc = read(
            "#+TITLE: Probe\n#+AUTHOR: Me\n#+DATE: 2026\n* Heading\nParagraph.\n#+BEGIN_SRC python\nx = 1\n#+END_SRC\n#+BEGIN_QUOTE\nA quote.\n#+END_QUOTE\n| Name | Qty |\n|------+-----|\n| Apple | 3 |\nFootnote[fn:1].\n[fn:1] The footnote text.\n: first\n:\n: third\n#+CAPTION: Fruit\n| a | b |\nlast\n",
            "org",
        );
        assert_eq!(
            doc.markdown,
            "**Author:** Me\n\n**Date:** 2026\n\n# Heading\nParagraph.\n\n```python\nx = 1\n```\n\n\
             > A quote.\n\n| Name | Qty |\n| --- | --- |\n| Apple | 3 |\n\nFootnote[^1].\n\n\
             [^1]: The footnote text.\n\n```\nfirst\n\nthird\n```\n\n*Fruit*\n\n\
             |  |  |\n| --- | --- |\n| a | b |\n\nlast\n"
        );
        assert_eq!(doc.metadata["author"], "Me");
        assert_eq!(doc.metadata["published"], "2026");
        // Several blank lines in the source stay one.
        assert_eq!(
            read("a\n\n\n\n#+BEGIN_EXAMPLE\nx\n#+END_EXAMPLE\n\n\nb\n", "org").markdown,
            "a\n\n```\nx\n```\n\nb\n"
        );
    }

    #[test]
    fn rst_blocks_never_share_a_line_run_with_their_neighbors() {
        let doc = read(
            "Text before.\n.. note::\n   A note.\n.. code-block:: python\n\n   x = 1\n.. image:: pic.png\n   :alt: A picture\n.. [1] The footnote text.\n:math:`E=mc^2` and\n\n.. math::\n\n   y\n",
            "rst",
        );
        assert_eq!(
            doc.markdown,
            "Text before.\n\n> **note**\n>\n> A note.\n\n```python\nx = 1\n```\n\n![A picture](pic.png)\n\n\
             [^1]: The footnote text.\n\n$E=mc^2$ and\n\n$$\ny\n$$\n"
        );
    }

    #[test]
    fn rst_definition_lists_become_a_bold_term_and_its_definition() {
        let doc = read(
            "Term\n   Definition of term.\n\nSecond *term*\n   First paragraph.\n\n   * a bullet\n   * another\n\nAfter.\n",
            "rst",
        );
        assert_eq!(
            doc.markdown,
            "**Term**\n\nDefinition of term.\n\n**Second *term***\n\nFirst paragraph.\n\n* a bullet\n* another\n\nAfter.\n"
        );
        // What is not a definition list stays: items and fields continued on
        // an indented line, a paragraph, a quotation after a blank line.
        for source in [
            "* item\n  continued\n",
            "1. item\n   continued\n",
            "(a) item\n    continued\n",
            ":field: value\n   continued\n",
            "-v  option text\n    continued\n",
            "Paragraph line\nTerm\n   not at a block start\n",
            "Intro.\n\n   A quotation.\n",
        ] {
            assert!(!read(source, "rst").markdown.contains("**"), "{source:?}");
        }
    }

    #[test]
    fn tex_blocks_never_share_a_paragraph_with_the_text_around_them() {
        let doc = read(
            r"\begin{document}
Text before.
\begin{itemize}\item First \item Second\begin{itemize}\item Nested\end{itemize}\end{itemize}
Text between.
\begin{equation}x=1\end{equation}
\begin{verbatim}
raw
\end{verbatim}
Text after.
\end{document}",
            "tex",
        );
        assert_eq!(
            doc.markdown,
            "Text before.\n\n- First \n- Second\n  - Nested\n\nText between.\n\n$$\nx=1\n$$\n\n```\nraw\n```\n\nText after.\n"
        );
    }

    #[test]
    fn rst_heading_levels_literals_and_fields() {
        let doc = read(
            "Top\n===\n\nMiddle\n------\n\nDeep\n~~~~\n\nAlso top\n========\n\n- ``文档.html``\n:author: Ada\n",
            "rst",
        );
        assert!(doc.markdown.starts_with("# Top\n"));
        assert!(doc.markdown.contains("## Middle\n"));
        assert!(doc.markdown.contains("### Deep\n"));
        assert!(doc.markdown.contains("# Also top\n"));
        assert!(doc.markdown.contains("- `文档.html`\n:author: Ada"));
        assert_eq!(
            read("======\nTitle\n======\n\nbody\n", "rst").markdown,
            "# Title\n\nbody\n"
        );
        assert!(
            !read("intro\n\n- one\n- two\n", "rst")
                .markdown
                .contains('#')
        );
    }

    #[test]
    fn rst_code_and_literal_blocks_preserve_syntax() {
        let doc = read(
            ".. code-block:: bash\n   :linenos:\n\n   curl -O \\\n     https://example.invalid/file\n   echo '```'\n\nThen::\n\n   # not a heading\n   50% done\n\nEnd\n",
            "rst",
        );
        assert!(
            doc.markdown
                .contains("````bash\ncurl -O \\\n  https://example.invalid/file\necho '```'\n````")
        );
        assert!(
            doc.markdown
                .contains("Then:\n\n```\n# not a heading\n50% done\n```")
        );
        assert!(doc.markdown.ends_with("End\n"));
    }

    #[test]
    fn rst_links_notes_math_and_image_directives() {
        let doc = read(
            "See `the site <https://example.invalid/a(b)>`_, Python_ and |project| [1]_.\n\n.. _Python: https://python.invalid/\n.. |project| replace:: Markitai\n.. [1] Footnote content.\n\n.. image:: image (1).png\n   :alt: 图片\n\n.. math:: E = mc^2\n\nUse :math:`\\alpha + x`.\n",
            "rst",
        );
        assert!(
            doc.markdown
                .contains("[the site](https://example.invalid/a%28b%29)")
        );
        assert!(
            doc.markdown
                .contains("[Python](https://python.invalid/) and Markitai [^1]")
        );
        assert!(doc.markdown.contains("[^1]: Footnote content."));
        assert!(doc.markdown.contains("![图片](image%20%281%29.png)"));
        assert!(doc.markdown.contains("$$\nE = mc^2\n$$"));
        assert!(doc.markdown.contains("Use $\\alpha + x$."));
    }

    #[test]
    fn rst_tables_and_unsupported_directives_do_not_discard_content() {
        let doc = read(
            "+------+-----+\n| Name | Age |\n+======+=====+\n| Ada  |  36 |\n+------+-----+\n\n.. include:: secret.txt\n",
            "rst",
        );
        assert!(
            doc.markdown
                .contains("| Name | Age |\n| --- | --- |\n| Ada | 36 |")
        );
        assert!(doc.markdown.contains(".. include:: secret.txt"));
        assert!(doc.warnings.iter().any(|w| w.contains("include")));
        let simple = read(
            "=====  ====\nName   Age\n=====  ====\nAda    36\n=====  ====\n",
            "rst",
        );
        assert!(
            simple
                .markdown
                .contains("| Name | Age |\n| --- | --- |\n| Ada | 36 |")
        );
        let spans = read(
            "+-----+-----+\n| a   | b   |\n+=====+=====+\n| spanning  |\n+-----------+\n",
            "rst",
        );
        assert!(spans.markdown.contains("| spanning  |"));
        assert!(!spans.warnings.is_empty());
    }

    #[test]
    fn org_metadata_headings_links_and_inline_boundaries() {
        let doc = read(
            "#+TITLE: My Notes\n#+AUTHOR: Ada\n\n* One\n** Two\nSee [[https://example.invalid][the site]] and [[https://plain.invalid]].\nrun ~ls -l~ or =pwd= now\na = b + c = d\n*bold* /italic/ _underlined_ +deleted+\n[[file:图片.png]]\n",
            "org",
        );
        assert_eq!(doc.metadata["title"], "My Notes");
        assert_eq!(doc.metadata["author"], "Ada");
        // The frontmatter of a local file holds only the title: the author
        // stays readable in the text.
        assert!(
            doc.markdown
                .starts_with("**Author:** Ada\n\n# One\n## Two\n"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("[the site](https://example.invalid) and <https://plain.invalid>")
        );
        assert!(
            doc.markdown
                .contains("run `ls -l` or `pwd` now\na = b + c = d")
        );
        assert!(
            doc.markdown
                .contains("**bold** *italic* <u>underlined</u> ~~deleted~~")
        );
        assert!(doc.markdown.contains("![](图片.png)"));
        assert_eq!(
            read("a/b/c file_name word+word\n", "org").markdown,
            "a/b/c file_name word+word\n"
        );
    }

    #[test]
    fn org_blocks_math_and_tables() {
        let doc = read(
            "#+BEGIN_SRC rust\nprintln!(\"*literal* ``` 50%\");\n#+END_SRC\n\n| Name | Age |\n|------+-----|\n| Ada  | 36  |\n\n#+BEGIN_QUOTE\n*strong* and \\(\\frac{a}{b}\\)\n#+END_QUOTE\n",
            "org",
        );
        assert!(
            doc.markdown
                .contains("````rust\nprintln!(\"*literal* ``` 50%\");\n````")
        );
        assert!(
            doc.markdown
                .contains("| Name | Age |\n| --- | --- |\n| Ada | 36 |")
        );
        assert!(doc.markdown.contains("> **strong** and $\\frac{a}{b}$"));
        let unclosed = read("#+BEGIN_SRC python\nprint(1)\n", "org");
        assert_eq!(unclosed.markdown, "```python\nprint(1)\n```\n");
        assert_eq!(unclosed.warnings.len(), 1);
    }

    #[test]
    fn org_source_blocks_preserve_leading_and_trailing_blank_lines() {
        let doc = read("#+BEGIN_SRC bash\n\n  echo kept\n\n#+END_SRC\n", "org");
        assert_eq!(doc.markdown, "```bash\n\n  echo kept\n\n```\n");
        assert_eq!(
            read("#+BEGIN_SRC bash\n#+END_SRC\n", "org").markdown,
            "```bash\n```\n"
        );
    }

    #[test]
    fn tex_notes_preserve_prose_and_structured_blocks() {
        let doc = read(
            r"\begin{document}A\footnote{A note.

A second paragraph.} and \emph{B\footnote{A note with \textbf{bold}.}}.\end{document}",
            "tex",
        );
        assert_eq!(
            doc.markdown,
            "A[^1] and *B[^2]*.\n\n[^1]: A note.\n\n    A second paragraph.\n\n[^2]: A note with **bold**.\n"
        );
        use pulldown_cmark::{Event, Options, Parser, Tag};
        let mut references = Vec::new();
        let mut definitions = Vec::new();
        for event in Parser::new_ext(&doc.markdown, Options::ENABLE_FOOTNOTES) {
            match event {
                Event::FootnoteReference(key) => references.push(key.to_string()),
                Event::Start(Tag::FootnoteDefinition(key)) => definitions.push(key.to_string()),
                _ => {}
            }
        }
        assert_eq!(references, ["1", "2"]);
        assert_eq!(definitions, references);
        let wrapped = read("Line\\\\\nnext", "tex");
        assert_eq!(wrapped.markdown, "Line  \nnext\n");
        let link = read(r"Source\footnote{\url{https://example.invalid/}}", "tex");
        assert!(link.markdown.contains("(<https://example.invalid/>)"));
        let unsupported = read(
            r"\begin{tabular}{ll}A\footnote{A note.} & B\\ C\end{tabular}",
            "tex",
        );
        assert!(!unsupported.markdown.contains("[^1]:"));
    }

    #[test]
    fn tex_nested_lists_indent_after_wide_markers() {
        let doc = read(
            r"\begin{enumerate}
\def\labelenumi{\arabic{enumi}.}
\setcounter{enumi}{9}
\item first

continuation
\begin{itemize}\item nested\end{itemize}
\item second\end{enumerate}",
            "tex",
        );
        assert_eq!(
            doc.markdown,
            "10. first\n\n    continuation\n    - nested\n11. second\n"
        );
        assert!(doc.warnings.is_empty());
    }

    #[test]
    fn tex_scripts_and_enumeration_keep_values_and_scope() {
        let mut warnings = Vec::new();
        let text = tex_render(
            r"H\textsubscript{2}O and a\textsuperscript{bc}d
\begin{enumerate}
\tightlist
\setcounter{enumi}{3}
\item first
\begin{enumerate}\item inside\end{enumerate}
\item next
\end{enumerate}",
            &mut warnings,
        );
        assert!(text.contains("H<sub>2</sub>O and a<sup>bc</sup>d"));
        assert!(text.contains("4. first\n   1. inside\n5. next"), "{text}");
        assert!(!text.contains("tightlist") && !text.contains("enumi"));
        assert!(warnings.is_empty());
    }

    #[test]
    fn tex_wrapped_titles_keep_their_markup_without_appending_the_bookmark() {
        let mut warnings = Vec::new();
        let title = "\\subsection{\\texorpdfstring{A \\href{/x}{wrapped\nlabel} and\n\\emph{emphasis}}{A wrapped label and emphasis}}";
        assert_eq!(
            tex_render(title, &mut warnings),
            "## A [wrapped label](/x) and *emphasis*\n\n"
        );
        assert_eq!(
            tex_render(r"\texorpdfstring{}{Fallback}", &mut warnings),
            "Fallback"
        );
        assert!(warnings.is_empty());
        let partial = tex_render(r"\texorpdfstring{Visible}{unfinished", &mut warnings);
        assert!(partial.contains("Visible") && partial.contains("unfinished"));
        assert!(!warnings.is_empty());
    }

    #[test]
    fn tex_maketitle_uses_current_declarations_exactly_once() {
        let doc = read(
            r"\title{Earlier}
\begin{document}
\title{Notes on
  \LaTeXe{} and \emph{fonts}}
\author{Ada\and Bea\thanks{Team B}}
\date{Spring}
\pagenumbering{roman}
\maketitle
\maketitle
Text\footnote{Body note.}
\end{document}",
            "tex",
        );
        assert!(
            doc.markdown
                .contains("# Notes on LaTeX2e and *fonts*\n\nAda  \nBea (Team B)\n\nSpring"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.markdown.matches("Notes on").count(), 1);
        assert!(!doc.markdown.contains("Earlier"));
        assert!(!doc.markdown.contains("roman"));
        assert!(doc.markdown.contains("[^1]: Body note."));
        assert_eq!(doc.metadata["author"], "Ada  \n Bea (Team B)");
        let doc = read(
            r"\title{Quiet}\begin{document}\verb|\maketitle| text\end{document}",
            "tex",
        );
        assert_eq!(doc.metadata["title"], "Quiet");
        assert!(!doc.markdown.contains("Quiet"));
        let doc = read(r"\maketitle\title{Later}text", "tex");
        assert!(!doc.markdown.contains("Later"));
        let doc = read(
            r"\title{T}\date{\today}\begin{document}\maketitle\end{document}",
            "tex",
        );
        assert_eq!(doc.markdown, "# T\n");
        assert_eq!(
            read(r"\LaTeXe{ text} \copyright{ 2026}", "tex").markdown,
            "LaTeX2e text © 2026\n"
        );
    }

    #[test]
    fn tex_document_metadata_and_nested_commands() {
        let doc = read(
            r"\documentclass{article}
\usepackage{amsmath}
\title{On \emph{Conversion}}
\begin{document}
\maketitle
\section{One}text
\subsection{Two}\subsubsection{Three}
\textbf{bold \emph{nested}} \textit{it} \texttt{code}
\label{sec:a}\textsc{Kept} words
\end{document}",
            "tex",
        );
        assert_eq!(doc.metadata["title"], "On *Conversion*");
        assert!(!doc.markdown.contains("documentclass"));
        assert!(doc.markdown.contains("# One"));
        assert!(doc.markdown.contains("## Two"));
        assert!(doc.markdown.contains("### Three"));
        assert!(doc.markdown.contains("**bold *nested*** *it* `code`"));
        assert!(doc.markdown.contains("Kept words"));
    }

    #[test]
    fn tex_comments_escapes_verbatim_and_math_are_contextual() {
        let doc = read(
            r"\begin{document}
kept 50\% here % discarded
\verb|a%{b} \textbf{x}| and $\frac{a_b}{c} + \alpha$
\begin{verbatim}
50% done
\textbf{not bold} ```
\end{verbatim}
\[
\sum_{i=1}^{n} x_i
\]
\begin{equation}E=mc^2\end{equation}
\end{document}",
            "tex",
        );
        assert!(doc.markdown.contains("kept 50% here\n"));
        assert!(!doc.markdown.contains("discarded"));
        assert!(doc.markdown.contains(r"`a%{b} \textbf{x}`"));
        assert!(doc.markdown.contains(r"$\frac{a_b}{c} + \alpha$"));
        assert!(
            doc.markdown
                .contains("````\n50% done\n\\textbf{not bold} ```\n````")
        );
        assert!(doc.markdown.contains("$$\n\\sum_{i=1}^{n} x_i\n$$"));
        assert!(doc.markdown.contains("$$\nE=mc^2\n$$"));
    }

    #[test]
    fn tex_nested_lists_links_images_and_tables() {
        let doc = read(
            r"\begin{document}
\begin{itemize}\item outer
\begin{enumerate}\item inner\end{enumerate}
\item[Label] final\end{itemize}
\href{https://example.invalid/a%20b}{the \emph{site}}
\includegraphics[width=2cm]{image (1).png}
\begin{tabular}{lc}
\hline Name & Amount \\ \hline
Ada \& Grace & $x_1$ \\ \hline
\end{tabular}
\end{document}",
            "tex",
        );
        assert!(doc.markdown.contains("- outer"));
        assert!(doc.markdown.contains("  1. inner"));
        assert!(doc.markdown.contains("- **Label** final"));
        assert!(
            doc.markdown
                .contains("[the *site*](https://example.invalid/a%20b)")
        );
        assert!(doc.markdown.contains("![](image%20%281%29.png)"));
        assert!(
            doc.markdown
                .contains("| Name | Amount |\n| --- | --- |\n| Ada & Grace | $x_1$ |")
        );
    }

    #[test]
    fn tex_malformed_and_unsupported_input_is_preserved_with_warnings() {
        let doc = read("\\begin{document}\n\\textbf{oops\n", "tex");
        assert!(doc.markdown.contains("oops"));
        assert!(!doc.warnings.is_empty());
        let doc = read(
            r"\begin{custom}Preserve \special{content}.\end{custom}
\input{outside.tex}
\begin{tabular}{cc}A & B \\ C\end{tabular}",
            "tex",
        );
        assert!(doc.markdown.contains("Preserve \\special{content}."));
        assert!(doc.markdown.contains("\\input{outside.tex}"));
        assert!(doc.markdown.contains("A & B"));
        assert!(doc.warnings.len() >= 3);
    }

    #[test]
    fn org_strips_property_and_logbook_drawers_and_heading_metadata() {
        let doc = read(
            "* TODO [#A] Architecture Design :core:perf:\n\
             :PROPERTIES:\n\
             :ID: arch-001\n\
             :OWNER: Bob\n\
             :END:\n\
             :LOGBOOK:\n\
             CLOCK: [2026-01-15 Thu 09:00]--[2026-01-15 Thu 10:00] =>  1:00\n\
             :END:\n\n\
             Prose with colons: 12:30:00 and :literal: stays intact.\n\n\
             ** DONE [#B] Section 2: Ratios 1:2 :release_1:\n\n\
             #+BEGIN_SRC org\n\
             :PROPERTIES:\n\
             :KEPT_IN_CODE: true\n\
             :END:\n\
             #+END_SRC\n",
            "org",
        );
        assert!(
            doc.markdown.contains("# Architecture Design\n"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("TODO"));
        assert!(!doc.markdown.contains("[#A]"));
        assert!(!doc.markdown.contains(":core:perf:"));
        assert!(!doc.markdown.contains(":OWNER:"));
        assert!(!doc.markdown.contains("CLOCK:"));
        assert!(
            doc.markdown
                .contains("Prose with colons: 12:30:00 and :literal: stays intact.")
        );
        assert!(
            doc.markdown.contains("## Section 2: Ratios 1:2\n"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains(":KEPT_IN_CODE: true"));
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    }

    #[test]
    fn rst_list_table_and_csv_table_render_and_block_external_includes() {
        let doc = read(
            r#".. list-table:: Metrics Table
   :header-rows: 1
   :widths: 20 80
   :stub-columns: 1

   * - Tool
     - Speed
   * - Rust
     - 0.4 ms

.. csv-table:: CSV Directive
   :header: "Region", "Value"

   "APAC", 42
   "EMEA", 38

.. csv-table:: Blocked File
   :file: secret.csv

.. csv-table:: Blocked URL
   :url: https://example.invalid/data.csv
"#,
            "rst",
        );
        assert!(
            doc.markdown
                .contains("*Metrics Table*\n\n| Tool | Speed |\n| --- | --- |\n| Rust | 0.4 ms |"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains(
                "*CSV Directive*\n\n| Region | Value |\n| --- | --- |\n| APAC | 42 |\n| EMEA | 38 |"
            ),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("```rst\n.. csv-table:: Blocked File"));
        assert!(doc.markdown.contains("```rst\n.. csv-table:: Blocked URL"));
        assert!(
            doc.warnings
                .iter()
                .any(|w| w.contains("csv-table") && w.contains("external resource")),
            "{:?}",
            doc.warnings
        );
    }

    #[test]
    fn tex_spanned_tables_render_as_clean_html_while_simple_tables_stay_gfm() {
        let doc = read(
            r"\begin{document}
\begin{tabular}{ccc}
\toprule
\multicolumn{2}{c}{Group} & Total \\
\midrule
\multirow{2}{*}{North} & Q1 & 10 \\
& Q2 & 20 \\
\bottomrule
\end{tabular}

\begin{tabular}{ll}
\hline
Key & Val \\
\hline
a & 1 \\
\hline
\end{tabular}
\end{document}",
            "tex",
        );
        assert!(doc.markdown.contains("<table>"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("<tr><th colspan=\"2\">Group</th><th>Total</th></tr>"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("<tr><td rowspan=\"2\">North</td><td>Q1</td><td>10</td></tr>"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("<tr><td>Q2</td><td>20</td></tr>"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("| Key | Val |\n| --- | --- |\n| a | 1 |"),
            "{}",
            doc.markdown
        );
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    }

    #[test]
    fn empty_unicode_and_crlf_inputs_are_supported() {
        for extension in ["rst", "org", "tex"] {
            assert_eq!(read("", extension).markdown, "");
            assert!(
                read("你好 🌍\r\n", extension)
                    .markdown
                    .contains("你好 🌍\n")
            );
        }
        assert!(extract("hello", "unknown").is_err());
    }

    #[test]
    fn streamed_content_preserves_blank_lines_inside_blocks() {
        let mut out = Blocks::new(16);
        out.separate();
        out.push("Text".into());
        out.push(String::new());
        push_block(&mut out, "~~~\nA\n\nB\n~~~".into());
        out.separate();
        out.push("Tail".into());
        assert_eq!(finish(out.text), "Text\n\n~~~\nA\n\nB\n~~~\n\nTail\n");
    }

    #[test]
    fn tex_delimiter_search_respects_comments_and_multibyte_text() {
        let source = "标题 % \\begin{document}\n\\begin{document}α测试\\verb|\\end{document}| β%\\end{document}\n结尾\\end{document}not included";
        let doc = extract(source, "tex").unwrap();
        assert!(doc.markdown.contains("α测试"));
        assert!(doc.markdown.contains('β') && doc.markdown.contains("结尾"));
        assert!(!doc.markdown.contains("not included"));
    }
}
