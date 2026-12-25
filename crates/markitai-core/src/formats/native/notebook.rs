//! Jupyter notebooks (nbformat 4): markdown, code and raw cells, and what the
//! code cells printed or drew.
//!
//! Outputs are bounded: each is cut to a few dozen lines with a note, the
//! whole notebook to a fixed amount of output text and of decoded images, and
//! nothing a notebook holds is executed or fetched.

use super::{fence, source_text};
use crate::{Asset, Document, Error, Result};
use base64::Engine as _;
use serde_json::Value;
use std::collections::BTreeSet;

/// Lines of one stream or result kept, the first `OUTPUT_HEAD` and the rest
/// from the end, with a note between them.
const OUTPUT_LINES: usize = 80;
const OUTPUT_HEAD: usize = 40;
/// A traceback keeps its first lines (the call) and its last (the error).
const TRACEBACK_LINES: usize = 30;
const TRACEBACK_HEAD: usize = 6;
/// Characters of one line kept (a printed array, a base64 blob).
const LINE_CHARS: usize = 500;
/// Output text and decoded image bytes kept per notebook.
const TEXT_BUDGET: usize = 4 * 1024 * 1024;
const IMAGE_BUDGET: usize = 64 * 1024 * 1024;

/// Image types a notebook stores as base64, with the extension of their file.
const IMAGE_TYPES: [(&str, &str); 5] = [
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
    ("image/bmp", "bmp"),
];

/// A notebook's text as a string, or `None` for anything else: a malformed
/// output is left out, it does not fail the notebook.
fn lenient_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| part.as_str())
            .collect::<Option<Vec<_>>>()
            .map(|parts| parts.concat()),
        _ => None,
    }
}

/// Text without the terminal control a program printed: color and cursor
/// sequences, and the overwriting a carriage return does (a progress bar
/// shows its last state).
fn terminal_text(text: &str) -> String {
    // Fast path: plain text with no ESC, CR, BS, C0/DEL, or non-ASCII C1 controls.
    let maybe_control = text
        .bytes()
        .any(|b| (b < 0x20 && !matches!(b, b'\t' | b'\n')) || b == 0x7f || b == 0xc2);
    if !maybe_control {
        return text.to_owned();
    }
    let mut stripped = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            if !c.is_control() || matches!(c, '\t' | '\n' | '\r' | '\u{8}') {
                stripped.push(c);
            }
            continue;
        }
        match chars.peek() {
            // CSI: parameters and intermediates, then a final byte.
            Some('[') => {
                chars.next();
                for next in chars.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&next) {
                        break;
                    }
                }
            }
            // OSC: a string up to BEL or ST.
            Some(']') => {
                chars.next();
                while let Some(next) = chars.next() {
                    if next == '\u{7}' {
                        break;
                    }
                    if next == '\u{1b}' {
                        if chars.peek() == Some(&'\\') {
                            chars.next();
                        }
                        break;
                    }
                }
            }
            // A character-set selection (`ESC ( B`) takes one more byte.
            Some('(' | ')' | '*' | '+') => {
                chars.next();
                chars.next();
            }
            Some(_) => {
                chars.next();
            }
            None => {}
        }
    }
    if !stripped.contains(['\r', '\u{8}']) {
        return stripped;
    }
    let mut output = String::with_capacity(stripped.len());
    let mut cells = Vec::new();
    for (i, line) in stripped.split('\n').enumerate() {
        if i > 0 {
            output.push('\n');
        }
        let last = line
            .rsplit('\r')
            .find(|part| !part.is_empty())
            .unwrap_or("");
        if !last.contains('\u{8}') {
            output.push_str(last);
            continue;
        }
        // A backspace moves the cursor, without erasing text unless a later
        // character replaces it. A progress bar can end with many of them.
        cells.clear();
        let mut cursor = 0usize;
        for ch in last.chars() {
            if ch == '\u{8}' {
                cursor = cursor.saturating_sub(1);
            } else {
                if cursor == cells.len() {
                    cells.push(ch);
                } else {
                    cells[cursor] = ch;
                }
                cursor += 1;
            }
        }
        output.extend(&cells);
    }
    output
}

/// `text` cut to `limit` lines (the first `head` and the last ones) with a
/// note between, each line to `LINE_CHARS` characters.
fn clip(text: &str, limit: usize, head: usize) -> String {
    let cut_line = |line: &str| {
        let line = line.trim_end();
        match line.char_indices().nth(LINE_CHARS) {
            Some((at, _)) => format!("{}… [line cut]", &line[..at]),
            None => line.to_owned(),
        }
    };
    let mut head_lines: Vec<String> = Vec::with_capacity(limit.min(256));
    let tail_cap = limit.saturating_sub(head);
    let mut tail_lines: std::collections::VecDeque<String> =
        std::collections::VecDeque::with_capacity(tail_cap.min(256));
    let mut total = 0usize;
    for raw in text.trim_end().lines() {
        total += 1;
        if total <= limit {
            head_lines.push(cut_line(raw));
        } else if tail_cap > 0 {
            if tail_lines.len() == tail_cap {
                tail_lines.pop_front();
            }
            tail_lines.push_back(cut_line(raw));
        }
    }
    if total <= limit {
        return head_lines.join("\n");
    }
    // When `total > limit`, lines `(head..limit)` are still sitting at the end of
    // `head_lines`; combine their tail with `tail_lines` to preserve exact order.
    let overflow = total - limit;
    let kept_head = head.min(head_lines.len());
    let mut final_tail: Vec<String> = Vec::with_capacity(tail_cap);
    if tail_lines.len() < tail_cap {
        let need_from_head = tail_cap - tail_lines.len();
        let start = head_lines.len().saturating_sub(need_from_head);
        final_tail.extend(head_lines[start..].iter().cloned());
    }
    final_tail.extend(tail_lines);
    format!(
        "{}\n… [{} lines omitted]\n{}",
        head_lines[..kept_head].join("\n"),
        overflow,
        final_tail.join("\n")
    )
}

#[derive(Default)]
struct Notebook {
    assets: Vec<Asset>,
    text_left: usize,
    image_left: usize,
    text_exhausted: bool,
    image_exhausted: bool,
    /// Data types of outputs that had no text or image form.
    skipped: BTreeSet<String>,
    undecodable_images: usize,
}

impl Notebook {
    /// A fenced block of output text, or nothing when there is none or the
    /// notebook's budget is spent (a note says so once).
    fn text_block(&mut self, text: &str, limit: usize, head: usize) -> Option<String> {
        let clipped = clip(&terminal_text(text), limit, head);
        if clipped.trim().is_empty() {
            return None;
        }
        self.spend_text(clipped.len())
            .then(|| fence(&clipped, "text"))
    }

    fn spend_text(&mut self, bytes: usize) -> bool {
        if bytes > self.text_left {
            self.text_exhausted = true;
            return false;
        }
        self.text_left -= bytes;
        true
    }

    /// A decoded image as an asset, and the Markdown that shows it.
    fn image(&mut self, encoded: &str, extension: &str, alt: &str) -> Option<String> {
        let encoded: String = encoded.chars().filter(|c| !c.is_whitespace()).collect();
        // The decoded size is known before decoding.
        if encoded.len() / 4 * 3 > self.image_left {
            self.image_exhausted = true;
            return None;
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&encoded)
            .ok()
            .filter(|bytes| !bytes.is_empty());
        let Some(bytes) = bytes else {
            self.undecodable_images += 1;
            return None;
        };
        self.image_left -= bytes.len();
        let name = format!("notebook-image-{}.{extension}", self.assets.len() + 1);
        let reference = format!("![{alt}](.markitai/assets/{name})");
        self.assets.push(Asset { name, bytes });
        Some(reference)
    }

    /// The blocks one code cell's outputs become.
    fn outputs(&mut self, outputs: Option<&Value>) -> Vec<String> {
        let Some(outputs) = outputs.and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut blocks = Vec::new();
        // Consecutive writes to one stream are one block, as the notebook shows them.
        let mut stream: Option<(String, String)> = None;
        for output in outputs {
            let kind = output.get("output_type").and_then(Value::as_str);
            if kind == Some("stream") {
                let name = output
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("stdout");
                let text = output
                    .get("text")
                    .and_then(lenient_text)
                    .unwrap_or_default();
                match &mut stream {
                    Some((current, pending)) if current == name => pending.push_str(&text),
                    _ => {
                        self.flush_stream(&mut stream, &mut blocks);
                        stream = Some((name.to_owned(), text));
                    }
                }
                continue;
            }
            self.flush_stream(&mut stream, &mut blocks);
            match kind {
                Some("execute_result" | "display_data") => {
                    if let Some(data) = output.get("data") {
                        self.rich(data, &mut blocks);
                    }
                }
                Some("error") => {
                    let name = output.get("ename").and_then(Value::as_str).unwrap_or("");
                    let value = output.get("evalue").and_then(Value::as_str).unwrap_or("");
                    let traceback = output
                        .get("traceback")
                        .and_then(Value::as_array)
                        .map(|lines| {
                            lines
                                .iter()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .unwrap_or_default();
                    let text = if terminal_text(&traceback).trim().is_empty() {
                        match (name, value) {
                            ("", value) => value.to_owned(),
                            (name, "") => name.to_owned(),
                            (name, value) => format!("{name}: {value}"),
                        }
                    } else {
                        traceback
                    };
                    blocks.extend(self.text_block(&text, TRACEBACK_LINES, TRACEBACK_HEAD));
                }
                _ => {}
            }
        }
        self.flush_stream(&mut stream, &mut blocks);
        blocks
    }

    fn flush_stream(&mut self, stream: &mut Option<(String, String)>, blocks: &mut Vec<String>) {
        if let Some((_, text)) = stream.take() {
            blocks.extend(self.text_block(&text, OUTPUT_LINES, OUTPUT_HEAD));
        }
    }

    /// A result or a display: Markdown when it has some, else its image,
    /// else converted HTML (when it yields meaningful Markdown, falling back
    /// when empty/script-only/style-only), else LaTeX math, else plain text
    /// (a figure's `<Figure size ...>` is only the object's name, so it gives
    /// way to the figure).
    fn rich(&mut self, data: &Value, blocks: &mut Vec<String>) {
        let Some(data) = data.as_object() else {
            return;
        };
        if let Some(markdown) = data.get("text/markdown").and_then(lenient_text) {
            let markdown = markdown.trim_matches('\n');
            if !markdown.trim().is_empty() {
                if self.spend_text(markdown.len()) {
                    blocks.push(markdown.to_owned());
                }
                return;
            }
        }
        let mut shown = false;
        for (mime, extension) in IMAGE_TYPES {
            if let Some(encoded) = data.get(mime).and_then(lenient_text) {
                if let Some(reference) = self.image(&encoded, extension, "output") {
                    blocks.push(reference);
                    shown = true;
                } else {
                    shown = true;
                    blocks.push("*[Image output omitted]*".to_owned());
                }
            }
        }
        if shown {
            return;
        }
        if let Some(html) = data.get("text/html").and_then(lenient_text)
            && !html.trim().is_empty()
            && html.len() <= TEXT_BUDGET
            && let Ok(rendered) = crate::formats::html::fragment(&html)
        {
            let cleaned = terminal_text(&rendered);
            let cleaned = cleaned.trim_matches('\n');
            if !cleaned.trim().is_empty() {
                if self.spend_text(cleaned.len()) {
                    blocks.push(cleaned.to_owned());
                }
                return;
            }
        }
        if let Some(latex) = data.get("text/latex").and_then(lenient_text)
            && let Some(rendered) = latex_output(&latex)
        {
            if self.spend_text(rendered.len()) {
                blocks.push(rendered);
            }
            return;
        }
        match data.get("text/plain").and_then(lenient_text) {
            Some(plain) => blocks.extend(self.text_block(&plain, OUTPUT_LINES, OUTPUT_HEAD)),
            None => {
                // Unrecognized data keys are untrusted. Keep only a
                // small set of plausible media types in diagnostics.
                for name in data.keys() {
                    if self.skipped.len() >= 8 {
                        self.skipped.insert("other formats".into());
                        break;
                    }
                    let token = |s: &str| {
                        !s.is_empty()
                            && s.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
                    };
                    if name.len() <= 96
                        && name
                            .split_once('/')
                            .is_some_and(|(a, b)| token(a) && token(b))
                    {
                        self.skipped.insert(name.clone());
                    } else {
                        self.skipped.insert("invalid media type".into());
                    }
                }
            }
        }
    }

    /// A markdown cell with its attached images (`![](attachment:name.png)`)
    /// pointing at assets. Scans the cell once in O(N) time, short-circuiting
    /// when no `"attachment:"` token appears, and matches complete attachment
    /// destinations so a shorter name (`a.png`) never rewrites a longer
    /// prefix-sharing name (`a.png.old`).
    fn markdown_cell(&mut self, source: &str, attachments: Option<&Value>) -> String {
        let text = source.trim_end();
        let Some(attachments) = attachments.and_then(Value::as_object) else {
            return text.to_owned();
        };
        if attachments.is_empty() || !text.contains("attachment:") {
            return text.to_owned();
        }
        let mut max_encoded_len = 0usize;
        let mut max_spaces = 0usize;
        for key in attachments.keys() {
            let spaces = key.bytes().filter(|&b| b == b' ').count();
            max_spaces = max_spaces.max(spaces);
            max_encoded_len = max_encoded_len.max(key.len().saturating_add(spaces * 2));
        }
        let max_spaces_checked = max_spaces.min(64);
        let bytes = text.as_bytes();
        let mut out = String::new();
        let mut copied = 0usize;
        let mut scan = 0usize;
        let mut resolved: std::collections::HashMap<String, Option<String>> =
            std::collections::HashMap::new();
        let mut cached_dq: Option<usize> = None;
        let mut no_dq = false;
        let mut cached_sq: Option<usize> = None;
        let mut no_sq = false;

        let try_key = |raw: &str| -> Option<String> {
            if attachments.contains_key(raw) {
                return Some(raw.to_owned());
            }
            if raw.contains("%20") {
                let unescaped = raw.replace("%20", " ");
                if attachments.contains_key(&unescaped) {
                    return Some(unescaped);
                }
            }
            None
        };

        while let Some(rel) = text[scan..].find("attachment:") {
            let att_start = scan + rel;
            let val_start = att_start + "attachment:".len();
            if att_start < 2 {
                scan = val_start;
                continue;
            }
            let prefix = &bytes[att_start - 2..att_start];
            let is_md = prefix == b"](";
            let is_dq = prefix == b"=\"";
            let is_sq = prefix == b"='";
            if !(is_md || is_dq || is_sq) {
                scan = val_start;
                continue;
            }
            let search_end = val_start
                .saturating_add(max_encoded_len)
                .saturating_add(1)
                .min(bytes.len());

            let mut matched: Option<(usize, String)> = None;
            if is_md {
                let mut spaces_seen = 0usize;
                for (offset, &b) in bytes[val_start..search_end].iter().enumerate() {
                    if matches!(b, b')' | b' ' | b'\t') {
                        let pos = val_start + offset;
                        if let Some(key) = try_key(&text[val_start..pos]) {
                            matched = Some((pos, key));
                            break;
                        }
                        if b == b')' {
                            break;
                        }
                        spaces_seen += 1;
                        if spaces_seen > max_spaces_checked {
                            break;
                        }
                    } else if matches!(b, b'\n' | b'\r') {
                        break;
                    }
                }
            } else if is_dq {
                if !no_dq {
                    let close = if let Some(c) = cached_dq.filter(|&c| c >= val_start) {
                        Some(c)
                    } else {
                        match memchr::memchr(b'"', &bytes[val_start..]) {
                            Some(rel_end) => {
                                let abs = val_start + rel_end;
                                cached_dq = Some(abs);
                                Some(abs)
                            }
                            None => {
                                no_dq = true;
                                None
                            }
                        }
                    };
                    if let Some(end) = close
                        && end <= search_end
                        && let Some(key) = try_key(&text[val_start..end])
                    {
                        matched = Some((end, key));
                    }
                }
            } else if !no_sq {
                let close = if let Some(c) = cached_sq.filter(|&c| c >= val_start) {
                    Some(c)
                } else {
                    match memchr::memchr(b'\'', &bytes[val_start..]) {
                        Some(rel_end) => {
                            let abs = val_start + rel_end;
                            cached_sq = Some(abs);
                            Some(abs)
                        }
                        None => {
                            no_sq = true;
                            None
                        }
                    }
                };
                if let Some(end) = close
                    && end <= search_end
                    && let Some(key) = try_key(&text[val_start..end])
                {
                    matched = Some((end, key));
                }
            }

            let Some((val_end, key)) = matched else {
                scan = val_start;
                continue;
            };

            let target = resolved
                .entry(key.clone())
                .or_insert_with(|| {
                    let bundle = attachments.get(&key)?;
                    for (mime, extension) in IMAGE_TYPES {
                        let Some(encoded) = bundle.get(mime).and_then(lenient_text) else {
                            continue;
                        };
                        let reference = self.image(&encoded, extension, "")?;
                        return reference
                            .strip_prefix("![](")
                            .and_then(|rest| rest.strip_suffix(')'))
                            .map(str::to_owned);
                    }
                    None
                })
                .clone();

            if let Some(target) = target {
                if out.is_empty() {
                    out.reserve(text.len());
                }
                out.push_str(&text[copied..att_start]);
                out.push_str(&target);
                copied = val_end;
            }
            scan = val_end;
        }
        if copied == 0 {
            return text.to_owned();
        }
        out.push_str(&text[copied..]);
        out
    }
}

/// Normalize a `text/latex` cell output into Markdown math syntax.
fn latex_output(raw: &str) -> Option<String> {
    let text = terminal_text(raw);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if (trimmed.len() >= 4 && trimmed.starts_with("$$") && trimmed.ends_with("$$"))
        || (trimmed.len() >= 2 && trimmed.starts_with('$') && trimmed.ends_with('$'))
    {
        return Some(trimmed.to_owned());
    }
    if let Some(inner) = trimmed
        .strip_prefix("\\[")
        .and_then(|rest| rest.strip_suffix("\\]"))
    {
        let inner = inner.trim();
        return (!inner.is_empty()).then(|| format!("$$\n{inner}\n$$"));
    }
    if let Some(inner) = trimmed
        .strip_prefix("\\(")
        .and_then(|rest| rest.strip_suffix("\\)"))
    {
        let inner = inner.trim();
        return (!inner.is_empty()).then(|| format!("${inner}$"));
    }
    Some(format!("$$\n{trimmed}\n$$"))
}

pub(super) fn read(source: &str) -> Result<Document> {
    read_within(source, TEXT_BUDGET, IMAGE_BUDGET)
}

fn read_within(source: &str, text_budget: usize, image_budget: usize) -> Result<Document> {
    let value: Value = serde_json::from_str(source)?;
    let cells = value
        .get("cells")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::Conversion(
                "Invalid notebook. Expected a top-level cells array in the .ipynb file".into(),
            )
        })?;
    let language = value
        .pointer("/metadata/language_info/name")
        .and_then(Value::as_str)
        .unwrap_or("python");
    let language: String = language
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-'))
        .take(64)
        .collect();
    let mut notebook = Notebook {
        text_left: text_budget,
        image_left: image_budget,
        ..Notebook::default()
    };
    let mut blocks = Vec::new();
    let mut warnings = Vec::new();
    let mut invalid = 0usize;
    // A cell cannot invalidate already decoded siblings. Keep diagnostics
    // bounded and never include arbitrary source or metadata in a warning.
    let mut report = |index: usize, reason: &str| {
        if invalid < 5 {
            warnings.push(format!("Invalid notebook cell {}. {reason}", index + 1));
        }
        invalid += 1;
    };
    for (index, item) in cells.iter().enumerate() {
        let Some(source) = item.get("source") else {
            report(index, "Missing source. This cell was omitted.");
            continue;
        };
        let Ok(content) = source_text(source) else {
            report(
                index,
                "Expected a source string or an array of strings. This cell was omitted.",
            );
            continue;
        };
        match item.get("cell_type").and_then(Value::as_str) {
            Some("code") => {
                blocks.push(fence(&content, &language));
                blocks.extend(notebook.outputs(item.get("outputs")));
            }
            Some("markdown") => {
                blocks.push(notebook.markdown_cell(&content, item.get("attachments")));
            }
            Some("raw") => blocks.push(fence(&content, "")),
            _ => {
                // An unknown dialect must not acquire executable meaning,
                // a Markdown interpretation or unverified output images.
                report(
                    index,
                    "Unknown cell_type. Its source was kept as literal text.",
                );
                blocks.push(fence(&content, ""));
            }
        }
    }
    if invalid > 0 && invalid == cells.len() {
        return Err(Error::Conversion("Notebook has no valid cells. Expected a code, markdown or raw cell with string source or an array of strings.".into()));
    }
    if invalid > warnings.len() {
        warnings.push(format!(
            "{} other notebook cells were invalid. Check their cell_type and source.",
            invalid - warnings.len()
        ));
    }
    if notebook.text_exhausted {
        blocks.push("*[Further notebook output omitted: the output limit was reached.]*".into());
        warnings.push(format!(
            "Notebook output beyond {} KiB was omitted.",
            text_budget / 1024
        ));
    }
    if notebook.image_exhausted {
        warnings.push(format!(
            "Notebook images beyond {} KiB were omitted.",
            image_budget / 1024
        ));
    }
    if notebook.undecodable_images > 0 {
        warnings.push(format!(
            "{} notebook image(s) were not valid base64 and were omitted.",
            notebook.undecodable_images
        ));
    }
    if !notebook.skipped.is_empty() {
        warnings.push(format!(
            "Notebook outputs with no text or image form ({}) were not converted.",
            notebook
                .skipped
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut result = Document {
        markdown: blocks.join("\n\n"),
        assets: notebook.assets,
        warnings,
        ..Document::default()
    };
    if let Some(title) = value.pointer("/metadata/title").and_then(Value::as_str) {
        result.metadata.insert("title".into(), title.into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A 1x1 PNG.
    const PIXEL: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==";

    fn notebook(cells: Value) -> String {
        json!({"nbformat": 4, "metadata": {"language_info": {"name": "python"}}, "cells": cells})
            .to_string()
    }

    fn code(source: &str, outputs: Value) -> Value {
        json!({"cell_type": "code", "source": source, "outputs": outputs})
    }

    #[test]
    fn streams_results_and_errors_follow_their_code_cell() {
        let doc = read(&notebook(json!([
            {"cell_type": "markdown", "source": "# Title"},
            code("print('hi')\ndf", json!([
                {"output_type": "stream", "name": "stdout", "text": ["hi\n"]},
                {"output_type": "stream", "name": "stdout", "text": ["again\n"]},
                {"output_type": "execute_result", "execution_count": 1,
                 "data": {"text/plain": ["   a  b\n", "0  1  2"],
                          "text/html": "<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>"}},
                {"output_type": "error", "ename": "ValueError", "evalue": "bad",
                 "traceback": ["\u{1b}[0;31m---------------\u{1b}[0m", "\u{1b}[0;31mValueError\u{1b}[0m: bad"]}
            ])),
            {"cell_type": "raw", "source": "raw text"}
        ])))
        .unwrap();
        assert_eq!(
            doc.markdown,
            "# Title\n\n```python\nprint('hi')\ndf\n```\n\n```text\nhi\nagain\n```\n\n\
             | a | b |\n| --- | --- |\n| 1 | 2 |\n\n```text\n---------------\nValueError: bad\n```\n\n\
             ```\nraw text\n```"
        );
        assert!(doc.assets.is_empty());
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    }

    #[test]
    fn html_output_strips_scripts_and_styles_and_falls_back_to_plain_when_empty() {
        let doc = read(&notebook(json!([code(
            "df",
            json!([
                {"output_type": "execute_result", "execution_count": 1, "data": {
                    "text/plain": "fallback plain",
                    "text/html": [
                        "<div><style scoped>.dataframe { color: red; }</style>",
                        "<script>alert('xss')</script>",
                        "<table border=\"1\" class=\"dataframe\">",
                        "<thead><tr><th></th><th>Metric</th><th>Score</th></tr></thead>",
                        "<tbody><tr><th>0</th><td>F1</td><td>0.985</td></tr></tbody>",
                        "</table></div>"
                    ]
                }},
                {"output_type": "display_data", "data": {
                    "text/plain": "kept plain fallback",
                    "text/html": "<script>console.log('only script')</script><style>.x{}</style><div id=\"empty\"></div>"
                }},
                {"output_type": "display_data", "data": {
                    "text/html": "<script>evil()</script><a href=\"javascript:alert(1)\">safe</a> <b>bold</b>"
                }},
                {"output_type": "execute_result", "execution_count": 2, "data": {
                    "text/latex": "\\[E = mc^2\\]",
                    "text/plain": "E = mc^2"
                }}
            ])
        )])))
        .unwrap();
        assert!(
            doc.markdown.contains("| Metric | Score |"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("| 0 | F1 | 0.985 |"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("```text\nkept plain fallback\n```"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("safe **bold**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("$$\nE = mc^2\n$$"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("<script"));
        assert!(!doc.markdown.contains("alert("));
        assert!(!doc.markdown.contains("javascript:"));
        assert!(!doc.markdown.contains(".dataframe"));
        assert!(doc.warnings.is_empty(), "{:?}", doc.warnings);
    }

    #[test]
    fn markdown_results_stay_markdown_and_the_other_stream_is_its_own_block() {
        let doc = read(&notebook(json!([code(
            "x",
            json!([
                {"output_type": "stream", "name": "stdout", "text": "out\n"},
                {"output_type": "stream", "name": "stderr", "text": "warning\n"},
                {"output_type": "display_data", "data": {
                    "text/markdown": ["**Result**\n", "\n", "| a |\n", "| - |\n", "| 1 |\n"],
                    "text/plain": "Result"}}
            ])
        )])))
        .unwrap();
        assert_eq!(
            doc.markdown,
            "```python\nx\n```\n\n```text\nout\n```\n\n```text\nwarning\n```\n\n\
             **Result**\n\n| a |\n| - |\n| 1 |"
        );
    }

    #[test]
    fn an_image_output_is_an_asset_and_replaces_the_figure_s_text_form() {
        let doc = read(&notebook(json!([code(
            "plot()",
            json!([
                {"output_type": "display_data", "data": {
                    "image/png": PIXEL, "text/plain": "<Figure size 640x480 with 1 Axes>"}},
                {"output_type": "display_data", "data": {
                    "image/jpeg": [&PIXEL[..20], "\n", &PIXEL[20..]]}}
            ])
        )])))
        .unwrap();
        assert_eq!(
            doc.markdown,
            "```python\nplot()\n```\n\n![output](.markitai/assets/notebook-image-1.png)\n\n\
             ![output](.markitai/assets/notebook-image-2.jpg)"
        );
        assert_eq!(doc.assets.len(), 2);
        assert_eq!(doc.assets[0].name, "notebook-image-1.png");
        assert_eq!(&doc.assets[0].bytes[1..4], b"PNG");
        assert!(!doc.markdown.contains("Figure"));
    }

    #[test]
    fn markdown_cell_attachments_become_assets() {
        let doc = read(&notebook(json!([
            {"cell_type": "markdown", "source": ["![a](attachment:my image.png) and ", "<img src=\"attachment:other.png\"> and ![missing](attachment:none.png)"],
             "attachments": {
                "my image.png": {"image/png": PIXEL},
                "other.png": {"image/png": PIXEL},
                "unused.png": {"image/png": PIXEL}}}
        ])))
        .unwrap();
        assert_eq!(
            doc.markdown,
            "![a](.markitai/assets/notebook-image-1.png) and \
             <img src=\".markitai/assets/notebook-image-2.png\"> and \
             ![missing](attachment:none.png)"
        );
        // Only the attachments the text uses are read.
        assert_eq!(doc.assets.len(), 2);
    }

    #[test]
    fn long_output_is_cut_with_a_note_and_a_traceback_keeps_its_ends() {
        let lines: Vec<String> = (1..=500).map(|n| format!("line {n}\n")).collect();
        let traceback: Vec<String> = (1..=100).map(|n| format!("frame {n}")).collect();
        let wide = "x".repeat(5000);
        let doc = read(&notebook(json!([code(
            "go()",
            json!([
                {"output_type": "stream", "name": "stdout", "text": lines},
                {"output_type": "stream", "name": "stderr", "text": wide},
                {"output_type": "error", "ename": "E", "evalue": "v", "traceback": traceback}
            ])
        )])))
        .unwrap();
        let text = &doc.markdown;
        assert!(
            text.contains("line 40\n… [420 lines omitted]\nline 461\n"),
            "{text}"
        );
        assert!(text.contains("line 500\n```"));
        assert!(!text.contains("line 41\n"));
        assert!(text.contains(&format!("{}… [line cut]", "x".repeat(500))));
        assert!(!text.contains(&"x".repeat(501)));
        assert!(
            text.contains("frame 6\n… [70 lines omitted]\nframe 77\n"),
            "{text}"
        );
        assert!(text.ends_with("frame 100\n```"));
    }

    #[test]
    fn terminal_control_is_removed_and_a_carriage_return_keeps_the_last_state() {
        assert_eq!(
            terminal_text("\u{1b}[1;32mok\u{1b}[0m \u{1b}]0;title\u{7}done \u{1b}[2K\u{1b}(Bx"),
            "ok done x"
        );
        assert_eq!(
            terminal_text("10%\r50%\r100%\nnext\r\nlast\r"),
            "100%\nnext\nlast"
        );
    }

    #[test]
    fn stream_backspaces_overwrite_only_the_replaced_text() {
        assert_eq!(
            terminal_text("\u{8}1β3\u{8}\u{8}中\nok\u{8}\u{8}\n\t\u{7}done\u{7f}"),
            "1中3\nok\n\tdone"
        );
        assert_eq!(terminal_text("50%\r99%\u{8}\u{8}8%\r\n"), "98%\n");
    }

    #[test]
    fn output_beyond_the_budgets_is_omitted_with_a_note_and_a_warning() {
        let big = "y".repeat(400);
        let outputs: Vec<Value> = (0..10)
            .map(|n| json!({"output_type": "stream", "name": if n % 2 == 0 { "stdout" } else { "stderr" }, "text": big}))
            .collect();
        let doc =
            read_within(&notebook(json!([code("a", json!(outputs))])), 1000, 1 << 20).unwrap();
        assert_eq!(doc.markdown.matches(&big).count(), 2);
        assert!(
            doc.markdown.ends_with("limit was reached.]*"),
            "{}",
            doc.markdown
        );
        assert!(doc.warnings.iter().any(|w| w.contains("omitted")));
        // Images count their decoded bytes.
        let image = json!({"output_type": "display_data", "data": {"image/png": PIXEL}});
        let doc = read_within(
            &notebook(json!([code("a", json!([image.clone(), image]))])),
            1000,
            80,
        )
        .unwrap();
        assert_eq!(doc.assets.len(), 1);
        assert!(doc.markdown.contains("*[Image output omitted]*"));
        assert!(doc.warnings.iter().any(|w| w.contains("images beyond")));
    }

    #[test]
    fn a_bad_cell_does_not_hide_valid_siblings_or_inject_output() {
        let input = notebook(json!([
            {"cell_type":"markdown","source":"# Before"},
            null,
            {"cell_type":"untrusted","source":"<script>plain</script>","outputs":[{"output_type":"stream","text":"bogus"}]},
            {"cell_type":"code","source":[4]},
            {"cell_type":"markdown","source":["After."]}
        ]));
        let doc = read(&input).unwrap();
        assert!(doc.markdown.starts_with("# Before") && doc.markdown.ends_with("After."));
        assert!(
            doc.markdown.contains("```\n<script>plain</script>\n```"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("bogus"));
        assert_eq!(doc.warnings.len(), 3);
        assert!(doc.warnings[0].contains("cell 2"));
        assert!(read(&notebook(json!([null,{"source":"unknown"}]))).is_err());
        let mut cells = vec![Value::Null; 500];
        cells.push(json!({"cell_type":"markdown","source":"ok"}));
        let many = read(&notebook(Value::Array(cells))).unwrap();
        assert_eq!(many.warnings.len(), 6);
        assert_eq!(many.markdown, "ok");
    }

    #[test]
    fn unknown_notebook_output_names_cannot_flood_the_warning() {
        let mut types = serde_json::Map::new();
        types.insert("\nUntrusted\x1b[1mName".to_owned(), Value::Null);
        types.insert("a".repeat(8192), Value::Null);
        for k in 0..1000 {
            types.insert(format!("application/example-{k}"), Value::Null);
        }
        let outputs = json!([{"output_type":"display_data","data":types}]);
        let doc = read(&notebook(json!([code("42", outputs)]))).unwrap();
        assert!(doc.markdown.contains("42"));
        let note = doc.warnings.join(" ");
        assert!(!note.contains("Untrusted") && !note.contains(char::is_control));
        assert!(note.contains("other formats") && note.len() < 1024);
    }

    #[test]
    fn malformed_outputs_do_not_fail_the_notebook() {
        let doc = read(&notebook(json!([
            code("a", json!("not a list")),
            code("b", json!([
                7,
                {"output_type": "stream", "text": 5},
                {"output_type": "execute_result", "data": "text"},
                {"output_type": "display_data", "data": {"image/png": "***not base64***"}},
                {"output_type": "display_data", "data": {"application/vnd.widget+json": {}, "application/json": {}}},
                {"output_type": "error"},
                {"output_type": "future"}
            ]))
        ])))
        .unwrap();
        assert_eq!(
            doc.markdown,
            "```python\na\n```\n\n```python\nb\n```\n\n*[Image output omitted]*"
        );
        assert!(doc.assets.is_empty());
        assert!(doc.warnings.iter().any(|w| w.contains("not valid base64")));
        assert!(
            doc.warnings
                .iter()
                .any(|w| w.contains("application/json, application/vnd.widget+json")),
            "{:?}",
            doc.warnings
        );
        // A notebook without outputs reads as it did.
        let plain = read(&notebook(json!([{"cell_type": "code", "source": "1"}]))).unwrap();
        assert_eq!(plain.markdown, "```python\n1\n```");
    }

    #[test]
    fn output_text_cannot_close_its_fence() {
        let doc = read(&notebook(json!([code(
            "a",
            json!([
                {"output_type": "stream", "name": "stdout", "text": "```\nnot code\n```\n"}
            ])
        )])))
        .unwrap();
        assert!(
            doc.markdown.ends_with("````text\n```\nnot code\n```\n````"),
            "{}",
            doc.markdown
        );
    }
}
