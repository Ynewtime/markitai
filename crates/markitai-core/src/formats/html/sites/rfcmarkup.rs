//! Preformatted IETF `rfcmarkup` HTML documents (`<pre>` + `<pre class="newpage">`
//! with `<span class="h1..h6">` headings, `<span class="grey">` running page
//! headers/footers, and inline `<a href>` references).
//!
//! Detected strictly from DOM structure so saved copies, mirrors, and loopback
//! fixtures all recover real headings, hyperlinks, prose reflow, and code blocks
//! instead of collapsing the entire RFC into opaque fenced code blocks.

use super::{Attribute, Reading, first};
use crate::formats::link_destination;
use scraper::{ElementRef, Html, Node};
use serde_json::{Map, Value};
use url::Url;

/// Cumulative safety bounds against adversarial HTML expansion (newline floods
/// or huge multi-line anchor href amplification). When exceeded, specialized
/// extraction aborts and falls back to the generic bounded HTML reader.
const MAX_RFC_LINES: usize = 100_000;
const MAX_RFC_HTML_BYTES: usize = 32 * 1024 * 1024;
/// Maximum lines over which a single `<a href>` may repeat its escaped destination.
const MAX_ANCHOR_WRAP_LINES: usize = 8;

fn is_non_content_or_hidden(element: ElementRef<'_>) -> bool {
    let value = element.value();
    matches!(
        value.name(),
        "script" | "style" | "noscript" | "template" | "svg"
    ) || super::super::is_hidden(element)
        || value
            .attribute("aria-hidden")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
}

fn is_visible_in_tree(element: ElementRef<'_>) -> bool {
    !std::iter::once(element)
        .chain(element.ancestors().filter_map(ElementRef::wrap))
        .any(is_non_content_or_hidden)
}

fn is_visible_top_pre(pre: ElementRef<'_>) -> bool {
    !is_non_content_or_hidden(pre)
        && !pre
            .ancestors()
            .filter_map(ElementRef::wrap)
            .enumerate()
            .any(|(depth, a)| {
                is_non_content_or_hidden(a) || (depth >= 1 && a.value().name() == "pre")
            })
}

/// Whether some ancestor of `element` (skipping the nearest `skip` ones) is a `<pre>`.
fn has_pre_ancestor(element: ElementRef<'_>, skip: usize) -> bool {
    element
        .ancestors()
        .skip(skip)
        .filter_map(ElementRef::wrap)
        .any(|a| a.value().name() == "pre")
}

fn selector_once(
    cell: &'static std::sync::OnceLock<scraper::Selector>,
    query: &str,
) -> &'static scraper::Selector {
    cell.get_or_init(|| super::super::selector(query))
}

/// Structural check: a document whose body is `<pre>` + `<pre class="newpage">`
/// containing `rfcmarkup` `<span class="h1..h6">` headings, no normal
/// `<h1>`/`<h2>` article headings outside `<pre>`, and no substantial visible
/// article prose outside `<pre>`.
pub(super) fn is_rfcmarkup_document(document: &Html) -> bool {
    static NEWPAGE: std::sync::OnceLock<scraper::Selector> = std::sync::OnceLock::new();
    static TOP_HEADINGS: std::sync::OnceLock<scraper::Selector> = std::sync::OnceLock::new();
    static PRE_HEADINGS: std::sync::OnceLock<scraper::Selector> = std::sync::OnceLock::new();
    static PRE_GREY: std::sync::OnceLock<scraper::Selector> = std::sync::OnceLock::new();
    let root = document.root_element();
    if !root
        .select(selector_once(&NEWPAGE, "pre.newpage"))
        .any(is_visible_in_tree)
    {
        return false;
    }
    // Normal HTML articles with visible `<h1>`/`<h2>` outside `<pre>` are not rfcmarkup.
    // Headings inside `<pre>` never decide this, so test that cheap walk first
    // and only check visibility for the rare heading outside every `<pre>`.
    for el in root.select(selector_once(&TOP_HEADINGS, "h1, h2")) {
        if !has_pre_ancestor(el, 0) && is_visible_in_tree(el) {
            return false;
        }
    }
    // Headings are legacy `<span class="h1..h6">` or, on `datatracker.ietf.org`,
    // real `<h1>`..`<h6>` elements inside the `<pre>`. Running page footers
    // (`<span class="grey">… [Page N]</span>`) also mark an RFC whose pages
    // carry few or only deep headings (RFC 791 has only `<h3>`s).
    let mut headings = 0usize;
    let mut has_top_heading = false;
    for heading in root.select(selector_once(
        &PRE_HEADINGS,
        "pre span.h1, pre span.h2, pre span.h3, pre span.h4, pre span.h5, pre span.h6, \
         pre h1, pre h2, pre h3, pre h4, pre h5, pre h6",
    )) {
        if !is_visible_in_tree(heading) {
            continue;
        }
        headings += 1;
        if matches!(heading_level(heading), Some(1 | 2)) {
            has_top_heading = true;
        }
        if headings >= 2 && has_top_heading {
            break;
        }
    }
    if headings < 2 || !has_top_heading {
        let page_footers = root
            .select(selector_once(&PRE_GREY, "pre span.grey"))
            .filter(|span| is_page_footer(span) && is_visible_in_tree(*span))
            .take(2)
            .count();
        if page_footers < 2 {
            return false;
        }
    }
    // Reject ordinary articles that embed an RFC excerpt alongside substantial
    // visible body prose outside `<pre>`.
    // Count the prose outside `<pre>` first: it is usually tiny, and only when
    // it reaches 40 words do the `<pre>` words need counting at all, and then
    // only until they reach four times the outside prose.
    if let Some(body) = first(root, "body") {
        let mut outside_words = 0usize;
        let mut pres: Vec<ElementRef<'_>> = Vec::new();
        let mut stack: Vec<ElementRef<'_>> = vec![body];
        while let Some(el) = stack.pop() {
            if is_non_content_or_hidden(el) {
                continue;
            }
            let tag = el.value().name();
            if matches!(tag, "nav" | "header" | "footer") || has_class(el, "noprint") {
                continue;
            }
            if tag == "pre" {
                pres.push(el);
                continue;
            }
            for child in el.children() {
                match child.value() {
                    Node::Text(text) => outside_words += super::super::count_words(text),
                    Node::Element(_) => stack.extend(ElementRef::wrap(child)),
                    _ => {}
                }
            }
        }
        if outside_words >= 40 {
            let needed = outside_words.saturating_mul(4);
            if count_pre_words_up_to(&pres, needed) < needed {
                return false;
            }
        }
    }
    true
}

/// Visible words inside the given `<pre>` subtrees, counted until `limit`.
fn count_pre_words_up_to(pres: &[ElementRef<'_>], limit: usize) -> usize {
    let mut words = 0usize;
    let mut stack: Vec<ElementRef<'_>> = pres.to_vec();
    while let Some(el) = stack.pop() {
        if is_non_content_or_hidden(el) {
            continue;
        }
        for child in el.children() {
            match child.value() {
                Node::Text(text) => {
                    words += super::super::count_words(text);
                    if words >= limit {
                        return words;
                    }
                }
                Node::Element(_) => stack.extend(ElementRef::wrap(child)),
                _ => {}
            }
        }
    }
    words
}

#[derive(Debug, Default)]
struct RfcLine {
    raw: String,
    html: String,
    heading_level: Option<u8>,
    heading_id: Option<String>,
    /// True when every non-whitespace character on this line came from `<span class="grey">`.
    saw_grey: bool,
    saw_non_grey: bool,
    has_link: bool,
    /// True on the first line of a `<pre class="newpage">` block.
    starts_page: bool,
}

impl RfcLine {
    /// Every text path marks `saw_grey`/`saw_non_grey` exactly when it
    /// appends non-whitespace, so a line with neither is all whitespace.
    fn is_blank(&self) -> bool {
        !(self.saw_grey || self.saw_non_grey)
    }

    fn is_running_chrome(&self) -> bool {
        self.saw_grey && !self.saw_non_grey && !self.is_blank()
    }

    fn indent(&self) -> usize {
        self.raw.bytes().take_while(|&b| b == b' ').count()
    }
}

/// A running page footer such as `Shafranovich   Informational   [Page 2]`.
fn is_page_footer(span: &ElementRef<'_>) -> bool {
    let mut text = String::new();
    for piece in span.text() {
        text.push_str(piece);
        if text.len() > 512 {
            return false;
        }
    }
    ends_with_page_marker(&text)
}

/// Whether a line ends with an RFC page marker such as `[Page 12]` or `[Page iii]`.
fn ends_with_page_marker(text: &str) -> bool {
    let text = text.trim_end();
    text.ends_with(']')
        && text.rfind("[Page ").is_some_and(|at| {
            let number = &text[at + "[Page ".len()..text.len() - 1];
            !number.is_empty() && number.chars().all(|c| c.is_ascii_alphanumeric())
        })
}

/// Lines of running page chrome that `<span class="grey">` does not mark.
/// Older RFCs (RFC 791) alternate left/right page headers, and the HTML greys
/// only some of them: a page's last line ending in `[Page N]` is its footer,
/// and a short block opening a page (or repeating a page opening elsewhere) is
/// its header when its first line is grey or opens other pages too.
fn unmarked_page_chrome(lines: &[RfcLine], page_starts: &[usize]) -> Vec<bool> {
    let mut drop = vec![false; lines.len()];
    let first_non_blank = |from: usize, to: usize| (from..to).find(|&i| !lines[i].is_blank());
    let key = |line: &RfcLine| collapse_internal_spaces(&line.raw);
    // The first line of every page, and how many pages open with it.
    let mut openers: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let bounds: Vec<(usize, usize)> = page_starts
        .iter()
        .enumerate()
        .map(|(n, &start)| {
            (
                start,
                page_starts.get(n + 1).copied().unwrap_or(lines.len()),
            )
        })
        .collect();
    for &(start, end) in &bounds {
        if let Some(i) = first_non_blank(start, end)
            && lines[i].heading_level.is_none()
        {
            *openers.entry(key(&lines[i])).or_default() += 1;
        }
        // Footer: the page's last non-blank line.
        if let Some(i) = (start..end).rev().find(|&i| !lines[i].is_blank())
            && lines[i].heading_level.is_none()
            && ends_with_page_marker(&lines[i].raw)
        {
            drop[i] = true;
        }
    }
    // Looked up for every block start: reuse one key buffer, and skip the
    // lookup entirely when no page opener repeats.
    let any_repeat = openers.values().any(|&count| count >= 2);
    let key_buf = std::cell::RefCell::new(String::new());
    let repeats = |line: &RfcLine| {
        if !any_repeat {
            return false;
        }
        let mut buf = key_buf.borrow_mut();
        collapse_internal_spaces_into(&line.raw, &mut buf);
        openers.get(buf.as_str()).is_some_and(|&count| count >= 2)
    };
    // A blank-delimited block of at most three plain lines within `limit`,
    // bounded to 4 lines so pathological `<pre class="newpage">` inputs stay O(n).
    let header_block = |first: usize, limit: usize| -> Option<usize> {
        let scan_end = limit.min(first.saturating_add(4));
        let end = (first..scan_end).find(|&i| lines[i].is_blank())?;
        (end - first <= 3
            && (first..end).all(|i| lines[i].heading_level.is_none() && !is_toc_line(&lines[i])))
        .then_some(end)
    };
    for &(start, end) in &bounds {
        let Some(first) = first_non_blank(start, end) else {
            continue;
        };
        let first_grey = lines[first].is_running_chrome();
        let first_repeats = repeats(&lines[first]);
        if !first_grey && !first_repeats {
            continue;
        }
        if let Some(block_end) = header_block(first, end) {
            if first_repeats {
                drop[first..block_end].fill(true);
            } else {
                // Only drop subsequent non-grey lines after a grey page opener when
                // they are also grey or repeating page-header lines, never prose.
                for i in first..block_end {
                    if lines[i].is_running_chrome() || repeats(&lines[i]) {
                        drop[i] = true;
                    } else {
                        break;
                    }
                }
            }
        } else if first_grey {
            drop[first] = true;
        }
    }
    // A page break inside one `<pre>`: a block of two or three lines that
    // opens with a repeating page header.
    let mut i = 0;
    while i < lines.len() {
        let starts_block = !lines[i].is_blank() && (i == 0 || lines[i - 1].is_blank());
        if starts_block
            && !drop[i]
            && repeats(&lines[i])
            && let Some(block_end) = header_block(i, lines.len())
            && block_end - i >= 2
        {
            drop[i..block_end].fill(true);
            i = block_end;
            continue;
        }
        i += 1;
    }
    drop
}

/// The level of an `<h1>`..`<h6>` element or a `<span class="h1..h6">`.
fn heading_level(element: ElementRef<'_>) -> Option<u8> {
    match element.value().name() {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        "h5" => Some(5),
        "h6" => Some(6),
        "span" => span_heading_level(element),
        _ => None,
    }
}

fn span_heading_level(element: ElementRef<'_>) -> Option<u8> {
    for class in element.value().class_names() {
        match class {
            "h1" => return Some(1),
            "h2" => return Some(2),
            "h3" => return Some(3),
            "h4" => return Some(4),
            "h5" => return Some(5),
            "h6" => return Some(6),
            _ => {}
        }
    }
    None
}

fn has_class(element: ElementRef<'_>, name: &str) -> bool {
    element.value().class_names().any(|c| c == name)
}

#[derive(Clone, Copy, Default)]
struct WalkState {
    in_grey: bool,
    heading_level: Option<u8>,
    in_selflink: bool,
}

struct WalkBudget {
    html_bytes: usize,
    exceeded: bool,
}

impl WalkBudget {
    fn new() -> Self {
        Self {
            html_bytes: 0,
            exceeded: false,
        }
    }

    fn charge(&mut self, bytes: usize) -> bool {
        match self.html_bytes.checked_add(bytes) {
            Some(total) if total <= MAX_RFC_HTML_BYTES => {
                self.html_bytes = total;
                true
            }
            _ => {
                self.exceeded = true;
                false
            }
        }
    }

    fn push_line(&mut self, lines: &mut Vec<RfcLine>, line: RfcLine) -> bool {
        if lines.len() >= MAX_RFC_LINES {
            self.exceeded = true;
            return false;
        }
        lines.push(line);
        true
    }
}

/// RFC lines run to 72 columns: size a fresh line once instead of growing it
/// through several reallocations.
fn reserve_line(line: &mut RfcLine, incoming: usize) {
    if line.raw.capacity() == 0 {
        line.raw.reserve(incoming.max(80));
        line.html.reserve(incoming.max(96));
    }
}

/// Append plain RFC text escaped for Markdown prose (prevents raw HTML tags
/// like `<foo@bar.com>` or `<token>`, stray emphasis/link markers like `*MUST*`,
/// `_term_`, `[Section 3.2]`, and backslashes/backticks while keeping intraword
/// `snake_case` underscores unescaped per CommonMark).
fn push_md_text(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let escape = match bytes[i] {
            b'\\' | b'`' | b'*' | b'[' | b']' => true,
            b'_' => {
                let prev_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
                let next_alnum = bytes.get(i + 1).is_some_and(u8::is_ascii_alphanumeric);
                !(prev_alnum && next_alnum)
            }
            b'<' => bytes.get(i + 1).is_some_and(|&next| {
                next.is_ascii_alphabetic() || matches!(next, b'/' | b'!' | b'?')
            }),
            _ => false,
        };
        if escape {
            if i > start {
                out.push_str(&text[start..i]);
            }
            out.push('\\');
            out.push(bytes[i] as char);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&text[start..]);
    }
}

/// Append link label text escaped for `[label](dest)`.
fn push_md_link_label(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let escape = matches!(bytes[i], b'\\' | b'[' | b']' | b'`')
            || (bytes[i] == b'<'
                && bytes.get(i + 1).is_some_and(|&next| {
                    next.is_ascii_alphabetic() || matches!(next, b'/' | b'!' | b'?')
                }));
        if escape {
            if i > start {
                out.push_str(&text[start..i]);
            }
            out.push('\\');
            out.push(bytes[i] as char);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&text[start..]);
    }
}

/// Collapse runs of whitespace to single spaces while trimming edges.
fn push_collapsed_md(md: &str, out: &mut String) -> bool {
    let start = out.len();
    let mut first = true;
    for word in md.split_whitespace() {
        if !first {
            out.push(' ');
        }
        first = false;
        out.push_str(word);
    }
    out.len() > start
}

fn push_text_lines(
    lines: &mut Vec<RfcLine>,
    text: &str,
    state: WalkState,
    budget: &mut WalkBudget,
) {
    for (idx, segment) in text.split('\n').enumerate() {
        if idx > 0 && !budget.push_line(lines, RfcLine::default()) {
            return;
        }
        let seg = segment.strip_suffix('\r').unwrap_or(segment);
        if seg.is_empty() {
            continue;
        }
        let line = lines.last_mut().expect("at least one line");
        reserve_line(line, seg.len());
        let before = line.html.len();
        line.raw.push_str(seg);
        push_md_text(seg, &mut line.html);
        if !budget.charge(line.html.len() - before + seg.len()) {
            return;
        }
        if !seg.trim().is_empty() {
            if state.in_grey {
                line.saw_grey = true;
            } else {
                line.saw_non_grey = true;
            }
            if let Some(level) = state.heading_level {
                line.heading_level = Some(line.heading_level.map_or(level, |prev| prev.min(level)));
            }
        }
    }
}

fn safe_href<'a>(raw: &'a str, base: Option<&Url>) -> Option<std::borrow::Cow<'a, str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("javascript:")
        || lower.starts_with("vbscript:")
        || lower.starts_with("data:")
    {
        return None;
    }
    // Keep same-document fragments verbatim; resolve relative links against the
    // document's effective base so saved pages keep clickable destinations.
    if trimmed.starts_with('#') {
        return Some(std::borrow::Cow::Borrowed(trimmed));
    }
    if let Some(base) = base
        && let Ok(resolved) = base.join(trimmed)
        && matches!(resolved.scheme(), "http" | "https" | "mailto")
    {
        return Some(std::borrow::Cow::Owned(resolved.into()));
    }
    Some(std::borrow::Cow::Borrowed(trimmed))
}

fn collect_visible_text(element: ElementRef<'_>, out: &mut String, budget: &mut WalkBudget) {
    for child in element.children() {
        if budget.exceeded {
            return;
        }
        match child.value() {
            Node::Text(text) => {
                if !budget.charge(text.len()) {
                    return;
                }
                out.push_str(text);
            }
            Node::Element(_) => {
                if let Some(el) = ElementRef::wrap(child)
                    && !is_non_content_or_hidden(el)
                {
                    collect_visible_text(el, out, budget);
                }
            }
            _ => {}
        }
    }
}

fn walk_pre_children(
    element: ElementRef<'_>,
    lines: &mut Vec<RfcLine>,
    state: WalkState,
    base: Option<&Url>,
    budget: &mut WalkBudget,
) {
    for child in element.children() {
        if budget.exceeded {
            return;
        }
        match child.value() {
            Node::Text(text) => push_text_lines(lines, text, state, budget),
            Node::Element(_) => {
                let Some(el) = ElementRef::wrap(child) else {
                    continue;
                };
                if is_non_content_or_hidden(el) {
                    continue;
                }
                match el.value().name() {
                    "span" => {
                        let mut next = state;
                        if has_class(el, "grey") {
                            next.in_grey = true;
                        }
                        if let Some(level) = span_heading_level(el) {
                            next.heading_level = Some(level);
                        }
                        walk_pre_children(el, lines, next, base, budget);
                    }
                    "a" => {
                        let raw_href = el.value().attribute("href").map(str::trim);
                        let is_selflink = has_class(el, "selflink")
                            || (state.heading_level.is_some()
                                && raw_href.is_none_or(|h| h.is_empty() || h.starts_with('#')));
                        if is_selflink {
                            if let Some(id) = el.value().attribute("id") {
                                let line = lines.last_mut().expect("at least one line");
                                if line.heading_id.is_none() && !id.is_empty() {
                                    line.heading_id = Some(id.to_owned());
                                }
                            }
                            let mut next = state;
                            next.in_selflink = true;
                            walk_pre_children(el, lines, next, base, budget);
                        } else if let Some(href) = el
                            .value()
                            .attribute("href")
                            .and_then(|raw| safe_href(raw, base))
                        {
                            let mut raw_link_text = String::new();
                            collect_visible_text(el, &mut raw_link_text, budget);
                            if budget.exceeded || raw_link_text.trim().is_empty() {
                                continue;
                            }
                            // Format destination once and cap multi-line href repetition
                            // so adversarial huge href + newline inputs cannot amplify.
                            let dest = link_destination(&href);
                            let nonempty_segments = raw_link_text
                                .split('\n')
                                .filter(|seg| !seg.strip_suffix('\r').unwrap_or(seg).is_empty())
                                .count();
                            let wrap_as_links = nonempty_segments <= MAX_ANCHOR_WRAP_LINES
                                && dest
                                    .len()
                                    .checked_mul(nonempty_segments)
                                    .is_some_and(|total| total <= 64 * 1024);
                            for (idx, seg) in raw_link_text.split('\n').enumerate() {
                                if idx > 0 && !budget.push_line(lines, RfcLine::default()) {
                                    return;
                                }
                                let seg = seg.strip_suffix('\r').unwrap_or(seg);
                                if seg.is_empty() {
                                    continue;
                                }
                                let line = lines.last_mut().expect("at least one line");
                                reserve_line(line, seg.len());
                                line.raw.push_str(seg);
                                if !seg.trim().is_empty() {
                                    if state.in_grey {
                                        line.saw_grey = true;
                                    } else {
                                        line.saw_non_grey = true;
                                    }
                                    if wrap_as_links || idx == 0 {
                                        line.has_link = true;
                                    }
                                }
                                let before = line.html.len();
                                if (wrap_as_links || idx == 0) && !seg.trim().is_empty() {
                                    let lead = seg.len() - seg.trim_start().len();
                                    let tail_start = seg.trim_end().len();
                                    if lead > 0 {
                                        line.html.push_str(&seg[..lead]);
                                    }
                                    line.html.push('[');
                                    push_md_link_label(&seg[lead..tail_start], &mut line.html);
                                    line.html.push_str("](");
                                    line.html.push_str(&dest);
                                    line.html.push(')');
                                    if tail_start < seg.len() {
                                        line.html.push_str(&seg[tail_start..]);
                                    }
                                } else {
                                    push_md_text(seg, &mut line.html);
                                }
                                if !budget.charge(line.html.len() - before) {
                                    return;
                                }
                            }
                        } else {
                            walk_pre_children(el, lines, state, base, budget);
                        }
                    }
                    "br" => {
                        let _ = budget.push_line(lines, RfcLine::default());
                    }
                    // `datatracker.ietf.org` writes headings as real elements in the
                    // `<pre>`: each one is a line of its own.
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        if !lines.last().is_some_and(RfcLine::is_blank)
                            && !budget.push_line(lines, RfcLine::default())
                        {
                            return;
                        }
                        let mut next = state;
                        next.heading_level = heading_level(el);
                        walk_pre_children(el, lines, next, base, budget);
                        if !budget.exceeded {
                            let _ = budget.push_line(lines, RfcLine::default());
                        }
                    }
                    _ => walk_pre_children(el, lines, state, base, budget),
                }
            }
            _ => {}
        }
    }
}

fn collapse_internal_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    collapse_internal_spaces_into(s, &mut out);
    out
}

fn collapse_internal_spaces_into(s: &str, out: &mut String) {
    out.clear();
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
}

fn is_unnumbered_section_heading(line: &RfcLine) -> bool {
    if line.indent() != 0 || line.has_link || line.heading_level.is_some() {
        return false;
    }
    let trimmed = line.raw.trim();
    if trimmed.len() < 4 || trimmed.len() > 64 {
        return false;
    }
    if trimmed.ends_with(['.', ':', ',', ';']) {
        return false;
    }
    let first = trimmed.chars().next().unwrap_or(' ');
    if !first.is_ascii_uppercase() {
        return false;
    }
    // Reject two-column RFC header rows (`Network Working Group     Y. Shafranovich`).
    if trimmed.contains("   ") {
        return false;
    }
    trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '’' | '&' | '/'))
}

fn is_toc_line(line: &RfcLine) -> bool {
    line.raw.contains("....")
}

fn is_bullet_start(raw: &str) -> Option<(usize, &str)> {
    let indent = raw.bytes().take_while(|&b| b == b' ').count();
    let rest = &raw[indent..];
    for marker in ["o  ", "*  ", "-  ", "•  "] {
        if let Some(after) = rest.strip_prefix(marker) {
            return Some((indent, after));
        }
    }
    None
}

fn strip_bullet_prefix_html(html: &str) -> String {
    let trimmed = html.trim_start();
    for marker in [
        "\\*  ", "\\* ", "o  ", "*  ", "-  ", "•  ", "o ", "* ", "- ", "• ",
    ] {
        if let Some(after) = trimmed.strip_prefix(marker) {
            return after.trim().to_owned();
        }
    }
    trimmed.trim().to_owned()
}

fn looks_like_preformatted_block(block: &[&RfcLine]) -> bool {
    if block.is_empty() || block.iter().any(|l| l.has_link) {
        return false;
    }
    let non_empty = || block.iter().copied().filter(|l| !l.is_blank());
    let non_empty_count = non_empty().count();
    if non_empty_count == 0 {
        return false;
    }
    // ASCII diagrams / tables / borders.
    let diagram_lines = non_empty()
        .filter(|l| {
            let t = l.raw.trim();
            // Every diagram marker needs a `+` or a `|`: most prose has neither.
            let (plus, pipes) = t.bytes().fold((false, 0usize), |(plus, pipes), b| {
                (plus || b == b'+', pipes + usize::from(b == b'|'))
            });
            (plus && (t.contains("+---") || t.contains("---+") || t.contains("+===")))
                || (t.starts_with('|') && t.ends_with('|'))
                || pipes >= 2
        })
        .count();
    if diagram_lines >= 2 {
        return true;
    }
    // Indented code / JSON / ABNF / grammar examples (indent >= 6 or ABNF `rule = ...`).
    let min_indent = non_empty().map(|l| l.indent()).min().unwrap_or(0);
    if min_indent >= 6 {
        return true;
    }
    let abnf_or_code = non_empty()
        .filter(|l| {
            let t = l.raw.trim();
            (t.contains(" = ") && !t.ends_with('.'))
                || t.starts_with(['{', '}', '[', ']'])
                || t.contains("CRLF")
                || t.contains("HEXDIG")
                || t.contains("DQUOTE")
        })
        .count();
    abnf_or_code >= 2 && abnf_or_code * 2 >= non_empty_count
}

fn looks_like_header_metadata_block(block: &[&RfcLine]) -> bool {
    block.iter().filter(|l| !l.is_blank()).any(|l| {
        let t = l.raw.trim();
        t.starts_with("Request for Comments:")
            || t.starts_with("Category:")
            || t.starts_with("Network Working Group")
            || t.starts_with("Internet Engineering Task Force")
            || t.starts_with("ISSN:")
    })
}

fn should_bridge_page_break(prev: &RfcLine, next: &RfcLine) -> bool {
    if prev.heading_level.is_some()
        || next.heading_level.is_some()
        || is_unnumbered_section_heading(prev)
        || is_unnumbered_section_heading(next)
        || is_toc_line(prev)
        || is_toc_line(next)
        || is_bullet_start(&next.raw).is_some()
    {
        return false;
    }
    // Body text is indented three spaces (two in some older RFCs such as RFC 791).
    if prev.indent() != next.indent() || !matches!(prev.indent(), 2 | 3) {
        return false;
    }
    let pt = prev.raw.trim_end();
    let nt = next.raw.trim_start();
    if pt.is_empty() || nt.is_empty() {
        return false;
    }
    // Continuation if previous line did not end a sentence, or next line starts lowercase.
    !pt.ends_with(['.', '!', '?', ':']) || nt.starts_with(|c: char| c.is_ascii_lowercase())
}

fn emit_heading_md(out: &mut String, level: u8, md: &str, anchor_id: Option<&str>) {
    let lvl = level.clamp(2, 6) as usize;
    let start = out.len();
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    if let Some(id) = anchor_id {
        out.push_str("<a id=\"");
        for ch in id.chars() {
            match ch {
                '"' => out.push_str("&quot;"),
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                _ => out.push(ch),
            }
        }
        out.push_str("\"></a>\n");
    }
    let heading_start = out.len();
    for _ in 0..lvl {
        out.push('#');
    }
    out.push(' ');
    let content_start = out.len();
    if !push_collapsed_md(md.trim(), out) {
        out.truncate(start);
        let _ = (heading_start, content_start);
    }
}

/// Append `html` with runs of whitespace outside tags collapsed to one space,
/// trimmed at both ends; returns whether anything was appended.
#[cfg(test)]
fn push_collapsed_html(html: &str, out: &mut String) -> bool {
    /// `char::is_whitespace` over ASCII (it includes vertical tab).
    fn ascii_space(b: u8) -> bool {
        matches!(b, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
    }
    let start = out.len();
    let bytes = html.as_bytes();
    let mut in_tag = false;
    let mut prev_space = false;
    // A collapsed space is written only once a later character follows it,
    // so leading and trailing spaces never reach `out`.
    let mut pending_space = false;
    let flush = |out: &mut String, pending: &mut bool| {
        if std::mem::take(pending) && out.len() > start {
            out.push(' ');
        }
    };
    let mut at = 0;
    while at < bytes.len() {
        let b = bytes[at];
        match b {
            b'<' | b'>' => {
                flush(out, &mut pending_space);
                in_tag = b == b'<';
                if in_tag {
                    prev_space = false;
                }
                out.push(b as char);
                at += 1;
            }
            0x80.. => {
                let ch = html[at..].chars().next().unwrap_or_default();
                at += ch.len_utf8();
                if !in_tag && ch.is_whitespace() {
                    pending_space |= !prev_space;
                    prev_space = true;
                } else {
                    flush(out, &mut pending_space);
                    prev_space = false;
                    out.push(ch);
                }
            }
            _ if !in_tag && ascii_space(b) => {
                pending_space |= !prev_space;
                prev_space = true;
                at += 1;
            }
            _ => {
                // Copy the whole run of plain ASCII up to the next byte that
                // changes state; runs end on ASCII, so on char boundaries.
                let end = bytes[at..]
                    .iter()
                    .position(|&b| matches!(b, b'<' | b'>' | 0x80..) || (!in_tag && ascii_space(b)))
                    .map_or(bytes.len(), |n| at + n);
                flush(out, &mut pending_space);
                prev_space = false;
                out.push_str(&html[at..end]);
                at = end;
            }
        }
    }
    // Whitespace kept verbatim inside an unterminated tag is trimmed too.
    let kept = out[start..].trim_end().len();
    out.truncate(start + kept);
    out.len() > start
}

fn emit_block_md(out: &mut String, block: &[&RfcLine]) {
    if block.is_empty() {
        return;
    }
    if block.len() == 1 && is_unnumbered_section_heading(block[0]) {
        emit_heading_md(out, 2, &block[0].html, None);
        return;
    }
    if looks_like_header_metadata_block(block) || block.iter().any(|l| is_toc_line(l)) {
        let start = out.len();
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        let body_start = out.len();
        for line in block {
            let mark = out.len();
            if mark > body_start {
                out.push_str("  \n");
            }
            if !push_collapsed_md(&line.html, out) {
                out.truncate(mark);
            }
        }
        if out.len() == body_start {
            out.truncate(start);
        }
        return;
    }
    if block.iter().any(|l| is_bullet_start(&l.raw).is_some()) {
        // Emit any lead lines before the first bullet as a paragraph, then bullet list items.
        let mut items: Vec<String> = Vec::new();
        let mut lead: Vec<String> = Vec::new();
        for line in block {
            if is_bullet_start(&line.raw).is_some() {
                items.push(strip_bullet_prefix_html(&line.html));
            } else if let Some(last) = items.last_mut() {
                last.push(' ');
                last.push_str(line.html.trim());
            } else {
                lead.push(line.html.trim().to_owned());
            }
        }
        if !lead.is_empty() {
            let start = out.len();
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            if !push_collapsed_md(&lead.join(" "), out) {
                out.truncate(start);
            }
        }
        if !items.is_empty() {
            let start = out.len();
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            let list_start = out.len();
            for item in items {
                let mark = out.len();
                if mark > list_start {
                    out.push('\n');
                }
                out.push_str("- ");
                if !push_collapsed_md(&item, out) {
                    out.truncate(mark);
                }
            }
            if out.len() == list_start {
                out.truncate(start);
            }
        }
        return;
    }
    if looks_like_preformatted_block(block) {
        let min_indent = block
            .iter()
            .filter(|l| !l.is_blank())
            .map(|l| l.indent())
            .min()
            .unwrap_or(0);
        // Compute a fence longer than any consecutive backtick run in the block.
        let mut max_ticks = 0usize;
        for line in block {
            let mut run = 0usize;
            for b in line.raw.bytes() {
                if b == b'`' {
                    run += 1;
                    max_ticks = max_ticks.max(run);
                } else {
                    run = 0;
                }
            }
        }
        let fence_len = (max_ticks + 1).max(3);
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        for _ in 0..fence_len {
            out.push('`');
        }
        out.push('\n');
        for (i, line) in block.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let slice = if line.raw.len() >= min_indent {
                &line.raw[min_indent..]
            } else {
                line.raw.trim_start()
            };
            out.push_str(slice.trim_end());
        }
        out.push('\n');
        for _ in 0..fence_len {
            out.push('`');
        }
        return;
    }
    // Standard prose paragraph (join soft line wraps; preserve hyphenated line breaks cleanly).
    let outer_start = out.len();
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    let start = out.len();
    for line in block {
        let mark = out.len();
        if mark > start {
            let joined = &out[start..];
            // Keep RFC hyphenated terms like `comma-` + `separated` without introducing a space.
            if !(joined.ends_with('-') && !joined.ends_with(" -") && !joined.ends_with("--")) {
                out.push(' ');
            }
        }
        if !push_collapsed_md(&line.html, out) {
            // An empty piece adds neither itself nor a separator.
            out.truncate(mark);
        }
    }
    if out.len() == start {
        out.truncate(outer_start);
    } else {
        let para = &out[start..];
        if para.starts_with("# ")
            || para.starts_with("> ")
            || para.starts_with("- ")
            || para.starts_with("+ ")
            || para.starts_with("~~~")
            || para.starts_with('=')
        {
            out.insert(start, '\\');
        } else {
            let digits = para.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0
                && digits <= 9
                && para
                    .as_bytes()
                    .get(digits)
                    .is_some_and(|&b| b == b'.' || b == b')')
                && para.as_bytes().get(digits + 1) == Some(&b' ')
            {
                out.insert(start + digits, '\\');
            }
        }
    }
}

pub(super) fn read_direct(document: &Html, address: Option<&Url>) -> Option<Reading<'static>> {
    if !is_rfcmarkup_document(document) {
        return None;
    }
    let root = document.root_element();
    let mut all_lines: Vec<RfcLine> = Vec::new();
    let mut page_starts: Vec<usize> = Vec::new();
    let mut budget = WalkBudget::new();
    static PRE: std::sync::OnceLock<scraper::Selector> = std::sync::OnceLock::new();
    for pre in root.select(selector_once(&PRE, "pre")) {
        if budget.exceeded {
            return None;
        }
        // One walk to the root decides both: the `<pre>` and every ancestor are
        // visible, and it is not nested in another `<pre>` (beyond its parent).
        // Descendants are then checked one element at a time while walking.
        if !is_visible_top_pre(pre) {
            continue;
        }
        let is_newpage = has_class(pre, "newpage");
        let start_idx = all_lines.len();
        page_starts.push(start_idx);
        if !budget.push_line(
            &mut all_lines,
            RfcLine {
                starts_page: is_newpage,
                ..Default::default()
            },
        ) {
            return None;
        }
        walk_pre_children(
            pre,
            &mut all_lines,
            WalkState::default(),
            address,
            &mut budget,
        );
        if budget.exceeded {
            return None;
        }
        if is_newpage && start_idx < all_lines.len() {
            all_lines[start_idx].starts_page = true;
        }
    }

    // Extract H1 title (supporting multi-line H1 spans) and strip running grey headers/footers.
    let mut title_parts: Vec<String> = Vec::new();
    let mut cleaned: Vec<RfcLine> = Vec::with_capacity(all_lines.len().min(4096));
    let mut pending_page_break = false;
    let unmarked_chrome = unmarked_page_chrome(&all_lines, &page_starts);
    for (mut line, chrome) in all_lines.into_iter().zip(unmarked_chrome) {
        if line.starts_page {
            pending_page_break = true;
        }
        if chrome || line.is_running_chrome() {
            continue;
        }
        if line.heading_level == Some(1) {
            let t = collapse_internal_spaces(&line.raw);
            if !t.is_empty() {
                title_parts.push(t);
            }
            continue;
        }
        if pending_page_break {
            if line.is_blank() {
                continue;
            }
            // Remove blank lines right before the page break if the prose continues across pages.
            let last_non_blank = cleaned.iter().rposition(|l| !l.is_blank());
            if let Some(prev_idx) = last_non_blank
                && should_bridge_page_break(&cleaned[prev_idx], &line)
            {
                cleaned.truncate(prev_idx + 1);
            } else if cleaned.last().is_some_and(|l| !l.is_blank()) {
                cleaned.push(RfcLine::default());
            }
            line.starts_page = false;
            pending_page_break = false;
        }
        cleaned.push(line);
    }

    let title = if !title_parts.is_empty() {
        title_parts.join(" ")
    } else {
        super::text_at(root, "title")?
    };

    // Collect internal `#fragment` link targets so referenced headings keep `<a id="..."></a>`.
    let mut linked_fragments = std::collections::HashSet::<String>::new();
    for line in &cleaned {
        if !line.has_link {
            continue;
        }
        let mut rest = line.html.as_str();
        while let Some(pos) = rest.find("](#") {
            let after = &rest[pos + 3..];
            if let Some(end) = after.find(')') {
                let frag = &after[..end];
                if !frag.is_empty() && !frag.contains(char::is_whitespace) {
                    linked_fragments.insert(frag.to_owned());
                }
                rest = &after[end + 1..];
            } else {
                break;
            }
        }
    }

    // Emit Markdown directly without building and re-parsing intermediate HTML.
    let body_estimate = cleaned
        .iter()
        .map(|l| l.html.len() + 2)
        .sum::<usize>()
        .saturating_add(title.len() + 64);
    let mut md = String::with_capacity(body_estimate);
    if !title.trim().is_empty() {
        md.push_str("# ");
        push_collapsed_md(title.trim(), &mut md);
    }
    let body_start = md.len();
    let mut block: Vec<&RfcLine> = Vec::new();
    for line in &cleaned {
        if let Some(level) = line.heading_level {
            emit_block_md(&mut md, &block);
            block.clear();
            let anchor_id = line
                .heading_id
                .as_deref()
                .filter(|id| linked_fragments.contains(*id));
            emit_heading_md(&mut md, level, &line.html, anchor_id);
            continue;
        }
        if line.is_blank() {
            emit_block_md(&mut md, &block);
            block.clear();
            continue;
        }
        block.push(line);
    }
    emit_block_md(&mut md, &block);

    if md[body_start..].trim().is_empty() {
        return None;
    }

    let mut metadata = Map::new();
    if !title.trim().is_empty() {
        metadata.insert("title".into(), Value::String(title));
    }
    if let Some(addr) = address {
        metadata.insert(
            "canonical_url".into(),
            Value::String(addr.as_str().to_owned()),
        );
    }

    Some(Reading {
        markdown: Some(md),
        in_tree: None,
        page: None,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::html::extract_html;

    /// The original allocate-then-trim collapse, kept as the reference.
    fn reference_collapse(html: &str) -> String {
        let mut out = String::new();
        let (mut in_tag, mut prev_space) = (false, false);
        for ch in html.chars() {
            match ch {
                '<' => {
                    in_tag = true;
                    prev_space = false;
                    out.push(ch);
                }
                '>' => {
                    in_tag = false;
                    out.push(ch);
                }
                c if !in_tag && c.is_whitespace() => {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                }
                c => {
                    prev_space = false;
                    out.push(c);
                }
            }
        }
        out.trim().to_owned()
    }

    #[test]
    fn streaming_html_space_collapse_matches_reference() {
        let cases = [
            "",
            "   ",
            "  1.  Introduction  ",
            "a \u{a0}\u{2003} b\u{a0}",
            "x\u{0b}\u{0c}\r\n\ty",
            "<a href=\"#s 1\">  RFC  3261 </a>  and   <a href=\"x\">y</a> ",
            "a > b  >  c",
            "comma-  separated\u{3000}全角  文字",
            "<a href=\"x\n\">",
            "  <b>bold</b>  ",
        ];
        for case in cases {
            let mut out = String::from("prefix ");
            let wrote = push_collapsed_html(case, &mut out);
            let expected = reference_collapse(case);
            assert_eq!(&out["prefix ".len()..], expected, "{case:?}");
            assert_eq!(wrote, !expected.is_empty(), "{case:?}");
        }
    }

    #[test]
    fn prose_gate_counts_pre_words_only_as_far_as_needed() {
        let prose = "word ".repeat(50);
        let rfc = |pre_words: usize| {
            format!(
                r#"<html><body><p>{prose}</p>
<pre><span class="h1">Title</span>
<span class="h2">1. Intro</span> {}</pre>
<pre class="newpage"><span class="h2">2. More</span></pre></body></html>"#,
                "w ".repeat(pre_words)
            )
        };
        // Outside prose (50 words) beats a quarter of the `<pre>` words.
        assert!(!is_rfcmarkup_document(&Html::parse_document(&rfc(100))));
        // `<pre>` words reach four times the outside prose: still an RFC.
        assert!(is_rfcmarkup_document(&Html::parse_document(&rfc(400))));
    }

    #[test]
    fn hidden_descendants_of_a_visible_pre_stay_out() {
        let html = r##"<!doctype html><html><head><title>RFC 9998</title></head><body>
<pre><span class="h1">Visible Title</span>

   Visible lead <span hidden>secret-span</span>text.
   More <span aria-hidden="true">secret-aria</span>prose <script>secret()</script>here.
</pre>
<pre class="newpage"><span class="h2"><a class="selflink" id="section-1" href="#section-1">1</a>. Section</span>

   Body.</pre>
</body></html>"##;
        let doc = extract_html(html, Some("https://www.rfc-editor.org/rfc/rfc9998.html")).unwrap();
        assert!(
            doc.markdown.contains("Visible lead text."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("More prose here."),
            "{}",
            doc.markdown
        );
        for secret in ["secret-span", "secret-aria", "secret()"] {
            assert!(!doc.markdown.contains(secret), "{}", doc.markdown);
        }
    }

    #[test]
    fn converts_rfcmarkup_pre_document_with_headings_links_and_bridged_pages() {
        let html = r##"<!doctype html><html><head><title>RFC 4180</title></head><body>
<pre>Network Working Group                                    Y. Shafranovich
Request for Comments: 4180                                  October 2005


   <span class="h1">Common Format and MIME Type for CSV Files</span>

Abstract

   This RFC documents CSV and registers "text/csv" per <a href="./rfc2048">RFC 2048</a>.

<span class="grey">Shafranovich                 Informational                      [Page 1]</span></pre>
<hr class='noprint'/><!--NewPage--><pre class='newpage'><span id="page-2" ></span>
<span class="grey"><a href="./rfc4180">RFC 4180</a>                CSV Format               October 2005</span>


<span class="h2"><a class="selflink" id="section-1" href="#section-1">1</a>.  Introduction</span>

   This paragraph starts on page two and references
   <a href="./rfc2046#section-4.1.1">Section 4.1.1 of RFC 2046</a> while continuing across

<span class="grey">Shafranovich                 Informational                      [Page 2]</span></pre>
<hr class='noprint'/><!--NewPage--><pre class='newpage'><span id="page-3" ></span>
<span class="grey"><a href="./rfc4180">RFC 4180</a>                CSV Format               October 2005</span>

   the page boundary seamlessly.

   <span class="h3"><a class="selflink" id="section-1.1" href="#section-1.1">1.1</a>.  Grammar</span>

       file = [header CRLF] record *(CRLF record) [CRLF]
       record = field *(COMMA field)
</pre></body></html>"##;

        let doc = extract_html(html, Some("https://www.rfc-editor.org/rfc/rfc4180.html"))
            .expect("convert rfcmarkup");
        assert!(
            doc.markdown
                .contains("# Common Format and MIME Type for CSV Files")
        );
        assert!(doc.markdown.contains("## 1. Introduction"));
        assert!(doc.markdown.contains("### 1.1. Grammar"));
        assert!(
            doc.markdown
                .contains("[RFC 2048](https://www.rfc-editor.org/rfc/rfc2048)")
        );
        assert!(doc.markdown.contains(
            "[Section 4.1.1 of RFC 2046](https://www.rfc-editor.org/rfc/rfc2046#section-4.1.1)"
        ));
        assert!(
            doc.markdown
                .contains("continuing across the page boundary seamlessly.")
        );
        assert!(!doc.markdown.contains("[Page 1]"));
        assert!(!doc.markdown.contains("[Page 2]"));
        assert!(doc.markdown.contains("```\nfile = [header CRLF]"));
    }

    #[test]
    fn ignores_ordinary_html_documents_with_code_blocks() {
        let html = r#"<html><body><h1>Guide</h1><pre class="newpage"><code>fn main() {}</code></pre></body></html>"#;
        let parsed = Html::parse_document(html);
        assert!(!is_rfcmarkup_document(&parsed));
    }

    #[test]
    fn rejects_articles_with_substantial_outside_prose_and_resolves_saved_base_links() {
        let article_with_excerpt = format!(
            r#"<html><body><p>{}</p><pre><span class="h1">Excerpt</span></pre><pre class="newpage"><span class="h2">1. Intro</span></pre><p>{}</p></body></html>"#,
            "This surrounding article explains why RFC excerpts appear inside prose. ".repeat(6),
            "Concluding discussion outside the embedded excerpt continues here. ".repeat(6),
        );
        let parsed = Html::parse_document(&article_with_excerpt);
        assert!(!is_rfcmarkup_document(&parsed));

        // Saved RFC document with `<base href>` resolves relative links without an explicit URL.
        let saved = r##"<!doctype html><html><head><title>RFC 4180</title><base href="https://www.rfc-editor.org/rfc/rfc4180.html"></head><body>
<pre><span class="h1">CSV Format</span>
<script>alert("hidden")</script><span style="display:none">invisible</span>
   See <a href="./rfc2048">RFC 2048</a> and <a href="#section-1">Section 1</a>.
</pre><pre class="newpage"><span class="h2"><a class="selflink" id="section-1" href="#section-1">1</a>. Intro</span>
   Body paragraph.</pre></body></html>"##;
        let doc = extract_html(saved, None).expect("convert saved rfcmarkup");
        assert!(
            doc.markdown
                .contains("[RFC 2048](https://www.rfc-editor.org/rfc/rfc2048)")
        );
        assert!(doc.markdown.contains("[Section 1](#section-1)"));
        assert!(!doc.markdown.contains("alert("));
        assert!(!doc.markdown.contains("invisible"));
    }

    #[test]
    fn ignores_hidden_rfc_recognition_markers_and_hidden_pre_sections() {
        // Hidden `<pre class="newpage">` and heading spans must not trigger rfcmarkup recognition.
        let hidden_only = r#"<!doctype html><html><head><title>Not RFC</title></head><body>
            <div hidden>
              <pre><span class="h1">Hidden Title</span></pre>
              <pre class="newpage"><span class="h2">1. Hidden Section</span></pre>
            </div>
            <p>Ordinary visible text.</p>
        </body></html>"#;
        let parsed = Html::parse_document(hidden_only);
        assert!(!is_rfcmarkup_document(&parsed));

        // Hidden `<pre>` blocks inside a real rfcmarkup document must be excluded from extraction.
        let with_hidden_sections = r##"<!doctype html><html><head><title>RFC 9999</title></head><body>
<pre><span class="h1">Visible RFC Title</span>

   Visible abstract text.
</pre>
<div style="display: none"><pre class="newpage"><span class="h2">99. Secret Section</span>
   Secret display-none content.</pre></div>
<pre hidden>   Secret hidden-attr content.</pre>
<section aria-hidden="true"><pre class="newpage">   Secret aria-hidden content.</pre></section>
<pre class="newpage"><span class="h2"><a class="selflink" id="section-1" href="#section-1">1</a>. Visible Section</span>

   Visible body paragraph.</pre>
</body></html>"##;
        let doc = extract_html(
            with_hidden_sections,
            Some("https://www.rfc-editor.org/rfc/rfc9999.html"),
        )
        .expect("convert rfcmarkup with hidden sections");
        assert!(
            doc.markdown.contains("# Visible RFC Title"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("## 1. Visible Section"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Visible body paragraph."),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Secret Section"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("Secret display-none"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Secret hidden-attr"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Secret aria-hidden"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn converts_datatracker_heading_elements_inside_pre() {
        // `datatracker.ietf.org/doc/html/rfcNNNN`: headings are real `<h1>`..`<h6>`
        // elements inside the `<pre>`, around page chrome outside it.
        let html = r##"<!doctype html><html><head><title>RFC 2045 - MIME Part One</title></head><body>
<nav class="navbar"><a href="/">Datatracker</a></nav>
<div class="rfcmarkup"><pre>Network Working Group                                          N. Freed
Request for Comments: 2045                                     Innosoft

                 <h1>Multipurpose Internet Mail Extensions</h1>
                            <h1>(MIME) Part One:</h1>

<h2><a class="selflink" id="section-1" href="#section-1">1</a>.  Introduction</h2>

   This document references <a href="/doc/html/rfc822">RFC 822</a> and continues

<span class="grey">Freed &amp; Borenstein          Standards Track                     [Page 1]</span></pre>
<pre class="newpage"><hr class="noprint" id="page-2"><span class="grey"><a href="/doc/html/rfc2045">RFC 2045</a>                Internet Message Bodies            November 1996</span>

   across the page boundary.

<h3><a class="selflink" id="section-1.1" href="#section-1.1">1.1</a>.  Motivation</h3>

   Motivation text.
<h3 style="display:none">Hidden Heading</h3>
<span class="grey">Freed &amp; Borenstein          Standards Track                     [Page 2]</span></pre></div>
<div class="d-print-none">Sidebar</div>
</body></html>"##;
        let parsed = Html::parse_document(html);
        assert!(is_rfcmarkup_document(&parsed));
        let doc = extract_html(html, Some("https://datatracker.ietf.org/doc/html/rfc2045"))
            .expect("convert datatracker rfc");
        let md = &doc.markdown;
        assert!(
            md.starts_with("# Multipurpose Internet Mail Extensions (MIME) Part One:"),
            "{md}"
        );
        assert!(md.contains("\n## 1. Introduction\n"), "{md}");
        assert!(md.contains("\n### 1.1. Motivation\n"), "{md}");
        assert!(
            md.contains("[RFC 822](https://datatracker.ietf.org/doc/html/rfc822) and continues across the page boundary."),
            "{md}"
        );
        assert!(md.contains("Motivation text."), "{md}");
        assert!(!md.contains("[Page"), "{md}");
        assert!(!md.contains("November 1996"), "{md}");
        assert!(!md.contains("Hidden Heading"), "{md}");
        assert!(!md.contains("```"), "{md}");

        // RFC 791 has only `<h3>`s: its running `[Page N]` footers mark it. Its
        // even pages carry unmarked (not grey) running headers and footers.
        let deep_only = r##"<html><head><title>RFC 791 - Internet Protocol</title></head><body><div class="rfcmarkup"><pre>
  Intro text of an old RFC.

<span class="grey">                                                                [Page 1]</span></pre>
<pre class="newpage"><hr class="noprint" id="page-2"><span class="grey">                                   September 1981</span>
Internet Protocol
Introduction


<h3><a class="selflink" id="section-1.1" href="#section-1.1">1.1</a>.  Motivation</h3>

  The Internet Protocol is designed for use in interconnected systems
  of networks and continues on

[Page 2]</pre>
<pre class="newpage"><hr class="noprint" id="page-3">
September 1981
                                                       Internet Protocol
                                                            Introduction


  the next page without a break.

<span class="grey">                                                                [Page 3]</span></pre></div></body></html>"##;
        let parsed = Html::parse_document(deep_only);
        assert!(is_rfcmarkup_document(&parsed));
        let doc = extract_html(
            deep_only,
            Some("https://datatracker.ietf.org/doc/html/rfc791"),
        )
        .expect("convert rfc 791");
        let md = &doc.markdown;
        assert!(md.contains("### 1.1. Motivation"), "{md}");
        assert!(
            md.contains("systems of networks and continues on the next page without a break."),
            "{md}"
        );
        assert!(!md.contains("[Page"), "{md}");
        assert!(!md.contains("September 1981"), "{md}");
        assert!(!md.contains("Introduction"), "{md}");
    }

    #[test]
    fn rfc_headings_keep_external_links_and_grey_openers_preserve_prose() {
        let html = r##"<!DOCTYPE html><html><head><title>RFC 2046</title></head><body><div class="content">
<pre>
<span class="h1">Multipurpose Internet Mail Extensions</span>

<span class="h4"><a class="selflink" id="section-5.2.1" href="#section-5.2.1">5.2.1</a>.  <a href="./rfc822">RFC822</a> Subtype</span>

   Opening paragraph of section 5.2.1.

<span class="grey">Freed &amp; Borenstein          Standards Track                     [Page 1]</span></pre>
<pre class="newpage"><hr class="noprint" id="page-2"><span class="grey">RFC 2046                   Media Types                     November 1996</span>
   Ordinary prose immediately after a grey page opener must survive.

<span class="grey">Freed &amp; Borenstein          Standards Track                     [Page 2]</span></pre></div></body></html>"##;
        let doc = extract_html(html, Some("https://datatracker.ietf.org/doc/html/rfc2046"))
            .expect("convert rfc 2046");
        let md = &doc.markdown;
        assert!(
            md.contains("[RFC822](https://datatracker.ietf.org/doc/html/rfc822)"),
            "external link inside RFC heading must be preserved:\n{md}"
        );
        assert!(
            md.contains("Ordinary prose immediately after a grey page opener must survive."),
            "ordinary prose after a grey page opener must survive:\n{md}"
        );
        assert!(!md.contains("[Page"), "{md}");
    }

    #[test]
    fn rfc_direct_markdown_escapes_prose_markers_and_keeps_bullets_and_snake_case() {
        let html = r##"<!DOCTYPE html><html><head><title>RFC 9999</title></head><body><div class="content">
<pre>
<span class="h1">Escaping Test</span>

<span class="h2"><a class="selflink" id="section-1" href="#section-1">1</a>.  Requirements</span>

   Implementations *MUST* check _every_ max_len in [Section 3.2] per <a href="./rfc2119">RFC 2119</a>.

   *  First bullet item with *emphasis*.

   *  Second bullet item.

<span class="grey">Author                       Standards Track                     [Page 1]</span></pre>
<pre class="newpage"><hr class="noprint" id="page-2"><span class="grey">RFC 9999                     Escaping Test                     May 2026</span>
   Second page prose keeps normal text readable.

<span class="grey">Author                       Standards Track                     [Page 2]</span></pre></div></body></html>"##;
        let doc = extract_html(html, Some("https://datatracker.ietf.org/doc/html/rfc9999"))
            .expect("convert rfc 9999");
        let md = &doc.markdown;
        assert!(md.contains(r"\*MUST\*"), "{md}");
        assert!(md.contains(r"\_every\_"), "{md}");
        assert!(md.contains("max_len"), "{md}");
        assert!(md.contains(r"\[Section 3.2\]"), "{md}");
        assert!(
            md.contains("[RFC 2119](https://datatracker.ietf.org/doc/html/rfc2119)"),
            "{md}"
        );
        assert!(
            md.contains(r"- First bullet item with \*emphasis\*."),
            "{md}"
        );
        assert!(md.contains("- Second bullet item."), "{md}");
    }
}
