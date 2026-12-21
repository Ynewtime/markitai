//! Preformatted IETF `rfcmarkup` HTML documents (`<pre>` + `<pre class="newpage">`
//! with `<span class="h1..h6">` headings, `<span class="grey">` running page
//! headers/footers, and inline `<a href>` references).
//!
//! Detected strictly from DOM structure so saved copies, mirrors, and loopback
//! fixtures all recover real headings, hyperlinks, prose reflow, and code blocks
//! instead of collapsing the entire RFC into opaque fenced code blocks.

use super::{Article, Attribute, escaped, first};
use scraper::{ElementRef, Html, Node};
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

/// Structural check: a document whose body is `<pre>` + `<pre class="newpage">`
/// containing `rfcmarkup` `<span class="h1..h6">` headings, no normal
/// `<h1>`/`<h2>` article headings outside `<pre>`, and no substantial visible
/// article prose outside `<pre>`.
pub(super) fn is_rfcmarkup_document(document: &Html) -> bool {
    let root = document.root_element();
    if !root
        .select(&super::super::selector("pre.newpage"))
        .any(is_visible_in_tree)
    {
        return false;
    }
    // Normal HTML articles with visible `<h1>`/`<h2>` outside `<pre>` are not rfcmarkup.
    for el in root.select(&super::super::selector("h1, h2")) {
        if !is_visible_in_tree(el) {
            continue;
        }
        if !el
            .ancestors()
            .filter_map(ElementRef::wrap)
            .any(|a| a.value().name() == "pre")
        {
            return false;
        }
    }
    let mut heading_spans = 0usize;
    let mut has_top_heading = false;
    for span in root.select(&super::super::selector(
        "pre span.h1, pre span.h2, pre span.h3, pre span.h4, pre span.h5, pre span.h6",
    )) {
        if !is_visible_in_tree(span) {
            continue;
        }
        heading_spans += 1;
        if span.value().class_names().any(|c| matches!(c, "h1" | "h2")) {
            has_top_heading = true;
        }
        if heading_spans >= 2 && has_top_heading {
            break;
        }
    }
    if heading_spans < 2 || !has_top_heading {
        return false;
    }
    // Reject ordinary articles that embed an RFC excerpt alongside substantial
    // visible body prose outside `<pre>`.
    if let Some(body) = first(root, "body") {
        let mut pre_words = 0usize;
        let mut outside_words = 0usize;
        let mut stack: Vec<(ElementRef<'_>, bool)> = vec![(body, false)];
        while let Some((el, in_pre)) = stack.pop() {
            if is_non_content_or_hidden(el) {
                continue;
            }
            let tag = el.value().name();
            if !in_pre && (matches!(tag, "nav" | "header" | "footer") || has_class(el, "noprint")) {
                continue;
            }
            let now_in_pre = in_pre || tag == "pre";
            for child in el.children() {
                match child.value() {
                    Node::Text(text) => {
                        let words = super::super::count_words(text);
                        if now_in_pre {
                            pre_words += words;
                        } else {
                            outside_words += words;
                        }
                    }
                    Node::Element(_) => {
                        if let Some(child_el) = ElementRef::wrap(child) {
                            stack.push((child_el, now_in_pre));
                        }
                    }
                    _ => {}
                }
            }
        }
        if outside_words >= 40 && outside_words.saturating_mul(4) > pre_words {
            return false;
        }
    }
    true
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
    fn is_blank(&self) -> bool {
        self.raw.trim().is_empty()
    }

    fn is_running_chrome(&self) -> bool {
        self.saw_grey && !self.saw_non_grey && !self.is_blank()
    }

    fn indent(&self) -> usize {
        self.raw.bytes().take_while(|&b| b == b' ').count()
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
        let before = line.html.len();
        line.raw.push_str(seg);
        escaped(seg, &mut line.html);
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
                        let is_selflink =
                            has_class(el, "selflink") || state.heading_level.is_some();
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
                            // Escape `href` once and cap multi-line href repetition
                            // so adversarial huge href + newline inputs cannot amplify.
                            let mut escaped_href = String::with_capacity(href.len());
                            escaped(&href, &mut escaped_href);
                            let nonempty_segments = raw_link_text
                                .split('\n')
                                .filter(|seg| !seg.strip_suffix('\r').unwrap_or(seg).is_empty())
                                .count();
                            let wrap_as_links = nonempty_segments <= MAX_ANCHOR_WRAP_LINES
                                && escaped_href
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
                                if wrap_as_links || idx == 0 {
                                    line.html.push_str("<a href=\"");
                                    line.html.push_str(&escaped_href);
                                    line.html.push_str("\">");
                                    escaped(seg, &mut line.html);
                                    line.html.push_str("</a>");
                                } else {
                                    escaped(seg, &mut line.html);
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
                    _ => walk_pre_children(el, lines, state, base, budget),
                }
            }
            _ => {}
        }
    }
}

fn collapse_internal_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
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
    for marker in ["o  ", "*  ", "-  ", "•  ", "o ", "* ", "- ", "• "] {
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
    let non_empty: Vec<&RfcLine> = block.iter().copied().filter(|l| !l.is_blank()).collect();
    if non_empty.is_empty() {
        return false;
    }
    // ASCII diagrams / tables / borders.
    let diagram_lines = non_empty
        .iter()
        .filter(|l| {
            let t = l.raw.trim();
            t.contains("+---")
                || t.contains("---+")
                || t.contains("+===")
                || (t.starts_with('|') && t.ends_with('|'))
                || t.chars().filter(|&c| c == '|').count() >= 2
        })
        .count();
    if diagram_lines >= 2 {
        return true;
    }
    // Indented code / JSON / ABNF / grammar examples (indent >= 6 or ABNF `rule = ...`).
    let min_indent = non_empty.iter().map(|l| l.indent()).min().unwrap_or(0);
    if min_indent >= 6 {
        return true;
    }
    let abnf_or_code = non_empty
        .iter()
        .filter(|l| {
            let t = l.raw.trim();
            (t.contains(" = ") && !t.ends_with('.'))
                || t.starts_with(['{', '}', '[', ']'])
                || t.contains("CRLF")
                || t.contains("HEXDIG")
                || t.contains("DQUOTE")
        })
        .count();
    abnf_or_code >= 2 && abnf_or_code * 2 >= non_empty.len()
}

fn looks_like_header_metadata_block(block: &[&RfcLine]) -> bool {
    let non_empty: Vec<&RfcLine> = block.iter().copied().filter(|l| !l.is_blank()).collect();
    !non_empty.is_empty()
        && non_empty.iter().any(|l| {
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
    if prev.indent() != 3 || next.indent() != 3 {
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

fn emit_heading(out: &mut String, level: u8, id: Option<&str>, html: &str) {
    let lvl = level.clamp(2, 6);
    out.push_str("<h");
    out.push((b'0' + lvl) as char);
    if let Some(id) = id {
        out.push_str(" id=\"");
        escaped(id, out);
        out.push('"');
    }
    out.push('>');
    // Collapse multiple spaces (e.g. `1.  Introduction` -> `1. Introduction`) while preserving HTML tags.
    let collapsed = collapse_html_spaces(html.trim());
    out.push_str(&collapsed);
    out.push_str("</h");
    out.push((b'0' + lvl) as char);
    out.push('>');
}

fn collapse_html_spaces(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut prev_space = false;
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

fn emit_block(out: &mut String, block: &[&RfcLine]) {
    if block.is_empty() {
        return;
    }
    if block.len() == 1 && is_unnumbered_section_heading(block[0]) {
        emit_heading(out, 2, None, &block[0].html);
        return;
    }
    if looks_like_header_metadata_block(block) {
        out.push_str("<p>");
        for (i, line) in block.iter().enumerate() {
            if i > 0 {
                out.push_str("<br>");
            }
            out.push_str(&collapse_html_spaces(&line.html));
        }
        out.push_str("</p>");
        return;
    }
    if block.iter().any(|l| is_toc_line(l)) {
        out.push_str("<p>");
        for (i, line) in block.iter().enumerate() {
            if i > 0 {
                out.push_str("<br>");
            }
            out.push_str(&collapse_html_spaces(&line.html));
        }
        out.push_str("</p>");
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
            out.push_str("<p>");
            out.push_str(&collapse_html_spaces(&lead.join(" ")));
            out.push_str("</p>");
        }
        if !items.is_empty() {
            out.push_str("<ul>");
            for item in items {
                out.push_str("<li>");
                out.push_str(&collapse_html_spaces(&item));
                out.push_str("</li>");
            }
            out.push_str("</ul>");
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
        out.push_str("<pre><code>");
        for (i, line) in block.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let slice = if line.raw.len() >= min_indent {
                &line.raw[min_indent..]
            } else {
                line.raw.trim_start()
            };
            escaped(slice.trim_end(), out);
        }
        out.push_str("</code></pre>");
        return;
    }
    // Standard prose paragraph (join soft line wraps; preserve hyphenated line breaks cleanly).
    out.push_str("<p>");
    let mut joined = String::new();
    for line in block {
        let piece = collapse_html_spaces(&line.html);
        if piece.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            if joined.ends_with('-') && !joined.ends_with(" -") && !joined.ends_with("--") {
                // Keep RFC hyphenated terms like `comma-` + `separated` without introducing a space.
            } else {
                joined.push(' ');
            }
        }
        joined.push_str(&piece);
    }
    out.push_str(&joined);
    out.push_str("</p>");
}

pub(super) fn read(document: &Html, address: Option<&Url>) -> Option<Article> {
    if !is_rfcmarkup_document(document) {
        return None;
    }
    let root = document.root_element();
    let mut all_lines: Vec<RfcLine> = Vec::new();
    let mut budget = WalkBudget::new();
    for pre in root.select(&super::super::selector("pre")) {
        if budget.exceeded {
            return None;
        }
        if !is_visible_in_tree(pre) {
            continue;
        }
        // Ignore nested `<pre>` if any ever appeared.
        if pre
            .ancestors()
            .skip(1)
            .filter_map(ElementRef::wrap)
            .any(|a| a.value().name() == "pre")
        {
            continue;
        }
        let is_newpage = has_class(pre, "newpage");
        let start_idx = all_lines.len();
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
    for mut line in all_lines {
        if line.starts_page {
            pending_page_break = true;
        }
        if line.is_running_chrome() {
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

    let mut body = String::with_capacity(cleaned.len().saturating_mul(64).min(256 * 1024));
    let mut block: Vec<&RfcLine> = Vec::new();
    for line in &cleaned {
        if let Some(level) = line.heading_level {
            emit_block(&mut body, &block);
            block.clear();
            emit_heading(&mut body, level, line.heading_id.as_deref(), &line.html);
            continue;
        }
        if line.is_blank() {
            emit_block(&mut body, &block);
            block.clear();
            continue;
        }
        block.push(line);
    }
    emit_block(&mut body, &block);

    if body.trim().is_empty() {
        return None;
    }

    Some(Article {
        reader: "rfcmarkup",
        title,
        canonical: address.map(|u| u.as_str().to_owned()),
        body,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::html::extract_html;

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
}
