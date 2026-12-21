//! Relationships and attributes that plain Markdown cannot express. Rebuild a small
//! vocabulary of static HTML, never copy an element's outer HTML. If a cell
//! needs the normal media, math, note or block readers, defer the whole
//! table to them rather than lose the cell.
use super::{
    Attribute, ElementRef, Footnotes, Out, Url, article, element_key, escaped, safe_url,
    saved_page_link, table_cells, table_span,
};

pub(super) const BLOCK: &str = "markitai-structure";
pub(super) const INLINE: &str = "markitai-inline-structure";
const MAX_BYTES: usize = 1024 * 1024;

/// Keep the human wording next to its machine-readable counterpart. This
/// function can only construct two elements with one literal attribute each.
pub(super) fn annotated(tag: &str, value: Option<&str>, body: &str) -> Option<String> {
    let value = value?.trim();
    if value.is_empty()
        || body.trim().is_empty()
        || body.contains('\n')
        || value == body
        || value.len() > 1024
        || value.chars().any(char::is_control)
    {
        return None;
    }
    let attribute = match tag {
        "abbr" => "title",
        "time"
            if value.len() <= 64
                && value.bytes().any(|b| b.is_ascii_digit())
                && value
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b"-+.: TZPWDHMSY".contains(&b)) =>
        {
            "datetime"
        }
        _ => return None,
    };
    let mut attr = String::new();
    escaped(value, &mut attr);
    // A pipe in a title would split a Markdown table cell.
    let attr = attr.replace('|', "&#124;");
    Some(format!("<{tag} {attribute}=\"{attr}\">{body}</{tag}>"))
}

fn destination(raw: &str, base: Option<&Url>, notes: &Footnotes<'_>) -> Option<String> {
    if base.is_none() {
        saved_page_link(raw, notes.link_base.as_ref())
    } else {
        safe_url(raw, base)
    }
}

/// The cite URL identifies the source, even when a figure caption also
/// gives the speaker's name. Emit it as the last paragraph of the quote.
pub(super) fn quote_source(raw: &str, base: Option<&Url>, notes: &Footnotes<'_>, output: &mut Out) {
    let Some(url) = destination(raw, base, notes) else {
        return;
    };
    // Citations must resolve to a public web scheme with no credentials.
    let Ok(link) = Url::parse(&url) else {
        return;
    };
    if !matches!(link.scheme(), "http" | "https")
        || !link.username().is_empty()
        || link.password().is_some()
        || link.host().is_none()
    {
        return;
    }
    output.start("p");
    output.text("— ");
    output.start("a");
    output.attribute("href", &url);
    output.text(&url);
    output.end("a");
    output.end("p");
}

/// `data-markup` is never imported from the input attribute list.
fn emit(output: &mut Out, html: &str) {
    output.start(BLOCK);
    output.attribute("data-markup", html);
    output.end(BLOCK);
}

struct Writer<'a, 'd> {
    base: Option<&'a Url>,
    notes: &'a Footnotes<'d>,
    html: String,
}
impl Writer<'_, '_> {
    // No blank line may terminate the CommonMark HTML block early.
    fn text(&mut self, s: &str) -> Option<()> {
        if s.len() > MAX_BYTES.saturating_sub(self.html.len()) {
            return None;
        }
        if s.contains(['\n', '\r']) {
            escaped(&s.replace(['\n', '\r'], " "), &mut self.html);
        } else {
            escaped(s, &mut self.html);
        }
        (self.html.len() <= MAX_BYTES).then_some(())
    }

    fn omitted(&self, element: ElementRef<'_>) -> bool {
        let facts = self.notes.facts;
        facts.hidden(element)
            || self.notes.left_out(element)
            || self.notes.removed.contains(&element_key(element))
            || (self.notes.prune_chrome && article::excluded(facts, element))
    }

    /// The text, emphasis and links inside a data cell or label.
    fn inline(&mut self, parent: ElementRef<'_>, depth: usize) -> Option<()> {
        if depth > 24 || self.html.len() > MAX_BYTES {
            return None;
        }
        for node in parent.children() {
            if let scraper::Node::Text(t) = node.value() {
                self.text(t)?;
                continue;
            }
            let Some(e) = ElementRef::wrap(node) else {
                continue;
            };
            if self.omitted(e) || header_padding(e) {
                continue;
            }
            let v = e.value();
            if self.notes.references.contains_key(&element_key(e))
                || v.attribute("data-latex").is_some()
            {
                return None;
            }
            let tag = match v.name() {
                "br" => {
                    self.html.push_str("<br>");
                    continue;
                }
                "script" | "style" | "template" | "button" | "input" | "noscript" => continue,
                "abbr" | "time" => {
                    let start = self.html.len();
                    self.inline(e, depth + 1)?;
                    let name = if v.name() == "abbr" {
                        "title"
                    } else {
                        "datetime"
                    };
                    if let Some(markup) =
                        annotated(v.name(), v.attribute(name), &self.html[start..])
                    {
                        self.html.truncate(start);
                        self.html.push_str(&markup);
                    }
                    continue;
                }
                "div" if parent.value().name() == "caption" => "div",
                "span" | "small" | "wbr" => {
                    self.inline(e, depth + 1)?;
                    continue;
                }
                "a" => {
                    let url = v
                        .attribute("href")
                        .and_then(|raw| destination(raw, self.base, self.notes));
                    if let Some(url) = url {
                        self.html.push_str("<a href=\"");
                        self.text(&url)?;
                        self.html.push_str("\">");
                        self.inline(e, depth + 1)?;
                        self.html.push_str("</a>");
                    } else {
                        self.inline(e, depth + 1)?;
                    }
                    continue;
                }
                name @ ("em" | "i" | "strong" | "b" | "s" | "u" | "del" | "ins" | "sub" | "sup"
                | "var" | "kbd" | "code" | "mark" | "cite" | "p") => name,
                _ => return None,
            };
            self.html.push('<');
            self.html.push_str(tag);
            self.html.push('>');
            self.inline(e, depth + 1)?;
            self.html.push_str("</");
            self.html.push_str(tag);
            self.html.push('>');
        }
        (self.html.len() <= MAX_BYTES).then_some(())
    }

    fn row(&mut self, row: ElementRef<'_>) -> Option<()> {
        if self.omitted(row) {
            return Some(());
        }
        self.html.push_str("<tr>");
        let mut columns = 0;
        for cell in table_cells(row) {
            let name = cell.value().name();
            columns += table_span(cell, "colspan");
            if columns > 256 {
                return None;
            }
            self.html.push('<');
            self.html.push_str(name);
            for attr in ["rowspan", "colspan"] {
                let span = table_span(cell, attr);
                if span > 1 {
                    self.html.push_str(&format!(" {attr}=\"{span}\""));
                }
            }
            if name == "th"
                && let Some(scope @ ("col" | "row" | "rowgroup" | "colgroup")) =
                    cell.value().attribute("scope")
            {
                self.html.push_str(&format!(" scope=\"{scope}\""));
            }
            self.html.push('>');
            if !self.omitted(cell) {
                self.inline(cell, 0)?;
            }
            self.html.push_str("</");
            self.html.push_str(name);
            self.html.push('>');
        }
        self.html.push_str("</tr>");
        (self.html.len() <= MAX_BYTES).then_some(())
    }
}

/// Where a header identifies several rows or columns, blank padding loses
/// its scope. Plain tables, layout tables and full-width banner cells keep
/// their existing Markdown rendering.
pub(super) fn grouped_table(
    table: ElementRef<'_>,
    rows: &[(ElementRef<'_>, bool)],
    base: Option<&Url>,
    notes: &Footnotes<'_>,
    output: &mut Out,
) -> Option<()> {
    if rows.len() < 2
        || !rows.iter().any(|(row, head)| {
            table_cells(*row).any(|c| {
                (*head || c.value().name() == "th")
                    && (table_span(c, "rowspan") > 1
                        || table_span(c, "colspan") > 1 && table_cells(*row).nth(1).is_some())
            })
        })
    {
        return None;
    }
    let mut writer = Writer {
        base,
        notes,
        html: String::from("<table>"),
    };
    for block in table.child_elements() {
        if writer.omitted(block) {
            continue;
        }
        match block.value().name() {
            "tr" => writer.row(block)?,
            "caption" => {
                writer.html.push_str("<caption>");
                writer.inline(block, 0)?;
                writer.html.push_str("</caption>");
            }
            tag @ ("thead" | "tbody" | "tfoot") => {
                writer.html.push('<');
                writer.html.push_str(tag);
                writer.html.push('>');
                for row in block.child_elements().filter(|e| e.value().name() == "tr") {
                    writer.row(row)?;
                }
                writer.html.push_str("</");
                writer.html.push_str(tag);
                writer.html.push('>');
            }
            "colgroup" | "col" => {}
            _ => return None,
        }
    }
    writer.html.push_str("</table>");
    emit(output, &writer.html);
    Some(())
}

/// Adjacent terms (synonyms) or definitions are ambiguous if rendered
/// as unrelated paragraphs. Keep simple one-to-one lists in Markdown.
pub(super) fn definitions(
    dl: ElementRef<'_>,
    base: Option<&Url>,
    notes: &Footnotes<'_>,
    output: &mut Out,
) -> Option<()> {
    let mut previous = "";
    let mut complex = false;
    for node in dl.children() {
        if matches!(node.value(),scraper::Node::Text(t) if !t.trim().is_empty()) {
            return None;
        }
        let Some(e) = ElementRef::wrap(node) else {
            continue;
        };
        let tag = e.value().name();
        if !matches!(tag, "dt" | "dd") || previous.is_empty() && tag == "dd" {
            return None;
        }
        complex |= previous == tag;
        previous = tag;
    }
    if !complex || previous != "dd" {
        return None;
    }
    let mut writer = Writer {
        base,
        notes,
        html: String::from("<dl>"),
    };
    for e in dl.child_elements() {
        if writer.omitted(e) {
            return None;
        }
        let tag = e.value().name();
        writer.html.push('<');
        writer.html.push_str(tag);
        writer.html.push('>');
        writer.inline(e, 0)?;
        writer.html.push_str("</");
        writer.html.push_str(tag);
        writer.html.push('>');
    }
    writer.html.push_str("</dl>");
    emit(output, &writer.html);
    Some(())
}

/// Old data tables use an otherwise empty transparent GIF and a line
/// break to pad column headings. Require the whole prefix and a separate
/// text label. A lazy image or a labelled figure still belongs to the page.
pub(super) fn header_padding(e: ElementRef<'_>) -> bool {
    if !matches!(e.value().name(), "img" | "br") {
        return false;
    }
    let Some(th) = e
        .parent()
        .and_then(ElementRef::wrap)
        .filter(|p| p.value().name() == "th")
    else {
        return false;
    };
    let mut children = th
        .children()
        .take(8)
        .filter(|node| !matches!(node.value(), scraper::Node::Text(t) if t.trim().is_empty()));
    let Some(img) = children
        .next()
        .and_then(ElementRef::wrap)
        .filter(|n| n.value().name() == "img")
    else {
        return false;
    };
    let Some(br) = children
        .next()
        .and_then(ElementRef::wrap)
        .filter(|n| n.value().name() == "br")
    else {
        return false;
    };
    if e != img && e != br {
        return false;
    }
    let v = img.value();
    matches!(v.attribute("alt"), Some("" | "blank space" | "spacer"))
        && ["title", "srcset", "width", "height", "style", "aria-label"]
            .iter()
            .all(|key| v.attribute(key).is_none())
        && v.attribute("src").is_some_and(|src| {
            matches!(
                src.rsplit('/').next(),
                Some("space.gif" | "spacer.gif" | "blank.gif")
            ) && super::srcset::image(v) == Some(src)
        })
        && th.text().any(|s| s.chars().any(char::is_alphanumeric))
}

/// Older pages put an empty named target just before a table or list.
/// Avoid introducing a block in the middle of a link, a heading or a cell.
pub(super) fn legacy_target(e: ElementRef<'_>) -> Option<&str> {
    let v = e.value();
    if v.name() != "a" || v.attribute("href").is_some() {
        return None;
    }
    let id = v.attribute("id").or_else(|| v.attribute("name"))?;
    (e.children().next().is_none()
        && matches!(
            e.parent().and_then(ElementRef::wrap)?.value().name(),
            "main" | "article" | "body" | "div" | "section"
        )
        && e.next_siblings()
            .take(8)
            .take_while(
                |node| !matches!(node.value(),scraper::Node::Text(t) if !t.trim().is_empty()),
            )
            .find_map(ElementRef::wrap)
            .is_some_and(|n| {
                matches!(n.value().name(), "table" | "ol" | "ul")
                    || article::heading(n)
                    || n.value().name() == "div"
                        && n.child_elements()
                            .next()
                            .is_some_and(|c| c.value().name() == "table")
            })
        && !e.ancestors().filter_map(ElementRef::wrap).any(|a| {
            matches!(
                a.value().name(),
                "table" | "blockquote" | "li" | "dl" | "pre" | "a"
            )
        }))
    .then_some(id)
}

/// Only explicitly linked custom targets need an HTML anchor.
/// Keep the narrow syntax even when the Markdown is rendered as raw HTML.
pub(super) fn fragment(href: &str) -> Option<&str> {
    let id = href.trim().strip_prefix('#')?;
    (id.len() <= 128
        && id.as_bytes().first()?.is_ascii_alphabetic()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')))
    .then_some(id)
}
pub(super) fn anchor(id: &str, output: &mut Out) {
    let mut html = String::from("<a id=\"");
    escaped(id, &mut html);
    html.push_str("\"></a>");
    emit(output, &html);
}

pub(super) fn inline_anchor(id: &str, output: &mut Out) {
    let mut html = String::from("<a id=\"");
    escaped(id, &mut html);
    html.push_str("\"></a>");
    output.start(INLINE);
    output.attribute("data-markup", &html);
    output.end(INLINE);
}
