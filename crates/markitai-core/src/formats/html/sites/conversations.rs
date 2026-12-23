//! AI conversation share and saved pages: ChatGPT, Claude, Gemini, and Grok.
//!
//! Adapted from Obsidian's MIT-licensed Defuddle conversation extractors and
//! extended for hybrid conversation + research-report/canvas/artifact layouts:
//! - Extracts chronological user and assistant turns, stripping screen-reader
//!   prefixes, action buttons, and workflow widgets.
//! - Preserves user prompts in fenced code blocks (`markdown` or `text`) with
//!   `<pre>` indentation, list markers, and attachments intact.
//! - Extracts standalone research reports, Canvas documents, and Artifacts
//!   into normalized `##` sections while demoting conversation headings so the
//!   document title stays the sole `H1`.

use super::super::Attribute;
use super::{
    Article, Dialect, clean_children, escaped, first, has_class, meta_content, substantial,
    text_at, text_of,
};
use scraper::{ElementRef, Html};
use serde_json::{Map, Value};
use std::collections::HashSet;
use url::Url;

struct Message {
    author: String,
    is_user: bool,
    plain: String,
    content_html: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PanelKind {
    ResearchReport,
    Canvas,
    Artifact,
}

struct SidePanel {
    kind: PanelKind,
    title: Option<String>,
    content_html: String,
}

struct SourceLink {
    href: String,
    label: String,
}

#[derive(Clone, Copy)]
enum DocLang {
    Zh,
    Ja,
    En,
}

fn detect_doc_lang(sample: &str) -> DocLang {
    let mut han = 0usize;
    let mut kana = 0usize;
    let mut non_space = 0usize;
    for ch in sample.chars().take(4000) {
        if !ch.is_whitespace() {
            non_space += 1;
        }
        match ch as u32 {
            0x3040..=0x30FF | 0x31F0..=0x31FF => kana += 1,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => han += 1,
            _ => {}
        }
    }
    if non_space == 0 {
        return DocLang::En;
    }
    // Require both a small floor and a meaningful CJK ratio so a few stray
    // CJK characters inside a long English conversation stay English.
    if kana >= 6 && (kana + han) * 10 >= non_space {
        DocLang::Ja
    } else if han >= 8 && han * 5 >= non_space {
        DocLang::Zh
    } else {
        DocLang::En
    }
}

fn conversation_section_heading(lang: DocLang) -> &'static str {
    match lang {
        DocLang::Zh => "对话记录",
        DocLang::Ja => "会話記録",
        DocLang::En => "Conversation",
    }
}

fn panel_badge_label(lang: DocLang, kind: PanelKind) -> &'static str {
    match (lang, kind) {
        (DocLang::Zh, PanelKind::ResearchReport) => "调研报告",
        (DocLang::Zh, PanelKind::Canvas) => "Canvas 文档",
        (DocLang::Zh, PanelKind::Artifact) => "文档制品",
        (DocLang::Ja, PanelKind::ResearchReport) => "リサーチレポート",
        (DocLang::Ja, PanelKind::Canvas) => "Canvas",
        (DocLang::Ja, PanelKind::Artifact) => "アーティファクト",
        (DocLang::En, PanelKind::ResearchReport) => "Research Report",
        (DocLang::En, PanelKind::Canvas) => "Canvas",
        (DocLang::En, PanelKind::Artifact) => "Artifact",
    }
}

/// Shift HTML heading tags (`<h1>`..`<h6>`) while ignoring anything inside `<pre>` or `<code>`.
/// When `align_exact` is true, shifts the minimum heading level present directly to
/// `target_min`; when false, only demotes if the minimum heading level is shallower
/// than `target_min`.
fn shift_html_headings(html: &str, target_min: u8, align_exact: bool) -> String {
    let min_level = find_min_heading_level(html);
    let Some(min_level) = min_level else {
        return html.to_owned();
    };
    let delta: i8 = if align_exact || min_level < target_min {
        target_min as i8 - min_level as i8
    } else {
        0
    };
    if delta == 0 {
        return html.to_owned();
    }

    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;
    let mut pre_depth = 0usize;
    let mut code_depth = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'<' {
                i += 1;
            }
            out.push_str(&html[start..i]);
            continue;
        }
        let Some(rel_end) = html[i..].find('>') else {
            out.push_str(&html[i..]);
            break;
        };
        let end = i + rel_end + 1;
        let tag = &html[i..end];
        let trimmed = tag.trim_start_matches('<').trim_start();
        let closing = trimmed.starts_with('/');
        let name_part = trimmed.trim_start_matches('/');
        let name_len = name_part
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric())
            .count();
        let name = &name_part[..name_len];
        if name.eq_ignore_ascii_case("pre") {
            if closing {
                pre_depth = pre_depth.saturating_sub(1);
            } else {
                pre_depth += 1;
            }
            out.push_str(tag);
        } else if name.eq_ignore_ascii_case("code") {
            if closing {
                code_depth = code_depth.saturating_sub(1);
            } else {
                code_depth += 1;
            }
            out.push_str(tag);
        } else if pre_depth == 0
            && code_depth == 0
            && name.len() == 2
            && name.as_bytes()[0].eq_ignore_ascii_case(&b'h')
            && matches!(name.as_bytes()[1], b'1'..=b'6')
        {
            let level = (name.as_bytes()[1] - b'0') as i8;
            let next_level = (level + delta).clamp(1, 6) as u8;
            let prefix_len = tag.len() - name_part.len();
            out.push_str(&tag[..prefix_len]);
            out.push('h');
            out.push((b'0' + next_level) as char);
            out.push_str(&name_part[2..]);
        } else {
            out.push_str(tag);
        }
        i = end;
    }
    out
}

fn find_min_heading_level(html: &str) -> Option<u8> {
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut pre_depth = 0usize;
    let mut code_depth = 0usize;
    let mut min_level: Option<u8> = None;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        let Some(rel_end) = html[i..].find('>') else {
            break;
        };
        let end = i + rel_end + 1;
        let tag = &html[i..end];
        let trimmed = tag.trim_start_matches('<').trim_start();
        let closing = trimmed.starts_with('/');
        let name_part = trimmed.trim_start_matches('/');
        let name_len = name_part
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric())
            .count();
        let name = &name_part[..name_len];
        if name.eq_ignore_ascii_case("pre") {
            if closing {
                pre_depth = pre_depth.saturating_sub(1);
            } else {
                pre_depth += 1;
            }
        } else if name.eq_ignore_ascii_case("code") {
            if closing {
                code_depth = code_depth.saturating_sub(1);
            } else {
                code_depth += 1;
            }
        } else if !closing
            && pre_depth == 0
            && code_depth == 0
            && name.len() == 2
            && name.as_bytes()[0].eq_ignore_ascii_case(&b'h')
            && matches!(name.as_bytes()[1], b'1'..=b'6')
        {
            let level = name.as_bytes()[1] - b'0';
            min_level = Some(min_level.map_or(level, |cur| cur.min(level)));
        }
        i = end;
    }
    min_level
}

fn starts_with_h2(html: &str) -> bool {
    let trimmed = html.trim_start();
    let lower: String = trimmed
        .chars()
        .take(4)
        .collect::<String>()
        .to_ascii_lowercase();
    lower.starts_with("<h2")
        && trimmed
            .as_bytes()
            .get(3)
            .is_some_and(|b| matches!(b, b'>' | b' ' | b'\t' | b'\n'))
}

fn summarize_turn_heading(prompt: &str, max_chars: usize) -> String {
    let first_line = prompt
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .trim_start_matches(['#', '-', '*', '>', ' ', '“', '"', '「', '『', '`']);
    let collapsed = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    let collapsed = collapsed.trim_end_matches(['”', '"', '」', '』']).trim();
    if collapsed.is_empty() {
        return String::new();
    }
    truncate_title(collapsed, max_chars)
}

fn truncate_title(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

fn page_title(document: &Html) -> Option<String> {
    text_at(document.root_element(), "title")
        .or_else(|| meta_content(document, "og:title"))
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}

/// Remove zero-width padding/BOM/soft-hyphen characters while preserving
/// U+200C (ZWNJ) and U+200D (ZWJ), which are semantically required for emoji
/// ZWJ sequences (`👨‍👩‍👧`) and Persian/Indic scripts.
fn strip_invisible(text: &str) -> String {
    text.replace(['\u{200B}', '\u{FEFF}', '\u{00AD}'], "")
}

/// Whether `text` contains no visible characters (ignoring whitespace and all
/// zero-width format characters including ZWNJ/ZWJ).
fn is_blank_visible(text: &str) -> bool {
    text.chars().all(|ch| {
        ch.is_whitespace()
            || matches!(
                ch,
                '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}'
            )
    })
}

fn wrap_paragraphs(raw: &str) -> String {
    let cleaned = strip_invisible(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("<p")
        || lower.contains("<pre")
        || lower.contains("<ul")
        || lower.contains("<ol")
        || lower.contains("<table")
        || lower.contains("<blockquote")
        || lower.contains("<h1")
        || lower.contains("<h2")
        || lower.contains("<h3")
    {
        trimmed.to_owned()
    } else {
        format!("<p>{trimmed}</p>")
    }
}

fn build_conversation(
    reader: &'static str,
    site: &'static str,
    title: String,
    messages: Vec<Message>,
    side_panels: Vec<SidePanel>,
    sources: Vec<SourceLink>,
) -> Option<Article> {
    let messages: Vec<Message> = messages
        .into_iter()
        .filter(|msg| {
            let cleaned = strip_invisible(&msg.content_html);
            substantial(&cleaned)
        })
        .collect();
    let side_panels: Vec<SidePanel> = side_panels
        .into_iter()
        .filter(|panel| {
            let cleaned = strip_invisible(&panel.content_html);
            substantial(&cleaned)
        })
        .collect();
    if messages.is_empty() && side_panels.is_empty() {
        return None;
    }

    let message_count = messages.len();
    let report_count = side_panels.len();
    let has_substantive_assistant = messages.iter().any(|m| !m.is_user);
    let hybrid = !side_panels.is_empty() && has_substantive_assistant;

    let mut lang_sample = title.clone();
    for m in messages.iter().take(4) {
        lang_sample.push(' ');
        lang_sample.push_str(&m.plain);
    }
    if let Some(p) = side_panels.first() {
        if let Some(t) = &p.title {
            lang_sample.push(' ');
            lang_sample.push_str(t);
        }
        lang_sample.push(' ');
        lang_sample.push_str(&p.content_html.chars().take(600).collect::<String>());
    }
    let lang = detect_doc_lang(&lang_sample);

    let mut body = String::new();
    if hybrid {
        // Hybrid document: keep the chronological main conversation cleanly
        // grouped under `## Conversation` / `## 对话记录` with per-exchange
        // `###` headings and nested `####` reply subheadings, followed by the
        // standalone report / canvas / artifact panel(s) normalized to `##`.
        body.push_str("<h2>");
        escaped(conversation_section_heading(lang), &mut body);
        body.push_str("</h2>");

        // Group messages into sequential exchanges: each user turn begins a new
        // exchange; leading assistant messages form an initial exchange.
        let mut exchanges: Vec<(Option<&Message>, Vec<&Message>)> = Vec::new();
        for msg in &messages {
            if msg.is_user {
                exchanges.push((Some(msg), Vec::new()));
            } else if let Some(last) = exchanges.last_mut() {
                last.1.push(msg);
            } else {
                exchanges.push((None, vec![msg]));
            }
        }

        let multi_exchange = exchanges.len() >= 2
            || messages
                .iter()
                .any(|m| !m.is_user && find_min_heading_level(&m.content_html).is_some());

        let mut exchange_num = 0usize;
        for (idx, (user_msg, replies)) in exchanges.into_iter().enumerate() {
            if idx > 0 {
                body.push_str("<hr>");
            }
            if multi_exchange {
                let heading_summary = user_msg
                    .map(|u| summarize_turn_heading(&u.plain, 38))
                    .filter(|s| !s.is_empty());
                if let Some(summary) = heading_summary {
                    exchange_num += 1;
                    body.push_str("<h3>");
                    escaped(&format!("{exchange_num}. {summary}"), &mut body);
                    body.push_str("</h3>");
                }
            }
            if let Some(u) = user_msg {
                if !u.author.is_empty() {
                    body.push_str("<p><strong>");
                    escaped(&u.author, &mut body);
                    body.push_str("</strong></p>");
                }
                body.push_str(&u.content_html);
            }
            let reply_min_heading = if multi_exchange { 4 } else { 3 };
            for reply in replies {
                if !reply.author.is_empty() {
                    body.push_str("<p><strong>");
                    escaped(&reply.author, &mut body);
                    body.push_str("</strong></p>");
                }
                let normalized =
                    shift_html_headings(&reply.content_html, reply_min_heading, multi_exchange);
                body.push_str(&normalized);
            }
        }

        for panel in side_panels {
            append_side_panel(&mut body, site, lang, panel, true, true);
        }
    } else {
        // Pure conversation OR pure single-prompt report/artifact: keep the
        // crisp speaker-separated layout while ensuring the document title
        // remains the sole H1 (assistant & report headings start at `<= H2`;
        // user prompts stay fenced verbatim).
        let mut wrote_any = false;
        for msg in messages {
            if wrote_any {
                body.push_str("<hr>");
            }
            wrote_any = true;
            if !msg.author.is_empty() {
                body.push_str("<p><strong>");
                escaped(&msg.author, &mut body);
                body.push_str("</strong></p>");
            }
            let normalized = if msg.is_user {
                msg.content_html
            } else {
                shift_html_headings(&msg.content_html, 2, false)
            };
            body.push_str(&normalized);
        }
        for (idx, panel) in side_panels.into_iter().enumerate() {
            append_side_panel(
                &mut body,
                site,
                lang,
                panel,
                wrote_any,
                idx > 0 || has_substantive_assistant,
            );
            wrote_any = true;
        }
    }

    if !sources.is_empty() {
        body.push_str("<h2>Sources</h2><ol>");
        for src in sources {
            body.push_str("<li><a href=\"");
            escaped(&src.href, &mut body);
            body.push_str("\">");
            escaped(&src.label, &mut body);
            body.push_str("</a></li>");
        }
        body.push_str("</ol>");
    }
    if !substantial(&body) {
        return None;
    }

    let mut metadata = Map::new();
    metadata.insert("message_count".into(), Value::from(message_count));
    if report_count > 0 {
        metadata.insert("report_count".into(), Value::from(report_count));
    }

    Some(Article {
        reader,
        title,
        site: Some(site.into()),
        body,
        metadata,
        ..Article::default()
    })
}

fn append_side_panel(
    body: &mut String,
    site: &str,
    lang: DocLang,
    panel: SidePanel,
    need_hr: bool,
    with_badge: bool,
) {
    if need_hr {
        body.push_str("<hr>");
    }
    let badge = panel_badge_label(lang, panel.kind);
    body.push_str("<p><strong>");
    if with_badge {
        escaped(&format!("{site} · {badge}"), body);
    } else {
        escaped(site, body);
    }
    body.push_str("</strong></p>");
    let normalized = shift_html_headings(&panel.content_html, 2, true);
    if !starts_with_h2(&normalized) {
        if let Some(title) = panel.title.as_deref() {
            body.push_str("<h2>");
            escaped(title, body);
            body.push_str("</h2>");
        } else if with_badge {
            body.push_str("<h2>");
            escaped(badge, body);
            body.push_str("</h2>");
        }
    }
    body.push_str(&normalized);
}

/// Outer-most matching descendants (discard any candidate contained inside another).
fn outermost<'a>(elements: Vec<ElementRef<'a>>) -> Vec<ElementRef<'a>> {
    let ids: HashSet<_> = elements.iter().map(|el| el.id()).collect();
    elements
        .into_iter()
        .filter(|el| !el.ancestors().any(|anc| ids.contains(&anc.id())))
        .collect()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_utf8(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn format_citation_label(href: &str) -> String {
    let domain = Url::parse(href)
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.trim_start_matches("www.").to_owned())
        })
        .unwrap_or_else(|| href.to_owned());
    let Some((_, raw_frag)) = href.split_once("#:~:text=") else {
        return domain;
    };
    // Split on raw `,` BEFORE percent-decoding so `%2C` inside the quoted text
    // stays part of the first segment instead of acting as a range separator.
    let raw_parts: Vec<&str> = raw_frag.split(',').collect();
    let first_decoded = raw_parts
        .first()
        .map(|s| percent_decode_utf8(s))
        .unwrap_or_default();
    let first = first_decoded.trim();
    if first.is_empty() {
        domain
    } else if raw_parts.len() > 1 {
        format!("{domain} — {first}...")
    } else {
        format!("{domain} — {first}")
    }
}

fn register_source(sources: &mut Vec<SourceLink>, href: &str) -> usize {
    if let Some(pos) = sources.iter().position(|s| s.href == href) {
        return pos + 1;
    }
    let label = format_citation_label(href);
    sources.push(SourceLink {
        href: href.to_owned(),
        label,
    });
    sources.len()
}

/// Whether a `<span>` wraps a single ChatGPT inline citation pill
/// (`<span>...<a href="http..." target="_blank" rel="noopener">short label</a>...</span>`).
fn chatgpt_citation_pill_href(span: ElementRef<'_>) -> Option<String> {
    if span.value().name() != "span" {
        return None;
    }
    let sel = super::super::selector(r#"a[href][target="_blank"][rel*="noopener"]"#);
    let mut anchors = span.select(&sel);
    let anchor = anchors.next()?;
    if anchors.next().is_some() {
        return None;
    }
    let href = anchor.value().attribute("href")?.trim();
    if !(href.starts_with("http://") || href.starts_with("https://")) {
        return None;
    }
    // The span must contain essentially just the citation pill, not surrounding prose.
    let span_text = text_of(span);
    let anchor_text = text_of(anchor);
    if span_text != anchor_text
        && !span_text.trim().is_empty()
        && span_text.len() > anchor_text.len() + 4
    {
        return None;
    }
    Some(href.to_owned())
}

/// Serialize a ChatGPT message container while replacing inline citation pill
/// spans in-place with `<sup>[N]</sup>` (leaving regular prose links intact and
/// skipping hidden/dropped subtrees so phantom sources are never registered).
fn collect_chatgpt_citations(container: ElementRef<'_>, sources: &mut Vec<SourceLink>) -> String {
    fn walk(el: ElementRef<'_>, sources: &mut Vec<SourceLink>, out: &mut String, depth: usize) {
        if depth > super::super::MAX_DEPTH {
            escaped(&text_of(el), out);
            return;
        }
        for child in el.children() {
            match child.value() {
                scraper::Node::Text(t) => escaped(t, out),
                scraper::Node::Element(v) => {
                    let Some(child_el) = ElementRef::wrap(child) else {
                        continue;
                    };
                    let name = v.name();
                    if matches!(name, "h4" | "h5" | "h6") && has_class(child_el, "sr-only") {
                        continue;
                    }
                    if name == "span"
                        && let Some(href) = chatgpt_citation_pill_href(child_el)
                    {
                        let idx = register_source(sources, &href);
                        out.push_str(&format!("<sup>[{idx}]</sup>"));
                        continue;
                    }
                    if name == "span" && v.attribute("data-state") == Some("closed") {
                        continue;
                    }
                    // If this subtree contains a citation pill, recurse so we replace only
                    // the pill in-place; otherwise hand off to `sites::Cleaner` for full
                    // code/math/image/link normalization.
                    let has_pill = child_el
                        .select(&super::super::selector(
                            r#"span a[href][target="_blank"][rel*="noopener"]"#,
                        ))
                        .next()
                        .is_some();
                    if has_pill && !matches!(name, "pre" | "code" | "script" | "style" | "button") {
                        out.push('<');
                        out.push_str(name);
                        if name == "a"
                            && let Some(href) = v.attribute("href")
                        {
                            out.push_str(" href=\"");
                            escaped(href.trim(), out);
                            out.push('"');
                        }
                        out.push('>');
                        walk(child_el, sources, out, depth + 1);
                        out.push_str("</");
                        out.push_str(name);
                        out.push('>');
                    } else {
                        out.push_str(&clean_children(
                            super::super::parse::fragment(&child_el.html()).root_element(),
                            Dialect::ChatGpt,
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    let mut out = String::new();
    walk(container, sources, &mut out, 0);
    out
}

fn unescape_html_attr(raw: &str) -> String {
    raw.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Collect external `http(s)` links inside Grok assistant bubbles into numbered
/// `## Sources` entries while keeping readable link text followed by `<sup>[N]</sup>`.
fn collect_grok_citations(cleaned: &str, sources: &mut Vec<SourceLink>) -> String {
    let mut out = String::with_capacity(cleaned.len());
    let mut rest = cleaned;
    while let Some(start) = rest.find("<a href=\"") {
        out.push_str(&rest[..start]);
        let after_prefix = &rest[start + "<a href=\"".len()..];
        let Some(quote_end) = after_prefix.find('"') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let href = &after_prefix[..quote_end];
        let after_quote = &after_prefix[quote_end + 1..];
        let Some(tag_end) = after_quote.find('>') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let inner_start = &after_quote[tag_end + 1..];
        let Some(close_pos) = inner_start.find("</a>") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let link_text = &inner_start[..close_pos];
        let after_close = &inner_start[close_pos + "</a>".len()..];

        if href.starts_with("http://") || href.starts_with("https://") {
            let unescaped_href = unescape_html_attr(href);
            let idx = register_source(sources, &unescaped_href);
            out.push_str(link_text);
            out.push_str(&format!("<sup>[{idx}]</sup>"));
        } else {
            let consumed = rest.len() - after_close.len();
            out.push_str(&rest[start..consumed]);
        }
        rest = after_close;
    }
    out.push_str(rest);
    out
}

pub(super) fn read_chatgpt(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let turn_sel = super::super::selector(r#"[data-testid^="conversation-turn-"]"#);
    let turns: Vec<ElementRef<'_>> = root.select(&turn_sel).collect();
    if turns.is_empty() {
        return None;
    }

    let sr_sel = super::super::selector("h4.sr-only, h5.sr-only, h6.sr-only");
    let role_sel = super::super::selector("[data-message-author-role]");
    let content_sel = super::super::selector(".markdown, .whitespace-pre-wrap");

    let mut messages = Vec::new();
    let mut sources = Vec::new();
    let mut first_user_text: Option<String> = None;

    for turn in &turns {
        let sr_author = turn
            .select(&sr_sel)
            .next()
            .map(text_of)
            .map(|t| t.trim_end_matches(':').trim().to_owned())
            .filter(|t| !t.is_empty());

        let msg_els: Vec<ElementRef<'_>> = turn
            .select(&role_sel)
            .filter(|el| {
                el.ancestors()
                    .filter_map(ElementRef::wrap)
                    .find(|anc| {
                        anc.value()
                            .attribute("data-testid")
                            .is_some_and(|v| v.starts_with("conversation-turn-"))
                    })
                    .is_some_and(|closest| closest.id() == turn.id())
            })
            .collect();

        if msg_els.is_empty() {
            let author = sr_author.unwrap_or_else(|| "Message".into());
            let cleaned = collect_chatgpt_citations(*turn, &mut sources);
            if substantial(&cleaned) {
                let content_html = wrap_paragraphs(&cleaned);
                let plain_text = strip_invisible(&text_of(
                    super::super::parse::fragment(&content_html).root_element(),
                ))
                .trim()
                .to_owned();
                messages.push(Message {
                    author,
                    is_user: false,
                    plain: plain_text,
                    content_html,
                });
            }
            continue;
        }

        let single_msg = msg_els.len() == 1;
        for (idx, msg_el) in msg_els.iter().enumerate() {
            let role = msg_el
                .value()
                .attribute("data-message-author-role")
                .unwrap_or("");
            let is_user = role == "user";
            let author = if idx == 0 && single_msg {
                sr_author.clone().unwrap_or_else(|| match role {
                    "user" => "You".into(),
                    "assistant" => "ChatGPT".into(),
                    other if !other.is_empty() => other.to_owned(),
                    _ => "Message".into(),
                })
            } else {
                match role {
                    "user" => "You".into(),
                    "assistant" => "ChatGPT".into(),
                    other if !other.is_empty() => other.to_owned(),
                    _ => "Message".into(),
                }
            };

            let mut parts = Vec::new();
            let mut plain_text = String::new();
            if is_user {
                let raw_prompt = extract_user_prompt_text(*msg_el);
                if !is_blank_visible(&raw_prompt) {
                    plain_text = raw_prompt.trim().to_owned();
                    parts.push(format_user_prompt_html(
                        &raw_prompt,
                        *msg_el,
                        Dialect::ChatGpt,
                    ));
                }
            }
            if parts.is_empty() {
                let mut candidates = Vec::new();
                if has_class(*msg_el, "markdown") || has_class(*msg_el, "whitespace-pre-wrap") {
                    candidates.push(*msg_el);
                }
                candidates.extend(msg_el.select(&content_sel));
                let outer = outermost(candidates);
                if outer.is_empty() {
                    let cleaned = collect_chatgpt_citations(*msg_el, &mut sources);
                    if substantial(&cleaned) {
                        parts.push(wrap_paragraphs(&cleaned));
                    }
                } else {
                    for content_el in outer {
                        let cleaned = collect_chatgpt_citations(content_el, &mut sources);
                        if substantial(&cleaned) {
                            parts.push(wrap_paragraphs(&cleaned));
                        }
                    }
                }
            }

            let content_html = parts.join("\n");
            if content_html.trim().is_empty() {
                continue;
            }
            if plain_text.is_empty() {
                plain_text = strip_invisible(&text_of(
                    super::super::parse::fragment(&content_html).root_element(),
                ))
                .trim()
                .to_owned();
            }
            if is_user && first_user_text.is_none() && !plain_text.is_empty() {
                first_user_text = Some(plain_text.clone());
            }
            messages.push(Message {
                author,
                is_user,
                plain: plain_text,
                content_html,
            });
        }
    }

    // ChatGPT Canvas and Deep Research render full reports inside side panels
    // outside `[data-testid^="conversation-turn-"]`.
    let turn_ids: HashSet<_> = turns.iter().map(|el| el.id()).collect();
    let existing_texts: Vec<String> = messages.iter().map(|m| m.plain.clone()).collect();
    let side_sel = super::super::selector(
        r#"[data-testid="canvas-panel"], [data-testid="screen-threadFlyOut"], [data-testid="deep-research-report"], .deep-research-report"#,
    );
    let side_panel_els = outermost(
        root.select(&side_sel)
            .filter(|el| !el.ancestors().any(|anc| turn_ids.contains(&anc.id())))
            .collect(),
    );
    let mut side_panels = Vec::new();
    for panel in side_panel_els {
        let testid = panel.value().attribute("data-testid").unwrap_or("");
        let kind = if testid.contains("deep-research") || has_class(panel, "deep-research-report") {
            PanelKind::ResearchReport
        } else {
            PanelKind::Canvas
        };
        let body_el = first(panel, ".markdown, .ProseMirror, article").unwrap_or(panel);
        let cleaned = collect_chatgpt_citations(body_el, &mut sources);
        let wrapped = wrap_paragraphs(&cleaned);
        if !substantial(&wrapped) {
            continue;
        }
        let plain = strip_invisible(&text_of(
            super::super::parse::fragment(&wrapped).root_element(),
        ));
        if plain.is_empty()
            || existing_texts
                .iter()
                .any(|e| e == &plain || e.contains(&plain))
        {
            continue;
        }
        side_panels.push(SidePanel {
            kind,
            title: text_at(panel, "header h1, header h2, [role=\"toolbar\"] span")
                .filter(|t| t.chars().count() >= 4),
            content_html: wrapped,
        });
    }

    let title = page_title(document)
        .filter(|t| t != "ChatGPT")
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "ChatGPT Conversation".into());

    build_conversation("chatgpt", "ChatGPT", title, messages, side_panels, sources)
}

pub(super) fn read_claude(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let sel = super::super::selector(
        r#"div[data-testid="user-message"], div[data-testid="assistant-message"], div.font-claude-response"#,
    );
    let nodes = outermost(root.select(&sel).collect());
    if nodes.is_empty() {
        return None;
    }

    let mut messages = Vec::new();
    let mut first_user_text: Option<String> = None;
    let node_ids: HashSet<_> = nodes.iter().map(|el| el.id()).collect();

    let md_sel = super::super::selector(".standard-markdown");
    for node in nodes {
        let testid = node.value().attribute("data-testid").unwrap_or("");
        let (author, is_user, plain, content_html) = if testid == "user-message" {
            let raw_prompt = extract_user_prompt_text(node);
            let trimmed = raw_prompt.trim().to_owned();
            if first_user_text.is_none() && !trimmed.is_empty() {
                first_user_text = Some(trimmed.clone());
            }
            let html = if !trimmed.is_empty() {
                format_user_prompt_html(&raw_prompt, node, Dialect::Plain)
            } else {
                wrap_paragraphs(&clean_children(node, Dialect::Plain))
            };
            ("You", true, trimmed, html)
        } else if testid == "assistant-message" || has_class(node, "font-claude-response") {
            let blocks = outermost(node.select(&md_sel).collect());
            let html = if blocks.is_empty() {
                clean_children(node, Dialect::Plain)
            } else {
                blocks
                    .into_iter()
                    .map(|b| clean_children(b, Dialect::Plain))
                    .filter(|s| substantial(s))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let wrapped = wrap_paragraphs(&html);
            let plain = strip_invisible(&text_of(
                super::super::parse::fragment(&wrapped).root_element(),
            ))
            .trim()
            .to_owned();
            ("Claude", false, plain, wrapped)
        } else {
            continue;
        };

        if !substantial(&content_html) {
            continue;
        }
        messages.push(Message {
            author: author.into(),
            is_user,
            plain,
            content_html,
        });
    }

    // Claude Artifacts render full documents or code in a side panel outside
    // the chat turns.
    let existing_texts: Vec<String> = messages.iter().map(|m| m.plain.clone()).collect();
    let artifact_sel = super::super::selector(
        r#"[data-testid="artifact-panel"], [data-testid="wiggle-controls-content"], [data-testid="code-artifact"]"#,
    );
    let artifacts = outermost(
        root.select(&artifact_sel)
            .filter(|el| !el.ancestors().any(|anc| node_ids.contains(&anc.id())))
            .collect(),
    );
    let mut side_panels = Vec::new();
    for panel in artifacts {
        let body_el = first(panel, ".standard-markdown, .markdown, pre, article").unwrap_or(panel);
        let raw_clean = if body_el.value().name() == "pre" {
            // Preserve the `<pre>` container itself when a code artifact is a bare `<pre>`.
            clean_children(
                super::super::parse::fragment(&body_el.html()).root_element(),
                Dialect::Plain,
            )
        } else {
            clean_children(body_el, Dialect::Plain)
        };
        let cleaned = wrap_paragraphs(&raw_clean);
        if !substantial(&cleaned) {
            continue;
        }
        let plain = strip_invisible(&text_of(
            super::super::parse::fragment(&cleaned).root_element(),
        ));
        if plain.is_empty()
            || existing_texts
                .iter()
                .any(|e| e == &plain || e.contains(&plain))
        {
            continue;
        }
        side_panels.push(SidePanel {
            kind: PanelKind::Artifact,
            title: text_at(panel, "header h1, header h2, [role=\"toolbar\"] span")
                .filter(|t| t.chars().count() >= 4),
            content_html: cleaned,
        });
    }

    let title = page_title(document)
        .filter(|t| t != "Claude")
        .map(|t| t.strip_suffix(" - Claude").unwrap_or(&t).trim().to_owned())
        .filter(|t| !t.is_empty())
        .or_else(|| text_at(root, "header .font-tiempos"))
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Claude Conversation".into());

    build_conversation("claude", "Claude", title, messages, side_panels, Vec::new())
}

/// Extract a user prompt as structured plain text, preserving `<pre>`
/// indentation and newlines verbatim, `<br>` line breaks, and `<ul>`/`<ol>`
/// list markers (`- `, `1. `).
fn extract_user_prompt_text(element: ElementRef<'_>) -> String {
    fn collect_pre(el: ElementRef<'_>, out: &mut String) {
        for child in el.children() {
            match child.value() {
                scraper::Node::Text(t) => out.push_str(t),
                scraper::Node::Element(v) => {
                    if let Some(child_el) = ElementRef::wrap(child) {
                        if matches!(v.name(), "script" | "style" | "button" | "mat-icon")
                            || has_class(child_el, "cdk-visually-hidden")
                            || has_class(child_el, "sr-only")
                            || has_class(child_el, "visually-hidden")
                        {
                            continue;
                        }
                        if v.name() == "br" {
                            out.push('\n');
                        } else {
                            collect_pre(child_el, out);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn flush_line(blocks: &mut Vec<String>, current: &mut String, keep_leading_indent: bool) {
        let piece = if keep_leading_indent {
            current.trim_matches(['\r', '\n'])
        } else {
            current.trim()
        };
        if !is_blank_visible(piece) {
            blocks.push(piece.to_owned());
        }
        current.clear();
    }

    fn walk(el: ElementRef<'_>, blocks: &mut Vec<String>, current: &mut String) {
        for child in el.children() {
            match child.value() {
                scraper::Node::Text(t) => current.push_str(t),
                scraper::Node::Element(v) => {
                    let Some(child_el) = ElementRef::wrap(child) else {
                        continue;
                    };
                    let name = v.name();
                    if matches!(name, "script" | "style" | "button" | "mat-icon")
                        || has_class(child_el, "cdk-visually-hidden")
                        || has_class(child_el, "sr-only")
                        || has_class(child_el, "visually-hidden")
                    {
                        continue;
                    }
                    if name == "br" {
                        current.push('\n');
                        continue;
                    }
                    if name == "pre" {
                        flush_line(blocks, current, false);
                        let mut pre_text = String::new();
                        collect_pre(child_el, &mut pre_text);
                        let trimmed = pre_text.trim_matches(['\r', '\n']);
                        if !is_blank_visible(trimmed) {
                            blocks.push(trimmed.to_owned());
                        }
                        continue;
                    }
                    if matches!(name, "ul" | "ol") {
                        flush_line(blocks, current, false);
                        let ordered = name == "ol";
                        let mut list_lines = Vec::new();
                        let mut num = 1usize;
                        for li in child_el.child_elements() {
                            if li.value().name() != "li" {
                                continue;
                            }
                            let mut item_blocks = Vec::new();
                            let mut item_cur = String::new();
                            walk(li, &mut item_blocks, &mut item_cur);
                            flush_line(&mut item_blocks, &mut item_cur, false);
                            let item_text = item_blocks.join("\n  ");
                            if !is_blank_visible(&item_text) {
                                if ordered {
                                    list_lines.push(format!("{num}. {item_text}"));
                                    num += 1;
                                } else {
                                    list_lines.push(format!("- {item_text}"));
                                }
                            }
                        }
                        if !list_lines.is_empty() {
                            blocks.push(list_lines.join("\n"));
                        }
                        continue;
                    }
                    let is_block = matches!(
                        name,
                        "p" | "div" | "li" | "blockquote" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                    );
                    if is_block {
                        let preserve_indent =
                            has_class(child_el, "whitespace-pre-wrap") || name == "pre";
                        flush_line(blocks, current, preserve_indent);
                        walk(child_el, blocks, current);
                        flush_line(blocks, current, preserve_indent);
                    } else {
                        walk(child_el, blocks, current);
                    }
                }
                _ => {}
            }
        }
    }

    let mut blocks = Vec::new();
    let mut current = String::new();
    let preserve_root_indent = has_class(element, "whitespace-pre-wrap");
    walk(element, &mut blocks, &mut current);
    flush_line(&mut blocks, &mut current, preserve_root_indent);
    strip_invisible(&blocks.join("\n\n"))
}

/// Whether a user prompt contains explicit Markdown formatting markers.
fn prompt_uses_markdown_syntax(text: &str) -> bool {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return false;
    }
    let has_bold_markers = text.matches("**").count() >= 2;
    let has_atx_heading = lines.iter().any(|line| {
        let hashes = line.bytes().take_while(|&b| b == b'#').count();
        (1..=6).contains(&hashes) && line.as_bytes().get(hashes) == Some(&b' ')
    });
    let has_code_fence = lines.iter().any(|line| line.starts_with("```"));
    let list_lines = lines
        .iter()
        .filter(|line| {
            line.starts_with("- ") || line.starts_with("* ") || {
                let digits = line.bytes().take_while(u8::is_ascii_digit).count();
                digits > 0
                    && matches!(line.as_bytes().get(digits), Some(b'.' | b')'))
                    && line.as_bytes().get(digits + 1) == Some(&b' ')
            }
        })
        .count();
    has_bold_markers || has_atx_heading || has_code_fence || list_lines >= 2
}

/// Wrap every user prompt consistently inside a fenced code block (`markdown` when
/// it contains Markdown syntax, `text` otherwise) so raw prompts are never
/// backslash-escaped, misrendered, or formatted inconsistently across turns, while
/// preserving leading indentation and any user-attached images below the prompt.
fn format_user_prompt_html(raw: &str, element: ElementRef<'_>, dialect: Dialect) -> String {
    let lang = if prompt_uses_markdown_syntax(raw) {
        "markdown"
    } else {
        "text"
    };
    let mut out = format!("<pre><code class=\"language-{lang}\">");
    // Trim only leading/trailing empty lines so first-line code indentation stays intact.
    escaped(raw.trim_matches(['\r', '\n']), &mut out);
    out.push_str("</code></pre>");
    let img_sel = super::super::selector("img[src]");
    if element.select(&img_sel).next().is_some() {
        let cleaned = strip_invisible(&clean_children(element, dialect));
        for img in super::super::parse::fragment(&cleaned)
            .root_element()
            .select(&img_sel)
        {
            out.push_str("<p>");
            out.push_str(&img.html());
            out.push_str("</p>");
        }
    }
    out
}

/// Extract a compact label from an embedded Gemini `<immersive-entry-chip>` /
/// `<deep-research-entry-chip>` widget (e.g. `"2026年12月黄金价格趋势研判 · 12月7日 14:53"`).
fn extract_gemini_entry_chip_label(model_resp: ElementRef<'_>) -> Option<String> {
    let chip = first(
        model_resp,
        "immersive-entry-chip, deep-research-entry-chip, extended-response-entry-chip",
    )?;
    let mut pieces = Vec::new();
    for node in chip.descendants() {
        let scraper::Node::Text(t) = node.value() else {
            continue;
        };
        if node.ancestors().filter_map(ElementRef::wrap).any(|anc| {
            matches!(anc.value().name(), "button" | "mat-icon" | "svg")
                || has_class(anc, "cdk-visually-hidden")
                || has_class(anc, "sr-only")
        }) {
            continue;
        }
        let s = strip_invisible(t).trim().to_owned();
        if s.is_empty() || matches!(s.as_str(), "打开" | "Open" | "開く" | "查看" | "View") {
            continue;
        }
        if !pieces.iter().any(|existing| existing == &s) {
            pieces.push(s);
        }
    }
    if pieces.is_empty() {
        None
    } else {
        Some(pieces.join(" · "))
    }
}

/// Extract the title shown in an immersive Deep Research / Canvas panel header
/// (for structural cross-referencing with its chat-timeline plan & entry cards).
fn gemini_panel_title(panel: ElementRef<'_>) -> Option<String> {
    for sel in [
        "deep-research-header",
        "immersive-panel-header",
        "[role=\"toolbar\"]",
        ".panel-header",
        ".toolbar-container",
    ] {
        if let Some(header) = first(panel, sel) {
            let mut title = String::new();
            for child in header.children() {
                match child.value() {
                    scraper::Node::Text(t) => title.push_str(t),
                    scraper::Node::Element(v)
                        if !matches!(v.name(), "button" | "mat-icon" | "svg") =>
                    {
                        if let Some(el) = ElementRef::wrap(child)
                            && !has_class(el, "action-buttons")
                        {
                            let piece = text_of(el);
                            if !piece.is_empty() {
                                if !title.is_empty() {
                                    title.push(' ');
                                }
                                title.push_str(&piece);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let cleaned = strip_invisible(&title).trim().to_owned();
            if cleaned.chars().count() >= 4 {
                return Some(cleaned);
            }
        }
    }
    None
}

/// Whether a Gemini `model-response` turn (evaluated *after* `Dialect::Gemini`
/// has already stripped interactive plan/entry-chip widgets) is pure workflow
/// boilerplate rather than substantive assistant prose.
///
/// Substantive replies (including short follow-up answers that mention a
/// report title or long prose discussing analysis/reports) are preserved.
fn is_gemini_workflow_boilerplate(
    model_resp: ElementRef<'_>,
    cleaned_plain: &str,
    panel_titles: &[String],
    has_entry_chip: bool,
    has_real_user_prompt: bool,
) -> bool {
    let trimmed = cleaned_plain.trim();
    if is_blank_visible(trimmed) {
        return true;
    }
    if first(model_resp, "h1, h2").is_some() {
        return false;
    }
    let has_plan_widget = first(
        model_resp,
        "deep-research-confirmation-widget, research-plan, deep-research-plan, \
         research-steps, confirmation-card, [data-test-id*=\"research-plan\"], \
         [data-test-id*=\"confirmation\"]",
    )
    .is_some();
    let char_len = trimmed.chars().count();
    if has_plan_widget && char_len < 240 {
        return true;
    }

    if char_len < 240
        && (trimmed.contains("这是我拟定的方案")
            || trimmed.contains("这是该主题的研究方案")
            || trimmed.contains("Here's my research plan")
            || trimmed.contains("Here is my research plan")
            || trimmed.contains("私が作成したリサーチ計画")
            || (char_len < 160 && trimmed.contains("分析结果") && trimmed.contains("生成报告"))
            || (char_len < 160
                && trimmed.contains("Analyzing results")
                && trimmed.contains("Creating report")))
    {
        return true;
    }

    if char_len < 260
        && (trimmed.contains("I've completed your research")
            || trimmed.contains("I have completed your research")
            || trimmed.contains("我已经完成了研究")
            || trimmed.contains("我已经完成研究")
            || trimmed.contains("已完成研究")
            || trimmed.contains("研究已完成")
            || trimmed.contains("リサーチが完了しました"))
    {
        return true;
    }

    // Cross-reference fallback for stripped HTML snapshots where custom entry
    // chip tags were flattened into plain text mentioning only the panel title.
    // Only applies when an entry-chip widget is present OR the container has no
    // real user question (synthetic/empty trigger), so real user Q&A answers
    // mentioning the report title are never dropped.
    (has_entry_chip || !has_real_user_prompt)
        && char_len < 200
        && panel_titles
            .iter()
            .any(|title| title.chars().count() >= 4 && trimmed.contains(title.as_str()))
}

/// Detect whether a specific Gemini `model-response` (or its immediate following
/// siblings before the next turn) renders interactive follow-up suggestion prompt
/// cards/chips after the answer body. Scoped strictly to `turn_node` and bounded
/// trailing siblings so one response's widgets never bleed onto another response.
fn gemini_turn_has_followup_suggestions(
    turn_node: ElementRef<'_>,
    content_el: ElementRef<'_>,
) -> bool {
    let widget_sel = super::super::selector(
        "suggested-prompts, suggested-follow-up, suggested-follow-ups, follow-up-prompts, \
         follow-up-suggestions, prompt-suggestions, related-prompts, response-suggestions, \
         suggestion-chips, suggestion-chip, next-step-prompts, mat-chip-listbox, mat-chip-set, \
         .suggested-prompts, .follow-up-prompts, .follow-up-suggestions, .prompt-suggestions, \
         .related-prompts, .response-suggestions, .suggestion-chips, .suggestion-chip, \
         .suggested-prompt, .suggested-prompt-chip, .follow-up-chip, .follow-up-button, \
         .next-step-prompt, [data-test-id*=\"suggestion\"], [data-test-id*=\"follow-up\"], \
         [data-test-id*=\"suggested-prompt\"]",
    );
    let turn_boundary_sel = super::super::selector("user-query, model-response");
    let in_user_query = |el: ElementRef<'_>| {
        el.ancestors()
            .filter_map(ElementRef::wrap)
            .any(|anc| anc.value().name() == "user-query")
    };

    // Collect `turn_node` plus any bounded following sibling elements up to the next turn.
    let mut scope_roots: Vec<ElementRef<'_>> = vec![turn_node];
    for sibling in turn_node.next_siblings() {
        let Some(el) = ElementRef::wrap(sibling) else {
            continue;
        };
        if matches!(el.value().name(), "user-query" | "model-response")
            || el.select(&turn_boundary_sel).next().is_some()
        {
            break;
        }
        scope_roots.push(el);
    }

    let is_widget_root = |el: ElementRef<'_>| {
        matches!(
            el.value().name(),
            "suggested-prompts"
                | "suggested-follow-up"
                | "suggested-follow-ups"
                | "follow-up-prompts"
                | "follow-up-suggestions"
                | "prompt-suggestions"
                | "related-prompts"
                | "response-suggestions"
                | "suggestion-chips"
                | "suggestion-chip"
                | "next-step-prompts"
                | "mat-chip-listbox"
                | "mat-chip-set"
        ) || el.value().attribute("data-test-id").is_some_and(|id| {
            let lower = id.to_ascii_lowercase();
            lower.contains("suggestion")
                || lower.contains("follow-up")
                || lower.contains("suggested-prompt")
        })
    };

    for root in &scope_roots {
        if is_widget_root(*root) || root.select(&widget_sel).any(|el| !in_user_query(el)) {
            return true;
        }
    }

    // Structural fallback resilient to Angular tag/class obfuscation: count
    // prompt-like clickable buttons within this turn's scope outside `.markdown`
    // and outside standard response toolbars/thinking/entry-chip widgets.
    let btn_sel = super::super::selector("button, [role=\"button\"]");
    let content_id = content_el.id();
    let mut prompt_buttons: HashSet<String> = HashSet::new();
    for root in &scope_roots {
        for btn in root.select(&btn_sel) {
            if btn.id() == content_id
                || btn.ancestors().any(|anc| anc.id() == content_id)
                || in_user_query(btn)
            {
                continue;
            }
            let in_chrome = btn.ancestors().filter_map(ElementRef::wrap).any(|anc| {
                matches!(
                    anc.value().name(),
                    "message-actions"
                        | "feedback-buttons"
                        | "tts-control"
                        | "model-thoughts"
                        | "thinking-panel"
                        | "sources-carousel"
                        | "sources-carousel-inline"
                        | "deep-research-confirmation-widget"
                        | "research-plan"
                        | "deep-research-plan"
                        | "immersive-entry-chip"
                        | "deep-research-entry-chip"
                        | "extended-response-entry-chip"
                        | "canvas-create-button"
                        | "immersive-content-actions"
                        | "deep-research-source-lists"
                        | "mat-toolbar"
                        | "toc-menu"
                ) || matches!(
                    anc.value().attribute("role"),
                    Some("toolbar" | "menu" | "menubar")
                )
            });
            if in_chrome {
                continue;
            }
            let label = strip_invisible(&text_of(btn));
            let trimmed = label.trim();
            let char_len = trimmed.chars().count();
            if !(8..=200).contains(&char_len) {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let is_ui_action = matches!(
                lower.as_str(),
                "show thinking"
                    | "hide thinking"
                    | "modify response"
                    | "export to docs"
                    | "draft in gmail"
                    | "share & export"
                    | "share and export"
                    | "open in canvas"
                    | "start research"
                    | "edit plan"
                    | "copy code"
                    | "show drafts"
                    | "more options"
            ) || matches!(
                trimmed,
                "显示思路"
                    | "隐藏思路"
                    | "分享和导出"
                    | "开始研究"
                    | "修改方案"
                    | "在画布中打开"
                    | "复制代码"
            );
            if !is_ui_action {
                prompt_buttons.insert(trimmed.to_owned());
                if prompt_buttons.len() >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

/// Strictly match explicit interactive follow-up offer / prompt-selection lead-ins
/// (never bare technical nouns like "next step" or "follow-up").
fn looks_like_gemini_followup_leadin(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    const ZH_PATTERNS: &[&str] = &[
        "我们可以任选",
        "你可以任选",
        "可以任选",
        "你可以选择",
        "我们可以从以下",
        "接下来我们可以",
        "接下来你想",
        "如果你想继续",
        "如果你愿意，我们",
        "如果你愿意，我",
        "需要我帮你",
        "需要我为你",
        "要不要我",
        "任选一个切口",
        "任选一个方向",
        "选一个切口",
        "选一个方向",
        "挑一个切口",
        "挑一个方向",
        "以下几个切口",
        "以下几个方向",
    ];
    if ZH_PATTERNS.iter().any(|p| trimmed.contains(p)) {
        return true;
    }
    const EN_PATTERNS: &[&str] = &[
        "would you like me to",
        "would you like to explore",
        "would you like to dive",
        "want me to",
        "we can explore",
        "you can choose",
        "pick one of",
        "choose one of",
        "here are a few ways we can",
        "here are a few follow-up",
        "which direction would you like",
        "where would you like to go next",
        "let me know which",
        "what would you like to explore next",
    ];
    if EN_PATTERNS.iter().any(|p| lower.contains(p)) {
        return true;
    }
    const JA_PATTERNS: &[&str] = &[
        "どれから進めますか",
        "どれから始めましょうか",
        "次はこちら",
        "次のステップとして",
        "さらに深掘りしますか",
        "続けましょうか",
    ];
    JA_PATTERNS.iter().any(|p| trimmed.contains(p))
}

fn is_single_emphasis_label(p_el: ElementRef<'_>, trimmed: &str) -> bool {
    let mut non_empty_children = 0usize;
    let mut emphasized_only = false;
    for child in p_el.children() {
        match child.value() {
            scraper::Node::Text(t) if t.trim().is_empty() => {}
            scraper::Node::Element(_) => {
                if let Some(el) = ElementRef::wrap(child) {
                    non_empty_children += 1;
                    emphasized_only = matches!(el.value().name(), "strong" | "b" | "em" | "i")
                        && strip_invisible(&text_of(el)).trim() == trimmed;
                }
            }
            _ => {
                non_empty_children += 1;
                emphasized_only = false;
            }
        }
    }
    non_empty_children == 1 && emphasized_only
}

/// Remove Gemini's trailing follow-up prompt lead-in paragraph (and any adjacent
/// `<hr>` divider) when it introduces clickable suggestion chips rendered outside
/// `.markdown`. Preserves ambiguous prose, standalone labels, and technical questions.
fn strip_trailing_gemini_followup_leadin(content_html: &str, has_followup_widgets: bool) -> String {
    let fragment = super::super::parse::fragment(content_html);
    let children: Vec<_> = fragment.root_element().children().collect();
    let is_blank = |idx: usize| -> bool {
        let node = children[idx];
        match node.value() {
            scraper::Node::Text(t) => t.trim().is_empty(),
            scraper::Node::Element(_) => ElementRef::wrap(node).is_some_and(|el| {
                el.value().name() != "hr"
                    && el.value().name() != "img"
                    && !el.html().contains("<img")
                    && strip_invisible(&text_of(el)).trim().is_empty()
            }),
            _ => true,
        }
    };
    let Some(mut last_idx) = (0..children.len()).rev().find(|&idx| !is_blank(idx)) else {
        return content_html.to_owned();
    };
    // Allow an optional trailing `<hr>` divider placed immediately after the lead-in.
    if ElementRef::wrap(children[last_idx]).is_some_and(|el| el.value().name() == "hr") {
        let Some(prev) = (0..last_idx).rev().find(|&idx| !is_blank(idx)) else {
            return content_html.to_owned();
        };
        last_idx = prev;
    }
    let Some(last_el) = ElementRef::wrap(children[last_idx]) else {
        return content_html.to_owned();
    };
    if last_el.value().name() != "p" {
        return content_html.to_owned();
    }
    let rich_sel = super::super::selector(
        "a, pre, code, img, table, ul, ol, blockquote, h1, h2, h3, h4, h5, h6",
    );
    if last_el.select(&rich_sel).next().is_some() {
        return content_html.to_owned();
    }
    let text = strip_invisible(&text_of(last_el));
    let trimmed = text.trim();
    let char_len = trimmed.chars().count();
    if !(10..=200).contains(&char_len) {
        return content_html.to_owned();
    }

    let hr_idx = (0..last_idx)
        .rev()
        .find(|&idx| !is_blank(idx))
        .filter(|&idx| ElementRef::wrap(children[idx]).is_some_and(|el| el.value().name() == "hr"));

    let ends_colon = trimmed.ends_with(':') || trimmed.ends_with('：');
    let ends_question = trimmed.ends_with('?') || trimmed.ends_with('？');
    let offer_phrase = looks_like_gemini_followup_leadin(trimmed);
    let label_only = is_single_emphasis_label(last_el, trimmed);

    let should_strip = if has_followup_widgets {
        (ends_colon && (!label_only || offer_phrase)) || (ends_question && offer_phrase)
    } else {
        ends_colon && offer_phrase && char_len >= 12 && !label_only
    };
    if !should_strip {
        return content_html.to_owned();
    }

    let cutoff = hr_idx.unwrap_or(last_idx);
    if !(0..cutoff).any(|idx| !is_blank(idx)) {
        return content_html.to_owned();
    }

    let mut out = String::new();
    for node in &children[..cutoff] {
        match node.value() {
            scraper::Node::Element(_) => {
                if let Some(el) = ElementRef::wrap(*node) {
                    out.push_str(&el.html());
                }
            }
            scraper::Node::Text(t) => escaped(t, &mut out),
            _ => {}
        }
    }
    out.trim().to_owned()
}

pub(super) fn read_gemini(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let container_sel = super::super::selector("div.conversation-container");
    let containers: Vec<ElementRef<'_>> = root.select(&container_sel).collect();

    struct GeminiTurn<'a> {
        container_idx: usize,
        is_user: bool,
        author: &'static str,
        content_html: String,
        plain: String,
        model_resp: Option<ElementRef<'a>>,
        entry_chip_label: Option<String>,
        is_workflow: bool,
    }

    let mut turns: Vec<GeminiTurn<'_>> = Vec::new();
    let mut message_texts: Vec<String> = Vec::new();
    let mut extracted_ids: HashSet<_> = HashSet::new();
    let mut first_user_text: Option<String> = None;
    let turn_node_sel = super::super::selector("user-query, model-response");

    for (container_idx, container) in containers.iter().enumerate() {
        for turn_node in outermost(container.select(&turn_node_sel).collect()) {
            match turn_node.value().name() {
                "user-query" => {
                    let query_el = first(turn_node, ".query-text").unwrap_or(turn_node);
                    extracted_ids.insert(query_el.id());
                    // Gemini marks uncollapsed `<p class="query-text-line">` with
                    // `aria-hidden="true"` (duplicating text inside `.cdk-visually-hidden`).
                    // Reading the query via `extract_user_prompt_text` preserves every
                    // visible user turn while dropping screen-reader prefixes and buttons.
                    let raw_prompt = extract_user_prompt_text(query_el);
                    let has_visible_text = !is_blank_visible(&raw_prompt);
                    let trimmed_prompt = if has_visible_text {
                        raw_prompt.trim().to_owned()
                    } else {
                        String::new()
                    };
                    let content_html = if has_visible_text {
                        format_user_prompt_html(&raw_prompt, query_el, Dialect::Gemini)
                    } else {
                        wrap_paragraphs(&strip_invisible(&clean_children(
                            query_el,
                            Dialect::Gemini,
                        )))
                    };
                    let plain = if !trimmed_prompt.is_empty() {
                        trimmed_prompt
                    } else {
                        strip_invisible(&text_of(
                            super::super::parse::fragment(&content_html).root_element(),
                        ))
                        .trim()
                        .to_owned()
                    };
                    if substantial(&content_html)
                        && (!is_blank_visible(&plain) || content_html.contains("<img"))
                    {
                        if first_user_text.is_none() && !is_blank_visible(&plain) {
                            first_user_text = Some(plain.clone());
                        }
                        if !is_blank_visible(&plain) {
                            message_texts.push(plain.clone());
                        }
                        turns.push(GeminiTurn {
                            container_idx,
                            is_user: true,
                            author: "You",
                            content_html,
                            plain,
                            model_resp: None,
                            entry_chip_label: None,
                            is_workflow: false,
                        });
                    }
                }
                "model-response" => {
                    let content_el = first(turn_node, "#extended-response-markdown-content")
                        .or_else(|| first(turn_node, ".model-response-text .markdown"))
                        .unwrap_or(turn_node);
                    extracted_ids.insert(content_el.id());
                    let entry_chip_label = extract_gemini_entry_chip_label(turn_node);
                    let has_followup = gemini_turn_has_followup_suggestions(turn_node, content_el);
                    let cleaned = strip_invisible(&clean_children(content_el, Dialect::Gemini));
                    let wrapped = wrap_paragraphs(&cleaned);
                    let content_html =
                        strip_trailing_gemini_followup_leadin(&wrapped, has_followup);
                    let plain = strip_invisible(&text_of(
                        super::super::parse::fragment(&content_html).root_element(),
                    ))
                    .trim()
                    .to_owned();
                    if substantial(&content_html) || entry_chip_label.is_some() {
                        if !is_blank_visible(&plain) {
                            message_texts.push(plain.clone());
                        }
                        turns.push(GeminiTurn {
                            container_idx,
                            is_user: false,
                            author: "Gemini",
                            content_html,
                            plain,
                            model_resp: Some(turn_node),
                            entry_chip_label,
                            is_workflow: false,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let already_extracted = |el: ElementRef<'_>, covered: &HashSet<_>| {
        covered.contains(&el.id()) || el.ancestors().any(|anc| covered.contains(&anc.id()))
    };

    // Gemini Deep Research and Canvas render full long-form reports inside an
    // immersive side panel (either outside `div.conversation-container` or
    // beside `.model-response-text`).
    let panel_sel = super::super::selector(
        "deep-research-immersive-panel, extended-response-panel, immersive-panel, immersive-editor, \
         [data-test-id=\"deep-research-panel\"], [data-test-id=\"immersive-panel\"], [data-test-id=\"canvas-panel\"]",
    );
    let panels = outermost(
        root.select(&panel_sel)
            .filter(|el| !already_extracted(*el, &extracted_ids))
            .collect(),
    );
    let panel_ids: HashSet<_> = panels.iter().map(|el| el.id()).collect();
    let panel_titles: Vec<String> = panels
        .iter()
        .filter_map(|panel| gemini_panel_title(*panel))
        .collect();

    struct PanelCandidate<'a> {
        kind: PanelKind,
        title: Option<String>,
        body_el: ElementRef<'a>,
    }

    let mut panel_candidates: Vec<PanelCandidate<'_>> = Vec::new();
    for panel in &panels {
        let name = panel.value().name();
        let testid = panel.value().attribute("data-test-id").unwrap_or("");
        let kind = if name == "deep-research-immersive-panel"
            || first(*panel, "deep-research-immersive-panel").is_some()
            || testid.contains("deep-research")
        {
            PanelKind::ResearchReport
        } else {
            PanelKind::Canvas
        };
        let body_el = first(*panel, "#extended-response-markdown-content")
            .or_else(|| first(*panel, "div.markdown.markdown-main-panel"))
            .or_else(|| first(*panel, "structured-content-container .markdown"))
            .or_else(|| first(*panel, "message-content .markdown"))
            .or_else(|| first(*panel, "div.ProseMirror"))
            .or_else(|| first(*panel, "structured-content-container"))
            .or_else(|| first(*panel, "message-content"))
            .or_else(|| first(*panel, ".markdown"))
            .unwrap_or(*panel);
        if !already_extracted(body_el, &extracted_ids) {
            panel_candidates.push(PanelCandidate {
                kind,
                title: gemini_panel_title(*panel),
                body_el,
            });
        }
    }

    // Defensive fallback: catch any standalone Gemini report markdown panel
    // not already extracted from chat turns or known panel tags.
    let fallback_sel = super::super::selector(
        "#extended-response-markdown-content, div.markdown.markdown-main-panel, \
         structured-content-container, response-element .markdown",
    );
    let fallback_bodies = outermost(
        root.select(&fallback_sel)
            .filter(|el| {
                !already_extracted(*el, &extracted_ids) && !already_extracted(*el, &panel_ids)
            })
            .collect(),
    );
    for body_el in fallback_bodies {
        panel_candidates.push(PanelCandidate {
            kind: PanelKind::ResearchReport,
            title: None,
            body_el,
        });
    }
    // Keep only outermost panel bodies so nested panels never duplicate content.
    let body_ids: HashSet<_> = panel_candidates.iter().map(|c| c.body_el.id()).collect();
    panel_candidates.retain(|c| {
        !c.body_el
            .ancestors()
            .any(|anc| body_ids.contains(&anc.id()))
    });

    let mut side_panels: Vec<SidePanel> = Vec::new();
    for candidate in panel_candidates {
        let cleaned = strip_invisible(&clean_children(candidate.body_el, Dialect::Gemini));
        let wrapped = wrap_paragraphs(&cleaned);
        if !substantial(&wrapped) {
            continue;
        }
        let plain = strip_invisible(&text_of(
            super::super::parse::fragment(&wrapped).root_element(),
        ))
        .trim()
        .to_owned();
        let duplicate = !plain.is_empty()
            && message_texts
                .iter()
                .any(|existing| existing == &plain || existing.contains(&plain));
        if duplicate {
            continue;
        }
        if !plain.is_empty() {
            message_texts.push(plain);
        }
        side_panels.push(SidePanel {
            kind: candidate.kind,
            title: candidate.title,
            content_html: wrapped,
        });
    }

    let has_final_report = !side_panels.is_empty();
    let containers_with_real_user: HashSet<usize> = turns
        .iter()
        .filter(|turn| turn.is_user && turn.plain.chars().count() > 24)
        .map(|turn| turn.container_idx)
        .collect();
    if has_final_report {
        for turn in &mut turns {
            if let Some(mr) = turn.model_resp {
                turn.is_workflow = is_gemini_workflow_boilerplate(
                    mr,
                    &turn.plain,
                    &panel_titles,
                    turn.entry_chip_label.is_some(),
                    containers_with_real_user.contains(&turn.container_idx),
                );
            }
        }
    }
    let workflow_containers: HashSet<usize> = turns
        .iter()
        .filter(|turn| turn.is_workflow)
        .map(|turn| turn.container_idx)
        .collect();

    // Determine whether this conversation has substantive chat replies outside
    // pure Deep Research workflow cards (Hybrid Mode vs Pure Deep Research Mode).
    let has_substantive_chat_reply = turns.iter().any(|turn| !turn.is_user && !turn.is_workflow);

    let mut messages: Vec<Message> = Vec::new();
    let mut kept_first_user = false;
    for turn in turns {
        if has_final_report {
            if turn.is_workflow {
                // In Hybrid Mode, if the immediately preceding kept message is a
                // user prompt whose workflow produced an entry-chip report card,
                // preserve the chip's verbatim title/timestamp as a concise quote
                // so the exchange does not dangle unanswered before follow-up Q&A.
                if has_substantive_chat_reply
                    && let Some(chip) = turn.entry_chip_label
                    && messages.last().is_some_and(|m| m.is_user)
                {
                    let mut quote_html = String::from("<blockquote><p>");
                    escaped(&chip, &mut quote_html);
                    quote_html.push_str("</p></blockquote>");
                    messages.push(Message {
                        author: "Gemini".into(),
                        is_user: false,
                        plain: chip,
                        content_html: quote_html,
                    });
                }
                continue;
            }
            // Clicking "Start research" on the plan card generates a follow-up
            // container whose user bubble is just a short synthetic trigger
            // paired with the Deep Research completion card; drop it once the
            // real initial user prompt has already been kept.
            if turn.is_user
                && kept_first_user
                && workflow_containers.contains(&turn.container_idx)
                && turn.plain.chars().count() <= 24
            {
                continue;
            }
        }
        if turn.is_user {
            kept_first_user = true;
        }
        if !substantial(&turn.content_html) {
            continue;
        }
        messages.push(Message {
            author: turn.author.into(),
            is_user: turn.is_user,
            plain: turn.plain,
            content_html: turn.content_html,
        });
    }

    if messages.is_empty() && side_panels.is_empty() {
        return None;
    }

    let mut sources = Vec::new();
    let mut seen_hrefs = HashSet::new();
    for item in root.select(&super::super::selector(
        "browse-item a[href], source-list a[href], sources-list a[href], inline-source-card a[href], .sources-container a[href]",
    )) {
        let Some(href) = item
            .value()
            .attribute("href")
            .map(str::trim)
            .filter(|h| h.starts_with("http://") || h.starts_with("https://"))
        else {
            continue;
        };
        if !seen_hrefs.insert(href.to_owned()) {
            continue;
        }
        let domain = text_at(item, ".domain").unwrap_or_default();
        let title = text_at(item, ".title")
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| text_of(item));
        let label = match (domain.is_empty(), title.is_empty()) {
            (false, false) => format!("{domain}: {title}"),
            (true, false) => title,
            (false, true) => domain,
            (true, true) => continue,
        };
        sources.push(SourceLink {
            href: href.to_owned(),
            label,
        });
    }

    let title = page_title(document)
        .map(|t| {
            t.strip_suffix(" - Google Gemini")
                .or_else(|| t.strip_suffix(" - Gemini"))
                .or_else(|| t.strip_suffix(" | Google Gemini"))
                .or_else(|| t.strip_suffix(" | Gemini"))
                .unwrap_or(&t)
                .trim()
                .to_owned()
        })
        .filter(|t| !t.is_empty() && t != "Gemini" && t != "Google Gemini")
        .or_else(|| text_at(root, ".title-text"))
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Gemini Conversation".into());

    build_conversation("gemini", "Gemini", title, messages, side_panels, sources)
}

pub(super) fn read_grok(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let container_sel =
        super::super::selector(".relative.group.flex.flex-col.justify-center.w-full");
    let containers: Vec<ElementRef<'_>> = root.select(&container_sel).collect();

    let mut messages = Vec::new();
    let mut sources = Vec::new();
    let mut first_user_text: Option<String> = None;

    for container in containers {
        let is_user = has_class(container, "items-end");
        let is_grok = has_class(container, "items-start");
        if !is_user && !is_grok {
            continue;
        }
        let Some(bubble) = first(container, ".message-bubble") else {
            continue;
        };
        if is_user {
            let raw = extract_user_prompt_text(bubble);
            let has_text = !is_blank_visible(&raw);
            let content_html = if has_text {
                format_user_prompt_html(&raw, bubble, Dialect::Grok)
            } else {
                // Preserve image-only user prompts instead of dropping them.
                wrap_paragraphs(&strip_invisible(&clean_children(bubble, Dialect::Grok)))
            };
            if !substantial(&content_html) && !content_html.contains("<img") {
                continue;
            }
            let trimmed = if has_text {
                raw.trim().to_owned()
            } else {
                String::new()
            };
            if first_user_text.is_none() && !trimmed.is_empty() {
                first_user_text = Some(trimmed.clone());
            }
            messages.push(Message {
                author: "You".into(),
                is_user: true,
                plain: trimmed,
                content_html,
            });
        } else {
            let cleaned = clean_children(bubble, Dialect::Grok);
            let with_refs = collect_grok_citations(&cleaned, &mut sources);
            if !substantial(&with_refs) {
                continue;
            }
            let wrapped = wrap_paragraphs(&with_refs);
            let plain = strip_invisible(&text_of(
                super::super::parse::fragment(&wrapped).root_element(),
            ))
            .trim()
            .to_owned();
            messages.push(Message {
                author: "Grok".into(),
                is_user: false,
                plain,
                content_html: wrapped,
            });
        }
    }

    let title = page_title(document)
        .filter(|t| t != "Grok" && !t.starts_with("Grok by "))
        .map(|t| t.strip_suffix(" - Grok").unwrap_or(&t).trim().to_owned())
        .filter(|t| !t.is_empty())
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Grok Conversation".into());

    build_conversation("grok", "Grok", title, messages, Vec::new(), sources)
}

#[cfg(test)]
mod tests {
    use crate::formats::html::extract_html;

    #[test]
    fn chatgpt_share_page_extracts_turns_and_strips_chrome() {
        let html = r#"<html><head><title>Rust Ownership Explained</title></head><body>
            <nav><a href="/">New chat</a><button>Sign up</button></nav>
            <main>
              <article data-testid="conversation-turn-1">
                <h5 class="sr-only">You said:</h5>
                <div data-message-author-role="user">
                  <div class="whitespace-pre-wrap">Explain Rust borrowing rules briefly.</div>
                </div>
              </article>
              <article data-testid="conversation-turn-2">
                <h6 class="sr-only">ChatGPT said:</h6>
                <div data-message-author-role="assistant">
                  <div class="markdown">
                    <p>You can have either one mutable reference or any number of immutable references.<span><a href="https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html#:~:text=mutable%20reference" target="_blank" rel="noopener">doc.rust-lang.org</a></span></p>
                    <pre><code class="language-rust">let s = String::from("hi");</code></pre>
                    <span data-state="closed">hidden tooltip</span>
                  </div>
                  <button>Copy code</button>
                </div>
              </article>
            </main></body></html>"#;
        let doc = extract_html(html, Some("https://chatgpt.com/share/abc-123")).unwrap();
        assert!(
            doc.markdown.starts_with("# Rust Ownership Explained"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**You said**"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("Explain Rust borrowing rules briefly."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**ChatGPT said**"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("one mutable reference"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("```rust"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("New chat"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("Copy code"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("hidden tooltip"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "ChatGPT");
        assert_eq!(doc.metadata["message_count"], 2);
        assert!(doc.markdown.contains("## Sources"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("doc.rust-lang.org — mutable reference"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn percent_decode_handles_non_ascii_after_percent_without_panicking() {
        let decoded = super::percent_decode_utf8("50%中%20ok%a中");
        assert_eq!(decoded, "50%中 ok%a中");
    }

    #[test]
    fn claude_share_page_extracts_user_and_assistant_turns() {
        let html = r#"<html><head><title>SQLite WAL Mode - Claude</title></head><body>
            <header><button>Share</button></header>
            <div data-testid="user-message"><p>Why use WAL mode in SQLite?</p></div>
            <div class="font-claude-response">
              <div class="standard-markdown">
                <p>WAL allows concurrent readers while a writer appends frames.</p>
              </div>
              <button>Retry</button>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://claude.ai/share/xyz")).unwrap();
        assert!(
            doc.markdown.starts_with("# SQLite WAL Mode"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**You**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Why use WAL mode in SQLite?"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**Claude**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("concurrent readers"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Retry"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "Claude");
    }

    #[test]
    fn gemini_share_page_extracts_turns_tables_and_sources() {
        let html = r#"<html><head><title>Gemini</title></head><body>
            <span class="title-text">HTTP/3 Overview</span>
            <div class="conversation-container">
              <user-query><div class="query-text">Compare HTTP/2 and HTTP/3.</div></user-query>
              <model-response>
                <div class="model-response-text">
                  <div class="markdown">
                    <p>HTTP/3 runs over QUIC instead of TCP.</p>
                    <div class="table-content"><table><thead><tr><th>Proto</th><th>Transport</th></tr></thead><tbody><tr><td>HTTP/2</td><td>TCP</td></tr><tr><td>HTTP/3</td><td>QUIC</td></tr></tbody></table></div>
                  </div>
                </div>
              </model-response>
            </div>
            <browse-item><a href="https://datatracker.ietf.org/doc/html/rfc9114"><span class="domain">ietf.org</span><span class="title">RFC 9114</span></a></browse-item>
        </body></html>"#;
        let doc = extract_html(html, Some("https://gemini.google.com/share/123")).unwrap();
        assert!(
            doc.markdown.starts_with("# HTTP/3 Overview"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**You**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**Gemini**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("QUIC"), "{}", doc.markdown);
        assert!(doc.markdown.contains("## Sources"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("[ietf.org: RFC 9114](https://datatracker.ietf.org/doc/html/rfc9114)"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Gemini");
    }

    #[test]
    fn gemini_saved_page_uses_html_title_and_strips_cdk_visually_hidden_speaker_prefixes() {
        let html = r#"<!-- saved from url=(0034)https://gemini.google.com/app/test -->
        <html><head><title>未来硬技能指南 - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <span class="cdk-visually-hidden">你说</span>
                <p>未来十年，必须掌握的硬技能有哪些？</p>
              </div>
            </user-query>
            <model-response>
              <span class="cdk-visually-hidden">Gemini 说</span>
              <div class="model-response-text">
                <div class="markdown">
                  <span class="cdk-visually-hidden">Gemini 说</span>
                  <p>建议围绕系统集成与工程能力构建护城河。</p>
                </div>
              </div>
            </model-response>
          </div>
        </body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(
            doc.markdown.starts_with("# 未来硬技能指南\n"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**You**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("未来十年，必须掌握的硬技能有哪些？"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("你说"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("Gemini 说"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**Gemini**"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "Gemini");
    }

    #[test]
    fn gemini_deep_research_extracts_immersive_report_panel_and_strips_toolbar() {
        let html = r#"<!-- saved from url=(0042)https://gemini.google.com/app/deep-res-123 -->
        <html><head><title>视频创作双轨蓝图 - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <span class="cdk-visually-hidden">你说</span>
                <p>请做一次视频创作双轨深度调研。</p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text">
                <div class="markdown">
                  <p>I've completed your research. Feel free to ask me follow-up questions or request changes.</p>
                </div>
              </div>
            </model-response>
          </div>
          <deep-research-immersive-panel>
            <deep-research-header role="toolbar">
              <span>2026视频创作双轨技能体系调研</span>
              <button>目录</button>
              <button>分享和导出</button>
              <button>创建</button>
            </deep-research-header>
            <div class="markdown markdown-main-panel">
              <h1>2026 年视频创作双轨实战调研：传统视听精髓与 AI Agent Skills</h1>
              <p>截至 2026 年底，<strong>“传统影视工业沉淀的视听语法”</strong>成为驾驭视频生成模型的最高杠杆。<source-inline-chip><span>v</span></source-inline-chip></p>
              <h2>一、传统专业视频制作的高口碑精髓</h2>
              <p>无论生成模型与剪辑软件如何迭代，观众大脑处理视听信息的生理与心理机制并未改变。</p>
            </div>
          </deep-research-immersive-panel>
        </body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(
            doc.markdown.starts_with("# 视频创作双轨蓝图\n"),
            "{}",
            doc.markdown
        );
        // Intermediate Deep Research completion handoff bubble is stripped once the
        // final report panel is extracted, while the full report is attributed cleanly.
        assert!(
            !doc.markdown.contains("I've completed your research."),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**Gemini**"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("2026 年视频创作双轨实战调研：传统视听精髓与 AI Agent Skills"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("一、传统专业视频制作的高口碑精髓"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("观众大脑处理视听信息的生理与心理机制并未改变"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("分享和导出"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("目录"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "Gemini");
    }

    #[test]
    fn gemini_deep_research_fences_structured_prompt_and_strips_plan_boilerplate() {
        let html = r#"<!-- saved from url=(0042)https://gemini.google.com/app/deep-res-456 -->
        <html><head><title>现金赛事广谱调研 - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <span class="cdk-visually-hidden">你说</span>
                <p>请开展一次深度调研，整理含现金奖金的公开赛事。</p>
                <p>### 重要前提</p>
                <p>- **不要以 AI 作为检索主题**</p>
                <p>1. **摄影 / 航拍**</p>
                <p>2. **设计 / 文创**</p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text">
                <div class="markdown">
                  <p>这是我拟定的方案。如果你需要进行任何改动，请在我开始研究前告诉我。</p>
                  <p>研究网站</p>
                  <p>分析结果</p>
                  <p>生成报告</p>
                  <p>只需要几分钟就可以准备好</p>
                </div>
              </div>
            </model-response>
          </div>
          <div class="conversation-container">
            <model-response>
              <div class="model-response-text">
                <div class="markdown">
                  <p>I've completed your research. Feel free to ask me follow-up questions or request changes.</p>
                  <p>含现金公开赛事全景调研</p>
                  <p>12月18日 09:16</p>
                </div>
              </div>
            </model-response>
          </div>
          <deep-research-immersive-panel>
            <div class="markdown markdown-main-panel">
              <h1>2026年12月—2027年12月全球及中国大陆多元化现金公开赛事全景调研报告</h1>
              <p>本报告共收录 58 项真实可核验赛事。</p>
            </div>
          </deep-research-immersive-panel>
        </body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert!(doc.markdown.contains("```markdown\n"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("### 重要前提\n\n- **不要以 AI 作为检索主题**"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("\\*\\*"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("这是我拟定的方案"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("只需要几分钟就可以准备好"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("I've completed your research."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("本报告共收录 58 项真实可核验赛事。"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn gemini_deep_research_drops_ghost_empty_user_turn_and_matches_panel_title_in_any_language() {
        let html = r#"<!-- saved from url=(0042)https://gemini.google.com/app/deep-res-fr -->
        <html><head><title>Analyse énergétique - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <p>Rédige une analyse complète du stockage par batterie en Europe.</p>
              </div>
            </user-query>
            <model-response>
              <deep-research-confirmation-widget>
                <p>Plan de recherche proposé pour Synthèse Stockage Batterie 2026</p>
                <button>Lancer la recherche</button>
              </deep-research-confirmation-widget>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text"><p>&#8203;</p></div>
            </user-query>
            <model-response>
              <div class="model-response-text">
                <div class="markdown">
                  <p>Votre rapport est prêt : Synthèse Stockage Batterie 2026</p>
                </div>
              </div>
            </model-response>
          </div>
          <deep-research-immersive-panel>
            <deep-research-header role="toolbar">
              <span>Synthèse Stockage Batterie 2026</span>
              <button>Exporter</button>
            </deep-research-header>
            <div class="markdown markdown-main-panel">
              <h1>Stockage par batterie en Europe : bilan 2026</h1>
              <p>La capacité installée atteint un niveau record sur le réseau européen.</p>
            </div>
          </deep-research-immersive-panel>
        </body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(
            doc.markdown.matches("**You**").count(),
            1,
            "{}",
            doc.markdown
        );
        assert_eq!(
            doc.markdown.matches("**Gemini**").count(),
            1,
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Plan de recherche proposé"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Votre rapport est prêt"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("La capacité installée atteint un niveau record"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn gemini_deep_research_fallback_catches_standalone_markdown_main_panel() {
        let html = r#"<html><head><title>Canvas Report - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Draft the architecture blueprint.</p></div></user-query>
            <model-response><div class="model-response-text"><div class="markdown"><p>Report ready.</p></div></div></model-response>
          </div>
          <custom-future-panel>
            <div class="panel-header"><span>Export</span></div>
            <div class="markdown markdown-main-panel">
              <h2>Architecture Blueprint</h2>
              <p>Event-driven pipeline separating ingestion from rendering.</p>
            </div>
          </custom-future-panel>
        </body></html>"#;
        let doc = extract_html(html, Some("https://gemini.google.com/app/canvas-1")).unwrap();
        assert!(
            doc.markdown.contains("Architecture Blueprint"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Event-driven pipeline separating ingestion from rendering."),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Export"), "{}", doc.markdown);
    }

    #[test]
    fn grok_share_page_extracts_bubbles_and_drops_deepsearch_chrome() {
        let html = r#"<html><head><title>Orbital Mechanics - Grok</title></head><body>
            <div class="relative group flex flex-col justify-center w-full items-end">
              <div class="message-bubble">What is delta-v?</div>
            </div>
            <div class="relative group flex flex-col justify-center w-full items-start">
              <div class="message-bubble">
                <div class="relative border border-border-l1 bg-surface-base">DeepSearch 12 sources</div>
                <p>Delta-v measures the impulse per unit spacecraft mass needed for a maneuver.</p>
              </div>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://grok.com/share/abc")).unwrap();
        assert!(
            doc.markdown.starts_with("# Orbital Mechanics"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**You**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("What is delta-v?"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**Grok**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("impulse per unit spacecraft mass"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("DeepSearch 12 sources"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Grok");

        // Also works on x.com/i/grok without hijacking normal x.com tweets.
        let xgrok = extract_html(html, Some("https://x.com/i/grok/share/abc")).unwrap();
        assert_eq!(xgrok.metadata["site"], "Grok");
    }

    #[test]
    fn chatgpt_and_claude_extract_side_panels_and_fence_structured_prompts() {
        let chatgpt = r#"<html><head><title>Canvas Spec</title></head><body>
          <article data-testid="conversation-turn-1">
            <div data-message-author-role="user">
              <div class="whitespace-pre-wrap"><p>Draft the spec.</p><p>### Requirements</p><p>- **Zero downtime**</p></div>
            </div>
          </article>
          <article data-testid="conversation-turn-2">
            <div data-message-author-role="assistant"><div class="markdown"><p>I opened the spec in Canvas.</p></div></div>
          </article>
          <div data-testid="canvas-panel">
            <div class="ProseMirror"><h2>Zero-Downtime Rollout Spec</h2><p>Use blue/green draining with health probes.</p></div>
          </div>
        </body></html>"#;
        let doc = extract_html(chatgpt, Some("https://chatgpt.com/c/abc")).unwrap();
        assert!(doc.markdown.contains("```markdown\n"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Zero-Downtime Rollout Spec"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("blue/green draining"),
            "{}",
            doc.markdown
        );

        let claude = r#"<html><head><title>Artifact Spec - Claude</title></head><body>
          <div data-testid="user-message"><p>### Checklist</p><p>- **Audit all readers**</p></div>
          <div class="font-claude-response"><div class="standard-markdown"><p>Created the audit artifact.</p></div></div>
          <div data-testid="artifact-panel"><div class="standard-markdown"><h2>Site Reader Audit</h2><p>All readers verified structurally.</p></div></div>
        </body></html>"#;
        let cdoc = extract_html(claude, Some("https://claude.ai/chat/123")).unwrap();
        assert!(cdoc.markdown.contains("```markdown\n"), "{}", cdoc.markdown);
        assert!(
            cdoc.markdown.contains("## Conversation"),
            "{}",
            cdoc.markdown
        );
        assert!(
            cdoc.markdown.contains("**Claude · Artifact**"),
            "{}",
            cdoc.markdown
        );
        assert!(
            cdoc.markdown.contains("## Site Reader Audit"),
            "{}",
            cdoc.markdown
        );
        assert!(
            cdoc.markdown.contains("All readers verified structurally."),
            "{}",
            cdoc.markdown
        );
    }

    #[test]
    fn gemini_hybrid_conversation_and_deep_research_preserves_aria_hidden_queries_and_clean_toc() {
        let html = r#"<!-- saved from url=(0042)https://gemini.google.com/app/hybrid-gold -->
        <html><head><title>宏观金属趋势分析 - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <h5 class="cdk-visually-hidden">你说 深度调研本周宏观金属走势</h5>
                <p class="query-text-line" aria-hidden="true"><span>深度调研本周宏观金属走势</span></p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>这是该主题的研究方案。如果你需要进行更新，请告诉我。</p>
                <deep-research-confirmation-widget><p>宏观金属周度研判</p></deep-research-confirmation-widget>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <h5 class="cdk-visually-hidden">你说 开始研究</h5>
                <p class="query-text-line" aria-hidden="true"><span>开始研究</span></p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>I've completed your research. Feel free to ask me follow-up questions or request changes.</p>
                <immersive-entry-chip><span>宏观金属周度研判</span><span>12月7日 14:53</span><button>打开</button></immersive-entry-chip>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text collapsed">
                <p class="query-text-line"><span>“内盘早盘报价上涨2%。”</span></p>
                <p class="query-text-line"><span>--- 从这个信息点看，是不是可以打时间差？</span></p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <h3>一、为什么不是时间差？</h3>
                <p>实际机制属于情绪均值回归<source-footnote><sup><source-inline-chip><span>1</span></source-inline-chip></sup></source-footnote>。</p>
                <h3>二、实战约束条件</h3>
                <p>手续费与滑点直接覆盖波动空间。</p>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <h5 class="cdk-visually-hidden">你说 总结报告核心结论</h5>
                <p class="query-text-line" aria-hidden="true"><span>总结报告核心结论</span></p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <h3>一、核心区间预测</h3>
                <p>短期维持宽幅震荡格局<sup><source-inline-chip><span>2</span></source-inline-chip></sup>。</p>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <h5 class="cdk-visually-hidden">你说 根据最新数据更新上述报告</h5>
                <p class="query-text-line" aria-hidden="true"><span>根据最新数据更新上述报告</span></p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>好的，我已结合截至12月11日的最新利率决议与通胀数据，为您更新完整报告与图表。</p>
                <immersive-entry-chip><span>宏观金属周度研判</span><span>12月11日 16:27</span></immersive-entry-chip>
              </div></div>
            </model-response>
          </div>
          <deep-research-immersive-panel>
            <deep-research-header role="toolbar"><span>宏观金属周度研判</span><button>分享和导出</button></deep-research-header>
            <div class="markdown markdown-main-panel">
              <h1>2026年12月宏观金属深度调研报告（12月11日更新）</h1>
              <h2>一、宏观成因与定价</h2>
              <p>实际利率与库存周期主导定价。</p>
              <h2>二、下周核心变量</h2>
              <h3>事件复盘</h3>
              <p>议息会议表态偏鹰。</p>
            </div>
          </deep-research-immersive-panel>
        </body></html>"#;
        let doc = extract_html(html, None).unwrap();
        let md = &doc.markdown;
        // Sole H1 is the document title; no second H1 in body.
        assert!(md.starts_with("# 宏观金属趋势分析\n"), "{md}");
        let h1_count = md.lines().filter(|l| l.starts_with("# ")).count();
        assert_eq!(h1_count, 1, "expected exactly one H1 in output:\n{md}");
        // Hybrid sections cleanly separated.
        assert!(md.contains("## 对话记录"), "{md}");
        assert!(md.contains("**Gemini · 调研报告**"), "{md}");
        assert!(
            md.contains("## 2026年12月宏观金属深度调研报告（12月11日更新）"),
            "{md}"
        );
        // Report headings normalized H1->H2, H2->H3, H3->H4.
        assert!(md.contains("### 一、宏观成因与定价"), "{md}");
        assert!(md.contains("#### 事件复盘"), "{md}");
        // All 4 substantive user turns recovered (including aria-hidden="true" short prompts!) and fenced consistently.
        assert!(md.contains("深度调研本周宏观金属走势"), "{md}");
        assert!(
            md.contains("--- 从这个信息点看，是不是可以打时间差？"),
            "{md}"
        );
        assert!(md.contains("总结报告核心结论"), "{md}");
        assert!(md.contains("根据最新数据更新上述报告"), "{md}");
        assert!(
            !md.contains("开始研究"),
            "synthetic click should be dropped:\n{md}"
        );
        assert_eq!(
            md.matches("```text\n").count(),
            4,
            "all 4 prompts should be consistently fenced:\n{md}"
        );
        // Turn headings group Q&A replies and demote reply headings to H4 so they never collide with report H3s.
        assert!(md.contains("### 1. 深度调研本周宏观金属走势"), "{md}");
        assert!(md.contains("### 2. 内盘早盘报价上涨2%。"), "{md}");
        assert!(md.contains("#### 一、为什么不是时间差？"), "{md}");
        assert!(md.contains("#### 一、核心区间预测"), "{md}");
        // Turn 1's entry chip preserved as concise quote under Exchange 1; Turn 4's real update summary preserved.
        assert!(md.contains("> 宏观金属周度研判 · 12月7日 14:53"), "{md}");
        assert!(md.contains("为您更新完整报告与图表"), "{md}");
        // Zero leaked empty <sup></sup> tags or workflow boilerplate.
        assert!(!md.contains("<sup></sup>"), "{md}");
        assert!(!md.contains("这是该主题的研究方案"), "{md}");
        assert!(!md.contains("I've completed your research"), "{md}");
        assert_eq!(doc.metadata["report_count"], 1);
    }

    #[test]
    fn conversations_preserve_zwj_indentation_lists_nested_fences_and_provider_edge_cases() {
        // 1. Citation label splits on raw comma BEFORE percent-decoding.
        assert_eq!(
            super::format_citation_label(
                "https://www.example.org/doc#:~:text=Hello%2C%20world,ending"
            ),
            "example.org — Hello, world..."
        );

        // 2. ZWJ emoji, <pre> indentation, <ul>/<ol> markers, nested ``` inside prompt,
        // and genuine Gemini replies mentioning panel title or 分析结果/生成报告 survive intact.
        let gemini = r#"<!-- saved from url=(0042)https://gemini.google.com/app/fidelity -->
        <html><head><title>Fidelity Check - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text">
                <p>Family emoji: 👨‍👩‍👧</p>
                <pre>  if (ok) {
    return 1;
  }</pre>
                <ul><li>Alpha</li><li>Beta</li></ul>
                <ol><li>First</li><li>Second</li></ol>
                <p>```rust</p>
                <p>fn main() {}</p>
                <p>```</p>
              </div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>I corrected the totals in Budget review after re-checking every quarterly row.</p>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query>
              <div class="query-text"><p>请详细解释分析结果与生成报告之间的数据校验流程，并列出每个阶段的输入输出。</p></div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>在完整的数据流中，分析结果会先经过口径对齐、去重和异常值排查，然后再进入生成报告阶段输出最终图表与结论。这一段是正文回复，超过两百字并且包含完整的工程解释，不能因为同时出现分析结果和生成报告这两个词就被误判为 Deep Research 的计划卡片而被删除。同时，所有关键指标都会保留可溯源的原始时间戳与版本信息，方便后续复核与审计。</p>
              </div></div>
            </model-response>
          </div>
          <deep-research-immersive-panel>
            <deep-research-header role="toolbar"><span>Budget review</span></deep-research-header>
            <div class="markdown markdown-main-panel">
              <h1>Budget review 2026</h1>
              <p>Annual consolidated numbers across divisions.</p>
            </div>
          </deep-research-immersive-panel>
        </body></html>"#;
        let doc = extract_html(gemini, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("👨‍👩‍👧"), "ZWJ emoji must stay intact:\n{md}");
        assert!(
            md.contains("  if (ok) {\n    return 1;\n  }"),
            "<pre> indentation must stay verbatim:\n{md}"
        );
        assert!(
            md.contains("- Alpha\n- Beta"),
            "ul markers must stay:\n{md}"
        );
        assert!(
            md.contains("1. First\n2. Second"),
            "ol markers must stay:\n{md}"
        );
        assert!(
            md.contains("````markdown\n") || md.contains("````text\n"),
            "prompt with nested ``` must use 4+ backticks:\n{md}"
        );
        assert!(
            md.contains("I corrected the totals in Budget review"),
            "genuine follow-up mentioning report title must NOT be deleted:\n{md}"
        );
        assert!(
            md.contains("不能因为同时出现分析结果和生成报告这两个词就被误判"),
            "long reply mentioning 分析结果 + 生成报告 must NOT be deleted:\n{md}"
        );

        // 3. Claude bare <pre> artifact preserves its code block, and Grok image-only user prompt survives.
        let claude_pre = r#"<html><head><title>Code Artifact - Claude</title></head><body>
          <div data-testid="user-message"><p>Write a tiny helper.</p></div>
          <div class="font-claude-response"><div class="standard-markdown"><p>Here it is in the artifact.</p></div></div>
          <div data-testid="code-artifact"><pre><code>fn add(a: i32, b: i32) -> i32 {
    a + b
}</code></pre></div>
        </body></html>"#;
        let cdoc = extract_html(claude_pre, Some("https://claude.ai/chat/art")).unwrap();
        assert!(
            cdoc.markdown.contains("```"),
            "Claude <pre> artifact must stay fenced:\n{}",
            cdoc.markdown
        );
        assert!(cdoc.markdown.contains("    a + b"), "{}", cdoc.markdown);

        let grok_img = r#"<html><head><title>Vision - Grok</title></head><body>
          <div class="relative group flex flex-col justify-center w-full items-end">
            <div class="message-bubble"><img src="https://img.example.test/chart.png" alt="Chart"></div>
          </div>
          <div class="relative group flex flex-col justify-center w-full items-start">
            <div class="message-bubble"><p>The chart trends upward in Q4.</p></div>
          </div>
        </body></html>"#;
        let gdoc = extract_html(grok_img, Some("https://grok.com/share/img")).unwrap();
        assert!(
            gdoc.markdown
                .contains("![Chart](https://img.example.test/chart.png)"),
            "{}",
            gdoc.markdown
        );
        assert!(
            gdoc.markdown.contains("The chart trends upward in Q4."),
            "{}",
            gdoc.markdown
        );
    }

    #[test]
    fn gemini_strips_followup_prompt_cards_and_trailing_leadin_without_false_positives() {
        // 1. Live DOM with follow-up prompt chips outside `.markdown` + `<hr>` + colon lead-in.
        let with_chips = r#"<!-- saved from url=(0045)https://gemini.google.com/app/a06324e5eaafe41e -->
        <html><head><title>未来硬技能指南 - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query>
              <div class="query-text"><p>如何构建商业获客闭环？</p></div>
            </user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <h3>四、商业获客闭环</h3>
                <ol>
                  <li>公开发布架构折中与排障复盘。</li>
                  <li>卡位生态上下游转介绍节点。</li>
                </ol>
                <hr>
                <p>补齐商业与交付闭环后，我们可以任选一个切口做实战推演或模板沉淀：</p>
              </div></div>
              <div class="response-footer">
                <button>模拟实战：拆解一个模糊AI需求的诊断与三档报价</button>
                <button>生成一份AI与云交付项目的防越界SOW核心条款模板</button>
                <button>制定技术军火库与商业获客双线并行的12个月行动表</button>
              </div>
              <message-actions role="toolbar"><button>Copy</button></message-actions>
            </model-response>
          </div>
        </body></html>"#;
        let doc = extract_html(with_chips, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("卡位生态上下游转介绍节点"), "{md}");
        assert!(
            !md.contains("补齐商业与交付闭环后"),
            "trailing follow-up lead-in should be stripped:\n{md}"
        );
        assert!(
            !md.contains("模拟实战：拆解一个模糊AI需求"),
            "follow-up prompt buttons must not leak:\n{md}"
        );
        assert!(
            !md.trim_end().ends_with("---"),
            "preceding <hr> divider before follow-up lead-in should also be removed:\n{md}"
        );

        // 2. Snapshot where follow-up cards were outside the captured markdown,
        // leaving only the dangling `<hr>` + explicit offer lead-in.
        let stripped_snapshot = r#"<!-- saved from url=(0045)https://gemini.google.com/app/snapshot-only -->
        <html><head><title>Snapshot - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Summarize the rollout.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>The phased rollout completes in three weekly milestones.</p>
                <hr>
                <p>补齐商业与交付闭环后，我们可以任选一个切口做实战推演或模板沉淀：</p>
              </div></div>
            </model-response>
          </div>
        </body></html>"#;
        let doc2 = extract_html(stripped_snapshot, None).unwrap();
        assert!(
            doc2.markdown
                .contains("The phased rollout completes in three weekly milestones."),
            "{}",
            doc2.markdown
        );
        assert!(
            !doc2.markdown.contains("我们可以任选一个切口"),
            "orphaned follow-up lead-in must be cleaned:\n{}",
            doc2.markdown
        );

        // 3. Widget-driven stripping where the lead-in does NOT match widget-free phrases
        // (proving widget detection actually drives stripping) AND data-test-id suggestion
        // spans are cleaned by Dialect::Gemini.
        let widget_driven = r#"<!-- saved from url=(0045)https://gemini.google.com/app/widget-driven -->
        <html><head><title>Widget Driven - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Summarize the migration steps.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Complete schema validation before switching production traffic.</p>
                <p>Based on this rollout plan, here are related topics to explore:</p>
              </div></div>
              <div data-test-id="follow-up-suggestions"><span>Draft rollback checklist for step 2</span><span>Compare canary timings</span></div>
            </model-response>
          </div>
        </body></html>"#;
        let doc_wd = extract_html(widget_driven, None).unwrap();
        assert!(
            doc_wd
                .markdown
                .contains("Complete schema validation before switching production traffic."),
            "{}",
            doc_wd.markdown
        );
        assert!(
            !doc_wd
                .markdown
                .contains("here are related topics to explore"),
            "widget-backed colon lead-in should be stripped:\n{}",
            doc_wd.markdown
        );
        assert!(
            !doc_wd.markdown.contains("Draft rollback checklist"),
            "data-test-id suggestion widget must not leak:\n{}",
            doc_wd.markdown
        );

        // 4. Multi-response isolation: two sibling `<model-response>` turns in ONE
        // conversation-container where ONLY the second has suggestion chips.
        // Turn 1's trailing colon paragraph MUST NOT be stripped by turn 2's chips.
        let multi_response = r#"<!-- saved from url=(0045)https://gemini.google.com/app/multi-resp -->
        <html><head><title>Multi Response - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Explain stage one and stage two.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Stage one initializes the local cache.</p>
                <p>Key invariant verified before handoff:</p>
              </div></div>
            </model-response>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Stage two commits the snapshot.</p>
                <p>Based on this architecture, try one of the prompts below:</p>
              </div></div>
              <div class="response-footer">
                <button>Trace stage two crash recovery under disk full</button>
                <button>Benchmark snapshot latency at 10k items</button>
              </div>
            </model-response>
          </div>
        </body></html>"#;
        let doc_multi = extract_html(multi_response, None).unwrap();
        assert!(
            doc_multi
                .markdown
                .contains("Key invariant verified before handoff:"),
            "turn 1 must NOT be affected by turn 2's suggestion chips:\n{}",
            doc_multi.markdown
        );
        assert!(
            !doc_multi.markdown.contains("try one of the prompts below:"),
            "turn 2's own lead-in should be stripped:\n{}",
            doc_multi.markdown
        );

        // 5. Negative preservation: bold labels, concluding technical questions (even with
        // widgets and <hr>), colon lists, and normal concluding sentences must NEVER be stripped.
        let preserve = r#"<!-- saved from url=(0045)https://gemini.google.com/app/preserve-prose -->
        <html><head><title>Preserve Prose - Google Gemini</title></head><body>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Give the field label.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Use this exact field label, including punctuation.</p>
                <p><strong>Next step:</strong></p>
              </div></div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Analyze deployment failure.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Consider the following failure scenario.</p>
                <hr>
                <p>What happens if the database fails during deployment?</p>
              </div></div>
              <div class="response-footer">
                <button>Explain automatic primary failover thresholds</button>
                <button>Show read-replica promotion sequence</button>
              </div>
            </model-response>
          </div>
          <div class="conversation-container">
            <user-query><div class="query-text"><p>Give the checklist.</p></div></user-query>
            <model-response>
              <div class="model-response-text"><div class="markdown">
                <p>Please check the following items:</p>
                <ul><li>Verify TLS certificates.</li><li>Rotate API tokens.</li></ul>
                <p>All production checks are complete.</p>
              </div></div>
            </model-response>
          </div>
        </body></html>"#;
        let doc3 = extract_html(preserve, None).unwrap();
        assert!(
            doc3.markdown.contains("**Next step:**"),
            "bold label without widgets must survive:\n{}",
            doc3.markdown
        );
        assert!(
            doc3.markdown
                .contains("What happens if the database fails during deployment?"),
            "concluding technical question must survive even with widgets and <hr>:\n{}",
            doc3.markdown
        );
        assert!(
            doc3.markdown.contains("Please check the following items:"),
            "{}",
            doc3.markdown
        );
        assert!(
            doc3.markdown
                .contains("All production checks are complete."),
            "{}",
            doc3.markdown
        );
    }
}
