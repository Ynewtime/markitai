//! AI conversation share pages: ChatGPT, Claude, Gemini, and Grok.
//!
//! Adapted from Obsidian's MIT-licensed Defuddle conversation extractors.
//! Each reader extracts the turn-by-turn user and assistant messages from
//! rendered or saved HTML, strips screen-reader prefixes, copy buttons, and
//! page chrome, and formats the conversation with clear bold speaker headers
//! and `<hr>` dividers between turns.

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
    content_html: String,
}

struct SourceLink {
    href: String,
    label: String,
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

fn wrap_paragraphs(raw: &str) -> String {
    let cleaned = raw.replace('\u{200B}', "");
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

fn plain_text_paragraphs(text: &str) -> String {
    let mut out = String::new();
    for para in text
        .replace('\u{200B}', "")
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        out.push_str("<p>");
        escaped(para, &mut out);
        out.push_str("</p>");
    }
    if out.is_empty() {
        let single = text.replace('\u{200B}', "");
        let single = single.trim();
        if !single.is_empty() {
            out.push_str("<p>");
            escaped(single, &mut out);
            out.push_str("</p>");
        }
    }
    out
}

fn build_conversation(
    reader: &'static str,
    site: &'static str,
    title: String,
    messages: Vec<Message>,
    sources: Vec<SourceLink>,
) -> Option<Article> {
    if messages.is_empty() {
        return None;
    }
    let count = messages.len();
    let mut body = String::new();
    for (idx, msg) in messages.into_iter().enumerate() {
        if idx > 0 {
            body.push_str("<hr>");
        }
        if !msg.author.is_empty() {
            body.push_str("<p><strong>");
            escaped(&msg.author, &mut body);
            body.push_str("</strong></p>");
        }
        body.push_str(&msg.content_html);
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
    metadata.insert("message_count".into(), Value::from(count));

    Some(Article {
        reader,
        title,
        site: Some(site.into()),
        body,
        metadata,
        ..Article::default()
    })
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
    let decoded = percent_decode_utf8(raw_frag).replace("%2C", ",");
    let parts: Vec<&str> = decoded.split(',').collect();
    let first = parts.first().map(|s| s.trim()).unwrap_or("");
    if first.is_empty() {
        domain
    } else if parts.len() > 1 {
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

        let role = msg_els
            .first()
            .and_then(|el| el.value().attribute("data-message-author-role"))
            .unwrap_or("");

        let author = sr_author.unwrap_or_else(|| match role {
            "user" => "You".into(),
            "assistant" => "ChatGPT".into(),
            other if !other.is_empty() => other.to_owned(),
            _ => "Message".into(),
        });

        let mut parts = Vec::new();
        if msg_els.is_empty() {
            let cleaned = collect_chatgpt_citations(*turn, &mut sources);
            if substantial(&cleaned) {
                parts.push(wrap_paragraphs(&cleaned));
            }
        } else {
            for msg_el in &msg_els {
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
        }

        let content_html = parts.join("\n");
        if content_html.trim().is_empty() {
            continue;
        }
        if role == "user" && first_user_text.is_none() {
            let txt = msg_els
                .first()
                .map(|el| text_of(*el))
                .unwrap_or_else(|| text_of(*turn));
            if !txt.is_empty() {
                first_user_text = Some(txt);
            }
        }
        messages.push(Message {
            author,
            content_html,
        });
    }

    let title = page_title(document)
        .filter(|t| t != "ChatGPT")
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "ChatGPT Conversation".into());

    build_conversation("chatgpt", "ChatGPT", title, messages, sources)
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

    let md_sel = super::super::selector(".standard-markdown");
    for node in nodes {
        let testid = node.value().attribute("data-testid").unwrap_or("");
        let (author, cleaned) = if testid == "user-message" {
            if first_user_text.is_none() {
                let t = text_of(node);
                if !t.is_empty() {
                    first_user_text = Some(t);
                }
            }
            ("You", clean_children(node, Dialect::Plain))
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
            ("Claude", html)
        } else {
            continue;
        };

        if !substantial(&cleaned) {
            continue;
        }
        messages.push(Message {
            author: author.into(),
            content_html: wrap_paragraphs(&cleaned),
        });
    }

    let title = page_title(document)
        .filter(|t| t != "Claude")
        .map(|t| t.strip_suffix(" - Claude").unwrap_or(&t).trim().to_owned())
        .filter(|t| !t.is_empty())
        .or_else(|| text_at(root, "header .font-tiempos"))
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Claude Conversation".into());

    build_conversation("claude", "Claude", title, messages, Vec::new())
}

pub(super) fn read_gemini(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let container_sel = super::super::selector("div.conversation-container");
    let containers: Vec<ElementRef<'_>> = root.select(&container_sel).collect();
    if containers.is_empty() {
        return None;
    }

    let mut messages = Vec::new();
    let mut first_user_text: Option<String> = None;

    for container in &containers {
        if let Some(user_query) = first(*container, "user-query") {
            let query_el = first(user_query, ".query-text").unwrap_or(user_query);
            let cleaned = clean_children(query_el, Dialect::Plain);
            if substantial(&cleaned) {
                if first_user_text.is_none() {
                    let t = text_of(query_el);
                    if !t.is_empty() {
                        first_user_text = Some(t);
                    }
                }
                messages.push(Message {
                    author: "You".into(),
                    content_html: wrap_paragraphs(&cleaned),
                });
            }
        }
        if let Some(model_resp) = first(*container, "model-response") {
            let content_el = first(model_resp, "#extended-response-markdown-content")
                .or_else(|| first(model_resp, ".model-response-text .markdown"))
                .unwrap_or(model_resp);
            let cleaned = clean_children(content_el, Dialect::Plain);
            if substantial(&cleaned) {
                messages.push(Message {
                    author: "Gemini".into(),
                    content_html: wrap_paragraphs(&cleaned),
                });
            }
        }
    }

    let mut sources = Vec::new();
    let mut seen_hrefs = HashSet::new();
    for item in root.select(&super::super::selector("browse-item a[href]")) {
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
        let title = text_at(item, ".title").unwrap_or_default();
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
        .filter(|t| !t.contains("Gemini"))
        .or_else(|| text_at(root, ".title-text"))
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Gemini Conversation".into());

    build_conversation("gemini", "Gemini", title, messages, sources)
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
            let raw = text_of(bubble);
            if raw.is_empty() {
                continue;
            }
            if first_user_text.is_none() {
                first_user_text = Some(raw.clone());
            }
            messages.push(Message {
                author: "You".into(),
                content_html: plain_text_paragraphs(&raw),
            });
        } else {
            let cleaned = clean_children(bubble, Dialect::Grok);
            let with_refs = collect_grok_citations(&cleaned, &mut sources);
            if !substantial(&with_refs) {
                continue;
            }
            messages.push(Message {
                author: "Grok".into(),
                content_html: wrap_paragraphs(&with_refs),
            });
        }
    }

    let title = page_title(document)
        .filter(|t| t != "Grok" && !t.starts_with("Grok by "))
        .map(|t| t.strip_suffix(" - Grok").unwrap_or(&t).trim().to_owned())
        .filter(|t| !t.is_empty())
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Grok Conversation".into());

    build_conversation("grok", "Grok", title, messages, sources)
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
}
