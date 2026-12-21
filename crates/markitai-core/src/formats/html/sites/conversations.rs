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
            let cleaned = clean_children(*turn, Dialect::ChatGpt);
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
                    let cleaned = clean_children(*msg_el, Dialect::ChatGpt);
                    if substantial(&cleaned) {
                        parts.push(wrap_paragraphs(&cleaned));
                    }
                } else {
                    for content_el in outer {
                        let cleaned = clean_children(content_el, Dialect::ChatGpt);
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

    build_conversation("chatgpt", "ChatGPT", title, messages, Vec::new())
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

    for node in nodes {
        let testid = node.value().attribute("data-testid").unwrap_or("");
        let (author, body_el) = if testid == "user-message" {
            if first_user_text.is_none() {
                let t = text_of(node);
                if !t.is_empty() {
                    first_user_text = Some(t);
                }
            }
            ("You", node)
        } else if testid == "assistant-message" || has_class(node, "font-claude-response") {
            let inner = first(node, ".standard-markdown").unwrap_or(node);
            ("Claude", inner)
        } else {
            continue;
        };

        let cleaned = clean_children(body_el, Dialect::Plain);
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
            if !substantial(&cleaned) {
                continue;
            }
            messages.push(Message {
                author: "Grok".into(),
                content_html: wrap_paragraphs(&cleaned),
            });
        }
    }

    let title = page_title(document)
        .filter(|t| t != "Grok" && !t.starts_with("Grok by "))
        .map(|t| t.strip_suffix(" - Grok").unwrap_or(&t).trim().to_owned())
        .filter(|t| !t.is_empty())
        .or_else(|| first_user_text.as_deref().map(|t| truncate_title(t, 50)))
        .unwrap_or_else(|| "Grok Conversation".into());

    build_conversation("grok", "Grok", title, messages, Vec::new())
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
                    <p>You can have either one mutable reference or any number of immutable references.</p>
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
