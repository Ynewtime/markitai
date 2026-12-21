//! Ward Cunningham's C2 Wiki (`wiki.c2.com` / `c2.com/cgi/wiki?...`).
//!
//! C2 Wiki renders its page text client-side from `c2.com/wiki/remodel/pages/<Title>`.
//! The fetch layer embeds that same-origin JSON in `<script id="markitai-c2-wiki">`,
//! and this offline reader converts the original wiki markup (`'''bold'''`,
//! `''italic''`, `----`, lists, definition lists, indented `<pre>`, and bare URLs)
//! into clean article HTML.

use super::{Article, escaped, first, substantial};
use scraper::Html;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use url::Url;

pub(crate) const SCRIPT_ID: &str = "markitai-c2-wiki";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct C2WikiPayload {
    pub title: String,
    pub text: String,
    pub date: Option<String>,
}

/// Extract the validated WikiWord page title from a C2 Wiki URL.
pub(crate) fn page_title_from_url(url: &Url) -> Option<String> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    let path = url.path();
    if host == "wiki.c2.com" {
        if !path.is_empty() && path != "/" {
            return None;
        }
    } else if host == "c2.com" || host == "www.c2.com" {
        if !(path == "/cgi/wiki" || path.starts_with("/cgi/wiki/")) {
            return None;
        }
    } else {
        return None;
    }
    let query = url.query().unwrap_or("").trim();
    if query.is_empty() {
        return Some("WelcomeVisitors".into());
    }
    for part in query.split('&') {
        if part.contains('=') {
            continue;
        }
        let candidate = part.trim();
        if !candidate.is_empty()
            && candidate.len() <= 128
            && candidate.as_bytes()[0].is_ascii_alphabetic()
            && candidate
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Some(candidate.to_owned());
        }
    }
    None
}

fn split_camel_title(title: &str) -> String {
    let mut out = String::with_capacity(title.len() + 8);
    let mut prev_lower = false;
    for ch in title.chars() {
        if prev_lower && ch.is_ascii_uppercase() {
            out.push(' ');
        }
        out.push(ch);
        prev_lower = ch.is_ascii_lowercase();
    }
    out
}

const MAX_LIST_DEPTH: usize = 8;

/// Render inline C2 Wiki formatting (`'''bold'''`, `''italic''`, bare `http(s)` URLs)
/// on raw (unescaped) wiki text, escaping plain text and URL attributes separately so
/// surrounding `<url>` or `"url"` never corrupts HTML entities.
fn apply_inline(raw_text: &str) -> String {
    static URL_RE: OnceLock<regex::Regex> = OnceLock::new();
    static BOLD_RE: OnceLock<regex::Regex> = OnceLock::new();
    static ITALIC_RE: OnceLock<regex::Regex> = OnceLock::new();

    let url_re =
        URL_RE.get_or_init(|| regex::Regex::new(r#"\bhttps?://[^\s<>"'\[\]()]+"#).unwrap());
    let bold_re = BOLD_RE.get_or_init(|| regex::Regex::new(r"'''(.+?)'''").unwrap());
    let italic_re = ITALIC_RE.get_or_init(|| regex::Regex::new(r"''(.+?)''").unwrap());

    let mut out = String::with_capacity(raw_text.len());
    let mut last = 0usize;
    let push_escaped_with_emph = |segment: &str, buf: &mut String| {
        let mut esc = String::with_capacity(segment.len());
        escaped(segment, &mut esc);
        let b = bold_re.replace_all(&esc, "<strong>$1</strong>");
        let i = italic_re.replace_all(&b, "<em>$1</em>");
        buf.push_str(&i);
    };

    for m in url_re.find_iter(raw_text) {
        push_escaped_with_emph(&raw_text[last..m.start()], &mut out);
        let raw_url = m.as_str();
        let trimmed = raw_url.trim_end_matches(['.', ',', '?', ';', ':']);
        let suffix = &raw_url[trimmed.len()..];
        let mut esc_url = String::with_capacity(trimmed.len());
        escaped(trimmed, &mut esc_url);
        let lower = trimmed.to_ascii_lowercase();
        if lower.ends_with(".png")
            || lower.ends_with(".jpg")
            || lower.ends_with(".jpeg")
            || lower.ends_with(".gif")
        {
            out.push_str("<img src=\"");
            out.push_str(&esc_url);
            out.push_str("\" alt=\"\">");
        } else {
            out.push_str("<a href=\"");
            out.push_str(&esc_url);
            out.push_str("\">");
            out.push_str(&esc_url);
            out.push_str("</a>");
        }
        escaped(suffix, &mut out);
        last = m.end();
    }
    push_escaped_with_emph(&raw_text[last..], &mut out);
    out
}

fn render_wiki_markup(text: &str) -> String {
    let joined = text.replace("\\\n", " ");
    let mut out = String::new();
    let mut open_tags: Vec<&'static str> = Vec::new();
    let mut para_buf: Vec<String> = Vec::new();

    let flush_para = |buf: &mut Vec<String>, out: &mut String| {
        if !buf.is_empty() {
            out.push_str("<p>");
            out.push_str(&buf.join(" "));
            out.push_str("</p>\n");
            buf.clear();
        }
    };

    let close_to = |depth: usize,
                    tag: Option<&'static str>,
                    open: &mut Vec<&'static str>,
                    out: &mut String| {
        let depth = depth.min(MAX_LIST_DEPTH);
        while open.len() > depth {
            if let Some(t) = open.pop() {
                out.push_str("</");
                out.push_str(t);
                out.push('>');
            }
        }
        if let Some(tag) = tag {
            if open.len() == depth && depth > 0 && open[depth - 1] != tag {
                if let Some(prev) = open.pop() {
                    out.push_str("</");
                    out.push_str(prev);
                    out.push('>');
                }
                out.push('<');
                out.push_str(tag);
                out.push('>');
                open.push(tag);
            }
            while open.len() < depth {
                out.push('<');
                out.push_str(tag);
                out.push('>');
                open.push(tag);
            }
        }
    };

    for raw_line in joined.lines() {
        if raw_line.trim().is_empty() {
            flush_para(&mut para_buf, &mut out);
            let in_list = open_tags.iter().any(|t| matches!(*t, "ul" | "ol" | "dl"));
            if !in_list {
                close_to(0, None, &mut open_tags, &mut out);
            }
            continue;
        }

        if raw_line.starts_with("----") && raw_line.bytes().all(|b| b == b'-') {
            flush_para(&mut para_buf, &mut out);
            close_to(0, None, &mut open_tags, &mut out);
            out.push_str("<hr>\n");
            continue;
        }

        let leading_tabs = raw_line.bytes().take_while(|&b| b == b'\t').count();
        if leading_tabs > 0 {
            let rest = &raw_line[leading_tabs..];
            if let Some(after_star) = rest.strip_prefix('*') {
                flush_para(&mut para_buf, &mut out);
                close_to(leading_tabs, Some("ul"), &mut open_tags, &mut out);
                out.push_str("<li>");
                out.push_str(&apply_inline(after_star.trim()));
                out.push_str("</li>\n");
                continue;
            }
            if let Some((term, def)) = rest.split_once(":\t") {
                flush_para(&mut para_buf, &mut out);
                close_to(leading_tabs, Some("dl"), &mut open_tags, &mut out);
                out.push_str("<dt>");
                out.push_str(&apply_inline(term.trim()));
                out.push_str("</dt><dd>");
                out.push_str(&apply_inline(def.trim()));
                out.push_str("</dd>\n");
                continue;
            }
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0
                && rest
                    .as_bytes()
                    .get(digits)
                    .is_some_and(|&b| b == b'.' || b == b' ' || b == b'\t')
            {
                let after = rest[digits..].strip_prefix('.').unwrap_or(&rest[digits..]);
                flush_para(&mut para_buf, &mut out);
                close_to(leading_tabs, Some("ol"), &mut open_tags, &mut out);
                out.push_str("<li>");
                out.push_str(&apply_inline(after.trim()));
                out.push_str("</li>\n");
                continue;
            }
        }

        let leading_stars = raw_line.bytes().take_while(|&b| b == b'*').count();
        if leading_stars > 0 && raw_line.as_bytes().get(leading_stars) == Some(&b' ') {
            flush_para(&mut para_buf, &mut out);
            close_to(leading_stars, Some("ul"), &mut open_tags, &mut out);
            out.push_str("<li>");
            out.push_str(&apply_inline(raw_line[leading_stars..].trim()));
            out.push_str("</li>\n");
            continue;
        }

        if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
            flush_para(&mut para_buf, &mut out);
            close_to(1, Some("pre"), &mut open_tags, &mut out);
            escaped(raw_line, &mut out);
            out.push('\n');
            continue;
        }

        close_to(0, None, &mut open_tags, &mut out);
        para_buf.push(apply_inline(raw_line));
    }

    flush_para(&mut para_buf, &mut out);
    close_to(0, None, &mut open_tags, &mut out);
    out
}

pub(super) fn read(document: &Html) -> Option<Article> {
    let script = first(document.root_element(), &format!("script#{SCRIPT_ID}"))?;
    let raw: String = script.text().collect();
    let payload: C2WikiPayload = serde_json::from_str(&raw).ok()?;
    if payload.text.trim().is_empty() {
        return None;
    }

    let mut body = render_wiki_markup(&payload.text);
    if let Some(date) = &payload.date {
        body.push_str("<hr><p>Last edit ");
        escaped(date, &mut body);
        body.push_str("</p>");
    }
    if !substantial(&body) {
        return None;
    }

    Some(Article {
        reader: "c2-wiki",
        title: split_camel_title(&payload.title),
        published: payload.date,
        site: Some("C2 Wiki".into()),
        body,
        ..Article::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c2_url_ignores_kv_query_params_and_inline_preserves_angle_brackets() {
        assert_eq!(
            page_title_from_url(
                &Url::parse("https://wiki.c2.com/?utm_source=hn&WikiWikiWeb").unwrap()
            )
            .as_deref(),
            Some("WikiWikiWeb")
        );
        assert_eq!(
            page_title_from_url(&Url::parse("https://wiki.c2.com/?search=Pattern").unwrap()),
            None
        );
        assert_eq!(
            page_title_from_url(&Url::parse("https://wiki.c2.com/other/page.html").unwrap()),
            None
        );
        let rendered = apply_inline("See <https://example.com/a> and \"https://example.com/b\".");
        assert!(
            rendered
                .contains("&lt;<a href=\"https://example.com/a\">https://example.com/a</a>&gt;"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "&quot;<a href=\"https://example.com/b\">https://example.com/b</a>&quot;."
            ),
            "{rendered}"
        );
    }
}
