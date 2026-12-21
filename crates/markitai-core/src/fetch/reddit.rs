//! Same-origin Reddit post & comment fallback (`old.reddit.com` and Atom `.rss`).
//!
//! Modeled on Obsidian's MIT-licensed Defuddle Reddit extractor: when a static
//! fetch of a Reddit comments URL (`reddit.com/r/<sub>/comments/<id>/...`) hits
//! a login wall, anti-bot error, or an unhydrated shreddit shell without
//! comments, tries `old.reddit.com` first (preserving nested threads and scores)
//! and falls back to the public Atom feed (`/.rss`), staying strictly on
//! `*.reddit.com` without sending credentials.

use crate::Document;
use crate::formats;
use std::sync::OnceLock;
use url::Url;

const TIMEOUT_SECS: u64 = 8;
const MAX_RESPONSE_BYTES: u64 = 8 << 20;
const USER_AGENT: &str = "markitai (+https://markitai.dev)";

pub(super) fn is_reddit_comments_url(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    if !(lower == "reddit.com" || lower.ends_with(".reddit.com")) {
        return false;
    }
    let segs: Vec<&str> = url
        .path_segments()
        .map(|s| s.filter(|p| !p.is_empty()).collect())
        .unwrap_or_default();
    matches!(segs.as_slice(), ["r", sub, "comments", id, ..] if !sub.is_empty() && !id.is_empty())
}

fn subreddit_from_url(url: &Url) -> String {
    url.path_segments()
        .and_then(|mut s| {
            let r = s.next()?;
            let sub = s.next()?;
            (r == "r" && !sub.is_empty()).then(|| sub.to_owned())
        })
        .unwrap_or_default()
}

fn is_login_wall(url: &Url) -> bool {
    let p = url.path().trim_end_matches('/');
    p == "/login"
}

/// Single-pass XML entity decoder so `&amp;lt;` decodes to `&lt;`, not `<`.
fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&i| i <= 12) {
            let entity = &after[..semi];
            let decoded = match entity {
                "lt" => Some("<".to_owned()),
                "gt" => Some(">".to_owned()),
                "quot" => Some("\"".to_owned()),
                "apos" => Some("'".to_owned()),
                "amp" => Some("&".to_owned()),
                num if num.starts_with("#x") || num.starts_with("#X") => {
                    u32::from_str_radix(&num[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                }
                num if num.starts_with('#') => num[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push_str(&ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn escape_html(text: &str, out: &mut String) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
}

struct FeedEntry {
    id: String,
    author: String,
    title: String,
    date: String,
    url: String,
    content_html: String,
}

fn capture_tag(entry: &str, re: &regex::Regex) -> String {
    re.captures(entry)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().trim().to_owned())
        .unwrap_or_default()
}

fn parse_atom_feed(xml: &str, url: &Url) -> Option<Document> {
    static ID_RE: OnceLock<regex::Regex> = OnceLock::new();
    static AUTHOR_RE: OnceLock<regex::Regex> = OnceLock::new();
    static TITLE_RE: OnceLock<regex::Regex> = OnceLock::new();
    static UPDATED_RE: OnceLock<regex::Regex> = OnceLock::new();
    static LINK_RE: OnceLock<regex::Regex> = OnceLock::new();
    static CONTENT_RE: OnceLock<regex::Regex> = OnceLock::new();

    let id_re = ID_RE.get_or_init(|| regex::Regex::new(r"(?s)<id>(.*?)</id>").unwrap());
    let author_re =
        AUTHOR_RE.get_or_init(|| regex::Regex::new(r"(?s)<author>.*?<name>(.*?)</name>").unwrap());
    let title_re = TITLE_RE.get_or_init(|| regex::Regex::new(r"(?s)<title>(.*?)</title>").unwrap());
    let updated_re =
        UPDATED_RE.get_or_init(|| regex::Regex::new(r"(?s)<updated>(.*?)</updated>").unwrap());
    let link_re = LINK_RE.get_or_init(|| regex::Regex::new(r#"<link[^>]*href="([^"]*)""#).unwrap());
    let content_re =
        CONTENT_RE.get_or_init(|| regex::Regex::new(r"(?s)<content[^>]*>(.*?)</content>").unwrap());

    let mut entries = Vec::new();
    for raw_entry in xml.split("<entry>").skip(1) {
        let id = capture_tag(raw_entry, id_re);
        if !(id.starts_with("t3_") || id.starts_with("t1_")) {
            continue;
        }
        let author = decode_xml_entities(&capture_tag(raw_entry, author_re))
            .trim_start_matches("/u/")
            .trim_start_matches("u/")
            .to_owned();
        let title = decode_xml_entities(&capture_tag(raw_entry, title_re));
        let updated = capture_tag(raw_entry, updated_re);
        let date = updated.split('T').next().unwrap_or("").to_owned();
        let link = decode_xml_entities(&capture_tag(raw_entry, link_re));
        let raw_content = decode_xml_entities(&capture_tag(raw_entry, content_re));
        let content_html = unwrap_feed_md(&raw_content);
        entries.push(FeedEntry {
            id,
            author,
            title,
            date,
            url: link,
            content_html,
        });
    }

    let post = entries.iter().find(|e| e.id.starts_with("t3_"));
    let comments: Vec<&FeedEntry> = entries
        .iter()
        .filter(|e| e.id.starts_with("t1_") && !e.content_html.trim().is_empty())
        .take(200)
        .collect();
    if post.is_none() && comments.is_empty() {
        return None;
    }

    let title = post
        .map(|p| p.title.as_str())
        .filter(|t| !t.is_empty())
        .unwrap_or("Reddit Post");
    let author = post.map(|p| p.author.as_str()).unwrap_or("");
    let sub = subreddit_from_url(url);
    let site = if sub.is_empty() {
        "Reddit".to_owned()
    } else {
        format!("r/{sub}")
    };

    let mut page = String::from(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"markitai-reader\" content=\"reddit-rss\">",
    );
    page.push_str("<meta property=\"og:site_name\" content=\"");
    escape_html(&site, &mut page);
    page.push_str("\">");
    if !author.is_empty() {
        page.push_str("<meta name=\"author\" content=\"");
        escape_html(author, &mut page);
        page.push_str("\">");
    }
    page.push_str("<title>");
    escape_html(title, &mut page);
    page.push_str("</title></head><body><article><h1>");
    escape_html(title, &mut page);
    page.push_str("</h1>");
    let mut byline = Vec::new();
    if !author.is_empty() {
        byline.push(format!("u/{author}"));
    }
    if !sub.is_empty() {
        byline.push(format!("r/{sub}"));
    }
    if !byline.is_empty() {
        page.push_str("<p>");
        escape_html(&byline.join(" · "), &mut page);
        page.push_str("</p>");
    }
    if let Some(p) = post
        && !p.content_html.trim().is_empty()
    {
        page.push_str(&p.content_html);
    }
    if !comments.is_empty() {
        page.push_str("<h2>Comments</h2>");
        for c in comments {
            page.push_str("<blockquote><p>");
            if !c.author.is_empty() {
                page.push_str("<strong>");
                escape_html(&c.author, &mut page);
                page.push_str("</strong>");
            }
            if !c.date.is_empty() {
                if !c.author.is_empty() {
                    page.push_str(" · ");
                }
                if !c.url.is_empty() {
                    page.push_str("<a href=\"");
                    escape_html(&c.url, &mut page);
                    page.push_str("\">");
                    escape_html(&c.date, &mut page);
                    page.push_str("</a>");
                } else {
                    escape_html(&c.date, &mut page);
                }
            }
            page.push_str("</p>");
            page.push_str(&c.content_html);
            page.push_str("</blockquote>");
        }
    }
    page.push_str("</article></body></html>");

    let mut doc = formats::extract_html(&page, Some(url.as_str())).ok()?;
    if doc.markdown.trim().is_empty() {
        return None;
    }
    doc.metadata.insert("site".into(), site.into());
    if !sub.is_empty() {
        doc.metadata.insert("subreddit".into(), sub.into());
    }
    Some(doc)
}

fn unwrap_feed_md(html: &str) -> String {
    let trimmed = html.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let frag = formats::parse_html(trimmed);
    if let Ok(sel) = scraper::Selector::parse(".md")
        && let Some(md) = frag.select(&sel).next()
    {
        return formats::clean_plain_fragment(&md.inner_html());
    }
    // For link/image posts without `.md`, Reddit's Atom feed wraps boilerplate
    // (`submitted by /u/... [link] [comments]`) in a layout table; drop that
    // boilerplate and keep only cleaned prose/images.
    let cleaned = formats::clean_plain_fragment(trimmed);
    if cleaned.contains("submitted by") && cleaned.contains("[comments]") {
        return String::new();
    }
    cleaned
}

fn allowed_reddit_hop(hop: &Url, old_origin: &str, rss_origin: &str) -> bool {
    if !hop.username().is_empty() || hop.password().is_some() {
        return false;
    }
    for origin in [old_origin, rss_origin] {
        if let Ok(origin_url) = Url::parse(origin)
            && hop.scheme() == origin_url.scheme()
            && hop.host_str() == origin_url.host_str()
            && hop.port_or_known_default() == origin_url.port_or_known_default()
        {
            return true;
        }
    }
    if hop.scheme() != "https" || hop.port().is_some() {
        return false;
    }
    hop.host_str()
        .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
        .is_some_and(|h| h == "reddit.com" || h.ends_with(".reddit.com"))
}

pub(super) fn fallback_document(url: &Url) -> Option<Document> {
    if cfg!(test) || !is_reddit_comments_url(url) {
        return None;
    }
    fallback_document_with_origins(url, "https://old.reddit.com", "https://www.reddit.com")
}

fn fallback_document_with_origins(
    url: &Url,
    old_origin: &str,
    rss_origin: &str,
) -> Option<Document> {
    if !is_reddit_comments_url(url) {
        return None;
    }
    let old_owned = old_origin.to_owned();
    let rss_owned = rss_origin.to_owned();
    let client = super::enrichment_client(TIMEOUT_SECS, move |hop| {
        allowed_reddit_hop(hop, &old_owned, &rss_owned)
    })
    .ok()?;
    let path = url.path().trim_end_matches('/');

    // 1. Prefer old.reddit.com (carries scores and full nested reply hierarchy).
    let old_url = format!("{}{path}/", old_origin.trim_end_matches('/'));
    if let Ok(resp) = client
        .get(&old_url)
        .header(reqwest::header::USER_AGENT, USER_AGENT)
        .header(
            reqwest::header::ACCEPT,
            "text/html,application/xhtml+xml;q=0.9",
        )
        .send()
        && resp.status().is_success()
        && allowed_reddit_hop(resp.url(), old_origin, rss_origin)
        && !is_login_wall(resp.url())
        && let Ok(bytes) = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES)
    {
        let html = String::from_utf8_lossy(&bytes);
        let parsed = formats::parse_html(&html);
        if let Ok(sel) = scraper::Selector::parse(".thing.link")
            && parsed.select(&sel).next().is_some()
            && let Ok(doc) = formats::checked_html(&html, &old_url, parsed)
            && !doc.markdown.trim().is_empty()
        {
            return Some(doc);
        }
    }

    // 2. Fall back to Reddit's public Atom feed (`/.rss`).
    let rss_url = format!("{}{path}/.rss", rss_origin.trim_end_matches('/'));
    let resp = client
        .get(&rss_url)
        .header(reqwest::header::USER_AGENT, USER_AGENT)
        .header(
            reqwest::header::ACCEPT,
            "application/atom+xml, application/rss+xml, application/xml",
        )
        .send()
        .ok()?;
    if !resp.status().is_success() || !allowed_reddit_hop(resp.url(), old_origin, rss_origin) {
        return None;
    }
    let bytes = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES).ok()?;
    let xml = String::from_utf8_lossy(&bytes);
    parse_atom_feed(&xml, url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn decodes_xml_entities_in_single_pass() {
        assert_eq!(
            decode_xml_entities("&amp;lt;div&amp;gt; &quot;hi&quot; &#65; &#x42;"),
            "&lt;div&gt; \"hi\" A B"
        );
    }

    #[test]
    fn falls_back_from_login_walled_old_reddit_to_atom_rss_feed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");

        let handle = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let line = req.lines().next().unwrap_or("");
                let resp = if line.contains("/.rss") {
                    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>t3_abc123</id>
    <author><name>/u/rust_op</name></author>
    <title>Benchmarking Rust Parsers</title>
    <updated>2026-04-10T12:00:00+00:00</updated>
    <link href="https://www.reddit.com/r/rust/comments/abc123/benchmarking/"/>
    <content type="html">&lt;div class="md"&gt;&lt;p&gt;Zero-copy HTML parsing beats regex.&lt;/p&gt;&lt;/div&gt;</content>
  </entry>
  <entry>
    <id>t1_c1</id>
    <author><name>/u/commenter</name></author>
    <updated>2026-04-10T13:00:00+00:00</updated>
    <link href="https://www.reddit.com/r/rust/comments/abc123/benchmarking/c1/"/>
    <content type="html">&lt;div class="md"&gt;&lt;p&gt;Great writeup with clear numbers.&lt;/p&gt;&lt;/div&gt;</content>
  </entry>
</feed>"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/atom+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
                        xml.len()
                    )
                } else {
                    "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_owned()
                };
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let url =
            Url::parse("https://www.reddit.com/r/rust/comments/abc123/benchmarking/").unwrap();
        let doc = fallback_document_with_origins(&url, &origin, &origin).expect("rss fallback doc");
        assert!(
            doc.markdown.starts_with("# Benchmarking Rust Parsers"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Zero-copy HTML parsing beats regex."),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Comments"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**commenter**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Great writeup with clear numbers."),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "r/rust");
        let _ = handle.join();
    }
}
