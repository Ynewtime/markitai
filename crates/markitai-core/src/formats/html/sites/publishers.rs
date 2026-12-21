//! Long-form publisher & encyclopedia readers: Medium, Substack full articles,
//! and Wikipedia.
//!
//! Substack full-article extraction intentionally leaves Substack Notes
//! (`ProseMirror.FeedProseMirror` without `div.body.markup` or preload
//! `body_html`) alone so `html.rs`'s dedicated `substack_note` reader handles
//! them unchanged.

use super::super::Attribute;
use super::forums::iso_date_prefix;
use super::{
    Article, Dialect, clean_children, clean_fragment, escaped, first, meta_content, substantial,
    text_at, text_of,
};
use scraper::{ElementRef, Html};
use serde_json::{Map, Value};
use std::sync::OnceLock;
use url::Url;

// ---- Medium ------------------------------------------------------------

pub(super) fn read_medium(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    let article = first(root, "article.meteredContent").or_else(|| first(root, "article"))?;

    let is_medium_host = address
        .and_then(Url::host_str)
        .is_some_and(|h| h == "medium.com" || h.ends_with(".medium.com"));
    let is_medium_meta = meta_content(document, "og:site_name").as_deref() == Some("Medium")
        || meta_content(document, "al:android:app_name").as_deref() == Some("Medium")
        || meta_content(document, "al:ios:app_name").as_deref() == Some("Medium");
    let has_metered = article.value().class_names().any(|c| c == "meteredContent");

    if !(is_medium_host || is_medium_meta || has_metered) {
        return None;
    }

    let title = text_at(root, r#"[data-testid="storyTitle"]"#)
        .or_else(|| text_at(article, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;
    let subtitle = text_at(root, ".pw-subtitle-paragraph");
    let author =
        text_at(root, r#"[data-testid="authorName"]"#).or_else(|| meta_content(document, "author"));
    let published = meta_content(document, "article:published_time");
    let site = meta_content(document, "og:site_name")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Medium".into());

    let mut body = String::new();
    if let Some(sub) = &subtitle {
        body.push_str("<p><em>");
        escaped(sub, &mut body);
        body.push_str("</em></p>");
    }
    body.push_str(&clean_children(article, Dialect::Medium));
    if !substantial(&body) {
        return None;
    }

    let mut byline = Vec::new();
    if let Some(a) = &author {
        byline.push(a.clone());
    }
    if let Some(p) = &published {
        let day = iso_date_prefix(p);
        if !day.is_empty() {
            byline.push(day);
        }
    }

    let mut metadata = Map::new();
    if let Some(sub) = subtitle {
        metadata.insert("description".into(), sub.into());
    }

    Some(Article {
        reader: "medium",
        title,
        author,
        published,
        site: Some(site),
        byline,
        body,
        metadata,
        ..Article::default()
    })
}

/// Detect whether an element inside a Medium article is Medium UI chrome.
pub(super) fn is_medium_chrome(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if let Some(testid) = value.attribute("data-testid") {
        let lower = testid.to_ascii_lowercase();
        if matches!(
            testid,
            "post-preview"
                | "authorPhoto"
                | "authorName"
                | "storyReadTime"
                | "storyPublishDate"
                | "storyTitle"
        ) || lower.contains("clap")
            || lower.contains("bookmark")
            || lower.contains("share")
            || lower.contains("response")
            || lower.contains("follow")
        {
            return true;
        }
    }
    if element
        .value()
        .class_names()
        .any(|c| c == "pw-subtitle-paragraph")
    {
        return true;
    }
    // Subscription promo links & their tight div wrappers.
    if value.name() == "a"
        && value
            .attribute("href")
            .is_some_and(|h| h.contains("medium.com/plans"))
    {
        return true;
    }
    if value.name() == "div"
        && first(element, r#"a[href*="medium.com/plans"]"#).is_some()
        && text_of(element).split_whitespace().count() <= 40
    {
        return true;
    }
    // Leaf UI labels (Member-only story, Listen, Share, N min read, short date stamps).
    if matches!(value.name(), "p" | "span" | "div")
        && element
            .select(&super::super::selector("img, pre, table, blockquote"))
            .next()
            .is_none()
    {
        let text = text_of(element);
        if is_medium_ui_text(&text) {
            return true;
        }
    }
    false
}

fn is_medium_ui_text(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return false;
    }
    if matches!(
        t,
        "Member-only story"
            | "Listen"
            | "Share"
            | "Top highlight"
            | "·"
            | "Follow"
            | "Sign up"
            | "Sign in"
            | "Press enter or click to view image in full size"
    ) {
        return true;
    }
    if t.len() < 32 {
        static READ_TIME: OnceLock<regex::Regex> = OnceLock::new();
        let read_time = READ_TIME.get_or_init(|| {
            regex::Regex::new(r"^(?:·\s*)?\d+\s+min\s+read$|^·\s*\d+\s*\w+\s+ago$|^[A-Z][a-z]{2}\s+\d{1,2},\s+\d{4}$")
                .expect("static regex")
        });
        if read_time.is_match(t) {
            return true;
        }
    }
    false
}

// ---- Substack Full Articles --------------------------------------------

struct SubstackPreload {
    title: Option<String>,
    subtitle: Option<String>,
    body_html: Option<String>,
    post_date: Option<String>,
    author: Option<String>,
}

fn extract_substack_preload(document: &Html) -> Option<SubstackPreload> {
    let parse_post = |data: &Value| -> Option<SubstackPreload> {
        let post = data
            .get("post")
            .or_else(|| data.pointer("/feedData/initialPost/post"))?;
        let obj = post.as_object()?;
        let body_html = obj
            .get("body_html")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let subtitle = obj
            .get("subtitle")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let post_date = obj
            .get("post_date")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let author = obj
            .get("publishedBylines")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|b| b.get("name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if body_html.is_none() && title.is_none() {
            return None;
        }
        Some(SubstackPreload {
            title,
            subtitle,
            body_html,
            post_date,
            author,
        })
    };

    if let Some(script) = first(document.root_element(), "script#preloads-json") {
        let raw: String = script.text().collect();
        if let Ok(json) = serde_json::from_str::<Value>(&raw)
            && let Some(preload) = parse_post(&json)
        {
            return Some(preload);
        }
    }

    for script in document.select(&super::super::selector("script")) {
        let raw: String = script.text().collect();
        if !raw.contains("window._preloads") || !raw.contains("body_html") {
            continue;
        }
        let Some(pos) = raw.find("JSON.parse(\"") else {
            continue;
        };
        let rest = &raw[pos + "JSON.parse(".len()..];
        if let Some(end) = find_js_string_end(rest)
            && let Ok(inner_json_str) = serde_json::from_str::<String>(&rest[..=end])
            && let Ok(json) = serde_json::from_str::<Value>(&inner_json_str)
            && let Some(preload) = parse_post(&json)
        {
            return Some(preload);
        }
    }
    None
}

fn find_js_string_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(b'"') {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i),
            _ => i += 1,
        }
    }
    None
}

fn parse_substack_byline_date(document: &Html) -> Option<String> {
    let byline = first(document.root_element(), r#"[class*="byline-wrapper"]"#)?;
    let raw = text_of(byline);
    // Insert a space on camelCase / glued transitions like "ZhutovFeb".
    let mut spaced = String::with_capacity(raw.len() + 8);
    let mut prev_lower = false;
    for ch in raw.chars() {
        if prev_lower && ch.is_ascii_uppercase() {
            spaced.push(' ');
        }
        spaced.push(ch);
        prev_lower = ch.is_ascii_lowercase();
    }
    static SUBSTACK_DATE: OnceLock<regex::Regex> = OnceLock::new();
    let re = SUBSTACK_DATE.get_or_init(|| {
        regex::Regex::new(
            r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(\d{4})\b",
        )
        .expect("static regex")
    });
    let caps = re.captures(&spaced)?;
    let month = match &caps[1] {
        "Jan" => "01",
        "Feb" => "02",
        "Mar" => "03",
        "Apr" => "04",
        "May" => "05",
        "Jun" => "06",
        "Jul" => "07",
        "Aug" => "08",
        "Sep" => "09",
        "Oct" => "10",
        "Nov" => "11",
        "Dec" => "12",
        _ => return None,
    };
    let day: u32 = caps[2].parse().ok()?;
    let year: u32 = caps[3].parse().ok()?;
    Some(format!("{year:04}-{month}-{day:02}T00:00:00+00:00"))
}

pub(super) fn read_substack(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    let rendered_body = first(root, "div.body.markup");
    let preload = extract_substack_preload(document);

    // Must be a full Substack article (NOT a Substack Note).
    let has_preload_body = preload
        .as_ref()
        .and_then(|p| p.body_html.as_ref())
        .is_some();
    if rendered_body.is_none() && !has_preload_body {
        return None;
    }

    // Verify Substack identity (domain, preload data, or substackcdn assets) so
    // non-Substack pages that happen to have `.body.markup` aren't hijacked.
    let is_substack_host = address
        .and_then(Url::host_str)
        .is_some_and(|h| h == "substack.com" || h.ends_with(".substack.com"));
    let has_cdn = !is_substack_host
        && preload.is_none()
        && document
            .select(&super::super::selector("link[href], script[src], img[src]"))
            .any(|el| {
                el.value()
                    .attribute("href")
                    .or_else(|| el.value().attribute("src"))
                    .is_some_and(|u| u.contains("substackcdn.com") || u.contains("substack.com/"))
            });
    if !is_substack_host && preload.is_none() && !has_cdn {
        return None;
    }

    let body = if let Some(el) = rendered_body {
        clean_children(el, Dialect::Substack)
    } else {
        let html = preload.as_ref().and_then(|p| p.body_html.as_deref())?;
        clean_fragment(html, Dialect::Substack)
    };
    if !substantial(&body) {
        return None;
    }

    let title = preload
        .as_ref()
        .and_then(|p| p.title.clone())
        .or_else(|| text_at(root, "h1.post-title"))
        .or_else(|| meta_content(document, "og:title"))
        .or_else(|| text_at(root, "title"))
        .unwrap_or_else(|| "Substack".into());
    let subtitle = preload
        .as_ref()
        .and_then(|p| p.subtitle.clone())
        .or_else(|| text_at(root, "h3.subtitle"));
    let author = preload
        .as_ref()
        .and_then(|p| p.author.clone())
        .or_else(|| text_at(root, r#"a[href*="substack.com/@"]"#))
        .or_else(|| meta_content(document, "author"));
    let published = preload
        .as_ref()
        .and_then(|p| p.post_date.clone())
        .or_else(|| meta_content(document, "article:published_time"))
        .or_else(|| parse_substack_byline_date(document));
    let site = meta_content(document, "og:site_name")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Substack".into());

    let mut full_body = String::new();
    if let Some(sub) = &subtitle {
        full_body.push_str("<p><em>");
        escaped(sub, &mut full_body);
        full_body.push_str("</em></p>");
    }
    full_body.push_str(&body);

    let mut byline = Vec::new();
    if let Some(a) = &author {
        byline.push(a.clone());
    }
    if let Some(p) = &published {
        let day = iso_date_prefix(p);
        if !day.is_empty() {
            byline.push(day);
        }
    }

    let mut metadata = Map::new();
    if let Some(sub) = subtitle {
        metadata.insert("description".into(), sub.into());
    }

    Some(Article {
        reader: "substack",
        title,
        author,
        published,
        site: Some(site),
        byline,
        body: full_body,
        metadata,
        ..Article::default()
    })
}

pub(super) fn is_substack_chrome(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if value
        .attribute("aria-label")
        .is_some_and(|l| l.eq_ignore_ascii_case("Voiceover player"))
    {
        return true;
    }
    value.class_names().any(|c| {
        c.contains("subscription-widget")
            || c.contains("subscribe-widget")
            || c.contains("SubscribeWidgetToDOM")
            || c.contains("digestPostEmbed")
            || c.contains("digest-post-embed")
            || c.contains("captioned-button-wrap")
            || c.contains("button-wrapper")
            || c.contains("share-dialog")
            || c == "image-link-expand"
    })
}

// ---- Wikipedia ---------------------------------------------------------

pub(super) fn read_wikipedia(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let content = first(root, "#mw-content-text .mw-parser-output")
        .or_else(|| first(root, "#mw-content-text"))?;

    let body = clean_children(content, Dialect::Wikipedia);
    if !substantial(&body) {
        return None;
    }

    let raw_title = text_at(root, "h1#firstHeading")
        .or_else(|| meta_content(document, "og:title"))
        .or_else(|| text_at(root, "title"))?;
    let title = strip_wikipedia_suffix(&raw_title);

    Some(Article {
        reader: "wikipedia",
        title,
        author: Some("Wikipedia".into()),
        site: Some("Wikipedia".into()),
        body,
        ..Article::default()
    })
}

fn strip_wikipedia_suffix(raw: &str) -> String {
    let trimmed = raw.trim();
    for sep in [" - Wikipedia", " – Wikipedia", " — Wikipedia"] {
        if let Some(stripped) = trimmed.strip_suffix(sep) {
            let s = stripped.trim();
            if !s.is_empty() {
                return s.to_owned();
            }
        }
    }
    trimmed.to_owned()
}

pub(super) fn is_wikipedia_chrome(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if matches!(
        value.id(),
        Some("toc" | "siteSub" | "contentSub" | "jump-to-nav" | "catlinks")
    ) {
        return true;
    }
    // Keep `.infobox` explicitly! Only strip Wikipedia editing, notice, navbox, and TOC chrome.
    let is_infobox = value.class_names().any(|c| c == "infobox");
    if is_infobox {
        return false;
    }
    value.class_names().any(|c| {
        matches!(
            c,
            "mw-editsection"
                | "navbox"
                | "vertical-navbox"
                | "sistersitebox"
                | "ambox"
                | "mbox-small"
                | "metadata"
                | "noprint"
                | "mw-jump-link"
                | "toc"
                | "mw-empty-elt"
                | "portal"
                | "catlinks"
                | "shortdescription"
                | "mw-cite-backlink"
                | "mw-indicators"
        )
    })
}

#[cfg(test)]
mod tests {
    use crate::formats::html::extract_html;

    #[test]
    fn medium_article_cleans_ui_chrome_and_preserves_zoomable_figure_images() {
        let html = r#"<html><head>
            <meta property="og:site_name" content="Better Programming">
            <meta property="al:android:app_name" content="Medium">
            <meta property="article:published_time" content="2026-04-12T08:00:00Z">
        </head><body>
            <article class="meteredContent">
              <p>Member-only story</p>
              <h1 data-testid="storyTitle">Zero-Copy Parsing in Rust</h1>
              <h2 class="pw-subtitle-paragraph">Designing fast scanners without allocations</h2>
              <div><span data-testid="authorName">Ada Lovelace</span><span data-testid="storyReadTime">6 min read</span></div>
              <p>Listen</p><p>Share</p>
              <p>Zero-copy parsing avoids heap churn by borrowing slices directly from the input buffer.</p>
              <figure>
                <div role="button"><img src="https://miro.medium.com/v2/diagram.png" alt="Architecture"></div>
                <figcaption>Memory layout diagram</figcaption>
              </figure>
              <div><a href="https://medium.com/plans">Upgrade to read unlimited member stories</a></div>
              <div data-testid="post-preview"><p>Recommended next post</p></div>
            </article>
        </body></html>"#;
        let doc = extract_html(html, Some("https://blog.example.com/zero-copy-rust")).unwrap();
        assert!(
            doc.markdown.starts_with("# Zero-Copy Parsing in Rust"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Designing fast scanners without allocations"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("borrowing slices directly"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("https://miro.medium.com/v2/diagram.png"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Member-only story"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Upgrade to read unlimited"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Recommended next post"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Better Programming");
        assert_eq!(doc.metadata["author"], "Ada Lovelace");
    }

    #[test]
    fn substack_ssr_preload_and_rendered_article_extract_cleanly() {
        let ssr = r#"<html><head>
            <meta property="og:site_name" content="Engineering Notes">
            <script id="preloads-json" type="application/json">{"post":{"title":"Systems Design","subtitle":"Notes on reliability","post_date":"2026-02-24T12:00:00Z","publishedBylines":[{"name":"Grace Hopper"}],"body_html":"<p>Resilient systems isolate failure domains cleanly.</p><div class=\"subscription-widget-wrap\"><p>Subscribe now</p></div>"}}</script>
        </head><body><div id="root">Loading...</div></body></html>"#;
        let doc = extract_html(ssr, Some("https://notes.substack.com/p/systems-design")).unwrap();
        assert!(
            doc.markdown.starts_with("# Systems Design"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Resilient systems isolate failure domains cleanly."),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Subscribe now"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("Loading..."), "{}", doc.markdown);
        assert_eq!(doc.metadata["author"], "Grace Hopper");
        assert_eq!(doc.metadata["site"], "Engineering Notes");
    }

    #[test]
    fn wikipedia_page_keeps_infobox_and_drops_edit_navbox_and_ambox_chrome() {
        let html = r#"<html><head>
            <meta property="og:title" content="Rust (programming language) - Wikipedia">
        </head><body>
            <nav id="mw-navigation">Main menu | Donate</nav>
            <h1 id="firstHeading">Rust (programming language)</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <div class="shortdescription">Multi-paradigm programming language</div>
              <table class="box-Cleanup ambox"><tr><td>This article needs cleanup.</td></tr></table>
              <table class="infobox"><tr><th>Designed by</th><td>Graydon Hoare</td></tr></table>
              <p>Rust is a general-purpose programming language emphasizing performance and memory safety.</p>
              <h2>History<span class="mw-editsection">[<a href="/edit">edit</a>]</span></h2>
              <p>Development began as a personal project in 2006.</p>
              <div class="navbox"><p>Programming languages footer navbox</p></div>
            </div></div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://en.wikipedia.org/wiki/Rust_(programming_language)"),
        )
        .unwrap();
        assert!(
            doc.markdown.starts_with("# Rust (programming language)"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("Graydon Hoare"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("emphasizing performance and memory safety"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## History"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("[edit]"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("This article needs cleanup"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Programming languages footer navbox"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Main menu"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "Wikipedia");
        assert_eq!(doc.metadata["author"], "Wikipedia");
    }
}
