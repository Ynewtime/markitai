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
    let metered = first(root, "article.meteredContent");
    let story_title = text_at(root, r#"[data-testid="storyTitle"]"#);
    // Do not hijack Medium profile/tag listing pages carrying multiple `<article>` preview cards.
    if metered.is_none()
        && story_title.is_none()
        && root
            .select(&super::super::selector("article"))
            .nth(1)
            .is_some()
    {
        return None;
    }
    let article = metered.or_else(|| first(root, "article"))?;
    if is_medium_chrome(article) {
        return None;
    }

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

    let title = story_title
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
            || lower.contains("subscribe")
            || lower.contains("newsletter")
            || lower.contains("signup")
            || lower.contains("featured-badge")
            || lower.contains("topic-pill")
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
    // Only inspect a link's surroundings if its destination looks like a widget.
    match value.name() {
        "a" => {
            return value.attribute("href").is_some_and(|href| {
                href.contains("medium.com/plans")
                    || (is_medium_tag_href(href) && is_medium_tag_pill(element))
            });
        }
        "h1" => {
            // Article::build emits the title. Keep later headings, and a first
            // section heading that differs from a separately supplied story title.
            let Some(article) = element
                .ancestors()
                .filter_map(ElementRef::wrap)
                .find(|a| a.value().name() == "article")
            else {
                return false;
            };
            if super::super::inside(article).find(|el| el.value().name() == "h1") != Some(element) {
                return false;
            }
            let root = article
                .ancestors()
                .filter_map(ElementRef::wrap)
                .last()
                .unwrap_or(article);
            return text_at(root, r#"[data-testid="storyTitle"]"#)
                .is_none_or(|title| title == text_of(element));
        }
        "p" | "span" | "label" | "h2" | "h3" => return medium_leaf_label(element),
        "div" | "section" | "aside" => {}
        _ => return false,
    }

    // Look for immediate widget signals before running subtree checks. Ordinary
    // article wrappers and prose should cost only a walk of their direct children.
    let mut subscribe = false;
    for child in element.child_elements() {
        match child.value().name() {
            "a" if value.name() == "div"
                && child
                    .value()
                    .attribute("href")
                    .is_some_and(|href| href.contains("medium.com/plans")) =>
            {
                return is_isolated_medium_plans_wrapper(element);
            }
            "form" | "input" | "button" => subscribe = true,
            "h2" | "h3" | "p"
                if child
                    .text()
                    .any(|text| text.contains("stories in your inbox")) =>
            {
                subscribe = true
            }
            _ => {}
        }
    }
    if subscribe
        && first(element, "pre, table, blockquote, img, figure, ul, ol, h1").is_none()
        && is_medium_subscribe_box(element)
    {
        return true;
    }
    value.name() == "div" && medium_leaf_label(element)
}

fn medium_leaf_label(element: ElementRef<'_>) -> bool {
    if element.child_elements().next().is_some() {
        return false;
    }
    let mut parts = element.text();
    let Some(text) = parts.next() else {
        return false;
    };
    let text = text.trim();
    if text.len() > 96 || parts.next().is_some() {
        return false;
    }
    if is_medium_ui_text(text) {
        return true;
    }
    // A date can be a changelog heading, including inside a nested span.
    is_medium_date(text)
        && !std::iter::once(element)
            .chain(element.ancestors().filter_map(ElementRef::wrap))
            .any(|el| matches!(el.value().name(), "h1" | "h2" | "h3" | "h4" | "h5" | "h6"))
}

fn is_medium_date(text: &str) -> bool {
    static DATE: OnceLock<regex::Regex> = OnceLock::new();
    (11..=12).contains(&text.len())
        && DATE
            .get_or_init(|| {
                regex::Regex::new(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$").expect("static regex")
            })
            .is_match(text)
}

fn is_isolated_medium_plans_wrapper(element: ElementRef<'_>) -> bool {
    if element
        .select(&super::super::selector(
            "p, h1, h2, h3, h4, h5, h6, pre, table, blockquote, img, figure, ul, ol",
        ))
        .next()
        .is_some()
    {
        return false;
    }
    if text_of(element).split_whitespace().count() > 40 {
        return false;
    }
    // Remove only the tightest container holding the plans link, never an outer wrapper.
    if element
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|child| {
            matches!(child.value().name(), "div" | "section" | "aside")
                && first(child, r#"a[href*="medium.com/plans"]"#).is_some()
        })
    {
        return false;
    }
    !element.select(&super::super::selector("a[href]")).any(|a| {
        a.value()
            .attribute("href")
            .is_none_or(|h| !h.contains("medium.com/plans"))
    })
}

fn has_medium_email_input(element: ElementRef<'_>) -> bool {
    element
        .select(&super::super::selector("input"))
        .any(|input| {
            let v = input.value();
            v.attribute("type")
                .is_some_and(|t| t.eq_ignore_ascii_case("email"))
                || v.attribute("placeholder")
                    .is_some_and(|p| p.to_ascii_lowercase().contains("email"))
                || v.attribute("aria-label")
                    .is_some_and(|a| a.to_ascii_lowercase().contains("email"))
        })
}

fn is_medium_subscribe_copy(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || is_medium_ui_text(trimmed) {
        return true;
    }
    if trimmed.split_whitespace().count() > 25 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("stories in your inbox")
        || lower.contains("join medium")
        || lower.contains("remember me for faster sign in")
        || lower.contains("get updates from")
        || lower.contains("subscribe")
        || lower.contains("newsletter")
        || lower.contains("enter your email")
        || lower.contains("your email")
}

fn is_medium_subscribe_signal(element: ElementRef<'_>) -> bool {
    let text = text_of(element);
    let words = text.split_whitespace().count();
    if words == 0 || words > 45 {
        return false;
    }
    if has_medium_email_input(element)
        && element
            .select(&super::super::selector(
                "button, input[type='submit'], input[type='checkbox']",
            ))
            .next()
            .is_some()
    {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    lower.contains("stories in your inbox")
        && (lower.contains("join medium for free")
            || lower.contains("remember me for faster sign in")
            || element
                .select(&super::super::selector("button"))
                .next()
                .is_some())
}

fn is_medium_subscribe_box(element: ElementRef<'_>) -> bool {
    if !is_medium_subscribe_signal(element) {
        return false;
    }
    // Reject any container that sweeps up legitimate non-subscribe paragraphs or headings.
    for block in element.select(&super::super::selector("p, h2, h3, h4, h5, h6, label")) {
        if !is_medium_subscribe_copy(&text_of(block)) {
            return false;
        }
    }
    // Reject any container with bare non-subscribe text or non-widget sibling blocks
    // alongside a nested email form/subscribe box.
    for child in element.children() {
        match child.value() {
            scraper::Node::Text(text) => {
                if !is_medium_subscribe_copy(text) {
                    return false;
                }
            }
            scraper::Node::Element(_) => {
                let Some(child_el) = ElementRef::wrap(child) else {
                    continue;
                };
                let child_tag = child_el.value().name();
                if matches!(
                    child_tag,
                    "hr" | "br" | "input" | "button" | "form" | "svg" | "script" | "style"
                ) {
                    continue;
                }
                if is_medium_subscribe_signal(child_el) {
                    continue;
                }
                if !is_medium_subscribe_copy(&text_of(child_el)) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn is_medium_tag_href(href: &str) -> bool {
    let trimmed = href.trim();
    trimmed.starts_with("/tag/")
        || trimmed.contains("medium.com/tag/")
        || trimmed.starts_with("/m/signin?")
}

/// Whether `element` contains any alphanumeric text outside `<a>`, `<button>`,
/// and non-content elements (such as `"Read "` / `" for context"` around a link).
fn has_non_link_prose(element: ElementRef<'_>) -> bool {
    let mut stack = vec![element];
    while let Some(node) = stack.pop() {
        for child in node.children() {
            match child.value() {
                scraper::Node::Text(text) => {
                    if text.chars().any(char::is_alphanumeric) {
                        return true;
                    }
                }
                scraper::Node::Element(_) => {
                    if let Some(el) = ElementRef::wrap(child)
                        && !matches!(
                            el.value().name(),
                            "a" | "button" | "script" | "style" | "svg" | "noscript" | "template"
                        )
                    {
                        stack.push(el);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn is_medium_tag_pill(element: ElementRef<'_>) -> bool {
    // Never strip inline links inside real prose contexts.
    if element.ancestors().filter_map(ElementRef::wrap).any(|anc| {
        matches!(
            anc.value().name(),
            "p" | "blockquote"
                | "td"
                | "th"
                | "figcaption"
                | "h1"
                | "h2"
                | "h3"
                | "h4"
                | "h5"
                | "h6"
        )
    }) {
        return false;
    }
    !element
        .parent()
        .and_then(ElementRef::wrap)
        .is_some_and(has_non_link_prose)
        && text_of(element).split_whitespace().count() <= 5
}

fn is_medium_ui_text(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return false;
    }
    if matches!(
        t,
        "Member-only story"
            | "Featured"
            | "Listen"
            | "Share"
            | "Top highlight"
            | "·"
            | "+"
            | "Follow"
            | "Follow publication"
            | "Sign up"
            | "Sign in"
            | "Press enter or click to view image in full size"
            | "Remember me for faster sign in"
            | "Join Medium for free to get updates from this writer."
            | "Subscribe"
    ) {
        return true;
    }
    if t.len() <= 96
        && t.starts_with("Get ")
        && t.to_ascii_lowercase().ends_with("stories in your inbox")
    {
        return true;
    }
    if t.len() < 32 {
        static READ_TIME: OnceLock<regex::Regex> = OnceLock::new();
        let read_time = READ_TIME.get_or_init(|| {
            regex::Regex::new(r"^(?:·\s*)?\d+\s+min\s+read$|^·\s*\d+\s*\w+\s+ago$")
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
        let Some(pre_pos) = raw.find("window._preloads") else {
            continue;
        };
        if !raw[pre_pos..].contains("body_html") {
            continue;
        }
        let Some(rel_pos) = raw[pre_pos..].find("JSON.parse(\"") else {
            continue;
        };
        let rest = &raw[pre_pos + rel_pos + "JSON.parse(".len()..];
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
            .select(&super::super::selector("link[href], script[src]"))
            .any(|el| {
                el.value()
                    .attribute("href")
                    .or_else(|| el.value().attribute("src"))
                    .and_then(|u| Url::parse(u.trim()).ok())
                    .and_then(|u| {
                        u.host_str()
                            .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
                    })
                    .is_some_and(|h| h == "substackcdn.com" || h.ends_with(".substackcdn.com"))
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

// ---- Wikipedia & Wikimedia sisters -------------------------------------

fn wikimedia_site_name(address: Option<&Url>) -> &'static str {
    let Some(host) = address.and_then(Url::host_str) else {
        return "Wikipedia";
    };
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    let within = |domain: &str| {
        lower == domain
            || lower
                .strip_suffix(domain)
                .is_some_and(|rest| rest.ends_with('.'))
    };
    if within("wikisource.org") {
        "Wikisource"
    } else if within("wikibooks.org") {
        "Wikibooks"
    } else if within("wiktionary.org") {
        "Wiktionary"
    } else {
        "Wikipedia"
    }
}

/// Zero-reparse in-tree Wikimedia reader: selects `#mw-content-text .mw-parser-output`
/// directly in the already-parsed `document` and renders it with Wikipedia chrome
/// filtering, avoiding serializing and re-parsing hundreds of KB of MediaWiki HTML.
pub(super) fn read_wikipedia_in_tree<'a>(
    document: &'a Html,
    address: Option<&Url>,
) -> Option<super::Reading<'a>> {
    let root = document.root_element();
    let content = first(root, "#mw-content-text .mw-parser-output")
        .or_else(|| first(root, "#mw-content-text"))?;

    // Fast check that the content container holds visible text, an image, or code
    // without serializing its entire subtree to HTML.
    let mut has_content = false;
    let mut stack: Vec<_> = content.children().rev().collect();
    while let Some(node) = stack.pop() {
        match node.value() {
            scraper::Node::Text(t) if !t.trim().is_empty() => {
                has_content = true;
                break;
            }
            scraper::Node::Element(val) => {
                let Some(el) = ElementRef::wrap(node) else {
                    continue;
                };
                let tag = val.name();
                if matches!(
                    tag,
                    "script" | "style" | "template" | "noscript" | "nav" | "svg"
                ) || super::super::is_hidden(el)
                    || is_wikipedia_chrome(el)
                {
                    continue;
                }
                if matches!(tag, "img" | "pre") {
                    has_content = true;
                    break;
                }
                stack.extend(node.children().rev());
            }
            _ => {}
        }
    }
    if !has_content {
        return None;
    }

    let raw_title = first(root, "h1#firstHeading")
        .map(visible_text_ignoring_style)
        .filter(|t| !t.is_empty())
        .or_else(|| meta_content(document, "og:title"))
        .or_else(|| text_at(root, "title"))?;
    let title = strip_wikipedia_suffix(&raw_title);
    let site = wikimedia_site_name(address);
    let author = if site == "Wikisource" {
        text_at(root, "#ws-author")
    } else {
        Some(site.into())
    };
    let canonical = first(root, "link[rel=\"canonical\"]")
        .and_then(|l| l.value().attribute("href"))
        .and_then(|href| super::super::safe_url(href, address))
        .or_else(|| address.map(|u| u.as_str().to_owned()));

    let mut metadata = Map::new();
    if !title.is_empty() {
        metadata.insert("title".into(), title.clone().into());
    }
    if let Some(author) = author {
        metadata.insert("author".into(), author.into());
    }
    metadata.insert("site".into(), site.into());
    if let Some(canonical) = canonical {
        metadata.insert("canonical_url".into(), canonical.into());
    }

    Some(super::Reading {
        markdown: None,
        in_tree: Some(super::InTreeReading {
            root: content,
            title,
            wikipedia: true,
        }),
        page: None,
        metadata,
    })
}

fn strip_wikipedia_suffix(raw: &str) -> String {
    let trimmed = raw.trim();
    for sep in [
        " - Wikipedia",
        " – Wikipedia",
        " — Wikipedia",
        " - Wikisource, the free online library",
        " – Wikisource, the free online library",
        " — Wikisource, the free online library",
        " - Wikisource",
        " – Wikisource",
        " — Wikisource",
        " - Wikibooks, open books for an open world",
        " – Wikibooks, open books for an open world",
        " — Wikibooks, open books for an open world",
        " - Wikibooks",
        " – Wikibooks",
        " — Wikibooks",
        " - Wiktionary, the free dictionary",
        " – Wiktionary, the free dictionary",
        " — Wiktionary, the free dictionary",
        " - Wiktionary",
        " – Wiktionary",
        " — Wiktionary",
    ] {
        if let Some(stripped) = trimmed.strip_suffix(sep) {
            let s = stripped.trim();
            if !s.is_empty() {
                return s.to_owned();
            }
        }
    }
    trimmed.to_owned()
}

pub(in super::super) fn is_wikipedia_chrome(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if matches!(
        value.id(),
        Some("toc" | "siteSub" | "contentSub" | "jump-to-nav" | "catlinks" | "ws-data")
    ) {
        return true;
    }
    if is_wikipedia_title_header(element) {
        return true;
    }
    if value.name() == "tr" {
        let mut cells = element.child_elements();
        if let (Some(cell), None) = (cells.next(), cells.next())
            && cell.value().name() == "td"
            && cell.value().class_names().any(|c| c == "navigation-only")
        {
            return true;
        }
    }
    // Keep `.infobox` explicitly! Only strip Wikipedia/Wikimedia editing, notice, navbox, and TOC chrome.
    let is_infobox = value
        .class_names()
        .any(|c| matches!(c, "infobox" | "infobox_v2" | "infobox_v3"));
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
                | "side-box"
                | "mw-authority-control"
                | "dablink"
                | "ambox"
                | "mbox-small"
                | "metadata"
                | "noprint"
                | "mw-jump-link"
                | "toc"
                | "mw-empty-elt"
                | "portal"
                | "catlinks"
                | "printfooter"
                | "shortdescription"
                | "mw-cite-backlink"
                | "mw-indicators"
                // Wikisource non-exportable header/footer/page-marker chrome.
                | "ws-noexport"
                | "ws-header"
                | "wst-header"
                // Template navbar (`v · t · e` / `查 · 论 · 编`) links to the
                // template's view, talk and edit pages, never article content.
                | "navbar"
                | "navbar-mini"
                | "nv-view"
                | "nv-talk"
                | "nv-edit"
                // French Wikipedia infobox edit/Wikidata footer cell.
                | "navigation-only"
        )
    })
}

/// Visible text of an element, ignoring `<style>`/`<script>` subtrees and
/// collapsing whitespace only after concatenating adjacent inline text nodes
/// (so `President<span typeof="mw:Entity">'</span>s` stays `President's`, and
/// `<div>Title<style>...</style></div>` stays `Title`).
fn visible_text_ignoring_style(element: ElementRef<'_>) -> String {
    let mut raw = String::new();
    let mut stack: Vec<_> = element
        .children()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    while let Some(node) = stack.pop() {
        match node.value() {
            scraper::Node::Text(text) => raw.push_str(text),
            scraper::Node::Element(val) if !matches!(val.name(), "style" | "script") => {
                let children: Vec<_> = node.children().collect();
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_infobox_class(element: ElementRef<'_>) -> bool {
    element
        .value()
        .class_names()
        .any(|c| matches!(c, "infobox" | "infobox_v2" | "infobox_v3"))
}

fn has_infobox_ancestor(element: ElementRef<'_>) -> bool {
    element
        .ancestors()
        .filter_map(ElementRef::wrap)
        .take(5)
        .any(is_infobox_class)
}

fn matches_wikipedia_title(element: ElementRef<'_>) -> bool {
    // Keep any header carrying a footnote reference, image, or nested table.
    if first(element, "sup, img, table").is_some() {
        return false;
    }
    let heading_text = visible_text_ignoring_style(element);
    if heading_text.is_empty() {
        return false;
    }
    element
        .ancestors()
        .filter_map(ElementRef::wrap)
        .last()
        .and_then(|root| first(root, "h1#firstHeading"))
        .is_some_and(|h1| visible_text_ignoring_style(h1) == heading_text)
}

/// An infobox title header that only repeats the page title:
/// - `<caption class="infobox-title">Title</caption>` (or unclassed caption of an
///   infobox / right-floated legacy infobox table)
/// - `<div class="entete ..."><div>Title</div></div>` inside French Wikipedia's
///   `.infobox_v3`
/// - a direct `<div>` title inside an infobox `<th>` (German Wikipedia)
/// - a single-cell `<tr><th class="infobox-above">Title</th></tr>` row
///
/// Headers carrying footnote references (`<sup>`) stay so their notes keep an anchor.
fn is_wikipedia_title_header(element: ElementRef<'_>) -> bool {
    let value = element.value();
    match value.name() {
        "caption" => {
            let in_infobox = value.class_names().any(|c| c == "infobox-title")
                || element
                    .parent()
                    .and_then(ElementRef::wrap)
                    .is_some_and(|table| {
                        is_infobox_class(table)
                            || (table.value().name() == "table"
                                && table.value().attribute("style").is_some_and(|s| {
                                    let compact: String = s
                                        .chars()
                                        .filter(|ch| !ch.is_whitespace())
                                        .collect::<String>()
                                        .to_ascii_lowercase();
                                    compact.contains("float:right")
                                }))
                    });
            in_infobox && matches_wikipedia_title(element)
        }
        "div" => {
            let is_fr_entete =
                value.class_names().any(|c| c == "entete") && has_infobox_ancestor(element);
            if is_fr_entete {
                return matches_wikipedia_title(element);
            }
            let is_th_title_div = element
                .parent()
                .and_then(ElementRef::wrap)
                .is_some_and(|p| p.value().name() == "th")
                && has_infobox_ancestor(element);
            is_th_title_div && matches_wikipedia_title(element)
        }
        "tr" => {
            if !has_infobox_ancestor(element) {
                return false;
            }
            let mut cells = element.child_elements();
            let Some(cell) = cells.next() else {
                return false;
            };
            if cells.next().is_some() || cell.value().name() != "th" {
                return false;
            }
            cell.value()
                .class_names()
                .any(|c| matches!(c, "infobox-above" | "infobox-title"))
                && matches_wikipedia_title(cell)
        }
        _ => false,
    }
}

// ---- NYTimes (`window.__preloadedData`) --------------------------------

/// Replace JavaScript `:undefined` property values with JSON `:null` outside
/// quoted string literals without corrupting multi-byte UTF-8 sequences.
fn sanitize_js_undefined_to_null(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            out.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push(b'"');
            i += 1;
            continue;
        }
        if b == b':' && bytes[i + 1..].starts_with(b"undefined") {
            let after = i + 1 + "undefined".len();
            let boundary = bytes
                .get(after)
                .is_none_or(|c| matches!(c, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'));
            if boundary {
                out.extend_from_slice(b":null");
                i = after;
                continue;
            }
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).expect("only ASCII tokens were spliced inside valid UTF-8")
}

/// Extract one balanced JSON object `{ ... }` prefix from `input` (respecting
/// JSON string quoting and escapes) so repeated assignments never rescan the
/// entire remaining script suffix.
fn extract_balanced_json_object(input: &str) -> Option<&str> {
    let bytes = input.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&input[..=i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn render_nyt_inline(item: &Value, out: &mut String) {
    let raw = item.get("text").and_then(Value::as_str).unwrap_or("");
    if raw.is_empty() {
        return;
    }
    // Emit opening tags in reverse nesting order, then escaped text once,
    // then closing tags in forward order (O(n) instead of O(formats * text)).
    const MAX_FORMATS: usize = 16;
    let mut opens: Vec<String> = Vec::new();
    let mut closes: Vec<&'static str> = Vec::new();
    if let Some(formats) = item.get("formats").and_then(Value::as_array) {
        for fmt in formats.iter().take(MAX_FORMATS) {
            match fmt.get("__typename").and_then(Value::as_str).unwrap_or("") {
                "BoldFormat" => {
                    opens.push("<strong>".to_owned());
                    closes.push("</strong>");
                }
                "ItalicFormat" => {
                    opens.push("<em>".to_owned());
                    closes.push("</em>");
                }
                "LinkFormat" => {
                    if let Some(url) = fmt
                        .get("url")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                    {
                        let mut href = String::new();
                        escaped(url, &mut href);
                        opens.push(format!("<a href=\"{href}\">"));
                        closes.push("</a>");
                    }
                }
                _ => {}
            }
        }
    }
    for open in opens.iter().rev() {
        out.push_str(open);
    }
    escaped(raw, out);
    for close in closes {
        out.push_str(close);
    }
}

fn best_nyt_image_url(media: &Value) -> Option<&str> {
    let crops = media.get("crops").and_then(Value::as_array)?;
    let valid_http = |u: &&str| u.starts_with("http://") || u.starts_with("https://");
    for preferred in ["superJumbo", "jumbo", "articleLarge"] {
        for crop in crops {
            if let Some(renditions) = crop.get("renditions").and_then(Value::as_array) {
                for r in renditions {
                    if r.get("name").and_then(Value::as_str) == Some(preferred)
                        && let Some(url) = r
                            .get("url")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(valid_http)
                    {
                        return Some(url);
                    }
                }
            }
        }
    }
    for crop in crops {
        if let Some(url) = crop
            .get("renditions")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|r| r.get("url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(valid_http)
        {
            return Some(url);
        }
    }
    None
}

fn render_nyt_blocks(blocks: &[Value]) -> String {
    let mut body = String::new();
    for block in blocks {
        let kind = block
            .get("__typename")
            .and_then(Value::as_str)
            .unwrap_or("");
        match kind {
            "ImageBlock" => {
                if let Some(media) = block.get("media")
                    && let Some(src) = best_nyt_image_url(media)
                {
                    let caption = media
                        .pointer("/caption/text")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .unwrap_or("");
                    let credit = media
                        .get("credit")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .unwrap_or("");
                    let alt = media
                        .get("altText")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(caption);
                    let mut figcap = String::new();
                    if !caption.is_empty() {
                        figcap.push_str(caption);
                    }
                    if !credit.is_empty() {
                        if !figcap.is_empty() {
                            figcap.push(' ');
                        }
                        figcap.push_str(credit);
                    }
                    if !figcap.is_empty() {
                        body.push_str("<figure><img src=\"");
                        escaped(src, &mut body);
                        body.push_str("\" alt=\"");
                        escaped(alt, &mut body);
                        body.push_str("\"><figcaption>");
                        escaped(&figcap, &mut body);
                        body.push_str("</figcaption></figure>");
                    } else {
                        body.push_str("<p><img src=\"");
                        escaped(src, &mut body);
                        body.push_str("\" alt=\"");
                        escaped(alt, &mut body);
                        body.push_str("\"></p>");
                    }
                }
            }
            "HeaderBasicBlock" | "Dropzone" => {}
            _ if block["text"].is_string() && !block["content"].is_array() => {
                render_nyt_inline(block, &mut body)
            }
            _ => {
                let tag = match kind {
                    "Heading1Block" => "h1",
                    "Heading2Block" => "h2",
                    "Heading3Block" => "h3",
                    "Heading4Block" => "h4",
                    "Heading5Block" => "h5",
                    "Heading6Block" => "h6",
                    "ListBlock"
                        if block["ordered"] == true
                            || block["isOrdered"] == true
                            || block["listType"]
                                .as_str()
                                .is_some_and(|t| t.eq_ignore_ascii_case("ordered")) =>
                    {
                        "ol"
                    }
                    "ListBlock" => "ul",
                    "ListItemBlock" => "li",
                    "BlockquoteBlock" | "PullquoteBlock" => "blockquote",
                    _ => "p",
                };
                let Some(content) = block.get("content").and_then(Value::as_array) else {
                    continue;
                };
                // List items and quotes can hold inline runs, nested blocks, or both.
                let inner = if matches!(tag, "li" | "ul" | "ol" | "blockquote") {
                    render_nyt_blocks(content)
                } else {
                    let mut text = String::new();
                    for item in content {
                        render_nyt_inline(item, &mut text);
                    }
                    text
                };
                if !inner.trim().is_empty() {
                    body.push('<');
                    body.push_str(tag);
                    body.push('>');
                    body.push_str(&inner);
                    body.push_str("</");
                    body.push_str(tag);
                    body.push('>');
                }
            }
        }
    }
    body
}

pub(super) fn read_nytimes(document: &Html) -> Option<Article> {
    let mut article_val = None;
    for script in document.select(&super::super::selector("script:not([src])")) {
        let raw: String = script.text().collect();
        let mut cursor = raw.as_str();
        while let Some(pos) = cursor.find("window.__preloadedData") {
            let after_var = &cursor[pos + "window.__preloadedData".len()..];
            let trimmed_eq = after_var.trim_start();
            let Some(after_eq) = trimmed_eq.strip_prefix('=') else {
                cursor = after_var;
                continue;
            };
            let rhs = after_eq.trim_start();
            if !rhs.starts_with('{') {
                cursor = after_eq;
                continue;
            }
            let Some(obj_slice) = extract_balanced_json_object(rhs) else {
                break;
            };
            let sanitized = sanitize_js_undefined_to_null(obj_slice);
            if let Ok(json) = serde_json::from_str::<Value>(&sanitized)
                && let Some(article) = json.pointer("/initialData/data/article")
            {
                article_val = Some(article.clone());
                break;
            }
            cursor = &rhs[obj_slice.len()..];
        }
        if article_val.is_some() {
            break;
        }
    }
    let article = article_val?;
    let blocks = article
        .pointer("/sprinkledBody/content")
        .or_else(|| article.pointer("/body/content"))
        .and_then(Value::as_array)?;
    if blocks.is_empty() {
        return None;
    }

    let body = render_nyt_blocks(blocks);
    if !substantial(&body) {
        return None;
    }

    let title = article
        .pointer("/headline/default")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| meta_content(document, "og:title"))?;
    let authors: Vec<String> = article
        .pointer("/bylines/0/creators")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|c| c.get("displayName").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let author = (!authors.is_empty())
        .then(|| authors.join(", "))
        .or_else(|| {
            let rendered = article
                .pointer("/bylines/0/renderedRepresentation")?
                .as_str()?
                .trim();
            let name = rendered.strip_prefix("By ").unwrap_or(rendered).trim();
            (!name.is_empty()).then(|| name.to_owned())
        });
    let published = article
        .get("firstPublished")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let summary = article
        .get("summary")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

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
    if let Some(desc) = summary {
        metadata.insert("description".into(), desc.into());
    }

    Some(Article {
        reader: "nytimes",
        title,
        author,
        published,
        site: Some("The New York Times".into()),
        byline,
        body,
        metadata,
        ..Article::default()
    })
}

// ---- LeetCode ----------------------------------------------------------

pub(super) fn read_leetcode(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let desc = first(root, r#"[data-track-load="description_content"]"#)?;
    let body = clean_children(desc, Dialect::Plain);
    if !substantial(&body) {
        return None;
    }
    let raw_title = meta_content(document, "og:title")
        .or_else(|| text_at(root, "title"))
        .unwrap_or_else(|| "LeetCode Problem".into());
    let mut title = raw_title.trim().to_owned();
    for sep in [
        " - LeetCode",
        " – LeetCode",
        " — LeetCode",
        " - 力扣（LeetCode）",
    ] {
        if let Some(stripped) = title.strip_suffix(sep) {
            let trimmed = stripped.trim();
            if !trimmed.is_empty() {
                title = trimmed.to_owned();
                break;
            }
        }
    }
    Some(Article {
        reader: "leetcode",
        title,
        site: Some("LeetCode".into()),
        body,
        ..Article::default()
    })
}

#[cfg(test)]
mod tests {
    use crate::formats::html::extract_html;

    #[test]
    fn medium_deduplicates_only_the_leading_matching_heading() {
        let html = r#"<article><section><h1>Release <em>notes</em></h1>
            <p>Release details and migration steps.</p><h1>Appendix</h1></section></article>"#;
        let doc = extract_html(html, Some("https://medium.com/@writer/notes")).unwrap();
        assert_eq!(
            doc.markdown.matches("# Release").count(),
            1,
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.starts_with("# Release notes"));
        assert!(doc.markdown.contains("# Appendix"));
        let different = format!(r#"<div data-testid="storyTitle">Guide</div>{html}"#);
        let doc = extract_html(&different, Some("https://medium.com/@writer/guide")).unwrap();
        assert!(doc.markdown.starts_with("# Guide"));
        assert!(doc.markdown.contains("# Release"), "{}", doc.markdown);
    }

    #[test]
    fn medium_preserves_date_headings_but_removes_ui_dates() {
        let html = r#"<article><h1>Changelog</h1><span>Mar 1, 2024</span>
            <div><h2>Mar 3, 2024</h2></div><p>First release.</p>
            <h3><span>Mar 10, 2024</span></h3><p>Follow-up release.</p></article>"#;
        let doc = extract_html(html, Some("https://medium.com/@writer/releases")).unwrap();
        assert!(!doc.markdown.contains("Mar 1, 2024"));
        assert!(doc.markdown.contains("## Mar 3, 2024"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("### Mar 10, 2024"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn medium_article_cleans_ui_chrome_and_preserves_zoomable_figure_images() {
        let html = r#"<html><head>
            <meta property="og:site_name" content="Better Programming">
            <meta property="al:android:app_name" content="Medium">
            <meta property="article:published_time" content="2026-04-12T08:00:00Z">
        </head><body>
            <article class="meteredContent">
              <p>Member-only story</p>
              <div><span>Featured</span></div>
              <div>
                <a href="https://medium.com/tag/claude-code">Claude Code</a><button>+</button>
                <a href="/tag/genai">Genai</a><button>+</button>
              </div>
              <h1 data-testid="storyTitle">Zero-Copy Parsing in Rust</h1>
              <h2 class="pw-subtitle-paragraph">Designing fast scanners without allocations</h2>
              <div><span data-testid="authorName">Ada Lovelace</span><span data-testid="storyReadTime">6 min read</span></div>
              <p>Listen</p><p>Share</p>
              <p>Zero-copy parsing avoids heap churn by borrowing slices directly from the input buffer.</p>
              <div role="separator"><span>·</span><span>·</span><span>·</span></div>
              <pre data-code-block-lang="markdown"><code>## How to work
1. Spawn planner</code></pre>
              <figure>
                <div role="button"><img src="https://miro.medium.com/v2/diagram.png" alt="Architecture"></div>
                <figcaption>Memory layout diagram</figcaption>
              </figure>
              <div><a href="https://medium.com/plans">Upgrade to read unlimited member stories</a></div>
              <div data-testid="post-preview"><p>Recommended next post</p></div>
              <div>
                <hr />
                <h2>Get Ada Lovelace’s stories in your inbox</h2>
                <p>Join Medium for free to get updates from this writer.</p>
                <div><input type="email" placeholder="Enter your email" /><button>Subscribe</button></div>
                <label><input type="checkbox" checked />Remember me for faster sign in</label>
                <hr />
              </div>
              <p>Final concluding paragraph stays intact.</p>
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
            !doc.markdown.contains("Featured")
                && !doc.markdown.contains("Claude Code")
                && !doc.markdown.contains("Genai"),
            "Medium featured badge and topic pills should be stripped:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("\n---\n"),
            "Medium role=separator divider should become thematic break:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("```markdown\n## How to work"),
            "Medium data-code-block-lang should be preserved on fenced code:\n{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Recommended next post"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("stories in your inbox")
                && !doc.markdown.contains("Join Medium for free")
                && !doc.markdown.contains("Remember me for faster sign in"),
            "in-article Medium subscribe box should be stripped:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Final concluding paragraph stays intact."),
            "prose after Medium subscribe box must remain:\n{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Better Programming");
        assert_eq!(doc.metadata["author"], "Ada Lovelace");
    }

    #[test]
    fn medium_cleanup_preserves_prose_beside_widgets_and_inline_tag_links() {
        let html = r#"<html><head>
            <meta property="og:site_name" content="Medium">
            <meta property="al:android:app_name" content="Medium">
        </head><body>
            <article class="meteredContent">
              <h1 data-testid="storyTitle">Safe Widget Stripping</h1>
              <section>
                <p>Short legitimate conclusion paragraph stays intact.</p>
                <form>
                  <input type="email" placeholder="Enter your email" />
                  <button>Subscribe</button>
                </form>
              </section>
              <div>
                <p>Important caveat right above the membership banner.</p>
                <div><a href="https://medium.com/plans">Upgrade to read unlimited member stories</a></div>
              </div>
              <ul>
                <li>Read <a href="/tag/rust">Rust</a> for context</li>
              </ul>
            </article>
        </body></html>"#;
        let doc = extract_html(html, Some("https://medium.com/@ada/safe-widgets")).unwrap();
        assert!(
            doc.markdown
                .contains("Short legitimate conclusion paragraph stays intact."),
            "section prose beside email form must survive:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Important caveat right above the membership banner."),
            "paragraph beside medium.com/plans banner must survive:\n{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Upgrade to read unlimited"),
            "isolated plans banner should still be stripped:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("Read [Rust](https://medium.com/tag/rust) for context"),
            "list item prose containing a /tag/ link must survive intact:\n{}",
            doc.markdown
        );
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

    #[test]
    fn wikipedia_removes_sister_projects_authority_and_disambiguation_but_keeps_infobox() {
        let html = r#"<h1 id="firstHeading">Example</h1><div id="mw-content-text">
            <div class="side-box">Commons media</div>
            <div class="mw-authority-control">Authority links</div>
            <div class="dablink">Other meanings</div>
            <table class="infobox"><tr><th>Founded</th><td>1990</td></tr></table>
            <p>Example article text.</p></div>"#;
        let doc = extract_html(html, Some("https://en.wikipedia.org/wiki/Example")).unwrap();
        assert!(doc.markdown.contains("Founded") && doc.markdown.contains("1990"));
        for label in ["Commons media", "Authority links", "Other meanings"] {
            assert!(!doc.markdown.contains(label), "{}", doc.markdown);
        }
    }

    #[test]
    fn wikipedia_strips_template_navbar_and_title_caption_but_keeps_infobox() {
        let html = r#"<html><head><title>元素周期表 - 维基百科</title></head><body>
            <h1 id="firstHeading">元素周期表</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <table class="infobox"><caption class="infobox-title">元素周期表</caption>
                <tr><th>提出者</th><td>门捷列夫</td></tr></table>
              <p>元素周期表是根据原子序数从小至大排序的化学元素列表。</p>
              <div class="navbar plainlinks hlist"><span>本模板：</span><ul>
                <li class="nv-view"><a href="/wiki/Template:X" title="Template:X"><span>查看</span></a></li>
                <li class="nv-talk"><a href="/wiki/Template_talk:X"><span>讨论</span></a></li>
                <li class="nv-edit"><a href="/wiki/Special:EditPage/Template:X"><span>编辑</span></a></li>
              </ul></div>
              <table><tr><th class="navbox-title"><div class="navbar plainlinks hlist navbar-mini"><ul>
                <li class="nv-view"><a href="/wiki/Template:Y"><abbr>查</abbr></a></li>
                <li class="nv-edit"><a href="/wiki/Special:EditPage/Template:Y"><abbr>编</abbr></a></li>
              </ul></div><div class="navbar-ct-mini">元素分类</div></th></tr>
              <tr><td>氢</td><td>氦</td></tr></table>
            </div></div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://zh.wikipedia.org/wiki/%E5%85%83%E7%B4%A0%E5%91%A8%E6%9C%9F%E8%A1%A8"),
        )
        .unwrap();
        assert!(doc.markdown.starts_with("# 元素周期表"), "{}", doc.markdown);
        assert_eq!(
            doc.markdown.matches("元素周期表").count(),
            2,
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("门捷列夫"), "{}", doc.markdown);
        assert!(doc.markdown.contains("原子序数"), "{}", doc.markdown);
        assert!(doc.markdown.contains("元素分类"), "{}", doc.markdown);
        assert!(doc.markdown.contains("氦"), "{}", doc.markdown);
        for chrome in ["EditPage", "Template_talk", "本模板", "查看", "编辑"] {
            assert!(!doc.markdown.contains(chrome), "{chrome}: {}", doc.markdown);
        }

        // Older templates leave the caption unclassed; a caption that differs
        // from the title, or anchors a footnote, stays.
        let legacy = r#"<h1 id="firstHeading">LP 658-2</h1><div id="mw-content-text">
            <table class="infobox"><caption>LP 658-2  </caption><tr><th>星座</th><td>天鸽座</td></tr></table>
            <table class="infobox"><caption>Other star</caption><tr><td>x</td></tr></table>
            <table class="infobox"><caption class="infobox-title">LP 658-2<sup class="reference"><a href="/n1">[a]</a></sup></caption><tr><td>y</td></tr></table>
            <p>LP 658-2是一颗白矮星，距离太阳约二十七光年，位于天鸽座。</p></div>"#;
        let doc = extract_html(legacy, Some("https://zh.wikipedia.org/wiki/LP_658-2")).unwrap();
        assert!(doc.markdown.contains("天鸽座"), "{}", doc.markdown);
        assert!(doc.markdown.contains("Other star"), "{}", doc.markdown);
        assert_eq!(
            doc.markdown.matches("LP 658-2").count(),
            3,
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn wikipedia_preserves_math_and_drops_small_icons() {
        let html = r#"<html><head><meta property="og:title" content="Mass–energy equivalence - Wikipedia"></head><body>
            <h1 id="firstHeading">Mass–energy equivalence</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <p>Energy obeys <span class="mwe-math-element"><span class="mwe-math-mathml-inline" style="display:none"><math alttext="E=mc^2"><mi>E</mi></math></span><img src="https://wikimedia.org/math.svg" alt="E=mc^2"></span> <img src="https://wikimedia.org/lock.png" width="16" height="16" alt="locked"> in special relativity.</p>
            </div></div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://en.wikipedia.org/wiki/Mass%E2%80%93energy_equivalence"),
        )
        .unwrap();
        assert!(doc.markdown.contains("$E=mc^2$"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("lock.png"), "{}", doc.markdown);
    }

    #[test]
    fn wikipedia_fr_strips_duplicate_entete_title_and_keeps_footnote_headers() {
        let html = r##"<html><body>
            <h1 id="firstHeading">Stephen van Haestregt</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <div class="infobox_v3 infobox">
                <div class="entete icon musique"><div>Stephen van Haestregt<style>.entete{color:red}</style></div></div>
                <table><caption>Biographie</caption><tr><th>Instrument</th><td>Batterie</td></tr></table>
              </div>
              <div class="infobox_v3 infobox">
                <div class="entete"><div>Stephen van Haestregt<sup class="reference"><a href="#cite_note-1">[1]</a></sup></div></div>
              </div>
              <p>Musicien néerlandais né en 1972.</p>
              <ol class="references"><li id="cite_note-1">Source note.</li></ol>
            </div></div>
        </body></html>"##;
        let doc = extract_html(
            html,
            Some("https://fr.wikipedia.org/wiki/Stephen_van_Haestregt"),
        )
        .unwrap();
        assert!(
            doc.markdown.starts_with("# Stephen van Haestregt"),
            "{}",
            doc.markdown
        );
        // Once in the H1, once in the footnote-bearing entete (duplicate plain entete stripped).
        assert_eq!(
            doc.markdown.matches("Stephen van Haestregt").count(),
            2,
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("Batterie"), "{}", doc.markdown);
        assert!(doc.markdown.contains("Source note."), "{}", doc.markdown);

        // Entity spans inside captions (`President<span>'</span>s`) must still match `h1#firstHeading`.
        let entity_html = r#"<html><body>
            <h1 id="firstHeading">President's commission</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <table class="infobox">
                <caption class="infobox-title">President<span typeof="mw:Entity">'</span>s commission</caption>
                <tr><th>Established</th><td>1989</td></tr>
              </table>
              <p>Commission details and findings.</p>
            </div></div>
        </body></html>"#;
        let entity_doc = extract_html(
            entity_html,
            Some("https://en.wikipedia.org/wiki/President%27s_commission"),
        )
        .unwrap();
        assert_eq!(
            entity_doc
                .markdown
                .matches("President's commission")
                .count(),
            1,
            "{}",
            entity_doc.markdown
        );
        assert!(
            entity_doc.markdown.contains("1989"),
            "{}",
            entity_doc.markdown
        );
    }

    #[test]
    fn wikipedia_fr_strips_infobox_navigation_only_edit_footer_row() {
        let html = r#"<html><body>
            <h1 id="firstHeading">Societatea Pentru Exploatări Tehnice</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <div class="infobox_v3 infobox">
                <table>
                  <tr><th>Création</th><td>1923</td></tr>
                  <tr><td class="navigation-only" colspan="2"><a href="https://fr.wikipedia.org/w/index.php?title=SET&amp;veaction=edit&amp;section=0">modifier</a> - <a href="https://fr.wikipedia.org/w/index.php?title=SET&amp;action=edit&amp;section=0">modifier le code</a> - <a href="https://www.wikidata.org/wiki/Q1">voir Wikidata</a></td></tr>
                </table>
              </div>
              <p>Constructeur aéronautique roumain actif de 1923 à 1953.</p>
            </div></div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://fr.wikipedia.org/wiki/Societatea_Pentru_Exploat%C4%83ri_Tehnice"),
        )
        .unwrap();
        assert!(doc.markdown.contains("1923"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Constructeur aéronautique roumain"),
            "{}",
            doc.markdown
        );
        for chrome in ["modifier le code", "voir Wikidata", "veaction=edit"] {
            assert!(!doc.markdown.contains(chrome), "{chrome}: {}", doc.markdown);
        }
    }

    #[test]
    fn wikipedia_unwraps_parsoid_sections_so_short_trailing_sections_survive() {
        let long_para = "This overview paragraph describes the company history, leather craftsmanship, original numbered bag collection, chestnut finish, twill lining, brass fittings, and international retail distribution across department stores in detail. ";
        let html = format!(
            r#"<html><body>
            <h1 id="firstHeading">Ghurka</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <section data-mw-section-id="0"><p>Ghurka is a leather goods maker founded in 1975.</p></section>
              <section data-mw-section-id="1"><h2>Overview</h2><p>{long_para}{long_para}</p><p>{long_para}</p></section>
              <section data-mw-section-id="2">
                <h2>Signature models</h2>
                <figure><img src="https://thumb.wikimedia.org/ghurka-1.jpg" width="250" height="207" alt="No.2 The Express"><figcaption>No.2 The Express</figcaption></figure>
                <ul><li>No.2 The Express</li><li>No.5 The Examiner</li></ul>
              </section>
            </div></div>
        </body></html>"#
        );
        let doc = extract_html(&html, Some("https://ja.wikipedia.org/wiki/Ghurka")).unwrap();
        assert!(doc.markdown.contains("## Overview"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("## Signature models"),
            "Parsoid section 2 heading must survive:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("ghurka-1.jpg"),
            "Parsoid section 2 image must survive:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("No.5 The Examiner"),
            "Parsoid section 2 list must survive:\n{}",
            doc.markdown
        );
    }

    #[test]
    fn wikisource_and_wikibooks_strip_chrome_and_preserve_body() {
        let ws_html = r#"<html><head><title>Telugu-English Dictionary/తై - Wikisource, the free online library</title></head><body>
            <div class="mw-indicators"><div id="mw-indicator-ws-export"><a href="https://ws-export.wmcloud.org/?format=epub">Download</a></div></div>
            <h1 id="firstHeading">Telugu-English Dictionary/తై</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <section data-mw-section-id="0">
                <div class="ws-header wst-header ws-noexport noprint">
                  <span>Telugu-English Dictionary by Peter Percival</span>
                  <div class="ws-noexport" id="ws-data"><span id="ws-author">Peter Percival</span></div>
                </div>
                <div class="prp-pages-output">
                  <p><span class="pagenum ws-pagenum"><span class="pagenum-inner ws-noexport">&#8203;</span></span></p>
                  <p>తైలము tailamu, n. Oil. 2. Ointment.</p>
                </div>
              </section>
              <div class="printfooter">Retrieved from Wikisource</div>
            </div></div>
            <div id="catlinks" class="catlinks">Category: Telugu-English Dictionary</div>
        </body></html>"#;
        let ws = extract_html(
            ws_html,
            Some("https://en.wikisource.org/wiki/Telugu-English_Dictionary/%E0%B0%A4%E0%B1%88"),
        )
        .unwrap();
        assert!(
            ws.markdown.starts_with("# Telugu-English Dictionary/తై"),
            "{}",
            ws.markdown
        );
        assert!(ws.markdown.contains("tailamu, n. Oil."), "{}", ws.markdown);
        assert!(!ws.markdown.contains("Download"), "{}", ws.markdown);
        assert!(!ws.markdown.contains("Category:"), "{}", ws.markdown);
        assert!(!ws.markdown.contains("Retrieved from"), "{}", ws.markdown);
        assert!(!ws.markdown.contains('\u{200b}'), "{}", ws.markdown);
        assert_eq!(ws.metadata["site"], "Wikisource");
        assert_eq!(ws.metadata["author"], "Peter Percival");

        let wb_html = r#"<html><head><title>Pinyin/Chemical - Wikibooks, open books for an open world</title></head><body>
            <h1 id="firstHeading">Pinyin/Chemical</h1>
            <div id="mw-content-text"><div class="mw-parser-output">
              <table class="notice noprint"><tr><td>Note: Pinyin tone marking</td></tr></table>
              <h2>Terms<span class="mw-editsection">[<a href="/edit">edit</a>]</span></h2>
              <ol><li>huahxuer d</li></ol>
            </div><div class="printfooter">Retrieved from Wikibooks</div></div>
            <div id="catlinks" class="catlinks">Category: Book:Pinyin</div>
        </body></html>"#;
        let wb = extract_html(
            wb_html,
            Some("https://en.wikibooks.org/wiki/Pinyin/Chemical"),
        )
        .unwrap();
        assert!(
            wb.markdown.starts_with("# Pinyin/Chemical"),
            "{}",
            wb.markdown
        );
        assert!(wb.markdown.contains("## Terms"), "{}", wb.markdown);
        assert!(wb.markdown.contains("huahxuer d"), "{}", wb.markdown);
        for gone in ["Note: Pinyin", "[edit]", "Category:", "Retrieved from"] {
            assert!(!wb.markdown.contains(gone), "{gone}: {}", wb.markdown);
        }
        assert_eq!(wb.metadata["site"], "Wikibooks");
    }

    #[test]
    fn nytimes_renders_nested_lists_quotes_headings_and_rendered_byline() {
        let html = r#"<script>window.__preloadedData = {"initialData":{"data":{"article":{
            "headline":{"default":"Field notes"},"bylines":[{"renderedRepresentation":"By Jane Reporter"}],
            "body":{"content":[
                {"__typename":"Heading1Block","content":[{"text":"Observations"}]},
                {"__typename":"ListBlock","content":[{"__typename":"ListItemBlock","content":[
                    {"__typename":"ParagraphBlock","content":[{"text":"First item"}]},
                    {"__typename":"ListBlock","ordered":true,"content":[
                        {"__typename":"ListItemBlock","content":[{"text":"Nested item"}]}]}
                ]}]},
                {"__typename":"BlockquoteBlock","content":[
                    {"__typename":"ParagraphBlock","content":[{"text":"Quoted paragraph"}]}]},
                {"__typename":"PullquoteBlock","content":[{"text":"Pull quote"}]},
                {"__typename":"Heading6Block","content":[{"text":"Sources"}]}
            ]}
        }}}};</script>"#;
        let doc = extract_html(html, Some("https://www.nytimes.com/example.html")).unwrap();
        assert_eq!(doc.metadata["author"], "Jane Reporter");
        for expected in [
            "# Observations",
            "* First item",
            "1. Nested item",
            "> Quoted paragraph",
            "> Pull quote",
            "###### Sources",
        ] {
            assert!(
                doc.markdown.contains(expected),
                "missing {expected} in {}",
                doc.markdown
            );
        }
    }

    #[test]
    fn nytimes_preserves_utf8_punctuation_with_trailing_js() {
        let html = r#"<html><head><script>
            if (window.__preloadedData) {}
            window.__preloadedData = {"initialData":{"data":{"article":{"headline":{"default":"“Curly” — Résumé"},"unused":undefined,"sprinkledBody":{"content":[{"__typename":"ParagraphBlock","content":[{"__typename":"TextInline","text":"“Café” — 2026年深度报道。"}]}]}}}}};
            window.__after = 1;
        </script></head><body><div id="app">shell</div></body></html>"#;
        let doc = extract_html(
            html,
            Some("https://www.nytimes.com/2026/04/15/world/utf8.html"),
        )
        .unwrap();
        assert!(
            doc.markdown.contains("# “Curly” — Résumé"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("“Café” — 2026年深度报道。"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn nytimes_preloaded_data_renders_blocks_inlines_and_best_image_crop() {
        let html = r#"<html><head><title>NYT</title>
            <script>window.__preloadedData = {"initialData":{"data":{"article":{"headline":{"default":"The Future of Compilers"},"summary":"A deep look at native toolchains.","firstPublished":"2026-04-15T10:00:00Z","unused":undefined,"bylines":[{"creators":[{"displayName":"Alice Reporter"}]}],"sprinkledBody":{"content":[{"__typename":"HeaderBasicBlock"},{"__typename":"ParagraphBlock","content":[{"__typename":"TextInline","text":"Modern "},{"__typename":"TextInline","text":"compilers","formats":[{"__typename":"BoldFormat"}]},{"__typename":"TextInline","text":" ship faster via "},{"__typename":"TextInline","text":"Rust","formats":[{"__typename":"LinkFormat","url":"https://www.rust-lang.org/"}]}]},{"__typename":"Heading2Block","content":[{"__typename":"TextInline","text":"Key Takeaways"}]},{"__typename":"ImageBlock","media":{"altText":"Server room","caption":{"text":"Build cluster."},"credit":"Photo by Bob","crops":[{"renditions":[{"name":"articleLarge","url":"https://static01.nyt.com/small.jpg"},{"name":"superJumbo","url":"https://static01.nyt.com/jumbo.jpg"}]}]}}]}}}}};</script>
        </head><body><div id="app">Subscribe to read</div></body></html>"#;
        let doc = extract_html(
            html,
            Some("https://www.nytimes.com/2026/04/15/technology/compilers.html"),
        )
        .unwrap();
        assert!(
            doc.markdown.starts_with("# The Future of Compilers"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains(
                "Modern **compilers** ship faster via [Rust](https://www.rust-lang.org/)"
            ),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("## Key Takeaways"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("https://static01.nyt.com/jumbo.jpg"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Build cluster. Photo by Bob"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Subscribe to read"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["author"], "Alice Reporter");
        assert_eq!(doc.metadata["site"], "The New York Times");
    }

    #[test]
    fn leetcode_extracts_description_content_and_cleans_title() {
        let html = r#"<html><head><meta property="og:title" content="Two Sum - LeetCode"></head><body>
            <nav>Problems | Contest | Discuss</nav>
            <div data-track-load="description_content">
              <p>Given an array of integers <code>nums</code> and an integer <code>target</code>, return indices of the two numbers.</p>
              <pre>Input: nums = [2,7,11,15], target = 9</pre>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://leetcode.com/problems/two-sum/")).unwrap();
        assert!(doc.markdown.starts_with("# Two Sum"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Given an array of integers `nums`"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Contest"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "LeetCode");
    }
}
