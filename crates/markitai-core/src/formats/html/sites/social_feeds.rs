//! Modern social feed & microblog readers: Bluesky, Mastodon (Fediverse),
//! Threads, and LinkedIn (posts + Pulse articles).
//!
//! Adapted from Obsidian's MIT-licensed Defuddle social extractors, reusing the
//! shared nested-comment and quoted-post HTML builders in `forums`.

use super::super::Attribute;
use super::forums::{
    CommentEntry, QuotedPost, append_comment_tree, iso_date_prefix, render_quoted_post,
    resolve_href,
};
use super::{
    Article, Dialect, clean_children, clean_fragment, escaped, first, has_class, meta_content,
    substantial, text_at, text_of,
};
use scraper::{ElementRef, Html, Node};
use serde_json::{Map, Value};
use std::collections::HashSet;
use url::Url;

fn clean_bidi(s: &str) -> String {
    s.chars()
        .filter(|&c| !matches!(c, '\u{200E}' | '\u{200F}' | '\u{200B}'))
        .collect()
}

fn post_title(author: &str, site: &str) -> String {
    let a = author.trim();
    if a.is_empty() {
        format!("Post on {site}")
    } else {
        format!("Post by {a} on {site}")
    }
}

fn outermost<'a>(elements: Vec<ElementRef<'a>>) -> Vec<ElementRef<'a>> {
    let ids: HashSet<_> = elements.iter().map(|el| el.id()).collect();
    elements
        .into_iter()
        .filter(|el| !el.ancestors().any(|anc| ids.contains(&anc.id())))
        .collect()
}

/// Serialize inline text and links from a social post container, stripping bidi
/// markers, resolving root-relative links against `default_origin`, and wrapping
/// bare prose in `<p>` without splitting existing HTML blocks.
fn social_text_paragraphs(element: ElementRef<'_>, default_origin: &str) -> String {
    let cleaned = clean_children(element, Dialect::Plain);
    let mut cleaned = clean_bidi(&cleaned);
    if !default_origin.is_empty() {
        let origin = default_origin.trim_end_matches('/');
        cleaned = cleaned.replace("href=\"/profile/", &format!("href=\"{origin}/profile/"));
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("<p")
        || lower.contains("<div")
        || lower.contains("<pre")
        || lower.contains("<ul")
        || lower.contains("<ol")
        || lower.contains("<blockquote")
        || lower.contains("<table")
    {
        trimmed.to_owned()
    } else {
        format!("<p>{trimmed}</p>")
    }
}

fn finish_social_post(mut article: Article, handle: &str) -> Option<Article> {
    if !substantial(&article.body) {
        return None;
    }
    let handle = handle.trim().trim_start_matches('@');
    article.author = article
        .author
        .filter(|name| !name.trim().is_empty())
        .or_else(|| (!handle.is_empty()).then(|| format!("@{handle}")));
    let author = article.author.as_deref().unwrap_or_default();
    article.title = post_title(author, article.site.as_deref()?);
    if !author.is_empty() {
        article.byline.push(author.to_owned());
    }
    if !handle.is_empty() && !author.contains(handle) {
        article.byline.push(format!("@{handle}"));
    }
    if let Some(published) = &article.published {
        let day = iso_date_prefix(published);
        if !day.is_empty() {
            article.byline.push(day);
        }
    }
    article.canonical = article
        .canonical
        .filter(|s| super::web_address(s).is_some());
    Some(article)
}

fn append_post_image(body: &mut String, src: &str, alt: &str) {
    let src = src.trim();
    if super::web_address(src).is_none() {
        return;
    }
    body.push_str("<p><img src=\"");
    escaped(src, body);
    body.push_str("\" alt=\"");
    escaped(alt, body);
    body.push_str("\"></p>");
}

fn append_open_graph_images(document: &Html, body: &mut String) {
    let mut seen = HashSet::new();
    for meta in document.select(&super::super::selector(r#"meta[property="og:image"]"#)) {
        let Some(src) = meta.value().attribute("content") else {
            continue;
        };
        if src.contains("/avatar_thumbnail/") || src.contains("/avatars/") || !seen.insert(src) {
            continue;
        }
        let full = src.replace("/feed_thumbnail/", "/feed_fullsize/");
        append_post_image(body, &full, "");
    }
}

fn plain_post_body(text: &str) -> String {
    let mut body = String::new();
    for paragraph in text.split("\n\n").map(str::trim).filter(|s| !s.is_empty()) {
        body.push_str("<p>");
        for (index, line) in paragraph.lines().enumerate() {
            if index > 0 {
                body.push_str("<br>");
            }
            escaped(line, &mut body);
        }
        body.push_str("</p>");
    }
    body
}

// ---- Bluesky -----------------------------------------------------------

fn bsky_handle(item: ElementRef<'_>) -> String {
    item.value()
        .attribute("data-testid")
        .and_then(|v| v.strip_prefix("postThreadItem-by-"))
        .map(str::trim)
        .unwrap_or("")
        .to_owned()
}

fn bsky_display_name(item: ElementRef<'_>) -> String {
    if let Some(avatar_link) = first(item, r#"a[aria-label*="avatar"]"#)
        && let Some(label) = avatar_link.value().attribute("aria-label")
        && let Some(name) = label.strip_suffix("'s avatar")
        && !name.trim().is_empty()
    {
        return name.trim().to_owned();
    }
    for link in item.select(&super::super::selector(r#"a[href^="/profile/"]"#)) {
        let txt = clean_bidi(&text_of(link));
        let t = txt.trim();
        if !t.is_empty() && !t.starts_with('@') && !t.contains("avatar") && !t.contains('·') {
            return t.to_owned();
        }
    }
    String::new()
}

fn bsky_has_top_connector(item: ElementRef<'_>) -> bool {
    let Some(first_child) = item.children().filter_map(ElementRef::wrap).next() else {
        return false;
    };
    first_child
        .select(&super::super::selector("div[style]"))
        .any(|div| {
            let style = div.value().attribute("style").unwrap_or("");
            style.contains("width: 2px") && style.contains("background-color")
        })
}

fn inside_nested_bsky_quote(el: ElementRef<'_>, item: ElementRef<'_>) -> bool {
    el.ancestors()
        .filter_map(ElementRef::wrap)
        .take_while(|anc| anc.id() != item.id())
        .any(|anc| {
            anc.value()
                .attribute("data-testid")
                .is_some_and(|v| v.starts_with("postThreadItem-by-"))
        })
}

fn bsky_post_content(item: ElementRef<'_>) -> String {
    let mut parts = Vec::new();
    // Main post text (exclude nested quoted post text).
    if let Some(text_div) = item
        .select(&super::super::selector(r#"div[data-word-wrap="1"]"#))
        .find(|el| !inside_nested_bsky_quote(*el, item))
    {
        let txt = social_text_paragraphs(text_div, "https://bsky.app");
        if substantial(&txt) {
            parts.push(txt);
        }
    }

    // Content images (upgrade thumbnail -> fullsize, skip avatars, link cards, and quoted posts).
    let img_sel =
        super::super::selector(r#"img[src*="/feed_thumbnail/"], img[src*="/feed_fullsize/"]"#);
    for img in item.select(&img_sel) {
        if inside_nested_bsky_quote(img, item)
            || img
                .ancestors()
                .filter_map(ElementRef::wrap)
                .take_while(|anc| anc.id() != item.id())
                .any(|anc| {
                    anc.value().name() == "a"
                        && anc.value().attribute("aria-label").is_some()
                        && first(anc, r#"div[style*="border"]"#).is_some()
                })
        {
            continue;
        }
        if let Some(src) = img
            .value()
            .attribute("src")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let full = src.replace("/feed_thumbnail/", "/feed_fullsize/");
            let alt = img.value().attribute("alt").unwrap_or("").trim();
            let mut html = String::from("<p><img src=\"");
            escaped(&full, &mut html);
            html.push_str("\" alt=\"");
            escaped(alt, &mut html);
            html.push_str("\"></p>");
            parts.push(html);
        }
    }

    // Bordered link card (exclude cards inside nested quoted posts).
    for link in item.select(&super::super::selector(r#"a[aria-label][href^="http"]"#)) {
        if inside_nested_bsky_quote(link, item) || first(link, r#"div[style*="border"]"#).is_none()
        {
            continue;
        }
        let href = link.value().attribute("href").unwrap_or("").trim();
        let title = link.value().attribute("aria-label").unwrap_or("").trim();
        if href.is_empty() || title.is_empty() {
            continue;
        }
        let mut card = String::new();
        if let Some(img) = first(link, "img[src]")
            && let Some(src) = img
                .value()
                .attribute("src")
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            card.push_str("<p><a href=\"");
            escaped(href, &mut card);
            card.push_str("\"><img src=\"");
            escaped(src, &mut card);
            card.push_str("\" alt=\"");
            escaped(title, &mut card);
            card.push_str("\"></a></p>");
        }
        card.push_str("<p><a href=\"");
        escaped(href, &mut card);
        card.push_str("\">");
        escaped(title, &mut card);
        card.push_str("</a></p>");
        parts.push(card);
        break;
    }

    // Nested quoted post.
    for embed in item.select(&super::super::selector(
        r#"[data-testid^="postThreadItem-by-"]"#,
    )) {
        if embed.id() == item.id() {
            continue;
        }
        let q_handle = bsky_handle(embed);
        let q_name = bsky_display_name(embed);
        let q_author = if !q_name.is_empty() && !q_handle.is_empty() {
            format!("{q_name} @{q_handle}")
        } else if !q_handle.is_empty() {
            format!("@{q_handle}")
        } else {
            q_name
        };
        let q_text = first(embed, r#"div[data-word-wrap="1"]"#)
            .map(|d| social_text_paragraphs(d, "https://bsky.app"))
            .unwrap_or_default();
        let q_html = render_quoted_post(&QuotedPost {
            author: q_author,
            date: String::new(),
            url: String::new(),
            content_html: q_text,
        });
        if !q_html.is_empty() {
            parts.push(q_html);
            break;
        }
    }

    parts.join("\n")
}

pub(super) fn read_bluesky(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let Some(screen) = first(root, r#"[data-testid="postThreadScreen"]"#) else {
        return read_static_bluesky(document);
    };
    let items = outermost(
        screen
            .select(&super::super::selector(
                r#"[data-testid^="postThreadItem-by-"]"#,
            ))
            .collect(),
    );
    let Some(&first_item) = items.first() else {
        return read_static_bluesky(document);
    };
    let main_handle = bsky_handle(first_item);
    let display_name = bsky_display_name(first_item);

    let mut thread_items = Vec::new();
    let mut reply_items = Vec::new();
    let mut thread_ended = false;
    for item in items {
        let handle = bsky_handle(item);
        if !thread_ended && !main_handle.is_empty() && handle == main_handle {
            thread_items.push(item);
        } else {
            thread_ended = true;
            reply_items.push(item);
        }
    }

    let mut body = thread_items
        .iter()
        .map(|item| bsky_post_content(*item))
        .filter(|part| substantial(part))
        .collect::<Vec<_>>()
        .join("<hr>");

    let mut depth = 0usize;
    let mut comments = Vec::new();
    for item in reply_items {
        if bsky_has_top_connector(item) {
            depth += 1;
        } else {
            depth = 0;
        }
        let handle = bsky_handle(item);
        let name = bsky_display_name(item);
        let author = if !name.is_empty() && !handle.is_empty() {
            format!("{name} @{handle}")
        } else if !handle.is_empty() {
            format!("@{handle}")
        } else {
            name
        };
        let permalink = first(item, r#"a[href*="/post/"]"#)
            .and_then(|a| a.value().attribute("href"))
            .map(|h| resolve_href(h, None, "https://bsky.app"))
            .unwrap_or_default();
        let date = first(item, r#"a[href*="/post/"]"#)
            .and_then(|a| a.value().attribute("aria-label"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let content_html = bsky_post_content(item);
        if substantial(&content_html) {
            comments.push(CommentEntry {
                author,
                date,
                score: String::new(),
                url: permalink,
                depth,
                content_html,
            });
        }
    }
    append_comment_tree(&mut body, "Replies", &comments);

    bluesky_article(document, display_name, main_handle, body, None)
}

fn read_static_bluesky(document: &Html) -> Option<Article> {
    // html5ever can expose the noscript contents as elements or raw text.
    let fragment;
    let summary = if let Some(summary) = first(document.root_element(), "#bsky_post_summary") {
        summary
    } else {
        let markup = document
            .select(&super::super::selector("noscript"))
            .flat_map(|el| el.text())
            .find(|text| text.contains("bsky_post_summary"))?;
        fragment = super::super::parse::fragment(markup);
        first(fragment.root_element(), "#bsky_post_summary")?
    };
    let display = text_at(summary, "#bsky_display_name").unwrap_or_default();
    let handle = text_at(summary, "#bsky_handle").unwrap_or_default();
    let text = first(summary, "#bsky_post_text")?;
    let mut body = if text.child_elements().next().is_some() {
        social_text_paragraphs(text, "https://bsky.app")
    } else {
        plain_post_body(&clean_bidi(&text.text().collect::<String>()))
    };
    append_open_graph_images(document, &mut body);
    bluesky_article(
        document,
        display,
        handle,
        body,
        text_at(summary, "#bsky_post_indexedat"),
    )
}

fn bluesky_article(
    document: &Html,
    display_name: String,
    main_handle: String,
    body: String,
    indexed_at: Option<String>,
) -> Option<Article> {
    let published = meta_content(document, "twitter:value1")
        .or_else(|| meta_content(document, "article:published_time"))
        .or(indexed_at);
    finish_social_post(
        Article {
            reader: "bluesky",
            author: Some(display_name),
            site: Some("Bluesky".into()),
            published,
            canonical: meta_content(document, "og:url"),
            body,
            ..Article::default()
        },
        &main_handle,
    )
}

// ---- Mastodon ----------------------------------------------------------

pub(super) fn is_mastodon_document(document: &Html) -> bool {
    let root = document.root_element();
    if first(
        root,
        "#mastodon, .detailed-status__wrapper .detailed-status__display-name",
    )
    .is_some()
    {
        return true;
    }
    if meta_content(document, "generator")
        .is_some_and(|g| g.to_ascii_lowercase().starts_with("mastodon"))
    {
        return true;
    }
    if let Some(script) = first(root, "script#initial-state") {
        let text: String = script.text().collect();
        if text.contains("mastodon/mastodon") || text.contains("\"mastodon\"") {
            return true;
        }
    }
    root.select(&super::super::selector(r#"link[rel="stylesheet"][href]"#))
        .any(|link| {
            link.value()
                .attribute("href")
                .is_some_and(|h| h.to_ascii_lowercase().contains("mastodon"))
        })
}

fn mastodon_full_handle(container: ElementRef<'_>) -> String {
    text_at(container, ".display-name__account, .detailed-status__display-name > span, .status__display-name > span")
        .map(|s| clean_bidi(&s).trim_start_matches('@').to_owned())
        .unwrap_or_default()
}

fn mastodon_display_name(container: ElementRef<'_>) -> String {
    let Some(el) = first(
        container,
        ".display-name__html, .detailed-status__display-name > strong, .status__display-name > strong",
    ) else {
        return String::new();
    };
    let cleaned = clean_children(el, Dialect::Mastodon);
    super::super::parse::fragment(&cleaned)
        .root_element()
        .text()
        .flat_map(str::split_whitespace)
        .collect::<Vec<_>>()
        .join(" ")
}

fn mastodon_post_content(container: ElementRef<'_>) -> String {
    let mut parts = Vec::new();
    if let Some(text_el) = first(container, ".status__content .status__content__text")
        .or_else(|| first(container, ".status__content"))
    {
        let cleaned = clean_children(text_el, Dialect::Mastodon);
        if substantial(&cleaned) {
            parts.push(cleaned);
        }
    }
    if let Some(gallery) = first(container, ".media-gallery") {
        for link in gallery.select(&super::super::selector(".media-gallery__item-thumbnail")) {
            let href = link.value().attribute("href").unwrap_or("").trim();
            let img = first(link, "img");
            let src = if href.starts_with("http://") || href.starts_with("https://") {
                href
            } else {
                img.and_then(|i| i.value().attribute("src"))
                    .unwrap_or("")
                    .trim()
            };
            if src.is_empty() || src.starts_with('#') {
                continue;
            }
            let alt = img
                .and_then(|i| i.value().attribute("alt"))
                .unwrap_or("")
                .trim();
            let mut html = String::from("<p><img src=\"");
            escaped(src, &mut html);
            html.push_str("\" alt=\"");
            escaped(alt, &mut html);
            html.push_str("\"></p>");
            parts.push(html);
        }
    }
    if let Some(card) = first(container, "a.status-card[href]")
        && let Some(href) = card
            .value()
            .attribute("href")
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let title = text_at(card, ".status-card__title").unwrap_or_else(|| href.to_owned());
        let desc = text_at(card, ".status-card__description");
        let mut card_html = String::new();
        if let Some(img) = first(card, ".status-card__image-image[src]")
            && let Some(src) = img
                .value()
                .attribute("src")
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            card_html.push_str("<p><a href=\"");
            escaped(href, &mut card_html);
            card_html.push_str("\"><img src=\"");
            escaped(src, &mut card_html);
            card_html.push_str("\" alt=\"");
            escaped(&title, &mut card_html);
            card_html.push_str("\"></a></p>");
        }
        card_html.push_str("<p><a href=\"");
        escaped(href, &mut card_html);
        card_html.push_str("\">");
        escaped(&title, &mut card_html);
        card_html.push_str("</a></p>");
        if let Some(desc) = desc {
            card_html.push_str("<p>");
            escaped(&desc, &mut card_html);
            card_html.push_str("</p>");
        }
        parts.push(card_html);
    }
    parts.join("\n")
}

fn normalized_mastodon_handle(handle: &str, address: Option<&Url>) -> String {
    let mut handle = handle.trim().to_ascii_lowercase();
    // Instances sometimes abbreviate a local account to just @user.
    if !handle.is_empty()
        && !handle.contains('@')
        && let Some(host) = address.and_then(Url::host_str)
    {
        handle.push('@');
        handle.push_str(host);
    }
    handle
}

fn mastodon_images(post: &Value, body: &mut String) {
    let mut seen = HashSet::new();
    for key in ["image", "attachment", "media_attachments"] {
        let Some(media) = post.get(key) else { continue };
        let items = media
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(media));
        for image in items {
            if matches!(image["type"].as_str(), Some("video" | "audio" | "gifv"))
                || image["mediaType"]
                    .as_str()
                    .is_some_and(|t| !t.starts_with("image/"))
                || matches!(image["@type"].as_str(), Some("VideoObject" | "AudioObject"))
            {
                continue;
            }
            let src = image.as_str().or_else(|| {
                ["contentURL", "contentUrl", "url"]
                    .iter()
                    .find_map(|key| image.get(key)?.as_str())
            });
            if let Some(src) = src
                && seen.insert(src)
            {
                let alt = image["description"]
                    .as_str()
                    .or_else(|| image["name"].as_str())
                    .unwrap_or("");
                append_post_image(body, src, alt);
            }
        }
    }
}

fn read_static_mastodon(document: &Html, address: Option<&Url>) -> Option<Article> {
    let post = document
        .select(&super::super::selector(
            r#"script[type="application/ld+json"]"#,
        ))
        .filter_map(|script| serde_json::from_str::<Value>(&script.text().collect::<String>()).ok())
        .find(|data| data["@type"] == "SocialMediaPosting");
    let mut site = meta_content(document, "og:site_name");
    let mut published = meta_content(document, "og:published_time");
    let mut canonical = meta_content(document, "og:url");
    let mut handle = meta_content(document, "profile:username").unwrap_or_default();
    let mut name = None;
    let mut body = String::new();
    if let Some(post) = post {
        if let Some(text) = post["text"].as_str() {
            body = clean_fragment(text, Dialect::Mastodon);
        }
        mastodon_images(&post, &mut body);
        let author = &post["author"];
        name = author["name"].as_str().map(str::to_owned);
        if let Some(account) = author["alternateName"].as_str() {
            handle = account.to_owned();
        }
        published = post["datePublished"]
            .as_str()
            .map(str::to_owned)
            .or(published);
        canonical = post["url"].as_str().map(str::to_owned).or(canonical);
    } else {
        let script = first(document.root_element(), "script#initial-state")?;
        let state: Value = serde_json::from_str(&script.text().collect::<String>()).ok()?;
        site = site.or_else(|| state.pointer("/meta/title")?.as_str().map(str::to_owned));
        let status = state.get("status").or_else(|| {
            let id = address?.path_segments()?.next_back()?;
            state.get("statuses")?.get(id)
        });
        if let Some(status) = status {
            body = clean_fragment(status["content"].as_str().unwrap_or(""), Dialect::Mastodon);
            mastodon_images(status, &mut body);
            let account = &status["account"];
            name = account["display_name"].as_str().map(str::to_owned);
            if let Some(acct) = account["acct"].as_str() {
                handle = acct.to_owned();
            }
            published = status["created_at"]
                .as_str()
                .map(str::to_owned)
                .or(published);
        } else if meta_content(document, "og:type").as_deref() == Some("article") {
            // Some servers only bootstrap instance settings. Never treat an
            // instance description or an account biography as a status.
            body = plain_post_body(&meta_content(document, "og:description")?);
            append_open_graph_images(document, &mut body);
            name = meta_content(document, "og:title")
                .map(|title| title.split(" (@").next().unwrap_or_default().to_owned());
        }
    }
    finish_social_post(
        Article {
            reader: "mastodon",
            author: name,
            site: Some(site.unwrap_or_else(|| "Mastodon".into())),
            published,
            canonical,
            body,
            ..Article::default()
        },
        &handle,
    )
}

pub(super) fn read_mastodon(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    if !is_mastodon_document(document) && address.and_then(Url::host_str) != Some("mastodon.social")
    {
        return None;
    }
    let Some(main_post) = first(root, ".detailed-status__wrapper") else {
        return read_static_mastodon(document, address);
    };
    let main_full_handle = mastodon_full_handle(main_post);
    let main_handle = normalized_mastodon_handle(&main_full_handle, address);
    let display_name = mastodon_display_name(main_post);

    // Only treat `.status__wrapper` items that appear AFTER `main_post` in document
    // order as thread continuations / replies (excluding ancestor parent posts above it).
    let mut seen_main = false;
    let mut reply_wrappers = Vec::new();
    for el in root.select(&super::super::selector(
        ".detailed-status__wrapper, .status__wrapper",
    )) {
        if el.id() == main_post.id() {
            seen_main = true;
            continue;
        }
        if seen_main && first(el, ".status[data-id], .status .status__display-name").is_some() {
            reply_wrappers.push(el);
        }
    }

    let mut thread_items = Vec::new();
    let mut reply_items = Vec::new();
    let mut thread_ended = false;
    for wrapper in reply_wrappers {
        let handle = normalized_mastodon_handle(&mastodon_full_handle(wrapper), address);
        if !thread_ended && !main_handle.is_empty() && handle == main_handle {
            thread_items.push(wrapper);
        } else {
            thread_ended = true;
            reply_items.push(wrapper);
        }
    }

    let mut post_parts = Vec::new();
    let main_content = mastodon_post_content(main_post);
    if substantial(&main_content) {
        post_parts.push(main_content);
    }
    for item in thread_items {
        let part = mastodon_post_content(item);
        if substantial(&part) {
            post_parts.push(part);
        }
    }
    let mut body = post_parts.join("<hr>");

    let mut depth = 0usize;
    let mut comments = Vec::new();
    for (idx, wrapper) in reply_items.iter().enumerate() {
        if first(*wrapper, ".status--first-in-thread").is_some() || idx == 0 {
            depth = 0;
        } else {
            depth += 1;
        }
        let handle = mastodon_full_handle(*wrapper);
        let name = mastodon_display_name(*wrapper);
        let author = if !name.is_empty() && !handle.is_empty() {
            format!("{name} @{handle}")
        } else if !handle.is_empty() {
            format!("@{handle}")
        } else {
            name
        };
        let date = first(*wrapper, "time[datetime]")
            .and_then(|t| t.value().attribute("datetime"))
            .map(iso_date_prefix)
            .unwrap_or_default();
        let url = first(*wrapper, "a.status__relative-time[href]")
            .and_then(|a| a.value().attribute("href"))
            .map(|href| resolve_href(href, address, ""))
            .unwrap_or_default();
        let content_html = mastodon_post_content(*wrapper);
        if substantial(&content_html) {
            comments.push(CommentEntry {
                author,
                date,
                score: String::new(),
                url,
                depth,
                content_html,
            });
        }
    }
    append_comment_tree(&mut body, "Replies", &comments);

    let site_name = meta_content(document, "og:site_name").unwrap_or_else(|| "Mastodon".into());
    let author = if !display_name.is_empty() {
        display_name
    } else if !main_full_handle.is_empty() {
        format!("@{main_full_handle}")
    } else {
        String::new()
    };
    let published = meta_content(document, "og:published_time").or_else(|| {
        first(main_post, "time[datetime]")
            .and_then(|t| t.value().attribute("datetime"))
            .map(|s| s.trim().to_owned())
    });
    finish_social_post(
        Article {
            reader: "mastodon",
            author: Some(author),
            site: Some(site_name),
            published,
            body,
            ..Article::default()
        },
        "",
    )
}

// ---- Threads -----------------------------------------------------------

struct ThreadsPostData {
    username: String,
    date: String,
    permalink: String,
    content_html: String,
}

fn threads_username(container: ElementRef<'_>) -> String {
    for link in container.select(&super::super::selector(r#"a[href^="/@"][role="link"]"#)) {
        let txt = text_of(link);
        if !txt.is_empty() && !txt.contains("profile picture") {
            return txt.trim_start_matches('@').to_owned();
        }
    }
    if let Some(link) = first(container, r#"a[href^="/@"]"#)
        && let Some(href) = link.value().attribute("href")
        && let Some(rest) = href.strip_prefix("/@")
    {
        return rest.split('/').next().unwrap_or("").to_owned();
    }
    String::new()
}

fn threads_unwrap_redirect(href: &str) -> Option<String> {
    let parsed = Url::parse(href.trim()).ok()?;
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let candidate = if host == "l.threads.com" || host == "l.threads.net" {
        parsed
            .query_pairs()
            .find(|(k, _)| k == "u")
            .map(|(_, u)| u.into_owned())?
    } else {
        href.trim().to_owned()
    };
    Url::parse(&candidate)
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
        .map(|u| u.to_string())
}

fn is_short_date_token(text: &str) -> bool {
    let b = text.as_bytes();
    b.len() == 8
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2] == b'/'
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
        && b[5] == b'/'
        && b[6].is_ascii_digit()
        && b[7].is_ascii_digit()
}

fn strip_thread_fraction(text: &str) -> String {
    let trimmed = text.trim();
    if let Some((prefix, suffix)) = trimmed.rsplit_once(' ')
        && let Some((a, b)) = suffix.split_once('/')
        && !a.is_empty()
        && !b.is_empty()
        && a.bytes().all(|c| c.is_ascii_digit())
        && b.bytes().all(|c| c.is_ascii_digit())
    {
        return prefix.trim().to_owned();
    }
    if let Some((a, b)) = trimmed.split_once('/')
        && !a.is_empty()
        && !b.is_empty()
        && a.bytes().all(|c| c.is_ascii_digit())
        && b.bytes().all(|c| c.is_ascii_digit())
    {
        return String::new();
    }
    trimmed.to_owned()
}

fn threads_post_content(container: ElementRef<'_>) -> String {
    let mut parts = Vec::new();
    let span_sel = super::super::selector(r#"span[dir="auto"]"#);
    let mut seen_texts = HashSet::new();
    let outer_spans = outermost(
        container
            .select(&span_sel)
            .filter(|span| {
                !span
                    .ancestors()
                    .filter_map(ElementRef::wrap)
                    .take_while(|anc| anc.id() != container.id())
                    .any(|anc| {
                        let v = anc.value();
                        v.name() == "time"
                            || v.attribute("role") == Some("button")
                            || v.attribute("data-pressable-container").is_some()
                            || (v.name() == "a"
                                && v.attribute("href").is_some_and(|h| {
                                    h.starts_with("/@")
                                        || h.contains("/post/")
                                        || h.contains("l.threads.com")
                                        || h.contains("l.threads.net")
                                }))
                    })
            })
            .collect(),
    );
    for span in outer_spans {
        let raw = text_of(span);
        if raw.is_empty()
            || matches!(raw.as_str(), "Author" | "·" | "Top" | "View activity")
            || is_short_date_token(&raw)
        {
            continue;
        }
        let cleaned_text = strip_thread_fraction(&raw);
        if cleaned_text.is_empty() || !seen_texts.insert(cleaned_text.clone()) {
            continue;
        }
        let mut p = String::from("<p>");
        escaped(&cleaned_text, &mut p);
        p.push_str("</p>");
        parts.push(p);
    }

    // Images (skip profile pictures, tiny icons, and link-card thumbnails).
    for img in container.select(&super::super::selector("img[src]")) {
        let in_nested_quote = img
            .ancestors()
            .filter_map(ElementRef::wrap)
            .take_while(|anc| anc.id() != container.id())
            .any(|anc| {
                anc.value().attribute("data-pressable-container").is_some()
                    || (anc.value().name() == "a"
                        && anc
                            .value()
                            .attribute("href")
                            .is_some_and(|h| h.contains("l.threads.com")))
            });
        if in_nested_quote {
            continue;
        }
        let alt = img.value().attribute("alt").unwrap_or("").trim();
        let src = img.value().attribute("src").unwrap_or("").trim();
        if src.is_empty() || alt.contains("profile picture") {
            continue;
        }
        if let Some(w) = img
            .value()
            .attribute("width")
            .and_then(|w| w.parse::<u32>().ok())
            && w > 0
            && w <= 48
        {
            continue;
        }
        let mut html = String::from("<p><img src=\"");
        escaped(src, &mut html);
        html.push_str("\" alt=\"");
        escaped(alt, &mut html);
        html.push_str("\"></p>");
        parts.push(html);
    }

    // Link card.
    if let Some(card) = first(
        container,
        r#"a[href*="l.threads.com"], a[href*="l.threads.net"]"#,
    ) && let Some(href) = card.value().attribute("href")
        && let Some(actual) = threads_unwrap_redirect(href)
    {
        let label = text_of(card);
        let mut html = String::from("<p><a href=\"");
        escaped(&actual, &mut html);
        html.push_str("\">");
        escaped(if label.is_empty() { &actual } else { &label }, &mut html);
        html.push_str("</a></p>");
        parts.push(html);
    }

    // Nested quoted post.
    if let Some(quoted) = container
        .select(&super::super::selector("[data-pressable-container]"))
        .find(|el| el.id() != container.id())
    {
        let q_user = threads_username(quoted);
        let q_date = first(quoted, "time[datetime]")
            .and_then(|t| t.value().attribute("datetime"))
            .map(iso_date_prefix)
            .unwrap_or_default();
        let mut q_content = String::new();
        let q_spans = outermost(
            quoted
                .select(&span_sel)
                .filter(|span| {
                    !span
                        .ancestors()
                        .filter_map(ElementRef::wrap)
                        .take_while(|anc| anc.id() != quoted.id())
                        .any(|anc| {
                            let v = anc.value();
                            v.name() == "time"
                                || v.attribute("role") == Some("button")
                                || (v.name() == "a"
                                    && v.attribute("href").is_some_and(|h| {
                                        h.starts_with("/@") && !h.contains("/post/")
                                    }))
                        })
                })
                .collect(),
        );
        for span in q_spans {
            let t = strip_thread_fraction(&text_of(span));
            if !t.is_empty() && !matches!(t.as_str(), "Author" | "·") && !is_short_date_token(&t) {
                q_content.push_str("<p>");
                escaped(&t, &mut q_content);
                q_content.push_str("</p>");
            }
        }
        let q_html = render_quoted_post(&QuotedPost {
            author: if q_user.is_empty() {
                String::new()
            } else {
                format!("@{q_user}")
            },
            date: q_date,
            url: String::new(),
            content_html: q_content,
        });
        if !q_html.is_empty() {
            parts.push(q_html);
        }
    }

    parts.join("\n")
}

fn find_threads_posts_in_json(val: &Value, depth: usize, out: &mut Vec<(String, String)>) {
    if depth > 30 || out.len() >= 100 {
        return;
    }
    match val {
        Value::Object(map) => {
            if let Some(user) = map
                .get("user")
                .and_then(|u| u.get("username"))
                .and_then(Value::as_str)
                && let Some(text) = extract_threads_text_fragments(val, 0)
            {
                out.push((user.to_owned(), text));
            }
            for (k, v) in map {
                if k == "quoted_post" {
                    continue;
                }
                find_threads_posts_in_json(v, depth + 1, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                find_threads_posts_in_json(item, depth + 1, out);
            }
        }
        _ => {}
    }
}

fn extract_threads_text_fragments(val: &Value, depth: usize) -> Option<String> {
    if depth > 8 {
        return None;
    }
    match val {
        Value::Object(map) => {
            if let Some(fragments) = map
                .get("text_fragments")
                .and_then(|tf| tf.get("fragments"))
                .and_then(Value::as_array)
            {
                let mut combined = String::new();
                for frag in fragments {
                    if let Some(plain) = frag.get("plaintext").and_then(Value::as_str) {
                        combined.push_str(plain);
                    } else if let Some(user) = frag
                        .pointer("/mention_fragment/username")
                        .and_then(Value::as_str)
                    {
                        combined.push('@');
                        combined.push_str(user);
                    } else if let Some(url) = frag.get("linkified_web_url").and_then(Value::as_str)
                    {
                        combined.push_str(url);
                    }
                }
                let trimmed = combined.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
            for (k, v) in map {
                if k == "quoted_post" {
                    continue;
                }
                if let Some(found) = extract_threads_text_fragments(v, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(arr) => arr
            .iter()
            .find_map(|item| extract_threads_text_fragments(item, depth + 1)),
        _ => None,
    }
}

pub(super) fn read_threads(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let pagelets: Vec<ElementRef<'_>> = root
        .select(&super::super::selector(
            r#"[data-pagelet^="threads_post_page_"]"#,
        ))
        .filter(|p| first(*p, r#"a[href^="/@"], time[datetime]"#).is_some())
        .collect();

    if !pagelets.is_empty() {
        let main_author = threads_username(pagelets[0]);
        let mut thread_posts: Vec<ThreadsPostData> = Vec::new();
        let mut reply_groups: Vec<Vec<ThreadsPostData>> = Vec::new();
        let mut thread_ended = false;

        for pagelet in pagelets {
            let containers = outermost(
                pagelet
                    .select(&super::super::selector("[data-pressable-container]"))
                    .collect(),
            );
            let mut posts = Vec::new();
            for c in containers {
                let username = threads_username(c);
                if username.is_empty() {
                    continue;
                }
                let date = first(c, "time[datetime]")
                    .and_then(|t| t.value().attribute("datetime"))
                    .map(iso_date_prefix)
                    .unwrap_or_default();
                let permalink = first(c, r#"a[href*="/post/"]"#)
                    .and_then(|a| a.value().attribute("href"))
                    .map(|h| resolve_href(h, None, "https://www.threads.com"))
                    .unwrap_or_default();
                let content_html = threads_post_content(c);
                if substantial(&content_html) {
                    posts.push(ThreadsPostData {
                        username,
                        date,
                        permalink,
                        content_html,
                    });
                }
            }
            if posts.is_empty() {
                continue;
            }
            if !thread_ended && posts.len() == 1 && posts[0].username == main_author {
                thread_posts.push(posts.remove(0));
            } else {
                thread_ended = true;
                reply_groups.push(posts);
            }
        }

        let mut body = thread_posts
            .iter()
            .map(|p| p.content_html.as_str())
            .collect::<Vec<_>>()
            .join("<hr>");
        let mut comments = Vec::new();
        for group in reply_groups {
            let single = group.len() == 1;
            for (i, post) in group.into_iter().enumerate() {
                comments.push(CommentEntry {
                    author: format!("@{}", post.username),
                    date: post.date,
                    score: String::new(),
                    url: post.permalink,
                    depth: if single { 0 } else { i },
                    content_html: post.content_html,
                });
            }
        }
        append_comment_tree(&mut body, "Replies", &comments);
        if !substantial(&body) {
            return None;
        }
        let author = (!main_author.is_empty()).then(|| format!("@{main_author}"));
        let published = thread_posts
            .first()
            .map(|p| p.date.clone())
            .filter(|d| !d.is_empty());
        let mut byline = Vec::new();
        if let Some(a) = &author {
            byline.push(a.clone());
        }
        if let Some(d) = &published {
            byline.push(d.clone());
        }
        return Some(Article {
            reader: "threads",
            title: post_title(author.as_deref().unwrap_or(""), "Threads"),
            author,
            published,
            site: Some("Threads".into()),
            byline,
            body,
            ..Article::default()
        });
    }

    // SSR fallback: `div[role="region"]` with `/@username` link + JSON reply scripts.
    let region = first(root, r#"div[role="region"]"#)?;
    let main_author = threads_username(region);
    if main_author.is_empty() {
        return None;
    }
    let mut body = threads_post_content(region);

    let mut json_posts = Vec::new();
    let mut seen = HashSet::new();
    for script in root.select(&super::super::selector(
        r#"script[type="application/json"]"#,
    )) {
        let raw: String = script.text().collect();
        if !raw.contains("\"text_fragments\"") || !raw.contains("\"username\"") {
            continue;
        }
        if let Ok(json) = serde_json::from_str::<Value>(&raw) {
            let mut found = Vec::new();
            find_threads_posts_in_json(&json, 0, &mut found);
            for (u, t) in found {
                let key = format!("{u}:{}", t.chars().take(80).collect::<String>());
                if seen.insert(key) {
                    json_posts.push((u, t));
                }
            }
        }
    }
    let mut comments = Vec::new();
    let mut skipped_root = false;
    for (u, t) in json_posts {
        if !skipped_root && u == main_author {
            skipped_root = true;
            continue;
        }
        let mut content_html = String::from("<p>");
        escaped(&t, &mut content_html);
        content_html.push_str("</p>");
        comments.push(CommentEntry {
            author: format!("@{u}"),
            date: String::new(),
            score: String::new(),
            url: String::new(),
            depth: 0,
            content_html,
        });
    }
    append_comment_tree(&mut body, "Replies", &comments);

    if !substantial(&body) {
        return None;
    }
    let author = format!("@{main_author}");
    let published = first(region, "time[datetime]")
        .and_then(|t| t.value().attribute("datetime"))
        .map(iso_date_prefix)
        .filter(|d| !d.is_empty());
    let mut byline = vec![author.clone()];
    if let Some(d) = &published {
        byline.push(d.clone());
    }
    Some(Article {
        reader: "threads",
        title: post_title(&author, "Threads"),
        author: Some(author),
        published,
        site: Some("Threads".into()),
        byline,
        body,
        ..Article::default()
    })
}

// ---- LinkedIn ----------------------------------------------------------

/// Extract visible text inside a LinkedIn element while skipping `.visually-hidden`
/// and optional badge/supplementary classes (bounded by `MAX_DEPTH`).
fn linkedin_visible_text(element: ElementRef<'_>, skip_classes: &[&str]) -> String {
    fn walk(el: ElementRef<'_>, skip_classes: &[&str], out: &mut String, depth: usize) {
        if has_class(el, "visually-hidden") || skip_classes.iter().any(|c| has_class(el, c)) {
            return;
        }
        if depth > super::super::MAX_DEPTH {
            out.extend(el.text());
            super::super::FLATTENED.with(|flattened| flattened.set(true));
            return;
        }
        for child in el.children() {
            match child.value() {
                Node::Text(t) => out.push_str(t),
                Node::Element(_) => {
                    if let Some(child_el) = ElementRef::wrap(child) {
                        walk(child_el, skip_classes, out, depth + 1);
                    }
                }
                _ => {}
            }
        }
    }
    let mut raw = String::new();
    walk(element, skip_classes, &mut raw, 0);
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn linkedin_commentary_html(el: ElementRef<'_>) -> String {
    let cleaned = clean_children(el, Dialect::LinkedIn);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.contains("<p") {
        trimmed.to_owned()
    } else {
        format!("<p>{trimmed}</p>")
    }
}

pub(super) fn read_linkedin(document: &Html) -> Option<Article> {
    let root = document.root_element();

    // 1. Feed / activity post (`[role="article"].feed-shared-update-v2`).
    if let Some(post) = first(root, r#"[role="article"].feed-shared-update-v2"#) {
        let quoted_wrapper = first(post, ".feed-shared-update-v2__update-content-wrapper");
        let main_text = post
            .select(&super::super::selector(
                ".update-components-text.update-components-update-v2__commentary",
            ))
            .find(|el| {
                !quoted_wrapper.is_some_and(|qw| el.ancestors().any(|anc| anc.id() == qw.id()))
            })
            .map(linkedin_commentary_html)
            .unwrap_or_default();

        let mut parts = Vec::new();
        if substantial(&main_text) {
            parts.push(main_text);
        }

        let inside_quoted_or_comment = |el: ElementRef<'_>| {
            quoted_wrapper.is_some_and(|qw| el.ancestors().any(|anc| anc.id() == qw.id()))
                || el.ancestors().filter_map(ElementRef::wrap).any(|anc| {
                    anc.value().name() == "article" && has_class(anc, "comments-comment-entity")
                })
        };

        for img in post.select(&super::super::selector(
            ".update-components-image img[src], .feed-shared-image img[src]",
        )) {
            if inside_quoted_or_comment(img) {
                continue;
            }
            let src = img.value().attribute("src").unwrap_or("").trim();
            if src.is_empty() || src.contains("profile-displayphoto") || src.contains("avm-avatar")
            {
                continue;
            }
            let alt = img.value().attribute("alt").unwrap_or("").trim();
            let mut html = String::from("<p><img src=\"");
            escaped(src, &mut html);
            html.push_str("\" alt=\"");
            escaped(alt, &mut html);
            html.push_str("\"></p>");
            parts.push(html);
        }

        if let Some(video) = post
            .select(&super::super::selector(
                ".update-components-linkedin-video video[poster]",
            ))
            .find(|v| !inside_quoted_or_comment(*v))
            && let Some(poster) = video
                .value()
                .attribute("poster")
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let mut html = String::from("<p><img src=\"");
            escaped(poster, &mut html);
            html.push_str("\" alt=\"Video thumbnail\"></p>");
            parts.push(html);
        }

        if let Some(qw) = quoted_wrapper {
            let q_author = first(qw, ".update-components-actor__title")
                .map(|el| {
                    linkedin_visible_text(
                        el,
                        &[
                            "update-components-actor__supplementary-actor-info",
                            "text-view-model__verified-icon",
                        ],
                    )
                })
                .unwrap_or_default();
            let q_content = first(
                qw,
                ".update-components-text.update-components-update-v2__commentary",
            )
            .map(linkedin_commentary_html)
            .unwrap_or_default();
            let q_url = first(
                qw,
                "a.update-components-mini-update-v2__link-to-details-page[href]",
            )
            .and_then(|a| a.value().attribute("href"))
            .map(|h| {
                let resolved = resolve_href(h, None, "https://www.linkedin.com");
                resolved.split('?').next().unwrap_or(&resolved).to_owned()
            })
            .unwrap_or_default();
            let q_html = render_quoted_post(&QuotedPost {
                author: q_author,
                date: String::new(),
                url: q_url,
                content_html: q_content,
            });
            if !q_html.is_empty() {
                parts.push(q_html);
            }
        }

        let mut body = parts.join("\n");

        let mut comments = Vec::new();
        let top_sel = super::super::selector(
            "article.comments-comment-entity:not(.comments-comment-entity--reply)",
        );
        let reply_sel =
            super::super::selector(".comments-replies-list article.comments-comment-entity--reply");
        let extract_comment = |el: ElementRef<'_>, depth: usize| -> Option<CommentEntry> {
            let author = text_at(el, ".comments-comment-meta__description-title")?;
            let content_html = first(
                el,
                ".comments-comment-entity__content .update-components-text",
            )
            .map(linkedin_commentary_html)
            .unwrap_or_default();
            if !substantial(&content_html) {
                return None;
            }
            let date = text_at(el, "time.comments-comment-meta__data").unwrap_or_default();
            let url = first(el, "a.comments-comment-meta__description-container[href]")
                .and_then(|a| a.value().attribute("href"))
                .map(|h| {
                    let resolved = resolve_href(h, None, "https://www.linkedin.com");
                    resolved.split('?').next().unwrap_or(&resolved).to_owned()
                })
                .unwrap_or_default();
            let score = text_at(
                el,
                ".comments-comment-social-bar__reactions-count--cr span.v-align-middle",
            )
            .map(|r| format!("{r} reactions"))
            .unwrap_or_default();
            Some(CommentEntry {
                author,
                date,
                score,
                url,
                depth,
                content_html,
            })
        };
        for top in post.select(&top_sel) {
            if let Some(c) = extract_comment(top, 0) {
                comments.push(c);
            }
            for reply in top.select(&reply_sel) {
                if let Some(r) = extract_comment(reply, 1) {
                    comments.push(r);
                }
            }
        }
        append_comment_tree(&mut body, "Comments", &comments);

        if !substantial(&body) {
            return None;
        }

        let author = first(post, ".update-components-actor__title")
            .map(|el| {
                linkedin_visible_text(
                    el,
                    &[
                        "update-components-actor__supplementary-actor-info",
                        "text-view-model__verified-icon",
                    ],
                )
            })
            .filter(|a| !a.is_empty());

        let mut metadata = Map::new();
        if let Some(urn) = post
            .value()
            .attribute("data-urn")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            metadata.insert("post_urn".into(), urn.into());
        }

        let title = post_title(author.as_deref().unwrap_or(""), "LinkedIn");
        let byline = author.iter().cloned().collect();
        return Some(Article {
            reader: "linkedin",
            title,
            author,
            site: Some("LinkedIn".into()),
            byline,
            body,
            metadata,
            ..Article::default()
        });
    }

    // 2. LinkedIn Pulse long-form article.
    let pulse_body =
        first(root, ".reader-article-content").or_else(|| first(root, "article.article-main"))?;
    let body = clean_children(pulse_body, Dialect::LinkedIn);
    if !substantial(&body) {
        return None;
    }
    let title = text_at(root, "h1.reader-article-header__title")
        .or_else(|| text_at(root, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;
    let author = meta_content(document, "author")
        .or_else(|| text_at(root, ".reader-author-info__author-link"));
    let published = meta_content(document, "article:published_time");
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
    Some(Article {
        reader: "linkedin",
        title,
        author,
        published,
        site: Some("LinkedIn".into()),
        byline,
        body,
        ..Article::default()
    })
}

#[cfg(test)]
mod tests {
    use crate::formats::html::extract_html;

    #[test]
    fn bluesky_reads_noscript_summary_and_post_images_without_avatars() {
        let html = r#"<html><head>
            <meta property="og:url" content="https://bsky.app/profile/ada.example/post/42">
            <meta property="og:image" content="https://cdn.bsky.app/img/avatar_thumbnail/face.jpg">
            <meta property="og:image" content="https://cdn.bsky.app/img/feed_thumbnail/photo.jpg">
            </head><body><noscript><div id="bsky_post_summary">
            <h3>Post</h3><p id="bsky_display_name">Ada</p><p id="bsky_handle">@ada.example</p>
            <p id="bsky_post_text">Rain &amp; sunshine.

A second paragraph.</p>
            <p id="bsky_post_indexedat">2026-12-19T01:27:46.153Z</p></div>
            <div>Enable JavaScript to use Bluesky.</div></noscript></body></html>"#;
        let doc = extract_html(html, None).unwrap();
        assert_eq!(doc.metadata["author"], "Ada");
        assert_eq!(doc.metadata["site"], "Bluesky");
        for expected in [
            "@ada.example",
            "2026-12-19",
            "Rain & sunshine.\n\nA second paragraph.",
            "/feed_fullsize/photo.jpg",
        ] {
            assert!(
                doc.markdown.contains(expected),
                "missing {expected} in {}",
                doc.markdown
            );
        }
        assert!(!doc.markdown.contains("face.jpg") && !doc.markdown.contains("Enable JavaScript"));
    }

    #[test]
    fn mastodon_same_local_part_on_another_host_starts_replies() {
        let html = r#"<div id="mastodon">
            <div class="detailed-status__wrapper"><span class="display-name__account">@Alice@Mastodon.Social</span>
                <div class="status__content"><p>Original post</p></div></div>
            <div class="status__wrapper"><div class="status" data-id="2">
                <span class="display-name__account">@alice</span>
                <div class="status__content"><p>Local continuation</p></div></div></div>
            <div class="status__wrapper"><div class="status" data-id="3">
                <span class="display-name__account">@alice@other.social</span>
                <div class="status__content"><p>Remote comment</p></div></div></div>
            </div>"#;
        let doc = extract_html(html, Some("https://mastodon.social/@alice/1")).unwrap();
        let (thread, replies) = doc.markdown.split_once("Replies").unwrap();
        assert!(thread.contains("Local continuation") && !thread.contains("Remote comment"));
        assert!(replies.contains("@alice@other.social") && replies.contains("Remote comment"));
    }

    #[test]
    fn mastodon_reads_static_json_ld_with_html_author_date_and_attachments() {
        let html = r#"<meta property="og:site_name" content="Example Social">
            <script type="application/ld+json">{"@type":"WebSite"}</script>
            <script type="application/ld+json">{"@type":"SocialMediaPosting",
            "author":{"name":"Ada","alternateName":"@ada@example.social"},
            "datePublished":"2026-04-05T09:00:00Z","url":"https://example.social/@ada/1",
            "text":"<p>Hello <a href=\"https://example.org/\">friends</a><span class=\"invisible\">hidden</span></p>",
            "image":[{"@type":"ImageObject","contentURL":"https://example.org/a.png","description":"Chart"}],
            "attachment":[{"type":"image","url":"https://example.org/b.png","name":"Map"}]}
            </script><div id="mastodon"></div>"#;
        let article = super::read_mastodon(&scraper::Html::parse_document(html), None).unwrap();
        assert_eq!(article.author.as_deref(), Some("Ada"));
        assert_eq!(article.published.as_deref(), Some("2026-04-05T09:00:00Z"));
        assert_eq!(
            article.canonical.as_deref(),
            Some("https://example.social/@ada/1")
        );
        let doc = extract_html(&article.build().page.unwrap(), None).unwrap();
        assert_eq!(doc.metadata["site"], "Example Social");
        for expected in [
            "@ada@example.social",
            "[friends](https://example.org/)",
            "![Chart](https://example.org/a.png)",
            "![Map](https://example.org/b.png)",
        ] {
            assert!(
                doc.markdown.contains(expected),
                "missing {expected} in {}",
                doc.markdown
            );
        }
        assert!(!doc.markdown.contains("hidden"));
    }

    #[test]
    fn mastodon_initial_state_selects_only_the_requested_status() {
        let html = r#"<div id="mastodon"></div><script id="initial-state" type="application/json">
            {"statuses":{"1":{"content":"<p>Another status</p>"},
              "2":{"content":"<p>Current status</p>","account":{"acct":"ada@example.social"},
                   "created_at":"2026-11-06T05:00:00Z","media_attachments":[
                     {"type":"image","url":"https://example.social/photo.jpg","description":"Clouds"}]}}}
            </script>"#;
        let url = url::Url::parse("https://example.social/@ada/2").unwrap();
        let article =
            super::read_mastodon(&scraper::Html::parse_document(html), Some(&url)).unwrap();
        assert_eq!(article.author.as_deref(), Some("@ada@example.social"));
        assert_eq!(article.published.as_deref(), Some("2026-11-06T05:00:00Z"));
        assert!(article.body.contains("Current status") && article.body.contains("photo.jpg"));
        assert!(!article.body.contains("Another status"));

        // Also verify end-to-end routing via `extract_html` (not only direct `read_mastodon`).
        let doc = extract_html(html, Some("https://example.social/@ada/2")).unwrap();
        assert_eq!(doc.metadata["author"], "@ada@example.social");
        assert!(doc.markdown.contains("Current status"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("![Clouds](https://example.social/photo.jpg)"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("Another status"), "{}", doc.markdown);
    }

    #[test]
    fn mastodon_settings_only_state_requires_post_metadata() {
        let html = r#"<script id="initial-state" type="application/json">{"meta":{
            "repository":"mastodon/mastodon","title":"Local Server"}}</script>
            <meta property="og:type" content="article">
            <meta property="og:title" content="Alice (@alice@example.social)">
            <meta property="og:description" content="Some &lt;code&gt; &amp; text.">"#;
        let read = |s: &str| super::read_mastodon(&scraper::Html::parse_document(s), None);
        let article = read(html).unwrap();
        assert_eq!(article.author.as_deref(), Some("Alice"));
        assert_eq!(article.site.as_deref(), Some("Local Server"));
        assert!(article.body.contains("Some &lt;code&gt; &amp; text."));
        assert!(read(&html.replace("article", "profile")).is_none());
    }

    #[test]
    fn bluesky_thread_upgrades_images_and_nests_replies() {
        let html = r#"<html><head><meta name="twitter:value1" content="2026-04-02T14:00:00Z"></head><body>
            <div data-testid="postThreadScreen">
              <div data-testid="postThreadItem-by-alice.bsky.social">
                <a aria-label="Alice's avatar" href="/profile/alice.bsky.social"></a>
                <div data-word-wrap="1">Part one of the thread on Bluesky.</div>
                <img src="https://cdn.bsky.app/img/feed_thumbnail/plain/did:plc:1/img1@jpeg" alt="Chart">
              </div>
              <div data-testid="postThreadItem-by-alice.bsky.social">
                <div data-word-wrap="1">Part two continues the analysis.</div>
              </div>
              <div data-testid="postThreadItem-by-bob.bsky.social">
                <div></div>
                <a href="/profile/bob.bsky.social">Bob</a>
                <a href="/profile/bob.bsky.social/post/r1" aria-label="April 2, 2026 at 3:00 PM">1h</a>
                <div data-word-wrap="1">Great thread!</div>
              </div>
              <div data-testid="postThreadItem-by-carol.bsky.social">
                <div><div style="width: 2px; background-color: rgb(200, 200, 200)"></div></div>
                <a href="/profile/carol.bsky.social">Carol</a>
                <a href="/profile/carol.bsky.social/post/r2" aria-label="April 2, 2026 at 3:05 PM">55m</a>
                <div data-word-wrap="1">Seconding this!</div>
              </div>
            </div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://bsky.app/profile/alice.bsky.social/post/abc"),
        )
        .unwrap();
        assert!(
            doc.markdown.contains("Part one of the thread on Bluesky."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Part two continues the analysis."),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("/feed_fullsize/"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("/feed_thumbnail/"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**Bob @bob.bsky.social**"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("> > **Carol @carol.bsky.social**"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Bluesky");
    }

    #[test]
    fn mastodon_status_works_on_custom_instance_and_replaces_emoji() {
        let html = r#"<html><head>
            <meta property="og:site_name" content="Hachyderm">
            <meta property="og:published_time" content="2026-04-05T09:00:00Z">
        </head><body>
            <div id="mastodon">
              <div class="detailed-status__wrapper">
                <span class="display-name__html">Ada <img class="emojione" alt="🦀" src="/crab.png"></span>
                <span class="display-name__account">@ada@hachyderm.io</span>
                <div class="status__content"><div class="status__content__text">
                  <p>Shipping native builds <a href="https://example.org/release"><span class="invisible">https://</span>example.org/release</a>!</p>
                </div></div>
              </div>
              <div class="status__wrapper">
                <div class="status status--first-in-thread" data-id="2">
                  <span class="display-name__html">Linus</span>
                  <span class="display-name__account">@linus@fosstodon.org</span>
                  <a class="status__relative-time" href="/@linus/2"><time datetime="2026-04-05T10:00:00Z">1h</time></a>
                  <div class="status__content"><div class="status__content__text"><p>Looks fast!</p></div></div>
                </div>
              </div>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://hachyderm.io/@ada/123456")).unwrap();
        assert!(doc.markdown.contains("Ada 🦀"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains(
                "Shipping native builds [example.org/release](https://example.org/release)!"
            ),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**Linus @linus@fosstodon.org**"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("Looks fast!"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "Hachyderm");
    }

    #[test]
    fn threads_pagelet_extracts_thread_and_replies() {
        let html = r#"<html><body>
            <div data-pagelet="threads_post_page_1">
              <div data-pressable-container="true">
                <a href="/@builder" role="link">builder</a>
                <a href="/@builder/post/p1"><time datetime="2026-04-03T12:00:00Z">2h</time></a>
                <span dir="auto">Launching v2 today! 1/2</span>
              </div>
            </div>
            <div data-pagelet="threads_post_page_2">
              <div data-pressable-container="true">
                <a href="/@reader" role="link">reader</a>
                <a href="/@reader/post/p2"><time datetime="2026-04-03T12:10:00Z">1h</time></a>
                <span dir="auto">Congrats on the launch!</span>
              </div>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://www.threads.com/@builder/post/p1")).unwrap();
        assert!(
            doc.markdown.contains("Launching v2 today!"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("1/2"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**@reader**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Congrats on the launch!"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Threads");
    }

    #[test]
    fn linkedin_post_extracts_commentary_quoted_repost_and_nested_comments() {
        let html = r#"<html><body>
            <div role="article" class="feed-shared-update-v2" data-urn="urn:li:activity:999">
              <span class="update-components-actor__title">Jane Doe<span class="visually-hidden">Jane Doe</span></span>
              <div class="update-components-text update-components-update-v2__commentary">
                <span>Great engineering lessons from scaling queues.</span>
                <button class="feed-shared-inline-show-more-text__see-more-less-toggle">...see more</button>
              </div>
              <div class="feed-shared-update-v2__update-content-wrapper">
                <span class="update-components-actor__title">Original Author</span>
                <div class="update-components-text update-components-update-v2__commentary">Always bound your retry buffers.</div>
              </div>
              <article class="comments-comment-entity">
                <span class="comments-comment-meta__description-title">Reviewer One</span>
                <time class="comments-comment-meta__data">2h</time>
                <div class="comments-comment-entity__content"><div class="update-components-text">Backpressure saved us last quarter.</div></div>
                <div class="comments-replies-list">
                  <article class="comments-comment-entity comments-comment-entity--reply">
                    <span class="comments-comment-meta__description-title">Jane Doe</span>
                    <div class="comments-comment-entity__content"><div class="update-components-text">Totally agree!</div></div>
                  </article>
                </div>
              </article>
            </div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://www.linkedin.com/posts/janedoe_scaling-999"),
        )
        .unwrap();
        assert!(
            doc.markdown
                .contains("Great engineering lessons from scaling queues."),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("see more"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("**Original Author**"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Always bound your retry buffers."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**Reviewer One**"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("> > **Jane Doe**"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "LinkedIn");
        assert_eq!(doc.metadata["author"], "Jane Doe");
    }
}
