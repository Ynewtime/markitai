//! Threaded forum readers: Reddit (shreddit + old Reddit) and Discourse, plus
//! shared nested-comment and quoted-post HTML helpers reused by social readers.

use super::super::Attribute;
use super::{
    Article, Dialect, clean_children, escaped, first, has_class, meta_content, substantial,
    text_at, text_of,
};
use scraper::{ElementRef, Html};
use serde_json::Map;
use url::Url;

const MAX_COMMENT_DEPTH: usize = 6;
const MAX_COMMENTS: usize = 200;

pub(super) struct CommentEntry {
    pub author: String,
    pub date: String,
    pub score: String,
    pub url: String,
    pub depth: usize,
    pub content_html: String,
}

pub(super) struct QuotedPost {
    pub author: String,
    pub date: String,
    pub url: String,
    pub content_html: String,
}

/// Extract a clean `YYYY-MM-DD` prefix from an ISO-8601 timestamp string.
pub(super) fn iso_date_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    let date = trimmed.split('T').next().unwrap_or(trimmed);
    let b = date.as_bytes();
    if b.len() >= 10
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        date[..10].to_owned()
    } else {
        String::new()
    }
}

/// Format an optional relative or absolute link against a base origin,
/// normalizing protocol-relative `//` URLs and rejecting non-`http(s)` schemes.
pub(super) fn resolve_href(href: &str, base: Option<&Url>, default_origin: &str) -> String {
    let trimmed = href.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let candidate = if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_owned()
    } else if let Some(base) = base
        && let Ok(joined) = base.join(trimmed)
    {
        joined.to_string()
    } else if trimmed.starts_with('/') && !default_origin.is_empty() {
        format!("{}{trimmed}", default_origin.trim_end_matches('/'))
    } else {
        return String::new();
    };
    Url::parse(&candidate)
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
        .map(|u| u.to_string())
        .unwrap_or_default()
}

/// Emit a Defuddle-style nested `<blockquote>` comment tree under `<h2>Comments</h2>`.
pub(super) fn append_comment_tree(out: &mut String, heading: &str, comments: &[CommentEntry]) {
    let valid: Vec<&CommentEntry> = comments
        .iter()
        .filter(|c| substantial(&c.content_html) || !c.author.is_empty())
        .take(MAX_COMMENTS)
        .collect();
    if valid.is_empty() {
        return;
    }

    out.push_str("<h2>");
    escaped(heading, out);
    out.push_str("</h2>");

    let mut open_depth = 0usize;
    for comment in valid {
        let target = comment.depth.min(MAX_COMMENT_DEPTH).min(open_depth);
        while open_depth > target {
            out.push_str("</blockquote>");
            open_depth -= 1;
        }
        out.push_str("<blockquote>");
        open_depth += 1;

        let mut header_parts = Vec::new();
        if !comment.author.is_empty() {
            let mut author_html = String::from("<strong>");
            escaped(&comment.author, &mut author_html);
            author_html.push_str("</strong>");
            header_parts.push(author_html);
        }
        if !comment.date.is_empty() {
            if !comment.url.is_empty() {
                let mut link_html = String::from("<a href=\"");
                escaped(&comment.url, &mut link_html);
                link_html.push_str("\">");
                escaped(&comment.date, &mut link_html);
                link_html.push_str("</a>");
                header_parts.push(link_html);
            } else {
                let mut date_html = String::new();
                escaped(&comment.date, &mut date_html);
                header_parts.push(date_html);
            }
        } else if !comment.url.is_empty() {
            let mut link_html = String::from("<a href=\"");
            escaped(&comment.url, &mut link_html);
            link_html.push_str("\">link</a>");
            header_parts.push(link_html);
        }
        if !comment.score.is_empty() {
            let mut score_html = String::new();
            escaped(&comment.score, &mut score_html);
            header_parts.push(score_html);
        }
        if !header_parts.is_empty() {
            out.push_str("<p>");
            out.push_str(&header_parts.join(" · "));
            out.push_str("</p>");
        }
        out.push_str(&comment.content_html);
    }
    while open_depth > 0 {
        out.push_str("</blockquote>");
        open_depth -= 1;
    }
}

/// Format an embedded/quoted social post as a clean `<blockquote>`.
pub(super) fn render_quoted_post(quoted: &QuotedPost) -> String {
    if quoted.author.is_empty() && quoted.content_html.trim().is_empty() {
        return String::new();
    }
    let mut out = String::from("<blockquote>");
    let mut header_parts = Vec::new();
    if !quoted.author.is_empty() {
        let mut a = String::from("<strong>");
        escaped(&quoted.author, &mut a);
        a.push_str("</strong>");
        header_parts.push(a);
    }
    if !quoted.date.is_empty() {
        if !quoted.url.is_empty() {
            let mut l = String::from("<a href=\"");
            escaped(&quoted.url, &mut l);
            l.push_str("\">");
            escaped(&quoted.date, &mut l);
            l.push_str("</a>");
            header_parts.push(l);
        } else {
            let mut d = String::new();
            escaped(&quoted.date, &mut d);
            header_parts.push(d);
        }
    } else if !quoted.url.is_empty() {
        let mut l = String::from("<a href=\"");
        escaped(&quoted.url, &mut l);
        l.push_str("\">link</a>");
        header_parts.push(l);
    }
    if !header_parts.is_empty() {
        out.push_str("<p>");
        out.push_str(&header_parts.join(" · "));
        out.push_str("</p>");
    }
    out.push_str(&quoted.content_html);
    out.push_str("</blockquote>");
    out
}

// ---- Reddit ------------------------------------------------------------

fn subreddit_from_url(address: Option<&Url>) -> Option<String> {
    let url = address?;
    let segs: Vec<&str> = url.path_segments()?.filter(|s| !s.is_empty()).collect();
    match segs.as_slice() {
        ["r", sub, ..] if !sub.is_empty() => Some((*sub).to_owned()),
        _ => None,
    }
}

fn read_old_reddit(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    // Bail on subreddit listing / homepage feeds (multiple `.thing.link` items or no `.commentarea`).
    first(root, ".commentarea")?;
    let link_sel = super::super::selector(".thing.link");
    let mut links = root.select(&link_sel);
    let thing_link = links.next()?;
    if links.next().is_some() {
        return None;
    }
    let title = text_at(thing_link, "a.title")
        .or_else(|| text_at(root, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;
    let author = thing_link
        .value()
        .attribute("data-author")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let subreddit = thing_link
        .value()
        .attribute("data-subreddit")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| subreddit_from_url(address));

    let mut body = String::new();
    if let Some(md) = first(thing_link, ".usertext-body .md") {
        body.push_str(&clean_children(md, Dialect::Plain));
    } else if let Some(link_el) = first(thing_link, "a.title[href]")
        && let Some(href) = link_el.value().attribute("href").map(str::trim)
        && (href.starts_with("http://") || href.starts_with("https://"))
    {
        body.push_str("<p><a href=\"");
        escaped(href, &mut body);
        body.push_str("\">");
        escaped(href, &mut body);
        body.push_str("</a></p>");
    }

    let mut comments = Vec::new();
    if let Some(area) = first(root, ".commentarea .sitetable") {
        collect_old_reddit_comments(area, 0, &mut comments);
    }
    append_comment_tree(&mut body, "Comments", &comments);

    if !substantial(&body) {
        return None;
    }

    let site = subreddit
        .as_deref()
        .map(|s| format!("r/{s}"))
        .unwrap_or_else(|| "Reddit".into());
    let mut byline = Vec::new();
    if let Some(a) = &author {
        byline.push(format!("u/{a}"));
    }
    if let Some(sub) = &subreddit {
        byline.push(format!("r/{sub}"));
    }

    let mut metadata = Map::new();
    if let Some(sub) = subreddit {
        metadata.insert("subreddit".into(), sub.into());
    }

    Some(Article {
        reader: "reddit",
        title,
        author,
        site: Some(site),
        byline,
        body,
        metadata,
        ..Article::default()
    })
}

fn collect_old_reddit_comments(
    container: ElementRef<'_>,
    depth: usize,
    out: &mut Vec<CommentEntry>,
) {
    if out.len() >= MAX_COMMENTS || depth > MAX_COMMENT_DEPTH {
        return;
    }
    for child in container.children().filter_map(ElementRef::wrap) {
        if !(has_class(child, "thing") && has_class(child, "comment")) {
            continue;
        }
        let author = child
            .value()
            .attribute("data-author")
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        let permalink = child
            .value()
            .attribute("data-permalink")
            .map(|p| resolve_href(p, None, "https://reddit.com"))
            .unwrap_or_default();
        let entry = child
            .children()
            .filter_map(ElementRef::wrap)
            .find(|el| has_class(*el, "entry"));
        let score = entry
            .and_then(|e| text_at(e, ".tagline .score.unvoted"))
            .unwrap_or_default();
        let date = entry
            .and_then(|e| first(e, ".tagline time[datetime]"))
            .and_then(|t| t.value().attribute("datetime"))
            .map(iso_date_prefix)
            .unwrap_or_default();
        let content_html = entry
            .and_then(|e| first(e, ".usertext-body .md"))
            .map(|md| clean_children(md, Dialect::Plain))
            .unwrap_or_default();

        if substantial(&content_html) {
            out.push(CommentEntry {
                author,
                date,
                score,
                url: permalink,
                depth,
                content_html,
            });
        }

        if let Some(child_box) = child
            .children()
            .filter_map(ElementRef::wrap)
            .find(|el| has_class(*el, "child"))
            && let Some(nested_table) = child_box
                .children()
                .filter_map(ElementRef::wrap)
                .find(|el| has_class(*el, "sitetable"))
        {
            collect_old_reddit_comments(nested_table, depth + 1, out);
        }
    }
}

fn read_shreddit(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    // Bail on multi-post subreddit/homepage feeds so listings aren't truncated to the first post.
    let post_sel = super::super::selector("shreddit-post");
    let mut posts = root.select(&post_sel);
    let post = posts.next()?;
    if posts.next().is_some() {
        return None;
    }
    let title = post
        .value()
        .attribute("post-title")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| text_at(post, "h1"))
        .or_else(|| text_at(root, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;
    let author = post
        .value()
        .attribute("author")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let subreddit = post
        .value()
        .attribute("subreddit-prefixed-name")
        .map(|s| s.trim().trim_start_matches("r/").to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            post.value()
                .attribute("subreddit-name")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| subreddit_from_url(address));

    let mut body = String::new();
    if let Some(text_body) = first(post, r#"[slot="text-body"]"#) {
        body.push_str(&clean_children(text_body, Dialect::Plain));
    }
    if let Some(img) =
        first(post, "#post-image").or_else(|| first(post, r#"[slot="post-media-container"] img"#))
        && let Some(src) = img
            .value()
            .attribute("src")
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let alt = img.value().attribute("alt").unwrap_or("").trim();
        body.push_str("<p><img src=\"");
        escaped(src, &mut body);
        body.push_str("\" alt=\"");
        escaped(alt, &mut body);
        body.push_str("\"></p>");
    }

    let mut comments = Vec::new();
    let comment_sel = super::super::selector("shreddit-comment");
    for comment in root.select(&comment_sel).take(MAX_COMMENTS) {
        let depth = comment
            .value()
            .attribute("depth")
            .and_then(|d| d.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let c_author = comment
            .value()
            .attribute("author")
            .map(str::trim)
            .unwrap_or("")
            .to_owned();
        let score = comment
            .value()
            .attribute("score")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("{s} points"))
            .unwrap_or_default();
        let permalink = comment
            .value()
            .attribute("permalink")
            .map(|p| resolve_href(p, None, "https://reddit.com"))
            .unwrap_or_default();
        let date = comment
            .value()
            .attribute("created")
            .or_else(|| {
                first(comment, "time[datetime]").and_then(|t| t.value().attribute("datetime"))
            })
            .map(iso_date_prefix)
            .unwrap_or_default();
        // Select direct comment body (avoid grabbing a nested shreddit-comment's slot)
        let content_html = comment
            .select(&super::super::selector(r#"[slot="comment"]"#))
            .find(|el| {
                el.ancestors()
                    .filter_map(ElementRef::wrap)
                    .find(|anc| anc.value().name() == "shreddit-comment")
                    .is_some_and(|anc| anc.id() == comment.id())
            })
            .map(|el| clean_children(el, Dialect::Plain))
            .unwrap_or_default();

        if substantial(&content_html) {
            comments.push(CommentEntry {
                author: c_author,
                date,
                score,
                url: permalink,
                depth,
                content_html,
            });
        }
    }
    append_comment_tree(&mut body, "Comments", &comments);

    if !substantial(&body) {
        return None;
    }

    let site = subreddit
        .as_deref()
        .map(|s| format!("r/{s}"))
        .unwrap_or_else(|| "Reddit".into());
    let mut byline = Vec::new();
    if let Some(a) = &author {
        byline.push(format!("u/{a}"));
    }
    if let Some(sub) = &subreddit {
        byline.push(format!("r/{sub}"));
    }

    let mut metadata = Map::new();
    if let Some(sub) = subreddit {
        metadata.insert("subreddit".into(), sub.into());
    }

    Some(Article {
        reader: "reddit",
        title,
        author,
        site: Some(site),
        byline,
        body,
        metadata,
        ..Article::default()
    })
}

pub(super) fn read_reddit(document: &Html, address: Option<&Url>) -> Option<Article> {
    read_old_reddit(document, address).or_else(|| read_shreddit(document, address))
}

// ---- Discourse ---------------------------------------------------------

fn discourse_visible(el: ElementRef<'_>) -> bool {
    !std::iter::once(el)
        .chain(el.ancestors().filter_map(ElementRef::wrap))
        .any(super::super::is_hidden)
}

/// The crawler view modern Discourse serves inside `<noscript data-path="/t/...">`.
/// A parser with scripting on (as browsers and this one parse) keeps a
/// `noscript`'s content as text, so the posts are its markup, not elements.
fn discourse_noscript_crawler(document: &Html) -> Option<String> {
    let mut candidates: Vec<(bool, String)> = document
        .select(&super::super::selector("noscript"))
        .filter(|noscript| discourse_visible(*noscript))
        .filter_map(|noscript| {
            let markup: String = noscript.text().collect();
            markup
                .contains("crawler-post")
                .then(|| (noscript.value().attribute("data-path").is_some(), markup))
        })
        .collect();
    // The page's own `noscript data-path` first.
    candidates.sort_by_key(|(has_path, _)| !*has_path);
    candidates.into_iter().next().map(|(_, markup)| markup)
}

pub(super) fn read_discourse(document: &Html, address: Option<&Url>) -> Option<Article> {
    let generator = meta_content(document, "generator").unwrap_or_default();
    if !generator.starts_with("Discourse") {
        return None;
    }
    if let Some(article) = read_discourse_in(document, document.root_element(), address) {
        return Some(article);
    }
    let markup = discourse_noscript_crawler(document)?;
    let fragment = super::super::parse::fragment(&markup);
    read_discourse_in(document, fragment.root_element(), address)
}

/// The topic whose posts are in `root`: the page itself, or the crawler view
/// parsed out of its `noscript` (head metadata still comes from `document`).
fn read_discourse_in(
    document: &Html,
    root: ElementRef<'_>,
    address: Option<&Url>,
) -> Option<Article> {
    let is_visible = discourse_visible;
    fn first_visible<'a>(scope: ElementRef<'a>, query: &str) -> Option<ElementRef<'a>> {
        scope
            .select(&super::super::selector(query))
            .find(|el| discourse_visible(*el))
    }
    // The Ember app's `.topic-post`s, or, in the server-rendered crawler view,
    // `.topic-body.crawler-post`s (meta in `.crawler-post-meta`, text in
    // `.post[itemprop="text"]`).
    let mut posts: Vec<ElementRef<'_>> = root
        .select(&super::super::selector(".topic-post"))
        .filter(|post| is_visible(*post))
        .collect();
    let crawler = posts.is_empty();
    if crawler {
        posts = root
            .select(&super::super::selector(".crawler-post"))
            .filter(|post| {
                // Visible and not a post quoted or nested in another.
                is_visible(*post)
                    && !post
                        .ancestors()
                        .filter_map(ElementRef::wrap)
                        .any(|a| has_class(a, "crawler-post"))
            })
            .collect();
    }
    if posts.is_empty() {
        return None;
    }

    let title = text_at(root, ".fancy-title")
        .or_else(|| {
            first(root, "h1[data-topic-id]").map(|h1| {
                let cleaned = clean_children(h1, Dialect::Discourse);
                super::super::parse::fragment(&cleaned)
                    .root_element()
                    .text()
                    .flat_map(str::split_whitespace)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        })
        .filter(|t| !t.is_empty())
        .or_else(|| text_at(root, "#topic-title h1"))
        .or_else(|| text_at(root, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;

    let site_name = meta_content(document, "og:site_name").unwrap_or_else(|| "Discourse".into());
    let category = text_at(root, ".badge-category__name")
        .or_else(|| text_at(root, "#topic-title .category-name"));
    let tags: Vec<String> = root
        .select(&super::super::selector("a.discourse-tag"))
        .filter_map(|el| {
            el.value()
                .attribute("data-tag-name")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| {
                    let t = text_of(el);
                    (!t.is_empty()).then_some(t)
                })
        })
        .collect();
    let published = meta_content(document, "article:published_time");

    let author_of = |post: ElementRef<'_>| -> String {
        first(post, ".names a[data-user-card]")
            .and_then(|el| {
                el.value()
                    .attribute("data-user-card")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .or_else(|| {
                        let t = text_of(el);
                        (!t.is_empty()).then_some(t)
                    })
            })
            .or_else(|| text_at(post, ".names .username"))
            .or_else(|| text_at(post, "[itemprop=\"author\"] [itemprop=\"name\"]"))
            .or_else(|| text_at(post, ".crawler-post-meta .creator"))
            .unwrap_or_default()
    };

    let date_of = |post: ElementRef<'_>| -> String {
        first(post, ".relative-date[data-time]")
            .and_then(|el| el.value().attribute("data-time"))
            .and_then(|raw| raw.trim().parse::<i64>().ok())
            .and_then(|ts| {
                let secs = if ts > 100_000_000_000 { ts / 1000 } else { ts };
                chrono::DateTime::<chrono::Utc>::from_timestamp(secs, 0)
                    .map(|dt| dt.format("%Y-%m-%d").to_string())
            })
            .or_else(|| {
                first(post, "time[datetime]")
                    .and_then(|t| t.value().attribute("datetime"))
                    .map(iso_date_prefix)
            })
            .unwrap_or_default()
    };

    let content_of = |post: ElementRef<'_>| -> String {
        first_visible(post, ".cooked")
            .or_else(|| first_visible(post, ".post[itemprop=\"text\"]"))
            .or_else(|| crawler.then(|| first_visible(post, ".post")).flatten())
            .map(|cooked| clean_children(cooked, Dialect::Discourse))
            .unwrap_or_default()
    };

    let op = posts
        .iter()
        .copied()
        .find(|p| has_class(*p, "topic-owner"))
        .or_else(|| posts.first().copied());

    let published = published.or_else(|| {
        op.and_then(|op_post| first(op_post, "time[datetime]"))
            .and_then(|t| t.value().attribute("datetime"))
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    });

    let mut body = String::new();
    let mut op_author = None;
    if let Some(op_post) = op {
        let a = author_of(op_post);
        if !a.is_empty() {
            op_author = Some(a);
        }
        body.push_str(&content_of(op_post));
    }

    let mut replies = Vec::new();
    for post in &posts {
        if op.is_some_and(|op_post| op_post.id() == post.id()) {
            continue;
        }
        let content_html = content_of(*post);
        if !substantial(&content_html) {
            continue;
        }
        // The crawler view names a post's address and likes in `meta`s that
        // are its own children (the author's `meta[itemprop=url]` is nested).
        let own_meta = |prop: &str| {
            post.children()
                .filter_map(ElementRef::wrap)
                .filter(|child| child.value().name() == "meta")
                .find(|child| child.value().attribute("itemprop") == Some(prop))
                .and_then(|child| child.value().attribute("content"))
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        let permalink = first(*post, "a.post-date[href]")
            .and_then(|a| a.value().attribute("href"))
            .or_else(|| own_meta("url"))
            .map(|href| resolve_href(href, address, ""))
            .unwrap_or_default();
        let likes = text_at(*post, "button.like-count")
            .filter(|s| !s.is_empty())
            .or_else(|| {
                own_meta("upvoteCount")
                    .filter(|count| *count != "0")
                    .map(str::to_owned)
            })
            .map(|s| format!("{s} likes"))
            .unwrap_or_default();
        replies.push(CommentEntry {
            author: author_of(*post),
            date: date_of(*post),
            score: likes,
            url: permalink,
            depth: 0,
            content_html,
        });
    }
    append_comment_tree(&mut body, "Replies", &replies);

    if !substantial(&body) {
        return None;
    }

    let mut byline = Vec::new();
    if let Some(a) = &op_author {
        byline.push(a.clone());
    }
    if let Some(cat) = &category {
        byline.push(cat.clone());
    }
    if let Some(pub_iso) = &published {
        let day = iso_date_prefix(pub_iso);
        if !day.is_empty() {
            byline.push(day);
        }
    }

    let mut metadata = Map::new();
    if let Some(cat) = category {
        metadata.insert("category".into(), cat.into());
    }
    if !tags.is_empty() {
        metadata.insert("tags".into(), tags.into());
    }

    Some(Article {
        reader: "discourse",
        title,
        author: op_author,
        published,
        site: Some(site_name),
        byline,
        body,
        metadata,
        ..Article::default()
    })
}

// ---- V2EX --------------------------------------------------------------

/// A V2EX time as it writes it in a `title` (`2026-12-21 21:51:41 +08:00`),
/// as ISO 8601.
fn v2ex_time(raw: &str) -> Option<String> {
    chrono::DateTime::parse_from_str(raw.trim(), "%Y-%m-%d %H:%M:%S %z")
        .ok()
        .map(|time| time.to_rfc3339_opts(chrono::SecondsFormat::Secs, false))
}

/// A V2EX topic (`/t/<id>`): its title, author, node and date, the topic text
/// and its supplements, and the replies on the page — without the sidebar
/// (`#Rightbar`: campaigns, node notes), ads or sign-in prompts.
pub(super) fn read_v2ex(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    let main = first(root, "#Main")?;
    let visible = discourse_visible;
    // The topic's own box is the one with the title.
    let topic = main
        .select(&super::super::selector(".box"))
        .find(|candidate| first(*candidate, ".header h1").is_some())?;
    let header = first(topic, ".header")?;
    let title = text_at(header, "h1")?;

    let author = header
        .select(&super::super::selector("small.gray a[href*=\"/member/\"]"))
        .map(text_of)
        .find(|name| !name.is_empty());
    let published = first(header, "small.gray span[title]")
        .and_then(|span| span.value().attribute("title"))
        .and_then(v2ex_time);
    let node = header
        .select(&super::super::selector("a[href^=\"/go/\"]"))
        .map(text_of)
        .find(|name| !name.is_empty());
    let tags: Vec<String> = root
        .select(&super::super::selector("#topic-replies a.tag, #Main a.tag"))
        .map(text_of)
        .filter(|tag| !tag.is_empty())
        .fold(Vec::new(), |mut tags, tag| {
            if !tags.contains(&tag) {
                tags.push(tag);
            }
            tags
        });

    let mut body = String::new();
    // The topic text, and each supplement under its own heading.
    for content in topic
        .select(&super::super::selector(".topic_content"))
        .filter(|content| {
            visible(*content)
                && !content
                    .ancestors()
                    .filter_map(ElementRef::wrap)
                    .any(|a| has_class(a, "subtle"))
        })
    {
        body.push_str(&clean_children(content, Dialect::Plain));
    }
    for supplement in topic
        .select(&super::super::selector(".subtle"))
        .filter(|el| visible(*el))
    {
        let Some(content) = first(supplement, ".topic_content").filter(|el| visible(*el)) else {
            continue;
        };
        let markup = clean_children(content, Dialect::Plain);
        if !substantial(&markup) {
            continue;
        }
        if let Some(label) = first(supplement, ".fade") {
            let name = label
                .children()
                .filter_map(|child| child.value().as_text().map(|t| t.to_string()))
                .collect::<String>();
            let name = name
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .trim_end_matches(['·', ' '])
                .to_owned();
            let when = first(label, "span[title]")
                .and_then(|span| span.value().attribute("title"))
                .and_then(v2ex_time)
                .map(|iso| super::show_time(&iso));
            let heading = match (name.is_empty(), when) {
                (false, Some(when)) => format!("{name} · {when}"),
                (false, None) => name,
                (true, Some(when)) => when,
                (true, None) => String::new(),
            };
            if !heading.is_empty() {
                body.push_str("<h2>");
                escaped(&heading, &mut body);
                body.push_str("</h2>");
            }
        }
        body.push_str(&markup);
    }

    let mut replies = Vec::new();
    for reply in main
        .select(&super::super::selector(
            "#topic-replies .cell[data-reply-id], .cell[id^=\"r_\"]",
        ))
        .filter(|el| visible(*el))
    {
        let Some(content) = first(reply, ".reply_content").filter(|el| visible(*el)) else {
            continue;
        };
        let content_html = clean_children(content, Dialect::Plain);
        if !substantial(&content_html) {
            continue;
        }
        let mut author = text_at(reply, "strong a[href*=\"/member/\"]").unwrap_or_default();
        if !author.is_empty() && first(reply, ".badge.op").is_some() {
            author.push_str(" (OP)");
        }
        let date = first(reply, "span.ago[title]")
            .and_then(|span| span.value().attribute("title"))
            .and_then(v2ex_time)
            .map(|iso| super::show_time(&iso))
            .unwrap_or_default();
        let floor = text_at(reply, "span.no")
            .map(|no| format!("#{no}"))
            .unwrap_or_default();
        let url = reply
            .value()
            .attribute("id")
            .map(|id| resolve_href(&format!("#{id}"), address, ""))
            .unwrap_or_default();
        replies.push(CommentEntry {
            author,
            date,
            score: floor,
            url,
            depth: 0,
            content_html,
        });
    }
    append_comment_tree(&mut body, "Replies", &replies);

    let mut byline = Vec::new();
    byline.extend(author.clone());
    byline.extend(node.clone());
    byline.extend(published.as_deref().map(super::show_time));
    if body.is_empty() && byline.is_empty() {
        return None;
    }

    let mut metadata = Map::new();
    if let Some(node) = node {
        metadata.insert("category".into(), node.into());
    }
    if !tags.is_empty() {
        metadata.insert("tags".into(), tags.into());
    }
    Some(Article {
        reader: "v2ex",
        title,
        author,
        published,
        site: Some("V2EX".into()),
        canonical: address.map(|url| {
            let mut url = url.clone();
            url.set_fragment(None);
            url.to_string()
        }),
        byline,
        body,
        metadata,
    })
}

// ---- LWN.net -----------------------------------------------------------

fn parse_lwn_date(text: &str) -> Option<String> {
    static LWN_DATE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = LWN_DATE.get_or_init(|| {
        regex::Regex::new(r"(?:Posted\s+)?(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),\s+(\d{4})").unwrap()
    });
    let caps = re.captures(text)?;
    let month = match &caps[1][..3] {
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
    Some(format!("{year:04}-{month}-{day:02}"))
}

fn lwn_direct_summary<'a>(box_el: ElementRef<'a>) -> Option<ElementRef<'a>> {
    box_el
        .children()
        .filter_map(ElementRef::wrap)
        .find(|el| el.value().name() == "summary")
}

pub(super) fn read_lwn(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let headline = first(root, ".PageHeadline")?;
    let article_text = first(root, ".ArticleText")?;
    let main = first(article_text, "main").unwrap_or(article_text);

    let title = text_at(headline, "h1").or_else(|| meta_content(document, "og:title"))?;
    let byline_el = first(root, ".Byline");
    let byline_text = byline_el.map(text_of).unwrap_or_default();
    let author = byline_el.and_then(|el| text_at(el, "b")).or_else(|| {
        let after_by = byline_text
            .split_once("by ")
            .or_else(|| byline_text.split_once("By "))
            .map(|(_, rest)| rest)?;
        let cut = after_by
            .split(['—', '–', '\n', '(', ';', '[', ']'])
            .next()
            .unwrap_or(after_by);
        let cut = cut.split("Posted").next().unwrap_or(cut);
        let cut = cut.split(" - ").next().unwrap_or(cut);
        let cleaned = cut.trim().trim_matches(['.', ',', ':', '[', ']']).trim();
        (!cleaned.is_empty()).then(|| cleaned.to_owned())
    });
    let published = parse_lwn_date(&byline_text);

    let mut body = clean_children(main, Dialect::Lwn);

    // Collect nested `details.CommentBox` discussions across the page (LWN places
    // them either inside `.ArticleText main` or as siblings right after `.ArticleText`).
    let box_sel = super::super::selector("details.CommentBox");
    let mut comments = Vec::new();
    for comment_box in root.select(&box_sel).take(MAX_COMMENTS) {
        let depth = comment_box
            .ancestors()
            .filter_map(ElementRef::wrap)
            .filter(|anc| anc.value().name() == "details" && has_class(*anc, "CommentBox"))
            .count();
        let Some(summary) = lwn_direct_summary(comment_box) else {
            continue;
        };
        let Some(poster) = first(summary, ".CommentPoster") else {
            continue;
        };
        let c_author = text_at(poster, "b").unwrap_or_default();
        let c_url = first(poster, r#"a[href^="/Articles/"]"#)
            .and_then(|a| a.value().attribute("href"))
            .map(|h| resolve_href(h, None, "https://lwn.net"))
            .unwrap_or_default();
        let c_date = parse_lwn_date(&text_of(poster)).unwrap_or_default();

        let c_title = text_at(summary, "h3.CommentTitle").unwrap_or_default();
        let parent_title = comment_box
            .ancestors()
            .filter_map(ElementRef::wrap)
            .find(|anc| anc.value().name() == "details" && has_class(*anc, "CommentBox"))
            .and_then(lwn_direct_summary)
            .and_then(|s| text_at(s, "h3.CommentTitle"))
            .unwrap_or_default();

        let mut content_html = String::new();
        if !c_title.is_empty() && c_title != parent_title {
            content_html.push_str("<p><strong>");
            escaped(&c_title, &mut content_html);
            content_html.push_str("</strong></p>");
        }
        if let Some(formatted) = comment_box
            .children()
            .filter_map(ElementRef::wrap)
            .find(|el| has_class(*el, "FormattedComment"))
        {
            content_html.push_str(&clean_children(formatted, Dialect::Plain));
        } else {
            for child in comment_box.children().filter_map(ElementRef::wrap) {
                let name = child.value().name();
                if matches!(name, "summary" | "details" | "form")
                    || has_class(child, "CommentReplyButton")
                    || (name == "a"
                        && child
                            .value()
                            .attribute("name")
                            .is_some_and(|n| n.starts_with("CommAnchor")))
                {
                    continue;
                }
                let frag = clean_children(child, Dialect::Plain);
                if substantial(&frag) {
                    content_html.push_str(&frag);
                }
            }
        }

        if substantial(&content_html) {
            comments.push(CommentEntry {
                author: c_author,
                date: c_date,
                score: String::new(),
                url: c_url,
                depth,
                content_html,
            });
        }
    }
    append_comment_tree(&mut body, "Comments", &comments);

    if !substantial(&body) {
        return None;
    }

    let mut byline = Vec::new();
    if let Some(a) = &author {
        byline.push(a.clone());
    }
    if let Some(p) = &published {
        byline.push(p.clone());
    }

    Some(Article {
        reader: "lwn",
        title,
        author,
        published,
        site: Some("LWN.net".into()),
        byline,
        body,
        ..Article::default()
    })
}

#[cfg(test)]
mod tests {
    use crate::formats::html::extract_html;

    #[test]
    fn shreddit_post_and_nested_comments_render_cleanly() {
        let html = r#"<html><head><title>Fast Rust parsers</title></head><body>
            <header><nav>Log In | Get App</nav></header>
            <shreddit-post author="rustacean" subreddit-prefixed-name="r/rust" post-title="Fast Rust parsers">
              <h1>Fast Rust parsers</h1>
              <div slot="text-body"><p>Sharing benchmarks for zero-copy HTML scanning.</p></div>
            </shreddit-post>
            <shreddit-comment author="alice" depth="0" score="42" permalink="/r/rust/comments/abc/c1" created="2026-04-01T10:00:00Z">
              <div slot="comment"><p>Impressive throughput numbers.</p></div>
            </shreddit-comment>
            <shreddit-comment author="bob" depth="1" score="15" permalink="/r/rust/comments/abc/c2" created="2026-04-01T11:00:00Z">
              <div slot="comment"><p>Agreed, SIMD really helps here.</p></div>
            </shreddit-comment>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://www.reddit.com/r/rust/comments/abc/fast_rust_parsers/"),
        )
        .unwrap();
        assert!(
            doc.markdown.starts_with("# Fast Rust parsers"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("zero-copy HTML scanning"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Comments"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**alice**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("42 points"), "{}", doc.markdown);
        assert!(doc.markdown.contains("> > **bob**"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("Log In"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "r/rust");
        assert_eq!(doc.metadata["author"], "rustacean");
    }

    #[test]
    fn old_reddit_post_and_nested_comments_render_cleanly() {
        let html = r#"<html><body>
            <div class="thing link" data-author="op_user" data-subreddit="programming">
              <a class="title" href="/r/programming/comments/1/hello">Old Reddit Thread</a>
              <div class="usertext-body"><div class="md"><p>Original post text on old reddit.</p></div></div>
            </div>
            <div class="commentarea">
              <div class="sitetable">
                <div class="thing comment" data-author="first" data-permalink="/r/programming/comments/1/c1">
                  <div class="entry">
                    <p class="tagline"><span class="score unvoted">9 points</span><time datetime="2026-03-10T08:00:00Z">1d</time></p>
                    <div class="usertext-body"><div class="md"><p>First level comment.</p></div></div>
                  </div>
                  <div class="child"><div class="sitetable">
                    <div class="thing comment" data-author="second" data-permalink="/r/programming/comments/1/c2">
                      <div class="entry">
                        <p class="tagline"><span class="score unvoted">3 points</span><time datetime="2026-03-10T09:00:00Z">1d</time></p>
                        <div class="usertext-body"><div class="md"><p>Second level reply.</p></div></div>
                      </div>
                    </div>
                  </div></div>
                </div>
              </div>
            </div>
        </body></html>"#;
        let doc = extract_html(
            html,
            Some("https://old.reddit.com/r/programming/comments/1/hello"),
        )
        .unwrap();
        assert!(
            doc.markdown.starts_with("# Old Reddit Thread"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Original post text on old reddit."),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**first**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("> > **second**"), "{}", doc.markdown);
        assert_eq!(doc.metadata["site"], "r/programming");
    }

    #[test]
    fn discourse_topic_extracts_op_and_replies_on_custom_domain() {
        let html = r##"<html><head>
            <meta name="generator" content="Discourse 3.4.0">
            <meta property="og:site_name" content="Rust Users Forum">
            <meta property="article:published_time" content="2026-05-01T12:00:00Z">
        </head><body>
            <h1 data-topic-id="99"><span class="fancy-title">Async trait ergonomics</span></h1>
            <span class="badge-category__name">help</span>
            <a class="discourse-tag" data-tag-name="async">async</a>
            <div class="topic-post topic-owner">
              <div class="names"><a data-user-card="starter">starter</a></div>
              <div class="cooked">
                <p>How should I structure async traits in 2026?<a class="anchor" href="#p1"></a></p>
                <div class="cooked-selection-barrier"><br></div>
              </div>
            </div>
            <div class="topic-post">
              <div class="names"><a data-user-card="helper">helper</a></div>
              <a class="post-date" href="/t/async-trait/99/2"><span class="relative-date" data-time="1777640400000">1h</span></a>
              <button class="like-count">7</button>
              <div class="cooked"><p>Native AFIT covers most non-dyn cases cleanly.</p></div>
            </div>
        </body></html>"##;
        let doc = extract_html(html, Some("https://users.rust-lang.org/t/async-trait/99")).unwrap();
        assert!(
            doc.markdown.starts_with("# Async trait ergonomics"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("How should I structure async traits in 2026?"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Replies"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**helper**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("7 likes"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("Native AFIT covers most non-dyn cases cleanly."),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "Rust Users Forum");
        assert_eq!(doc.metadata["category"], "help");
    }

    #[test]
    fn discourse_crawler_view_extracts_op_and_replies_with_authors_and_dates() {
        // The server-rendered page Discourse sends to clients without JavaScript.
        let html = r##"<!DOCTYPE html><html><head><title>HTML parser benchmarks - Forum</title>
            <meta name="generator" content="Discourse 2026.12.0-latest - https://github.com/discourse/discourse">
            <meta property="og:site_name" content="Rust Users Forum"></head><body>
            <header><a href="/">Forum home chrome</a></header>
            <div id="main-outlet" class="wrap" role="main">
              <div id="topic-title"><h1><a href="/t/html-parser-benchmarks/123456">HTML parser benchmarks</a></h1>
                <div class="topic-category"><span class='category-name' itemprop='name'>help</span></div></div>
              <div itemscope itemtype="https://schema.org/DiscussionForumPosting">
                <div id='post_1' class='topic-body crawler-post'>
                  <div class='crawler-post-meta'>
                    <span class="creator" itemprop="author" itemscope><a rel='nofollow' href='https://forum.test/u/ferris'><span itemprop="name">ferris</span></a>
                      <meta itemprop='url' content='https://forum.test/u/ferris'></span>
                    <span class="crawler-post-infos"><time datetime='2026-03-10T08:30:00Z' class='post-time'>March 10, 2026</time><span itemprop="position">1</span></span>
                  </div>
                  <div class='post' itemprop="text"><p>How fast is html5ever on large documents?</p>
                    <pre><code class="lang-rust">let doc = Html::parse_document(input);</code></pre></div>
                  <div class='crawler-linkback-list'><div><a href="https://forum.test/t/other/1">Linkback chrome</a></div></div>
                </div>
                <div id='post_2' itemprop="comment" class='topic-body crawler-post'>
                  <div class='crawler-post-meta'>
                    <span class="creator" itemprop="author" itemscope><a rel='nofollow' href='https://forum.test/u/corrode'><span itemprop="name">corrode</span></a>
                      <meta itemprop='url' content='https://forum.test/u/corrode'></span>
                    <span class="crawler-post-infos"><time itemprop="datePublished" datetime='2026-03-11T09:15:00Z' class='post-time'>March 11, 2026</time><span itemprop="position">2</span></span>
                  </div>
                  <div class='post' itemprop="text"><p>Avoiding repeated selector scans doubles throughput.</p></div>
                  <meta itemprop='upvoteCount' content='4'><meta itemprop='url' content='https://forum.test/t/html-parser-benchmarks/123456/2'>
                </div>
              </div>
              <div id="related-topics"><h3>Related topics</h3><table><tr><td>Related chrome</td></tr></table></div>
            </div></body></html>"##;
        let doc = extract_html(
            html,
            Some("https://forum.test/t/html-parser-benchmarks/123456"),
        )
        .unwrap();
        let md = &doc.markdown;
        assert!(md.starts_with("# HTML parser benchmarks"), "{md}");
        assert!(md.contains("ferris · help · 2026-03-10"), "{md}");
        assert!(
            md.contains("How fast is html5ever on large documents?"),
            "{md}"
        );
        assert!(
            md.contains("```rust\nlet doc = Html::parse_document(input);\n```"),
            "{md}"
        );
        assert!(md.contains("## Replies"), "{md}");
        assert!(md.contains("**corrode**"), "{md}");
        assert!(md.contains("2026-03-11"), "{md}");
        assert!(md.contains("4 likes"), "{md}");
        assert!(
            md.contains("https://forum.test/t/html-parser-benchmarks/123456/2"),
            "{md}"
        );
        assert!(
            md.contains("Avoiding repeated selector scans doubles throughput."),
            "{md}"
        );
        for chrome in ["Forum home chrome", "Linkback chrome", "Related chrome"] {
            assert!(!md.contains(chrome), "{chrome}: {md}");
        }
        assert_eq!(doc.metadata["author"], "ferris");
        assert_eq!(doc.metadata["category"], "help");
        assert_eq!(doc.metadata["site"], "Rust Users Forum");
    }

    #[test]
    fn lwn_article_and_nested_comment_boxes_render_cleanly() {
        let html = r#"<html><body>
            <div class="PageHeadline"><h1>Linux Scheduler Improvements</h1></div>
            <div class="Byline">By Jonathan Corbet — Posted April 8, 2026</div>
            <div class="ArticleText"><main>
              <p>The EEVDF scheduler continues to evolve in recent kernels.</p>
              <details class="CommentBox" open>
                <summary>
                  <h3 class="CommentTitle">Latency benefits</h3>
                  <div class="CommentPoster">Posted April 9, 2026 by <b>kerneldev</b> (<a href="/Articles/1001/">#1001</a>)</div>
                </summary>
                <div class="FormattedComment"><p>Interactive desktop latency dropped noticeably.</p></div>
                <details class="CommentBox" open>
                  <summary>
                    <h3 class="CommentTitle">Latency benefits</h3>
                    <div class="CommentPoster">Posted April 9, 2026 by <b>tester</b> (<a href="/Articles/1002/">#1002</a>)</div>
                  </summary>
                  <div class="FormattedComment"><p>Confirmed on audio workloads too.</p></div>
                </details>
              </details>
            </main></div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://lwn.net/Articles/1000/")).unwrap();
        assert!(
            doc.markdown.starts_with("# Linux Scheduler Improvements"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("EEVDF scheduler continues to evolve"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Comments"), "{}", doc.markdown);
        assert!(doc.markdown.contains("**kerneldev**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("**Latency benefits**"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("> > **tester**"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Confirmed on audio workloads too."),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["author"], "Jonathan Corbet");
        assert_eq!(doc.metadata["site"], "LWN.net");
    }

    #[test]
    fn discourse_hidden_crawler_posts_and_hidden_post_bodies_are_omitted() {
        let html = r#"<html><head><meta name="generator" content="Discourse 3.4.0"></head><body>
            <div id="topic-title"><h1>Visible topic</h1></div>
            <div class="topic-body crawler-post" hidden>
              <div class="crawler-post-meta"><span itemprop="author"><span itemprop="name">ghost</span></span></div>
              <div class="post" itemprop="text"><p>Secret hidden OP</p></div>
            </div>
            <div class="topic-body crawler-post">
              <div class="crawler-post-meta"><span itemprop="author"><span itemprop="name">alice</span></span></div>
              <div class="post" itemprop="text" style="display:none"><p>Secret hidden body</p></div>
              <div class="post" itemprop="text"><p>Public post body</p></div>
            </div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://forum.example.org/t/visible/1")).unwrap();
        assert!(
            doc.markdown.contains("Public post body"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Secret hidden OP"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Secret hidden body"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("ghost"), "{}", doc.markdown);
    }

    #[test]
    fn discourse_noscript_crawler_view_extracts_op_and_replies_without_hidden_posts() {
        // Modern Discourse serves the crawler view only inside
        // `<noscript data-path>`, which a scripting parser keeps as text.
        let html = r##"<!DOCTYPE html><html><head>
            <meta name="generator" content="Discourse 2026.12.0-latest - https://github.com/discourse/discourse">
            <meta property="og:site_name" content="Discussions on Python.org">
            <noscript><style>#d-splash { display: none; }</style></noscript>
            </head><body>
            <section id="d-splash"><div class="preloader-text">Loading</div></section>
            <noscript data-path="/t/steve-stepping-away/110381">
              <header><a href="/">Discussions on Python.org</a></header>
              <div id="main-outlet" class="wrap" role="main">
                <div id="topic-title"><h1><a href="/t/steve-stepping-away/110381">Steve stepping away</a></h1>
                  <div class="topic-category"><span class='category-name' itemprop='name'>Core Development</span></div></div>
                <div itemscope itemtype="http://schema.org/DiscussionForumPosting">
                  <div id='post_1' class='topic-body crawler-post'>
                    <div class='crawler-post-meta'><span class="creator" itemprop="author"><a href='/u/steve.dower'><span itemprop="name">steve.dower</span></a></span>
                      <span class="crawler-post-infos"><time datetime='2026-11-30T15:19:12Z' class='post-time'>November 30, 2026</time></span></div>
                    <div class='post' itemprop='text'><p>After many years I am stepping away from core work &amp; triage.</p></div>
                  </div>
                  <div id='post_2' itemprop='comment' class='topic-body crawler-post'>
                    <div class='crawler-post-meta'><span class="creator" itemprop="author"><a href='/u/guido'><span itemprop="name">guido</span></a></span>
                      <span class="crawler-post-infos"><time itemprop='datePublished' datetime='2026-12-01T09:00:00Z' class='post-time'>December 1, 2026</time></span></div>
                    <div class='post' itemprop='text'><p>Thank you for everything you did for Windows support.</p></div>
                    <meta itemprop='url' content='https://discuss.python.org/t/steve-stepping-away/110381/2'>
                  </div>
                  <div id='post_3' itemprop='comment' class='topic-body crawler-post' hidden>
                    <div class='crawler-post-meta'><span itemprop="author"><span itemprop="name">ghost</span></span></div>
                    <div class='post' itemprop='text'><p>Secret hidden reply</p></div>
                  </div>
                  <div id='post_4' itemprop='comment' class='topic-body crawler-post'>
                    <div class='crawler-post-meta'><span itemprop="author"><span itemprop="name">alice</span></span></div>
                    <div class='post' itemprop='text' style='display:none'><p>Secret hidden body</p></div>
                    <div class='post' itemprop='text'><p>Public reply body.</p></div>
                  </div>
                </div>
              </div>
              <footer class="noscript-footer-nav"><a href="/privacy">Privacy chrome</a></footer>
            </noscript>
        </body></html>"##;
        let doc = extract_html(
            html,
            Some("https://discuss.python.org/t/steve-stepping-away/110381"),
        )
        .unwrap();
        let md = &doc.markdown;
        assert!(md.starts_with("# Steve stepping away"), "{md}");
        assert!(
            md.contains("steve.dower · Core Development · 2026-11-30"),
            "{md}"
        );
        assert!(
            md.contains("stepping away from core work & triage."),
            "{md}"
        );
        assert!(md.contains("## Replies"), "{md}");
        assert!(md.contains("**guido**"), "{md}");
        assert!(md.contains("Windows support"), "{md}");
        assert!(md.contains("Public reply body."), "{md}");
        for gone in [
            "Secret hidden reply",
            "Secret hidden body",
            "ghost",
            "Privacy chrome",
            "Loading",
        ] {
            assert!(!md.contains(gone), "{gone}: {md}");
        }
        assert_eq!(doc.metadata["author"], "steve.dower");
        assert_eq!(doc.metadata["site"], "Discussions on Python.org");
    }

    #[test]
    fn a_hidden_discourse_noscript_is_not_read() {
        let html = r#"<html><head><meta name="generator" content="Discourse 3.4.0"></head><body>
            <main><h1>Fallback page</h1><p>Visible page text that the generic reader keeps.</p></main>
            <noscript data-path="/t/x/1" hidden><div class="topic-body crawler-post">
              <div class="post" itemprop="text"><p>Secret noscript post</p></div></div></noscript>
        </body></html>"#;
        let doc = extract_html(html, Some("https://forum.example.org/t/x/1")).unwrap();
        assert!(
            !doc.markdown.contains("Secret noscript post"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn v2ex_topic_extracts_body_supplements_and_replies_without_sidebar_ads() {
        let html = r#"<!DOCTYPE html><html><head><title>Fast HTML reader - V2EX</title></head><body>
            <div id="Wrapper"><div class="content">
              <div id="Rightbar">
                <div class="box"><div class="inner"><a href="/advertise">Advertisement</a><p>Sidebar node promo text</p></div></div>
              </div>
              <div id="Main">
                <div class="box">
                  <div class="header">
                    <div><a href="/">V2EX</a> &rsaquo; <a href="/go/create">分享创造</a></div>
                    <h1>做了个轻量的文档转换工具</h1>
                    <small class="gray"><a href="/member/alice">alice</a> · <span title="2026-12-21 09:04:51 +08:00">14h ago</span> · 123 views</small>
                  </div>
                  <div class="cell">
                    <div class="topic_content"><div class="markdown_body"><p>支持常见论坛和百科站点的干净提取。</p></div></div>
                  </div>
                  <div class="subtle">
                    <span class="fade">Supplement 1 &nbsp;·&nbsp; <span title="2026-12-21 12:19:32 +08:00">11h ago</span></span>
                    <div class="topic_content"><div class="markdown_body"><p>已补充支持增量更新。</p></div></div>
                  </div>
                </div>
                <div id="topic-replies">
                  <div class="box">
                    <div class="cell"><a href="/tag/rust" class="tag">rust</a><a href="/tag/html" class="tag">html</a></div>
                    <div id="r_101" class="cell" data-reply-id="101">
                      <strong><a href="/member/bob">bob</a></strong>
                      <span class="ago" title="2026-12-21 13:00:00 +08:00">10h ago</span>
                      <span class="no">1</span>
                      <div class="reply_content"><p>用起来很顺手，速度很快。</p></div>
                    </div>
                    <div id="r_102" class="cell" data-reply-id="102">
                      <strong><a href="/member/alice">alice</a></strong>
                      <span class="badge op">OP</span>
                      <span class="ago" title="2026-12-21 13:15:00 +08:00">9h ago</span>
                      <span class="no">2</span>
                      <div class="reply_content"><p>谢谢支持！</p></div>
                    </div>
                    <div id="r_103" class="cell" data-reply-id="103" hidden>
                      <strong><a href="/member/ghost">ghost</a></strong>
                      <div class="reply_content"><p>Hidden spam reply</p></div>
                    </div>
                  </div>
                </div>
              </div>
            </div></div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://www.v2ex.com/t/1266151#reply2")).unwrap();
        let md = &doc.markdown;
        assert!(md.starts_with("# 做了个轻量的文档转换工具"), "{md}");
        assert!(md.contains("alice · 分享创造 · 2026-12-21 09:04"), "{md}");
        assert!(md.contains("支持常见论坛和百科站点的干净提取。"), "{md}");
        assert!(md.contains("## Supplement 1 · 2026-12-21 12:19"), "{md}");
        assert!(md.contains("已补充支持增量更新。"), "{md}");
        assert!(md.contains("## Replies"), "{md}");
        assert!(md.contains("**bob**"), "{md}");
        assert!(md.contains("#1"), "{md}");
        assert!(md.contains("用起来很顺手，速度很快。"), "{md}");
        assert!(md.contains("**alice (OP)**"), "{md}");
        assert!(md.contains("谢谢支持！"), "{md}");
        for gone in [
            "Advertisement",
            "Sidebar node promo text",
            "Hidden spam reply",
            "ghost",
        ] {
            assert!(!md.contains(gone), "{gone}: {md}");
        }
        assert_eq!(doc.metadata["site"], "V2EX");
        assert_eq!(doc.metadata["author"], "alice");
        assert_eq!(doc.metadata["category"], "分享创造");
    }

    #[test]
    fn lwn_bracketed_posted_byline_strips_brackets_and_keeps_version_links() {
        // Long enough (>70 words) to exercise `furniture::beside_body` pruning
        // for both leading and trailing inline links inside direct prose.
        let html = r#"<html><body>
            <div class="PageHeadline"><h1>Stable kernel updates</h1></div>
            <div class="Byline">[Posted December 19, 2026 by corbet]</div>
            <div class="ArticleText"><main>
              Greg Kroah-Hartman has released the
              <a href="/Articles/1115167/">7.3.10</a> and
              <a href="/Articles/1115168/">6.18.69</a> stable kernel updates.
              <p>These maintenance releases include important fixes across networking, filesystems,
              memory management, block storage, scheduling, architecture support, and device drivers
              for production deployments. Maintainers recommend upgrading promptly after testing on
              representative hardware, especially for systems running long-term support branches
              with untrusted network workloads and multi-tenant container environments. Detailed
              shortlogs and individual subsystem patches are available through the kernel archive
              and mailing list summaries for every supported stable tree this week.</p>
              See also <a href="/Articles/1115169/">6.12.71</a> for older branches.
            </main></div>
        </body></html>"#;
        let doc = extract_html(html, Some("https://lwn.net/Articles/1115200/")).unwrap();
        assert_eq!(doc.metadata["author"], "corbet");
        assert!(
            doc.markdown
                .contains("[7.3.10](https://lwn.net/Articles/1115167/)"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("[6.18.69](https://lwn.net/Articles/1115168/)"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("[6.12.71](https://lwn.net/Articles/1115169/)"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("corbet]"), "{}", doc.markdown);
    }

    #[test]
    fn reddit_subreddit_listing_with_multiple_posts_is_not_truncated_to_one() {
        let html = r#"<html><body>
            <shreddit-post author="a" post-title="First Post"><div slot="text-body"><p>First body.</p></div></shreddit-post>
            <shreddit-post author="b" post-title="Second Post"><div slot="text-body"><p>Second body.</p></div></shreddit-post>
        </body></html>"#;
        let doc = extract_html(html, Some("https://www.reddit.com/r/rust/")).unwrap();
        assert!(doc.markdown.contains("First body."), "{}", doc.markdown);
        assert!(doc.markdown.contains("Second body."), "{}", doc.markdown);
    }
}
