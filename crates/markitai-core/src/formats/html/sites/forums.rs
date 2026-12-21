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

pub(super) fn read_discourse(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    let generator = meta_content(document, "generator").unwrap_or_default();
    if !generator.starts_with("Discourse") {
        return None;
    }
    let post_sel = super::super::selector(".topic-post");
    let posts: Vec<ElementRef<'_>> = root.select(&post_sel).collect();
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
        .or_else(|| text_at(root, "h1"))
        .or_else(|| meta_content(document, "og:title"))?;

    let site_name = meta_content(document, "og:site_name").unwrap_or_else(|| "Discourse".into());
    let category = text_at(root, ".badge-category__name");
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
        first(post, ".cooked")
            .map(|cooked| clean_children(cooked, Dialect::Discourse))
            .unwrap_or_default()
    };

    let op = posts
        .iter()
        .copied()
        .find(|p| has_class(*p, "topic-owner"))
        .or_else(|| posts.first().copied());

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
        let permalink = first(*post, "a.post-date[href]")
            .and_then(|a| a.value().attribute("href"))
            .map(|href| resolve_href(href, address, ""))
            .unwrap_or_default();
        let likes = text_at(*post, "button.like-count")
            .filter(|s| !s.is_empty())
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
            .split(['—', '–', '\n', '(', ';'])
            .next()
            .unwrap_or(after_by);
        let cut = cut.split("Posted").next().unwrap_or(cut);
        let cut = cut.split(" - ").next().unwrap_or(cut);
        let cleaned = cut.trim().trim_matches(['.', ',', ':']).trim();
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
