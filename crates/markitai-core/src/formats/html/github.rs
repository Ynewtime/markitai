//! GitHub's issue viewer can provide the conversation in its React route,
//! the DOM, or both. Read each post once and omit timeline events, badges,
//! reaction controls and screen-reader copies of the headers.

use super::Attribute;
use super::hacker_news::escaped;
use super::{Announcement, Landmarks, parse, plain as text_of, render_clean, safe_url, selector};
use crate::Result;
use crate::formats::link_destination;
use scraper::{ElementRef, Html};
use serde_json::{Map, Value};
use std::collections::HashSet;
use url::Url;

fn first<'a>(element: ElementRef<'a>, query: &str) -> Option<ElementRef<'a>> {
    element.select(&selector(query)).next()
}

/// A title, login or label is plain text, even when it came from JSON.
fn inline(text: &str) -> String {
    escaped(text)
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace(['\r', '\n'], " ")
}

fn linked(text: String, href: Option<&str>) -> String {
    match href {
        Some(href) => format!("[{text}]({})", link_destination(href)),
        None => text,
    }
}

fn href(link: ElementRef<'_>, base: Option<&Url>) -> Option<String> {
    safe_url(link.value().attribute("href")?, base)
}

fn utc_day(stamp: &str) -> Option<String> {
    chrono::DateTime::parse_from_rfc3339(stamp.trim())
        .ok()
        .map(|time| time.naive_utc().date().to_string())
}

fn day(time: ElementRef<'_>) -> Option<String> {
    utc_day(time.value().attribute("datetime")?)
}

#[derive(Default)]
struct Header {
    author: Option<String>,
    profile: Option<String>,
    day: Option<String>,
    permalink: Option<String>,
}

impl Header {
    fn byline(&self) -> String {
        let mut parts = Vec::new();
        if let Some(author) = &self.author {
            parts.push(linked(
                format!("**{}**", inline(author)),
                self.profile.as_deref(),
            ));
        }
        if let Some(date) = &self.day {
            parts.push(linked(date.clone(), self.permalink.as_deref()));
        }
        parts.join(" · ")
    }

    fn metadata(&self) -> Map<String, Value> {
        let mut metadata = Map::new();
        if let Some(author) = &self.author {
            metadata.insert("author".into(), author.as_str().into());
        }
        if let Some(date) = &self.day {
            metadata.insert("published".into(), date.as_str().into());
        }
        metadata
    }
}

fn header(post: ElementRef<'_>, author: &str, link: &str, base: Option<&Url>) -> Header {
    let author = first(post, author)
        .map(text_of)
        .filter(|name| !name.is_empty());
    let link = first(post, link);
    let time = link
        .and_then(|link| first(link, "relative-time"))
        .or_else(|| first(post, "relative-time"));
    Header {
        author,
        day: time.and_then(day),
        permalink: link.and_then(|link| href(link, base)),
        ..Default::default()
    }
}

fn body(post: ElementRef<'_>, base: Option<&Url>) -> Result<String> {
    match first(post, ".markdown-body") {
        Some(body) => render_clean(body, base),
        None => Ok(String::new()),
    }
}

/// Quote directly into the thread, including blank lines and code blocks.
fn comment(comments: &mut String, header: Header, text: &str) {
    if text.is_empty() {
        return;
    }
    if comments.is_empty() {
        comments.push_str("\n\n---\n\n## Comments");
    }
    comments.push('\n');
    let byline = header.byline();
    if !byline.is_empty() {
        comments.push_str("\n> ");
        comments.push_str(&byline);
        comments.push_str("\n>");
    }
    for line in text.lines() {
        comments.push_str("\n>");
        if !line.is_empty() {
            comments.push(' ');
            comments.push_str(line);
        }
    }
}

/// Only read the route's own post. Other objects (notably linked issues
/// and cross-references) can contain the same fields.
fn embedded(page: &Landmarks<'_>, route: &str, pointer: &str) -> Option<Value> {
    page.scripts.iter().find_map(|script| {
        let el = script.value();
        if el.attribute("data-target") != Some("react-app.embeddedData")
            || el.attribute("type") != Some("application/json")
        {
            return None;
        }
        let source = script.text().next()?;
        // Repository pages use the same script for unrelated (large) routes.
        if !source.contains(route) {
            return None;
        }
        let mut data: Value = serde_json::from_str(source).ok()?;
        let post = data
            .get_mut("payload")?
            .get_mut(route)?
            .pointer_mut(pointer)?;
        post.is_object().then(|| post.take())
    })
}

fn field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn connection(value: &Value) -> impl Iterator<Item = &Value> {
    value["edges"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|edge| edge.get("node"))
        .chain(value["nodes"].as_array().into_iter().flatten())
}

fn json_header(post: &Value, stamp: Option<&str>, base: Option<&Url>) -> Header {
    Header {
        author: field(&post["author"], "login").map(str::to_owned),
        profile: field(&post["author"], "profileUrl").and_then(|url| safe_url(url, base)),
        day: field(post, "createdAt").or(stamp).and_then(utc_day),
        permalink: field(post, "url").and_then(|url| safe_url(url, base)),
    }
}

/// Prefer the rendered fragment, which includes GitHub's resolved links,
/// syntax highlighting and mentions. When only raw Markdown `body` is present,
/// render it through pulldown-cmark and pass it through `render_clean`.
fn json_body(post: &Value, base: Option<&Url>) -> Result<String> {
    if let Some(html) = field(post, "bodyHTML") {
        return render_clean(parse::fragment(html).root_element(), base);
    }
    // Render raw Markdown through pulldown-cmark -> render_clean so every post's
    // reference links are resolved independently (preventing cross-post link
    // injection), inline HTML is sanitized without dropping Markdown links or
    // formatting, and relative URLs resolve against `base`.
    let source = post["body"]
        .as_str()
        .unwrap_or_default()
        .trim_matches(['\r', '\n']);
    if source.is_empty() {
        return Ok(String::new());
    }
    let rendered_html = markdown_to_html(source);
    render_clean(parse::fragment(&rendered_html).root_element(), base)
}

/// Minimal GFM-to-HTML serializer for `json_body` using `pulldown_cmark`
/// without enabling its optional `html` crate feature. The output is fed
/// immediately to `parse::fragment` + `render_clean` for sanitization and URL
/// resolution.
fn markdown_to_html(source: &str) -> String {
    use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};

    fn push_escaped(out: &mut String, text: &str) {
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

    let options =
        Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TABLES | Options::ENABLE_TASKLISTS;
    let mut out = String::with_capacity(source.len().saturating_mul(2));
    let mut in_table_head = false;
    let mut image_stack: Vec<(String, String, String)> = Vec::new();

    for event in Parser::new_ext(source, options) {
        if let Some((_, _, alt)) = image_stack.last_mut() {
            match event {
                Event::Start(Tag::Image {
                    dest_url, title, ..
                }) => {
                    image_stack.push((dest_url.into_string(), title.into_string(), String::new()))
                }
                Event::End(TagEnd::Image) => {
                    let (src, title, inner_alt) = image_stack.pop().unwrap();
                    if let Some((_, _, parent_alt)) = image_stack.last_mut() {
                        parent_alt.push_str(&inner_alt);
                    } else {
                        out.push_str("<img src=\"");
                        push_escaped(&mut out, &src);
                        out.push_str("\" alt=\"");
                        push_escaped(&mut out, &inner_alt);
                        out.push('"');
                        if !title.is_empty() {
                            out.push_str(" title=\"");
                            push_escaped(&mut out, &title);
                            out.push('"');
                        }
                        out.push('>');
                    }
                }
                Event::Text(text) | Event::Code(text) => alt.push_str(&text),
                Event::SoftBreak | Event::HardBreak => alt.push(' '),
                _ => {}
            }
            continue;
        }

        match event {
            Event::Start(tag) => match tag {
                Tag::Paragraph => out.push_str("<p>"),
                Tag::Heading { level, .. } => {
                    let n = match level {
                        HeadingLevel::H1 => '1',
                        HeadingLevel::H2 => '2',
                        HeadingLevel::H3 => '3',
                        HeadingLevel::H4 => '4',
                        HeadingLevel::H5 => '5',
                        HeadingLevel::H6 => '6',
                    };
                    out.push_str("<h");
                    out.push(n);
                    out.push('>');
                }
                Tag::BlockQuote(_) => out.push_str("<blockquote>"),
                Tag::CodeBlock(kind) => {
                    out.push_str("<pre><code");
                    if let CodeBlockKind::Fenced(info) = kind
                        && let Some(lang) = info.split_whitespace().next()
                        && !lang.is_empty()
                    {
                        out.push_str(" class=\"language-");
                        push_escaped(&mut out, lang);
                        out.push('"');
                    }
                    out.push('>');
                }
                Tag::List(None) => out.push_str("<ul>"),
                Tag::List(Some(1)) => out.push_str("<ol>"),
                Tag::List(Some(start)) => {
                    out.push_str("<ol start=\"");
                    out.push_str(&start.to_string());
                    out.push_str("\">");
                }
                Tag::Item => out.push_str("<li>"),
                Tag::Emphasis => out.push_str("<em>"),
                Tag::Strong => out.push_str("<strong>"),
                Tag::Strikethrough => out.push_str("<del>"),
                Tag::Link {
                    dest_url, title, ..
                } => {
                    out.push_str("<a href=\"");
                    push_escaped(&mut out, &dest_url);
                    out.push('"');
                    if !title.is_empty() {
                        out.push_str(" title=\"");
                        push_escaped(&mut out, &title);
                        out.push('"');
                    }
                    out.push('>');
                }
                Tag::Image {
                    dest_url, title, ..
                } => {
                    image_stack.push((dest_url.into_string(), title.into_string(), String::new()));
                }
                Tag::Table(_) => out.push_str("<table>"),
                Tag::TableHead => {
                    in_table_head = true;
                    out.push_str("<thead><tr>");
                }
                Tag::TableRow => out.push_str("<tr>"),
                Tag::TableCell => out.push_str(if in_table_head { "<th>" } else { "<td>" }),
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::Paragraph => out.push_str("</p>"),
                TagEnd::Heading(level) => {
                    let n = match level {
                        HeadingLevel::H1 => '1',
                        HeadingLevel::H2 => '2',
                        HeadingLevel::H3 => '3',
                        HeadingLevel::H4 => '4',
                        HeadingLevel::H5 => '5',
                        HeadingLevel::H6 => '6',
                    };
                    out.push_str("</h");
                    out.push(n);
                    out.push('>');
                }
                TagEnd::BlockQuote(_) => out.push_str("</blockquote>"),
                TagEnd::CodeBlock => out.push_str("</code></pre>"),
                TagEnd::List(false) => out.push_str("</ul>"),
                TagEnd::List(true) => out.push_str("</ol>"),
                TagEnd::Item => out.push_str("</li>"),
                TagEnd::Emphasis => out.push_str("</em>"),
                TagEnd::Strong => out.push_str("</strong>"),
                TagEnd::Strikethrough => out.push_str("</del>"),
                TagEnd::Link => out.push_str("</a>"),
                TagEnd::Table => out.push_str("</table>"),
                TagEnd::TableHead => {
                    in_table_head = false;
                    out.push_str("</tr></thead>");
                }
                TagEnd::TableRow => out.push_str("</tr>"),
                TagEnd::TableCell => out.push_str(if in_table_head { "</th>" } else { "</td>" }),
                _ => {}
            },
            Event::Text(text) => push_escaped(&mut out, &text),
            Event::Code(code) => {
                out.push_str("<code>");
                push_escaped(&mut out, &code);
                out.push_str("</code>");
            }
            Event::Html(html) | Event::InlineHtml(html) => out.push_str(&html),
            Event::SoftBreak => out.push('\n'),
            Event::HardBreak => out.push_str("<br>"),
            Event::Rule => out.push_str("<hr>"),
            Event::TaskListMarker(checked) => {
                if checked {
                    out.push_str("<input type=\"checkbox\" checked disabled> ");
                } else {
                    out.push_str("<input type=\"checkbox\" disabled> ");
                }
            }
            _ => {}
        }
    }
    out
}

/// Both issues and pull requests have a React title and status, even when
/// the conversation itself is rendered by the older pull request template.
fn thread(post: &Value, header: Header, text: &str, base: Option<&Url>) -> Announcement {
    let mut metadata = header.metadata();
    metadata.insert("site".into(), "GitHub".into());
    let mut blocks = Vec::new();
    if let Some(title) = field(post, "title") {
        metadata.insert("title".into(), title.into());
        let mut heading = format!("# {}", inline(title));
        if let Some(number) = post["number"].as_u64() {
            heading.push_str(&format!(" #{number}"));
        }
        blocks.push(heading);
    }
    let mut details = Vec::new();
    if let Some(state) = field(post, "state") {
        metadata.insert("state".into(), state.into());
        let status = match (state, field(post, "stateReason")) {
            ("CLOSED", Some("NOT_PLANNED")) => "Closed as not planned",
            ("CLOSED", Some("DUPLICATE")) => "Closed as duplicate",
            ("CLOSED", _) => "Closed",
            ("OPEN", _) => "Open",
            ("MERGED", _) => "Merged",
            ("DRAFT", _) => "Draft",
            _ => state,
        };
        let mut status = inline(status);
        for pr in connection(&post["closedByPullRequestsReferences"]) {
            if let Some(number) = pr["number"].as_u64()
                && let Some(url) = field(pr, "url").and_then(|url| safe_url(url, base))
            {
                status.push(' ');
                status.push_str(&linked(format!("#{number}"), Some(&url)));
            }
        }
        details.push(status);
    }
    let byline = header.byline();
    if !byline.is_empty() {
        details.push(byline);
    }
    let mut labels = Vec::new();
    let mut links = Vec::new();
    for label in connection(&post["labels"]) {
        if let Some(name) = field(label, "name") {
            labels.push(name);
            let url = field(label, "url").and_then(|url| safe_url(url, base));
            links.push(linked(inline(name), url.as_deref()));
        }
    }
    if !labels.is_empty() {
        metadata.insert("labels".into(), labels.into());
        details.push(links.join(", "));
    }
    if !details.is_empty() {
        blocks.push(details.join(" · "));
    }
    let mut markdown = blocks.join("\n\n");
    if !text.is_empty() {
        if !markdown.is_empty() {
            markdown.push_str("\n\n");
        }
        markdown.push_str(text);
    }
    Announcement { markdown, metadata }
}

fn json_comments(issue: &Value, base: Option<&Url>) -> Result<String> {
    // The first and last pages of the timeline can overlap. The bounded
    // conversation feed instead puts its timestamp on the enclosing entry
    // and returns the newest comments first.
    let timeline = connection(&issue["timelineItems"])
        .chain(connection(&issue["backTimelineItems"]))
        .filter(|node| node["__typename"] == "IssueComment")
        .map(|node| (node, field(node, "createdAt")));
    let mut entries: Vec<_> = issue["conversation"]["entries"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| entry["kind"] == "comment")
        .map(|entry| (&entry["comment"], field(entry, "timestamp")))
        .collect();
    entries.sort_by_key(|(_, timestamp)| *timestamp);
    let mut seen = HashSet::new();
    let mut comments = String::new();
    for (post, stamp) in timeline.chain(entries) {
        if post["isHidden"] == true || post["isMinimized"] == true {
            continue;
        }
        let id_key = field(post, "id");
        let url_key = field(post, "url");
        if id_key.is_some_and(|k| seen.contains(k)) || url_key.is_some_and(|k| seen.contains(k)) {
            continue;
        }
        let text = json_body(post, base)?;
        if text.is_empty() {
            continue;
        }
        if let Some(k) = id_key {
            seen.insert(k);
        }
        if let Some(k) = url_key {
            seen.insert(k);
        }
        comment(&mut comments, json_header(post, stamp, base), &text);
    }
    Ok(comments)
}

fn dom_comments(
    viewer: ElementRef<'_>,
    opening: ElementRef<'_>,
    base: Option<&Url>,
) -> Result<String> {
    let mut comments = String::new();
    for post in viewer.select(&selector(".react-issue-comment")) {
        if post.ancestors().any(|parent| parent.id() == opening.id()) {
            continue;
        }
        let text = body(post, base)?;
        let header = header(
            post,
            r#"a[data-testid="avatar-link"]"#,
            r##"a[href*="#issuecomment-"]"##,
            base,
        );
        comment(&mut comments, header, &text);
    }
    Ok(comments)
}

fn issue(page: &Landmarks<'_>, base: Option<&Url>) -> Result<Option<Announcement>> {
    let opening = page.issue;
    let mut viewer_comments = String::new();
    let mut dom_opening_body = String::new();
    if let Some(opening) = opening {
        if let Some(viewer) = opening
            .ancestors()
            .filter_map(ElementRef::wrap)
            .find(|parent| {
                parent.value().attribute("data-testid") == Some("issue-viewer-container")
            })
        {
            viewer_comments = dom_comments(viewer, opening, base)?;
        }
        dom_opening_body = first(opening, r#"[data-testid="issue-body-viewer"]"#)
            .map(|viewer| body(viewer, base))
            .transpose()?
            .unwrap_or_default();
        // When a browser-rendered React `issue-viewer-container` already has
        // both the opening post and rendered comments in the DOM, prefer it
        // over embedded hydration JSON (which may be stale). Modern static SSR
        // pages use `issues.conversation.region` with stub comment nodes lacking
        // full metadata/timestamps, so those intentionally fall through to JSON.
        if !dom_opening_body.is_empty() && !viewer_comments.is_empty() {
            let metadata = header(
                opening,
                r#"a[data-testid="issue-body-header-author"]"#,
                r#"a[data-testid="issue-body-header-link"]"#,
                base,
            )
            .metadata();
            let mut markdown = dom_opening_body;
            markdown.push_str(&viewer_comments);
            return Ok(Some(Announcement { markdown, metadata }));
        }
    }

    if let Some(post) = embedded(page, "issueViewerRoute", "/data/repository/issue") {
        let mut text = json_body(&post, base)?;
        let mut header = json_header(&post, None, base);
        if let Some(opening) = opening {
            if let Some(link) = first(opening, r#"a[data-testid="issue-body-header-link"]"#) {
                header.permalink = href(link, base).or(header.permalink);
            }
            if text.is_empty() {
                text = if !dom_opening_body.is_empty() {
                    dom_opening_body.clone()
                } else {
                    body(opening, base)?
                };
            }
        }
        let json_thread_comments = json_comments(&post, base)?;
        let thread_comments = if !json_thread_comments.is_empty() {
            json_thread_comments.as_str()
        } else {
            viewer_comments.as_str()
        };
        if !text.is_empty() || !thread_comments.is_empty() || field(&post, "title").is_some() {
            let mut result = thread(&post, header, &text, base);
            result.markdown.push_str(thread_comments);
            return Ok(Some(result));
        }
    }

    if let Some(opening) = opening {
        let mut comments = viewer_comments;
        if comments.is_empty()
            && let Some(region) = opening
                .ancestors()
                .filter_map(ElementRef::wrap)
                .find(|parent| {
                    parent.value().attribute("data-telemetry-action")
                        == Some("issues.conversation.region")
                })
        {
            comments = dom_comments(region, opening, base)?;
        }
        if !dom_opening_body.is_empty() || !comments.is_empty() {
            let metadata = header(
                opening,
                r#"a[data-testid="issue-body-header-author"]"#,
                r#"a[data-testid="issue-body-header-link"]"#,
                base,
            )
            .metadata();
            let mut markdown = dom_opening_body;
            markdown.push_str(&comments);
            if markdown.starts_with('\n') {
                markdown = markdown.trim_start().to_owned();
            }
            return Ok(Some(Announcement { markdown, metadata }));
        }
    }

    Ok(None)
}

/// Fast pre-parse path for static SSR GitHub issue pages carrying
/// `issueViewerRoute` JSON inside `<script type="application/json"
/// data-target="react-app.embeddedData">`. Avoids parsing hundreds of KB of
/// GitHub chrome HTML when no browser-rendered `issue-viewer-container` is
/// present; falls back to full DOM parsing on any ambiguity or empty body.
pub(super) fn try_extract_issue_raw(source: &str, base: &Url) -> Result<Option<Announcement>> {
    let host = base
        .host_str()
        .unwrap_or_default()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if !matches!(host.as_str(), "github.com" | "www.github.com")
        || !base.path().contains("/issues/")
    {
        return Ok(None);
    }
    let bytes = source.as_bytes();
    if memchr::memmem::find(bytes, b"issueViewerRoute").is_none()
        || memchr::memmem::find(bytes, b"issue-viewer-container").is_some()
    {
        return Ok(None);
    }
    let mut pos = 0usize;
    let mut post_opt: Option<Value> = None;
    while pos < bytes.len() {
        let Some(rel) = memchr::memmem::find(&bytes[pos..], b"react-app.embeddedData") else {
            break;
        };
        let at = pos + rel;
        let search_start = at.saturating_sub(256);
        let Some(lt_rel) = bytes[search_start..at].iter().rposition(|&b| b == b'<') else {
            pos = at + 22;
            continue;
        };
        let lt = search_start + lt_rel;
        let Some(gt_rel) = memchr::memchr(b'>', &bytes[at..]) else {
            break;
        };
        let gt = at + gt_rel;
        let open_tag = &bytes[lt..=gt];
        let Some(end_rel) = memchr::memmem::find(&bytes[gt + 1..], b"</script>") else {
            break;
        };
        let body_start = gt + 1;
        let body_end = body_start + end_rel;
        pos = body_end + 9;
        if memchr::memmem::find(open_tag, b"application/json").is_none() {
            continue;
        }
        let script_body = &source[body_start..body_end];
        if !script_body.contains("issueViewerRoute") {
            continue;
        }
        if let Ok(mut data) = serde_json::from_str::<Value>(script_body)
            && let Some(post) = data
                .get_mut("payload")
                .and_then(|p| p.get_mut("issueViewerRoute"))
                .and_then(|r| r.pointer_mut("/data/repository/issue"))
            && post.is_object()
        {
            post_opt = Some(post.take());
            break;
        }
    }
    let Some(post) = post_opt else {
        return Ok(None);
    };
    let text = json_body(&post, Some(base))?;
    if text.is_empty() {
        return Ok(None);
    }
    let header = json_header(&post, None, Some(base));
    let thread_comments = json_comments(&post, Some(base))?;
    let mut result = thread(&post, header, &text, Some(base));
    result.markdown.push_str(&thread_comments);
    // Match DOM path metadata: populate `canonical_url` and `description` when present in `<head>`.
    let head = &source[..source.floor_char_boundary(source.len().min(32 * 1024))];
    if !result.metadata.contains_key("canonical_url")
        && let Some(canon) = extract_head_link_canonical(head, base)
    {
        result.metadata.insert("canonical_url".into(), canon.into());
    }
    if !result.metadata.contains_key("description")
        && let Some(desc) = extract_head_meta_description(head)
    {
        result.metadata.insert("description".into(), desc.into());
    }
    Ok(Some(result))
}

fn extract_head_link_canonical(head: &str, base: &Url) -> Option<String> {
    let bytes = head.as_bytes();
    let mut pos = 0usize;
    while pos + 10 < bytes.len() {
        let rel = memchr::memmem::find(&bytes[pos..], b"<link")?;
        let lt = pos + rel;
        let gt = lt + memchr::memchr(b'>', &bytes[lt..])?;
        let tag = &head[lt..=gt];
        pos = gt + 1;
        if (tag.contains("rel=\"canonical\"") || tag.contains("rel='canonical'"))
            && let Some(href) = extract_html_attr(tag, "href")
            && let Some(resolved) = safe_url(&href, Some(base))
        {
            return Some(resolved);
        }
    }
    None
}

fn extract_head_meta_description(head: &str) -> Option<String> {
    let bytes = head.as_bytes();
    let mut pos = 0usize;
    while pos + 10 < bytes.len() {
        let rel = memchr::memmem::find(&bytes[pos..], b"<meta")?;
        let lt = pos + rel;
        let gt = lt + memchr::memchr(b'>', &bytes[lt..])?;
        let tag = &head[lt..=gt];
        pos = gt + 1;
        let is_desc = tag.contains("name=\"description\"")
            || tag.contains("name='description'")
            || tag.contains("property=\"og:description\"")
            || tag.contains("property='og:description'");
        if is_desc
            && let Some(content) = extract_html_attr(tag, "content")
            && !content.trim().is_empty()
        {
            return Some(content.trim().to_owned());
        }
    }
    None
}

fn extract_html_attr(tag: &str, name: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{name}={quote}");
        if let Some(idx) = tag.find(&pat) {
            let val_start = idx + pat.len();
            if let Some(end) = tag[val_start..].find(quote) {
                let raw = &tag[val_start..val_start + end];
                let decoded = raw
                    .replace("&amp;", "&")
                    .replace("&quot;", "\"")
                    .replace("&#39;", "'")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">");
                return Some(decoded);
            }
        }
    }
    None
}

/// GitHub issue, pull request, or release page.
pub(super) fn page(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    let github = is_github_page(landmarks, base);
    if (github || landmarks.issue.is_some())
        && let Some(found) = issue(landmarks, base)?
    {
        return Ok(Some(found));
    }
    if !github {
        return Ok(None);
    }
    if let Some(found) = release(document, landmarks, base)? {
        return Ok(Some(found));
    }
    pull_request(document, landmarks, base)
}

fn is_github_page(landmarks: &Landmarks<'_>, base: Option<&Url>) -> bool {
    if base.and_then(Url::host_str).is_some_and(|host| {
        host.eq_ignore_ascii_case("github.com") || host.ends_with(".github.com")
    }) {
        return true;
    }
    landmarks.metas.iter().any(|meta| {
        let key = meta
            .value()
            .attribute("property")
            .or_else(|| meta.value().attribute("name"));
        let content = meta.value().attribute("content").map(str::trim);
        matches!(
            (key, content),
            (Some("og:site_name"), Some(val)) if val.eq_ignore_ascii_case("GitHub")
        ) || matches!(key, Some("octolytics-dimension-repository_nwo"))
    })
}

fn og_url_path<'a>(landmarks: &'a Landmarks<'a>) -> Option<&'a str> {
    landmarks.metas.iter().find_map(|meta| {
        let key = meta
            .value()
            .attribute("property")
            .or_else(|| meta.value().attribute("name"))?;
        if key.eq_ignore_ascii_case("og:url") {
            meta.value().attribute("content").map(str::trim)
        } else {
            None
        }
    })
}

/// A browser save may contain the expanded list. A static page has only
/// the URL of the asset listing. Do not treat downloads in the prose as a
/// second list of assets or fetch the fragment during extraction.
fn release_assets(root: ElementRef<'_>, body: ElementRef<'_>, base: Option<&Url>) -> String {
    let mut assets = String::new();
    let mut seen = HashSet::new();
    for link in root.select(&selector(
        r#"a[href*="/releases/download/"], details a[href*="/archive/"]"#,
    )) {
        if link.ancestors().any(|node| node.id() == body.id()) {
            continue;
        }
        let name = text_of(link);
        if let Some(url) = href(link, base)
            && !name.is_empty()
            && seen.insert(url.clone())
        {
            assets.push_str("\n* ");
            assets.push_str(&linked(inline(&name), Some(&url)));
        }
    }
    if assets.is_empty()
        && let Some(fragment) = first(
            root,
            r#"include-fragment[src*="/releases/expanded_assets/"]"#,
        )
        && let Some(url) = fragment
            .value()
            .attribute("src")
            .and_then(|src| safe_url(src, base))
    {
        let count = fragment
            .ancestors()
            .filter_map(ElementRef::wrap)
            .find(|el| el.value().name() == "details")
            .and_then(|details| first(details, "summary .Counter"))
            .and_then(|count| text_of(count).parse::<usize>().ok());
        let label = match count {
            Some(1) => "View 1 asset".into(),
            Some(n) => format!("View {n} assets"),
            None => "View assets".into(),
        };
        assets.push('\n');
        assets.push_str(&linked(label, Some(&url)));
    }
    assets
}

fn release(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    let path_is_release = base.is_some_and(|url| url.path().contains("/releases/tag/"))
        || og_url_path(landmarks).is_some_and(|url| url.contains("/releases/tag/"));
    if !path_is_release {
        return Ok(None);
    }
    let root = document.root_element();
    // Tags without a published release have a commit description instead
    // of a Markdown body, and two copies of the ref for responsive layouts.
    let Some(body_el) = first(root, r#"[data-test-selector="body-content"]"#)
        .or_else(|| first(root, ".release-main-section .commit-desc"))
    else {
        return Ok(None);
    };
    let notes = render_clean(body_el, base)?;
    let scope = body_el.parent().and_then(ElementRef::wrap).unwrap_or(root);
    let tag_title = first(scope, r#".release-header a[href*="/releases/tag/"]"#);
    let title = tag_title
        .or_else(|| {
            root.select(&selector("h1")).find(|h1| {
                !super::is_hidden(*h1)
                    && !h1
                        .ancestors()
                        .filter_map(ElementRef::wrap)
                        .any(|node| node.value().name() == "dialog" || super::is_hidden(node))
            })
        })
        .map(text_of)
        .filter(|text| !text.is_empty());
    // Keep the release bar separate from mentions, timestamps and links
    // in the changelog, and from the commit signature's verification date.
    let bar = |query: &str| {
        scope.select(&selector(query)).find(|el| {
            !el.ancestors().any(|node| {
                node.id() == body_el.id()
                    || ElementRef::wrap(node)
                        .is_some_and(|a| matches!(a.value().name(), "dialog" | "details"))
            })
        })
    };
    let mut metadata = Map::new();
    metadata.insert("site".into(), "GitHub".into());
    let mut blocks = Vec::new();
    if let Some(title) = title {
        blocks.push(format!("# {}", inline(&title)));
        metadata.insert("title".into(), title.into());
    }
    let mut details = Vec::new();
    for (key, query) in [
        ("tag", r#"a[href*="/tree/"]"#),
        ("commit", r#"a[href*="/commit/"]"#),
    ] {
        if let Some(link) = bar(query) {
            let text = text_of(link);
            if !text.is_empty() {
                details.push(linked(inline(&text), href(link, base).as_deref()));
                metadata.insert(key.into(), text.into());
            }
        }
    }
    let mut byline = String::new();
    if let Some(link) = bar(r#"a[href^="/apps/"], a.author, a.text-bold[href^="/"]"#) {
        let author = text_of(link);
        if !author.is_empty() {
            byline = linked(inline(&author), href(link, base).as_deref());
            metadata.insert("author".into(), author.into());
        }
    }
    if let Some(stamp) =
        bar("relative-time[datetime]").and_then(|time| time.value().attribute("datetime"))
        && let Ok(time) = chrono::DateTime::parse_from_rfc3339(stamp.trim())
    {
        let utc = time.naive_utc();
        metadata.insert("published".into(), utc.date().to_string().into());
        if !byline.is_empty() {
            byline.push_str(if tag_title.is_some() {
                " tagged this "
            } else {
                " released this "
            });
        }
        let url = tag_title.and_then(|link| href(link, base));
        byline.push_str(&linked(
            utc.format("%-d %b %Y, %H:%M UTC").to_string(),
            url.as_deref(),
        ));
    }
    if !byline.is_empty() {
        details.push(byline);
    }
    if let Some(link) = bar(r#"a[href*="/compare/"]"#)
        && let Some(url) = href(link, base)
        && let Some(parent) = link.parent().and_then(ElementRef::wrap)
    {
        let comparison = text_of(parent);
        if comparison.ends_with("since this release") {
            details.push(linked(
                inline(comparison.trim_start_matches(['·', ' '])),
                Some(&url),
            ));
        }
    }
    let assets = release_assets(root, body_el, base);
    if notes.is_empty() && assets.is_empty() {
        return Ok(None);
    }
    if !assets.is_empty() && !details.is_empty() {
        blocks.push(details.join(" · "));
    }
    if !notes.is_empty() {
        blocks.push(notes);
    }
    if !assets.is_empty() {
        blocks.push(format!("## Assets\n{assets}"));
    }
    Ok(Some(Announcement {
        markdown: blocks.join("\n\n"),
        metadata,
    }))
}

fn has_class(element: ElementRef<'_>, name: &str) -> bool {
    element.value().class_names().any(|class| class == name)
}

fn code_span(text: &str) -> String {
    let longest = text.split(|ch| ch != '`').map(str::len).max().unwrap_or(0);
    let ticks = "`".repeat(longest + 1);
    if text.starts_with('`') || text.ends_with('`') {
        format!("{ticks} {text} {ticks}")
    } else {
        format!("{ticks}{text}{ticks}")
    }
}

fn diff_fence(body: &str) -> String {
    let longest = body.split(|ch| ch != '`').map(str::len).max().unwrap_or(0);
    "`".repeat(longest.max(2) + 1)
}

fn review_thread_container(post: ElementRef<'_>) -> Option<ElementRef<'_>> {
    if !has_class(post, "review-comment") {
        return None;
    }
    post.ancestors().filter_map(ElementRef::wrap).find(|el| {
        el.value().name() == "review-thread-collapsible"
            || has_class(*el, "review-thread-component")
            || has_class(*el, "js-resolvable-timeline-thread-container")
    })
}

fn render_diff_table(table: ElementRef<'_>) -> Option<String> {
    let mut lines = Vec::new();
    for row in table.select(&selector("tr")) {
        let Some(cell) = row
            .child_elements()
            .find(|child| child.value().name() == "td" && has_class(*child, "blob-code"))
        else {
            continue;
        };
        let inner = first(cell, ".blob-code-inner").unwrap_or(cell);
        let raw: String = inner.text().collect();
        let line = raw.trim_matches(['\r', '\n']).trim_end();
        let prefix = if has_class(cell, "blob-code-addition") {
            "+"
        } else if has_class(cell, "blob-code-deletion") {
            "-"
        } else if has_class(cell, "blob-code-context") {
            " "
        } else if has_class(cell, "blob-code-hunk") {
            lines.push(line.trim().to_owned());
            continue;
        } else {
            ""
        };
        lines.push(format!("{prefix}{line}"));
    }
    if lines.is_empty() {
        return None;
    }
    let body = lines.join("\n");
    let fence = diff_fence(&body);
    Some(format!("{fence}diff\n{body}\n{fence}"))
}

fn review_thread_context(thread: ElementRef<'_>, base: Option<&Url>) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(link) = first(thread, r##"a[href*="#diff-"]"##) {
        let path = text_of(link);
        if !path.is_empty() {
            let mut heading = format!(
                "### {}",
                linked(code_span(&path), href(link, base).as_deref())
            );
            if let Some(range) = first(thread, ".js-multi-line-preview-start")
                .and_then(|start| start.parent().and_then(ElementRef::wrap))
                .map(text_of)
                .filter(|s| !s.is_empty() && s.len() <= 80)
            {
                heading.push_str(" · ");
                heading.push_str(&inline(&range));
            }
            parts.push(heading);
        }
    }
    if let Some(table) = first(thread, "table.diff-table")
        && let Some(diff) = render_diff_table(table)
    {
        parts.push(diff);
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

fn pull_request(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    let root = document.root_element();
    let path_is_pr = base.is_some_and(|url| url.path().contains("/pull/"))
        || og_url_path(landmarks).is_some_and(|url| url.contains("/pull/"));
    let opening = first(root, r#"[id^="pullrequest-"]"#).or_else(|| {
        path_is_pr
            .then(|| first(root, ".timeline-comment"))
            .flatten()
    });
    let Some(opening) = opening else {
        return Ok(None);
    };
    let text = match first(opening, ".comment-body.markdown-body") {
        Some(body_el) => render_clean(body_el, base)?,
        None => String::new(),
    };
    let author = first(opening, ".author").or_else(|| first(root, ".gh-header-meta .author"));
    let mut op = Header {
        author: author.map(text_of).filter(|name| !name.is_empty()),
        day: first(opening, "relative-time[datetime]").and_then(day),
        ..Default::default()
    };
    let layout = embedded(landmarks, "pullRequestsLayoutRoute", "/pullRequest");
    let mut comments = String::new();
    let mut seen_comments = HashSet::new();
    let mut seen_threads = HashSet::new();
    for post in root.select(&selector(".timeline-comment, .review-comment")) {
        if post.id() == opening.id()
            || post
                .ancestors()
                .any(|ancestor| ancestor.id() == opening.id())
        {
            continue;
        }
        let Some(comment_body) = first(post, ".comment-body.markdown-body") else {
            continue;
        };
        let rendered = render_clean(comment_body, base)?;
        if rendered.is_empty() {
            continue;
        }
        let mut author = header(
            post,
            ".author",
            r##"a[href*="#issuecomment-"], a[href*="#discussion_r"]"##,
            base,
        );
        if layout.is_some() {
            author.profile = first(post, ".author").and_then(|el| href(el, base));
            // A review summary and its enclosing review share an id. Only
            // the outer header has the timestamp. Inline review replies
            // have their own discussion_r links, which take precedence.
            if let Some(id) = post
                .value()
                .id()
                .filter(|id| id.starts_with("pullrequestreview-"))
                && let Some(review) = post
                    .ancestors()
                    .filter_map(ElementRef::wrap)
                    .find(|el| el.value().id() == Some(id))
                && let Some(link) =
                    first(review, r##"a.js-timestamp[href^="#pullrequestreview-"]"##)
            {
                author.day = first(link, "relative-time[datetime]").and_then(day);
                author.permalink = href(link, base);
            }
            if let Some(fragment) = author
                .permalink
                .as_deref()
                .filter(|url| url.starts_with('#'))
                && let Some(url) = base.and_then(|base| base.join(fragment).ok())
            {
                author.permalink = Some(url.into());
            }
        }
        let id_key = post
            .value()
            .id()
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        let url_key = author.permalink.clone();
        let frag_key = url_key
            .as_deref()
            .and_then(|u| u.split_once('#').map(|(_, f)| f.to_owned()))
            .filter(|f| !f.is_empty());
        if id_key.as_deref().is_some_and(|k| seen_comments.contains(k))
            || url_key
                .as_deref()
                .is_some_and(|k| seen_comments.contains(k))
            || frag_key
                .as_deref()
                .is_some_and(|k| seen_comments.contains(k))
        {
            continue;
        }
        if let Some(k) = id_key {
            seen_comments.insert(k);
        }
        if let Some(k) = url_key {
            seen_comments.insert(k);
        }
        if let Some(k) = frag_key {
            seen_comments.insert(k);
        }
        if let Some(thread) = review_thread_container(post)
            && seen_threads.insert(thread.id())
            && let Some(context) = review_thread_context(thread, base)
        {
            if comments.is_empty() {
                comments.push_str("\n\n---\n\n## Comments");
            }
            comments.push_str("\n\n");
            comments.push_str(&context);
        }
        comment(&mut comments, author, &rendered);
    }
    if text.is_empty() && comments.is_empty() && layout.is_none() {
        return Ok(None);
    }
    let mut result = if let Some(pr) = &layout {
        let info = json_header(pr, field(pr, "createdTime"), base);
        op.author = op.author.or(info.author);
        op.day = op.day.or(info.day);
        op.profile = author.and_then(|el| href(el, base)).or(info.profile);
        thread(pr, op, &text, base)
    } else {
        let mut metadata = op.metadata();
        metadata.insert("site".into(), "GitHub".into());
        Announcement {
            markdown: text,
            metadata,
        }
    };
    result.markdown.push_str(&comments);
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::super::extract_html;

    fn react_issue(issue: serde_json::Value) -> String {
        format!(
            r#"<meta property="og:site_name" content="GitHub">
            <script type="application/json" data-target="react-app.embeddedData">{}</script>"#,
            serde_json::json!({"payload":{"issueViewerRoute":{"data":{"repository":{"issue":issue}}}}})
                .to_string().replace('<', r"\u003c")
        )
    }

    #[test]
    fn react_issue_recovers_both_timeline_segments_without_replaying_events_or_markup() {
        let page = react_issue(serde_json::json!({
            "title": "Fix [parser] <img src=x>", "number": 5, "state": "OPEN",
            "author": {"login": "ada", "profileUrl": "/ada"},
            "createdAt": "2026-02-03T01:15:00+02:00",
            "labels": {"edges": [{"node":{"name":"bug", "url":"/o/r/labels/bug"}}]},
            "body": "unrendered copy",
            "bodyHTML": "<h2>Steps</h2><p>Open <a href='/o/r'>repo</a> &amp; run <code>test</code>.</p>",
            "timelineItems": {"edges":[
                {"node":{"__typename":"LabeledEvent","body":"ignore event"}},
                {"node":{"__typename":"IssueComment","id":"A","author":{"login":"g*"},
                  "createdAt":"2026-02-04T01:00:00Z","url":"/o/r/issues/5#issuecomment-1",
                  "bodyHTML":"<p>First <a href='javascript:bad()'>reply</a></p>"}}
            ]},
            "backTimelineItems":{"nodes":[
                {"__typename":"IssueComment","id":"A","body":"duplicate"},
                {"__typename":"IssueComment","isHidden":true,"body":"hidden"},
                {"__typename":"IssueComment","isMinimized":true,"body":"minimized"},
                {"__typename":"IssueComment","createdAt":"2026-02-05T00:00:00Z","url":"javascript:bad()",
                 "bodyHTML":"<p>Last &lt;em&gt;</p><script>bad()</script><p>More</p>"}
            ]}
        }));
        let page = format!(
            r#"{page}<div data-testid="issue-viewer-container">
            <div data-testid="issue-viewer-issue-container"><div data-testid="issue-body-viewer">
            <div class="markdown-body">truncated</div></div></div>
            <div class="react-issue-comment"><div class="markdown-body"></div></div></div>"#
        );
        let doc = extract_html(&page, Some("https://github.com/o/r/issues/5")).unwrap();
        assert_eq!(doc.metadata["title"], "Fix [parser] <img src=x>");
        assert_eq!(doc.metadata["state"], "OPEN");
        assert_eq!(doc.metadata["author"], "ada");
        assert_eq!(doc.metadata["published"], "2026-02-02");
        assert_eq!(doc.metadata["labels"], serde_json::json!(["bug"]));
        assert_eq!(
            doc.markdown,
            concat!(
                "# Fix \\[parser\\] &lt;img src=x> #5\n\n",
                "Open · [**ada**](https://github.com/ada) · 2026-02-02 · [bug](https://github.com/o/r/labels/bug)\n\n",
                "## Steps\n\nOpen [repo](https://github.com/o/r) & run `test`.\n\n",
                "---\n\n## Comments\n\n> **g\\*** · [2026-02-04](https://github.com/o/r/issues/5#issuecomment-1)\n>\n",
                "> First reply\n\n> 2026-02-05\n>\n> Last \\<em>\n>\n> More"
            )
        );
    }

    #[test]
    fn react_conversation_uses_entry_timestamps_and_keeps_comments_on_an_empty_issue() {
        let page = react_issue(serde_json::json!({
            "title":"No description", "bodyHTML":"", "body":"",
            "conversation":{"entries":[
                {"kind":"comment", "timestamp":"2026-08-12T10:20:00Z",
                 "comment":{"body":"A **Markdown** reply."}},
                {"kind":"group", "comment":{"body":"not a comment"}},
                {"kind":"comment", "timestamp":"2026-08-10T08:00:00Z",
                 "comment":{"bodyHTML":"<p>Earlier</p>"}}
            ]}
        }));
        let doc = extract_html(&page, None).unwrap();
        assert_eq!(
            doc.markdown,
            "# No description\n\n---\n\n## Comments\n\n\
            > 2026-08-10\n>\n> Earlier\n\n> 2026-08-12\n>\n> A **Markdown** reply."
        );
    }

    #[test]
    fn rendered_thread_wins_over_duplicate_embedded_conversation() {
        let data = react_issue(serde_json::json!({
            "title":"Stale title", "body":"Stale opening",
            "timelineItems":{"nodes":[{"__typename":"IssueComment","body":"Stale reply"}]}
        }));
        let page = format!(
            r#"{data}<div data-testid="issue-viewer-container">
            <div data-testid="issue-viewer-issue-container">
            <div data-testid="issue-body-viewer"><div class="markdown-body">Opening</div></div></div>
            <div class="react-issue-comment"><div class="markdown-body">Reply</div></div></div>"#
        );
        let doc = extract_html(&page, Some("https://github.com/o/r/issues/5")).unwrap();
        assert_eq!(doc.markdown, "Opening\n\n---\n\n## Comments\n\n> Reply");
    }

    #[test]
    fn markdown_fallback_does_not_emit_active_html_or_unsafe_links() {
        let page = react_issue(serde_json::json!({
            "title":"Safe",
            "body":"<img src='javascript:bad()' onerror='bad()'>Text [click](javascript:bad())"
        }));
        let doc = extract_html(&page, None).unwrap();
        assert!(doc.markdown.contains("Text"));
        assert!(!doc.markdown.contains("<img"));
        assert!(
            !pulldown_cmark::Parser::new(&doc.markdown).any(|event| matches!(
                event,
                pulldown_cmark::Event::Start(
                    pulldown_cmark::Tag::Link { .. } | pulldown_cmark::Tag::Image { .. }
                )
            ))
        );
    }

    #[test]
    fn release_preserves_changelog_links_and_only_lists_expanded_assets_once() {
        let page = r##"<main><h1>Widget 2</h1>
            <div data-test-selector="body-content" class="markdown-body">
                <h2>Changes<a class="anchor" href="#changes"></a></h2>
                <p><a href="/o/r/compare/v1...v2">Full changelog</a></p>
                <p><a href="/o/r/releases/download/v2/readme">Instructions</a></p>
            </div><details><summary>Assets</summary>
                <a href="/o/r/releases/download/v2/file.zip">file.zip</a>
                <a href="/o/r/releases/download/v2/file.zip">file.zip</a>
                <a href="/o/r/archive/refs/tags/v2.tar.gz">Source code</a>
            </details></main>"##;
        let doc = extract_html(page, Some("https://github.com/o/r/releases/tag/v2")).unwrap();
        assert!(doc.markdown.starts_with("# Widget 2\n\n## Changes\n\n[Full changelog](https://github.com/o/r/compare/v1...v2)"), "{}", doc.markdown);
        assert_eq!(doc.markdown.matches("/download/v2/readme").count(), 1);
        assert!(doc.markdown.ends_with("## Assets\n\n* [file.zip](https://github.com/o/r/releases/download/v2/file.zip)\n* [Source code](https://github.com/o/r/archive/refs/tags/v2.tar.gz)"));
    }

    #[test]
    fn tag_page_uses_visible_header_description_and_lazy_asset_listing() {
        let page = r#"<main><h1 class="sr-only">Releases</h1>
            <div class="release-main-section">
                <div class="release-header"><a href="/o/r/releases/tag/v2">Widget 2</a>
                <a href="/o/r/tree/v2">v2</a>
                <details><relative-time datetime="2026-01-01T00:00:00Z"></relative-time></details>
                <a class="author" href="/ada">ada</a>
                <relative-time datetime="2026-01-04T12:01:00Z"></relative-time></div>
                <div class="commit-desc"><pre>Tagged the next build</pre></div>
                <details><summary>Assets <span class="Counter">2</span></summary>
                    <include-fragment src="/o/r/releases/expanded_assets/v2">Loading</include-fragment>
                </details>
            </div></main>"#;
        let doc = extract_html(page, Some("https://github.com/o/r/releases/tag/v2")).unwrap();
        assert_eq!(doc.metadata["title"], "Widget 2");
        assert_eq!(doc.metadata["tag"], "v2");
        assert_eq!(doc.metadata["published"], "2026-01-04");
        assert!(
            doc.markdown
                .contains("[ada](https://github.com/ada) tagged this")
        );
        assert!(doc.markdown.contains("Tagged the next build"));
        assert!(doc.markdown.ends_with(
            "## Assets\n\n[View 2 assets](https://github.com/o/r/releases/expanded_assets/v2)"
        ));
        assert!(!doc.markdown.contains("Loading"));
    }

    #[test]
    fn modern_pull_request_uses_layout_title_and_rendered_thread() {
        let page = r##"<script type="application/json" data-target="react-app.embeddedData">
            {"payload":{"pullRequestsLayoutRoute":{"pullRequest":{
                "title":"Fix parser","number":42,"state":"MERGED","author":{"login":"ada"}
            }}}}</script>
            <div id="pullrequest-1" class="timeline-comment">
                <div class="comment-body markdown-body">Opening</div></div>
            <div class="timeline-comment"><a href="#issuecomment-2">
                <relative-time datetime="2026-03-04T00:00:00Z"></relative-time></a>
                <div class="comment-body markdown-body">Reply</div></div>
            <div id="pullrequestreview-3">
                <a class="js-timestamp" href="#pullrequestreview-3">
                <relative-time datetime="2026-03-05T00:00:00Z"></relative-time></a>
                <div class="timeline-comment" id="pullrequestreview-3">
                <div class="comment-body markdown-body">Review</div></div></div>"##;
        let doc = extract_html(page, Some("https://github.com/o/r/pull/42")).unwrap();
        assert_eq!(doc.metadata["state"], "MERGED");
        assert_eq!(
            doc.markdown,
            "# Fix parser #42\n\nMerged · **ada**\n\nOpening\n\n---\n\n## Comments\n\n\
            > [2026-03-04](https://github.com/o/r/pull/42#issuecomment-2)\n>\n> Reply\n\n\
            > [2026-03-05](https://github.com/o/r/pull/42#pullrequestreview-3)\n>\n> Review"
        );
    }

    /// A post's header as the viewer writes it, then its body.
    fn post(author: &str, author_id: &str, link: &str, stamp: &str, text: &str) -> String {
        format!(
            r#"<a href="https://github.com/{author}" aria-label="@{author}'s profile"><img data-testid="github-avatar" src="https://avatars.githubusercontent.com/u/1?v=4&amp;size=80"></a>
            <div><h3 class="sr-only">{author} commented <relative-time datetime="{stamp}">on May 26, 2025</relative-time></h3>
            <a data-testid="{author_id}" href="/{author}">{author}</a>
            <span>opened <a {link}><relative-time datetime="{stamp}">on May 26, 2025</relative-time></a></span>
            <span><span>·</span><span>edited by <a href="https://github.com/{author}">{author}</a></span></span>
            <span data-testid="comment-author-association">Contributor</span><button aria-label="Open edits">Edits</button></div>
            <div data-testid="issue-body-viewer"><div data-testid="markdown-body" class="markdown-body"><div class="markdown-body">{text}</div></div></div>
            <div role="toolbar" aria-label="Reactions"><button>👍 2</button></div>"#
        )
    }

    #[test]
    fn an_issue_is_its_opening_post_then_its_comments_without_the_viewer_chrome() {
        let opening = post(
            "ada",
            "issue-body-header-author",
            r##"data-testid="issue-body-header-link" href="https://github.com/o/r/issues/5#issue-1""##,
            "2025-05-25T20:35:48.000Z",
            "<p>The <code>parse</code> call fails.</p>",
        );
        let reply = |author: &str, id: &str, stamp: &str, text: &str| {
            format!(
                r#"<div data-testid="timeline-row-border-{id}"><div class="react-issue-comment">{}</div></div>"#,
                post(
                    author,
                    "avatar-link",
                    &format!(r##"href="https://github.com/o/r/issues/5#issuecomment-{id}""##),
                    stamp,
                    text
                )
            )
        };
        let page = format!(
            r#"<html><head><meta property="og:url" content="https://github.com/o/r/issues/5"></head><body>
            <div data-testid="issue-viewer-container"><h1 data-testid="issue-title">Parse fails <span>#5</span></h1><span data-testid="header-state">Open</span>
            <div data-testid="issue-viewer-issue-container"><h2 class="sr-only">Description</h2>{opening}</div>
            <div data-testid="issue-timeline-container"><h2 class="sr-only">Activity</h2>{}
            <div><a href="/grace">grace</a> added the <span>bug</span> label</div>{}</div></div></body></html>"#,
            reply(
                "grace",
                "11",
                "2025-05-25T22:14:08.000Z",
                "<p>Reproduced *here*.</p>"
            ),
            reply(
                "ada",
                "12",
                "2025-06-02T08:00:00.000Z",
                r#"<p>Fixed in <a href="https://github.com/o/r/pull/6">#6</a>.</p>"#
            ),
        );
        let doc = extract_html(&page, Some("https://github.com/o/r/issues/5")).unwrap();
        assert_eq!(
            doc.markdown,
            "The `parse` call fails.\n\n---\n\n## Comments\n\n\
             > **grace** · [2025-05-25](https://github.com/o/r/issues/5#issuecomment-11)\n>\n> Reproduced \\*here\\*.\n\n\
             > **ada** · [2025-06-02](https://github.com/o/r/issues/5#issuecomment-12)\n>\n> Fixed in [#6](https://github.com/o/r/pull/6)."
        );
        assert_eq!(doc.metadata["author"], "ada");
        assert_eq!(doc.metadata["published"], "2025-05-25");
        // A page saved without its address is read by the viewer's markup.
        let saved = extract_html(&page, None).unwrap();
        assert_eq!(saved.markdown, doc.markdown);
    }

    #[test]
    fn a_release_page_keeps_the_heading_and_notes_without_navigation_or_compare_dialog() {
        let page = r#"<html><head>
            <meta property="og:site_name" content="GitHub" />
            <meta property="og:url" content="/acme/widget/releases/tag/v1.4.0" />
            <title>Release widget 1.4.0 · acme/widget · GitHub</title>
        </head><body>
            <h2 class="prc-src-InternalVisuallyHidden-2YaI6">Repository navigation</h2>
            <nav aria-label="Repository"><a href="/acme/widget">Code</a></nav>
            <main>
                <div>
                    <h1 class="tmp-mr-3 d-inline">widget 1.4.0</h1>
                    <a href="/acme/widget/releases/latest">Latest</a>
                    <select-panel><dialog-helper><dialog class="Overlay">
                        <h1 class="Overlay-title">Choose a tag to compare</h1>
                        <div>Filter</div>
                        <a href="/acme/widget/tags">View all tags</a>
                    </dialog></dialog-helper></select-panel>
                </div>
                <div>
                    <div>
                        <a class="text-bold" href="/apps/github-actions">github-actions</a>
                        released this
                        <relative-time datetime="2026-12-21T00:17:31Z">21 Dec 00:17</relative-time>
                        <a href="/acme/widget/tree/v1.4.0">v1.4.0</a>
                        <a href="/acme/widget/commit/2a142a25"><code>2a142a2</code></a>
                    </div>
                    <div data-test-selector="body-content" class="markdown-body">
                        <p>Major workbench UI/UX release.</p>
                        <h2>What's Changed</h2>
                        <ul><li>Faster PDF extraction.</li></ul>
                    </div>
                </div>
            </main>
        </body></html>"#;
        let doc = extract_html(
            page,
            Some("https://github.com/acme/widget/releases/tag/v1.4.0"),
        )
        .unwrap();
        assert_eq!(
            doc.markdown,
            "# widget 1.4.0\n\nMajor workbench UI/UX release.\n\n## What's Changed\n\n* Faster PDF extraction."
        );
        assert_eq!(doc.metadata["title"], "widget 1.4.0");
        assert_eq!(doc.metadata["author"], "github-actions");
        assert_eq!(doc.metadata["published"], "2026-12-21");
        assert_eq!(doc.metadata["tag"], "v1.4.0");
        assert!(!doc.markdown.contains("Repository navigation"));
        assert!(!doc.markdown.contains("Choose a tag to compare"));
        assert!(!doc.markdown.contains("View all tags"));
    }

    #[test]
    fn a_pull_request_page_extracts_body_and_comments_without_chrome() {
        let page = r#"<html><head>
            <meta property="og:site_name" content="GitHub" />
            <meta property="og:url" content="https://github.com/o/r/pull/42" />
            <title>Fix parser by ada · Pull Request #42 · o/r</title>
        </head><body>
            <main>
                <div id="pullrequest-100" class="timeline-comment">
                    <a class="author" href="/ada">ada</a>
                    <relative-time datetime="2026-05-01T12:00:00Z">May 1, 2026</relative-time>
                    <div class="comment-body markdown-body"><p>Fixes edge case in HTML parser.</p></div>
                </div>
                <div class="timeline-comment">
                    <a class="author" href="/grace">grace</a>
                    <a href="https://github.com/o/r/pull/42#issuecomment-99"><relative-time datetime="2026-05-02T09:30:00Z">May 2, 2026</relative-time></a>
                    <div class="comment-body markdown-body"><p>Looks great!</p></div>
                </div>
            </main>
        </body></html>"#;
        let doc = extract_html(page, Some("https://github.com/o/r/pull/42")).unwrap();
        assert_eq!(
            doc.markdown,
            "Fixes edge case in HTML parser.\n\n---\n\n## Comments\n\n> **grace** · [2026-05-02](https://github.com/o/r/pull/42#issuecomment-99)\n>\n> Looks great!"
        );
        assert_eq!(doc.metadata["author"], "ada");
        assert_eq!(doc.metadata["published"], "2026-05-01");
    }

    #[test]
    fn closed_dialog_and_visually_hidden_nav_headings_are_excluded_on_generic_pages() {
        let page = r#"<html><body>
            <main>
                <h2 class="prc-src-InternalVisuallyHidden-2YaI6">Repository navigation</h2>
                <article>
                    <h1>Real Heading</h1>
                    <p>Body text with a <a href="https://example.com">link<span class="sr-only"> (opens in a new tab)</span></a>.</p>
                </article>
                <dialog class="Overlay">
                    <h1>Choose a tag to compare</h1>
                    <p>Filter</p>
                    <a href="/tags">View all tags</a>
                </dialog>
            </main>
        </body></html>"#;
        let doc = extract_html(page, Some("https://example.com/page")).unwrap();
        assert!(doc.markdown.contains("# Real Heading"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("[link](https://example.com)"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("opens in a new tab"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Repository navigation"),
            "{}",
            doc.markdown
        );
        assert!(
            !doc.markdown.contains("Choose a tag to compare"),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn pull_request_includes_inline_review_diff_context_and_deduplicates_comments() {
        let page = r##"<script type="application/json" data-target="react-app.embeddedData">
            {"payload":{"pullRequestsLayoutRoute":{"pullRequest":{
                "title":"Switch check to native tsc","number":35938,"state":"MERGED","author":{"login":"ada"}
            }}}}</script>
            <div id="pullrequest-1" class="timeline-comment">
                <div class="comment-body markdown-body"><p>Switches default checker.</p></div>
            </div>
            <review-thread-collapsible class="review-thread-component">
                <div>
                    <a href="/o/r/pull/35938/files#diff-abc">cli/tools/check.rs</a>
                </div>
                <div>
                    <div>Comment on lines <span class="js-multi-line-preview-start">+301</span> to <span class="js-multi-line-preview-end">+302</span></div>
                    <table class="diff-table">
                        <tr>
                            <td class="blob-num">301</td>
                            <td class="blob-code blob-code-deletion"><span class="blob-code-inner">let old = true;</span></td>
                        </tr>
                        <tr>
                            <td class="blob-num">302</td>
                            <td class="blob-code blob-code-addition"><span class="blob-code-inner">let native = true;</span></td>
                        </tr>
                    </table>
                    <div class="js-inline-comments-container">
                        <div id="discussion_r100" class="review-comment">
                            <a class="author" href="/grace">grace</a>
                            <a href="#discussion_r100"><relative-time datetime="2026-07-10T00:00:00Z"></relative-time></a>
                            <div class="comment-body markdown-body"><p>Should this use the graph?</p></div>
                        </div>
                        <div id="discussion_r101" class="review-comment">
                            <a class="author" href="/ada">ada</a>
                            <a href="#discussion_r101"><relative-time datetime="2026-07-11T00:00:00Z"></relative-time></a>
                            <div class="comment-body markdown-body"><p>Good call, follow-up.</p></div>
                        </div>
                    </div>
                </div>
            </review-thread-collapsible>
            <div id="discussion_r100" class="review-comment">
                <a class="author" href="/grace">grace</a>
                <a href="#discussion_r100"><relative-time datetime="2026-07-10T00:00:00Z"></relative-time></a>
                <div class="comment-body markdown-body"><p>Should this use the graph?</p></div>
            </div>"##;
        let doc = extract_html(page, Some("https://github.com/o/r/pull/35938")).unwrap();
        assert!(
            doc.markdown.contains(
                "### [`cli/tools/check.rs`](https://github.com/o/r/pull/35938/files#diff-abc) · Comment on lines +301 to +302"
            ),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("```diff\n-let old = true;\n+let native = true;\n```"),
            "{}",
            doc.markdown
        );
        assert_eq!(
            doc.markdown.matches("Should this use the graph?").count(),
            1,
            "duplicate discussion_r100 should be deduplicated:\n{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("Good call, follow-up."),
            "{}",
            doc.markdown
        );
    }

    #[test]
    fn pull_request_with_empty_description_still_keeps_title_and_comments() {
        let page = r##"<script type="application/json" data-target="react-app.embeddedData">
            {"payload":{"pullRequestsLayoutRoute":{"pullRequest":{
                "title":"Quick fix","number":7,"state":"OPEN","author":{"login":"ada"}
            }}}}</script>
            <div id="pullrequest-7" class="timeline-comment">
                <div class="comment-body markdown-body"></div>
            </div>
            <div id="issuecomment-8" class="timeline-comment">
                <a class="author" href="/grace">grace</a>
                <a href="#issuecomment-8"><relative-time datetime="2026-07-12T00:00:00Z"></relative-time></a>
                <div class="comment-body markdown-body"><p>LGTM</p></div>
            </div>"##;
        let doc = extract_html(page, Some("https://github.com/o/r/pull/7")).unwrap();
        assert!(
            doc.markdown.starts_with("# Quick fix #7\n\nOpen · **ada**"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("> LGTM"), "{}", doc.markdown);
    }

    #[test]
    fn json_body_isolates_reference_links_and_diff_fence_handles_indented_backticks() {
        // 1. Cross-post reference link injection must not bind OP's `[click][x]` to a comment's
        //    `[x]: javascript:alert(1)`, while inline HTML + relative Markdown links stay clean.
        let issue_page = react_issue(serde_json::json!({
            "title": "Security check",
            "number": 9,
            "state": "OPEN",
            "author": {"login": "ada"},
            "body": "See [click][x] and <span>details</span> in [docs](/o/r/blob/main/README.md).<script>alert(1)</script>",
            "frontTimelineItems": {"edges": [{"node": {
                "__typename": "IssueComment",
                "id": "IC_1",
                "url": "https://github.com/o/r/issues/9#issuecomment-1",
                "author": {"login": "mallory"},
                "createdAt": "2026-08-01T00:00:00Z",
                "body": "[x]: javascript:alert(1)\n\nNormal comment."
            }}]}
        }));
        let issue_doc = extract_html(&issue_page, Some("https://github.com/o/r/issues/9")).unwrap();
        assert!(
            !issue_doc
                .markdown
                .to_ascii_lowercase()
                .contains("javascript:"),
            "cross-post javascript link must not survive:\n{}",
            issue_doc.markdown
        );
        assert!(
            !issue_doc.markdown.contains("alert(1)"),
            "script content must not survive:\n{}",
            issue_doc.markdown
        );
        assert!(
            issue_doc
                .markdown
                .contains("[docs](https://github.com/o/r/blob/main/README.md)"),
            "relative Markdown link alongside inline HTML should resolve cleanly:\n{}",
            issue_doc.markdown
        );

        // 2. Indented ``` inside a PR review diff hunk must widen the outer diff fence.
        let pr_page = r##"<script type="application/json" data-target="react-app.embeddedData">
            {"payload":{"pullRequestsLayoutRoute":{"pullRequest":{
                "title":"Fence test","number":10,"state":"OPEN","author":{"login":"ada"}
            }}}}</script>
            <div id="pullrequest-10" class="timeline-comment">
                <div class="comment-body markdown-body"><p>Body.</p></div>
            </div>
            <review-thread-collapsible class="review-thread-component">
                <div><a href="/o/r/pull/10/files#diff-1">README.md</a></div>
                <div>
                    <table class="diff-table">
                        <tr>
                            <td class="blob-num">1</td>
                            <td class="blob-code blob-code-addition"><span class="blob-code-inner">  ```rust</span></td>
                        </tr>
                    </table>
                    <div class="js-inline-comments-container">
                        <div id="discussion_r1" class="review-comment">
                            <a class="author" href="/grace">grace</a>
                            <a href="#discussion_r1"><relative-time datetime="2026-08-02T00:00:00Z"></relative-time></a>
                            <div class="comment-body markdown-body"><p>Check fence.</p></div>
                        </div>
                    </div>
                </div>
            </review-thread-collapsible>"##;
        let pr_doc = extract_html(pr_page, Some("https://github.com/o/r/pull/10")).unwrap();
        assert!(
            pr_doc.markdown.contains("````diff\n+  ```rust\n````"),
            "indented triple backticks in diff must use a 4-backtick outer fence:\n{}",
            pr_doc.markdown
        );
    }
}
