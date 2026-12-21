//! A GitHub issue: its opening post, then its discussion. GitHub's issue
//! viewer (React, tagged with `data-testid`) surrounds every post with an
//! avatar, a heading only screen readers see ("octocat commented on May 26,
//! 2025"), the "opened on … · edited by …" line, badges and edit-history and
//! reaction controls. The reader writes the opening post's body, then each
//! comment under `## Comments` as a block quote headed `**author** ·
//! [date](permalink)`, the format of the Hacker News and X readers and of the
//! reference's comment threads. Timeline events (labels, references, closing)
//! are not comments and are left out.

use super::Attribute;
use super::hacker_news::escaped;
use super::{Announcement, Landmarks, render_clean, safe_url, selector};
use crate::Result;
use scraper::{ElementRef, Html};
use serde_json::Map;
use url::Url;

fn first<'a>(element: ElementRef<'a>, query: &str) -> Option<ElementRef<'a>> {
    element.select(&selector(query)).next()
}

fn text_of(element: ElementRef<'_>) -> String {
    element
        .text()
        .flat_map(str::split_whitespace)
        .collect::<Vec<_>>()
        .join(" ")
}

/// The UTC day (`YYYY-MM-DD`) of a `relative-time` stamp, which does not
/// change with the time zone the page was saved in.
fn day(time: ElementRef<'_>) -> Option<String> {
    let stamp = time.value().attribute("datetime")?;
    chrono::DateTime::parse_from_rfc3339(stamp.trim())
        .ok()
        .map(|time| time.naive_utc().date().to_string())
}

/// A post's author and the day and permalink of its date link.
struct Header {
    author: Option<String>,
    day: Option<String>,
    permalink: Option<String>,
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
        permalink: link
            .and_then(|link| link.value().attribute("href"))
            .and_then(|href| safe_url(href, base)),
    }
}

/// A post's Markdown body: the first `.markdown-body`, written once (the
/// viewer nests one inside another).
fn body(post: ElementRef<'_>, base: Option<&Url>) -> Result<String> {
    match first(post, ".markdown-body") {
        Some(body) => render_clean(body, base),
        None => Ok(String::new()),
    }
}

/// A comment as block-quote lines: its header, a blank line, its body.
fn comment(post: ElementRef<'_>, base: Option<&Url>) -> Result<Option<Vec<String>>> {
    let text = body(post, base)?;
    if text.is_empty() {
        return Ok(None);
    }
    let header = header(
        post,
        r#"a[data-testid="avatar-link"]"#,
        r##"a[href*="#issuecomment-"]"##,
        base,
    );
    let mut parts = Vec::new();
    if let Some(author) = &header.author {
        parts.push(format!("**{}**", escaped(author)));
    }
    if let Some(day) = header.day {
        parts.push(match header.permalink {
            Some(url) => format!("[{day}]({url})"),
            None => day,
        });
    }
    let mut lines = Vec::new();
    if !parts.is_empty() {
        lines.push(parts.join(" · "));
        lines.push(String::new());
    }
    lines.extend(text.lines().map(str::to_owned));
    Ok(Some(lines))
}

/// GitHub issue, pull request, or release page.
pub(super) fn page(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    if let Some(found) = issue(landmarks, base)? {
        return Ok(Some(found));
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

fn release(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    if !is_github_page(landmarks, base) {
        return Ok(None);
    }
    let path_is_release = base.is_some_and(|url| url.path().contains("/releases/tag/"))
        || og_url_path(landmarks).is_some_and(|url| url.contains("/releases/tag/"));
    if !path_is_release {
        return Ok(None);
    }
    let root = document.root_element();
    let Some(body_el) = first(root, r#"[data-test-selector="body-content"].markdown-body"#)
        .or_else(|| first(root, r#"[data-test-selector="body-content"]"#))
    else {
        return Ok(None);
    };
    let notes = render_clean(body_el, base)?;
    if notes.trim().is_empty() {
        return Ok(None);
    }

    // Prefer the first visible <h1> outside closed dialogs/overlays.
    let title = root
        .select(&selector("h1"))
        .find(|h1| {
            !h1.ancestors()
                .filter_map(ElementRef::wrap)
                .any(|node| node.value().name() == "dialog" || super::is_hidden(node))
        })
        .map(text_of)
        .filter(|text| !text.is_empty());

    // Author & timestamp sit in the release metadata bar just above body-content.
    let scope = body_el.parent().and_then(ElementRef::wrap).unwrap_or(root);
    let author = first(
        scope,
        r#"a[href^="/apps/"], a.author, a.text-bold[href^="/"]"#,
    )
    .map(text_of)
    .filter(|name| !name.is_empty());
    let published = first(scope, "relative-time[datetime]").and_then(day);
    let tag = first(scope, r#"a[href*="/tree/"]"#)
        .map(text_of)
        .filter(|text| !text.is_empty());

    let mut metadata = Map::new();
    if let Some(title) = &title {
        metadata.insert("title".into(), title.clone().into());
    }
    if let Some(author) = author {
        metadata.insert("author".into(), author.into());
    }
    if let Some(published) = published {
        metadata.insert("published".into(), published.into());
    }
    if let Some(tag) = tag {
        metadata.insert("tag".into(), tag.into());
    }
    metadata.insert("site".into(), "GitHub".into());

    let mut markdown = String::new();
    if let Some(title) = &title {
        markdown.push_str("# ");
        markdown.push_str(title);
        markdown.push_str("\n\n");
    }
    markdown.push_str(notes.trim());

    // If assets were expanded (e.g. from a browser-rendered page), list them cleanly.
    let assets: Vec<(String, String)> = root
        .select(&selector(r#"a[href*="/releases/download/"]"#))
        .filter_map(|link| {
            let name = text_of(link);
            let href = link
                .value()
                .attribute("href")
                .and_then(|raw| safe_url(raw, base))?;
            (!name.is_empty()).then_some((name, href))
        })
        .collect();
    if !assets.is_empty() {
        markdown.push_str("\n\n## Assets\n\n");
        for (name, href) in assets {
            markdown.push_str(&format!("* [{}]({href})\n", escaped(&name)));
        }
        markdown.truncate(markdown.trim_end().len());
    }

    Ok(Some(Announcement { markdown, metadata }))
}

fn pull_request(
    document: &Html,
    landmarks: &Landmarks<'_>,
    base: Option<&Url>,
) -> Result<Option<Announcement>> {
    if !is_github_page(landmarks, base) {
        return Ok(None);
    }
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
    let Some(body_el) = first(opening, ".comment-body.markdown-body") else {
        return Ok(None);
    };
    let text = render_clean(body_el, base)?;
    if text.trim().is_empty() {
        return Ok(None);
    }

    let mut metadata = Map::new();
    let author = first(opening, ".author")
        .or_else(|| first(root, ".gh-header-meta .author"))
        .map(text_of)
        .filter(|name| !name.is_empty());
    let published = first(opening, "relative-time[datetime]").and_then(day);
    if let Some(author) = author {
        metadata.insert("author".into(), author.into());
    }
    if let Some(published) = published {
        metadata.insert("published".into(), published.into());
    }
    metadata.insert("site".into(), "GitHub".into());

    let mut markdown = text;
    let mut quoted = Vec::new();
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
        if rendered.trim().is_empty() {
            continue;
        }
        let c_author = first(post, ".author")
            .map(text_of)
            .filter(|name| !name.is_empty());
        let link = first(
            post,
            r##"a[href*="#issuecomment-"], a[href*="#discussion_r"]"##,
        );
        let c_day = link
            .and_then(|l| first(l, "relative-time[datetime]"))
            .or_else(|| first(post, "relative-time[datetime]"))
            .and_then(day);
        let permalink = link
            .and_then(|l| l.value().attribute("href"))
            .and_then(|href| safe_url(href, base));

        let mut parts = Vec::new();
        if let Some(author) = &c_author {
            parts.push(format!("**{}**", escaped(author)));
        }
        if let Some(day) = c_day {
            parts.push(match permalink {
                Some(url) => format!("[{day}]({url})"),
                None => day,
            });
        }
        let mut lines = Vec::new();
        if !parts.is_empty() {
            lines.push(parts.join(" · "));
            lines.push(String::new());
        }
        lines.extend(rendered.lines().map(str::to_owned));
        quoted.push(
            lines
                .iter()
                .map(|line| {
                    if line.is_empty() {
                        ">".to_owned()
                    } else {
                        format!("> {line}")
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    if !quoted.is_empty() {
        markdown.push_str("\n\n---\n\n## Comments\n\n");
        markdown.push_str(&quoted.join("\n\n"));
    }
    Ok(Some(Announcement { markdown, metadata }))
}

/// The issue of a page that GitHub's issue viewer renders, as Markdown with
/// its author and date.
pub(super) fn issue(page: &Landmarks<'_>, base: Option<&Url>) -> Result<Option<Announcement>> {
    let Some(opening) = page.issue else {
        return Ok(None);
    };
    let Some(viewer) = first(opening, r#"[data-testid="issue-body-viewer"]"#) else {
        return Ok(None);
    };
    let text = body(viewer, base)?;
    if text.is_empty() {
        return Ok(None);
    }
    let mut metadata = Map::new();
    let header = header(
        opening,
        r#"a[data-testid="issue-body-header-author"]"#,
        r#"a[data-testid="issue-body-header-link"]"#,
        base,
    );
    if let Some(author) = header.author {
        metadata.insert("author".into(), author.into());
    }
    if let Some(day) = header.day {
        metadata.insert("published".into(), day.into());
    }
    let mut markdown = text;
    let comments = opening
        .ancestors()
        .filter_map(ElementRef::wrap)
        .find(|parent| parent.value().attribute("data-testid") == Some("issue-viewer-container"))
        .map(|viewer| {
            viewer
                .select(&selector(".react-issue-comment"))
                .filter(|post| !post.ancestors().any(|parent| parent.id() == opening.id()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut quoted = Vec::new();
    for post in comments {
        if let Some(lines) = comment(post, base)? {
            quoted.push(
                lines
                    .iter()
                    .map(|line| {
                        if line.is_empty() {
                            ">".to_owned()
                        } else {
                            format!("> {line}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
        }
    }
    if !quoted.is_empty() {
        markdown.push_str("\n\n---\n\n## Comments\n\n");
        markdown.push_str(&quoted.join("\n\n"));
    }
    Ok(Some(Announcement { markdown, metadata }))
}

#[cfg(test)]
mod tests {
    use super::super::extract_html;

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
            <meta property="og:url" content="/Ynewtime/markitai/releases/tag/v2.6.0" />
            <title>Release markitai 2.6.0 · Ynewtime/markitai · GitHub</title>
        </head><body>
            <h2 class="prc-src-InternalVisuallyHidden-2YaI6">Repository navigation</h2>
            <nav aria-label="Repository"><a href="/Ynewtime/markitai">Code</a></nav>
            <main>
                <div>
                    <h1 class="tmp-mr-3 d-inline">markitai 2.6.0</h1>
                    <a href="/Ynewtime/markitai/releases/latest">Latest</a>
                    <select-panel><dialog-helper><dialog class="Overlay">
                        <h1 class="Overlay-title">Choose a tag to compare</h1>
                        <div>Filter</div>
                        <a href="/Ynewtime/markitai/tags">View all tags</a>
                    </dialog></dialog-helper></select-panel>
                </div>
                <div>
                    <div>
                        <a class="text-bold" href="/apps/github-actions">github-actions</a>
                        released this
                        <relative-time datetime="2026-12-21T00:17:31Z">21 Dec 00:17</relative-time>
                        <a href="/Ynewtime/markitai/tree/v2.6.0">v2.6.0</a>
                        <a href="/Ynewtime/markitai/commit/2a142a25"><code>2a142a2</code></a>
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
            Some("https://github.com/Ynewtime/markitai/releases/tag/v2.6.0"),
        )
        .unwrap();
        assert_eq!(
            doc.markdown,
            "# markitai 2.6.0\n\nMajor workbench UI/UX release.\n\n## What's Changed\n\n* Faster PDF extraction."
        );
        assert_eq!(doc.metadata["title"], "markitai 2.6.0");
        assert_eq!(doc.metadata["author"], "github-actions");
        assert_eq!(doc.metadata["published"], "2026-12-21");
        assert_eq!(doc.metadata["tag"], "v2.6.0");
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
}
