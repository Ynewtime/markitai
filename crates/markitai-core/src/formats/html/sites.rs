//! Readers for reading sites whose pages the generic reader reads poorly.
//!
//! A reader runs only for a page that identifies itself as one of the site's
//! pages: its own address, or, for a page saved from a browser (which has no
//! address), the `<!-- saved from url=... -->` comment, the canonical link, the
//! `og:url` property or `<base href>` that names the site, and, when a page
//! names no address at all, the site's own markers. It reads what the page
//! itself serves (markup, or the JSON its scripts embed for their own
//! rendering) and builds a clean article page that the generic reader then
//! converts, so tables, code, images and links come out as on every other
//! page. When a reader finds none of its markers, or what it builds converts
//! to nothing, the generic reader reads the original page.

pub(crate) mod bilibili;
mod blogs;
pub(crate) mod c2_wiki;
mod conversations;
mod douban;
mod forums;
pub(super) mod publishers;
mod rfcmarkup;
mod social_feeds;
mod wechat;
pub(crate) mod youtube;
mod zhihu;

use super::{Attribute, escaped};
use scraper::{ElementRef, Html, Node};
use serde_json::{Map, Value};
use std::sync::OnceLock;
use url::Url;

/// The marker a built page carries, so that it is never read a second time.
const MARKER: &str = "markitai-reader";

/// An in-tree article selection inside the already-parsed `document`, avoiding
/// HTML serialization and a second `html5ever` parse.
pub(super) struct InTreeReading<'a> {
    pub root: ElementRef<'a>,
    pub title: String,
    pub wikipedia: bool,
}

/// What a reader made of a page.
pub(super) struct Reading<'a> {
    /// Direct Markdown output when a site reader emits finished Markdown
    /// without needing a second HTML parse/conversion pass.
    pub markdown: Option<String>,
    /// In-tree root selection inside the already-parsed document.
    pub in_tree: Option<InTreeReading<'a>>,
    /// A cleaned page for the generic reader, in place of the original.
    pub page: Option<String>,
    /// Metadata that replaces what the generic reader finds.
    pub metadata: Map<String, Value>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Site {
    Zhihu,
    WeChat,
    Cnblogs,
    Jianshu,
    Kr36,
    Bilibili,
    Oschina,
    Douban,
    YouTube,
    ChatGpt,
    Claude,
    Gemini,
    Grok,
    Reddit,
    Discourse,
    V2ex,
    Medium,
    Substack,
    Wikipedia,
    Bluesky,
    Mastodon,
    Threads,
    LinkedIn,
    Nytimes,
    Lwn,
    LeetCode,
    C2Wiki,
    RfcMarkup,
}

/// The site a host belongs to.
fn site_of(host: &str) -> Option<Site> {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    let within = |domain: &str| {
        host == domain
            || host
                .strip_suffix(domain)
                .is_some_and(|rest| rest.ends_with('.'))
    };
    if within("zhihu.com") {
        Some(Site::Zhihu)
    } else if host == "mp.weixin.qq.com" {
        Some(Site::WeChat)
    } else if within("cnblogs.com") {
        Some(Site::Cnblogs)
    } else if within("jianshu.com") {
        Some(Site::Jianshu)
    } else if within("36kr.com") {
        Some(Site::Kr36)
    } else if within("bilibili.com") {
        Some(Site::Bilibili)
    } else if within("oschina.net") {
        Some(Site::Oschina)
    } else if within("douban.com") {
        Some(Site::Douban)
    } else if within("youtube.com") || host == "youtu.be" {
        Some(Site::YouTube)
    } else if within("chatgpt.com") || host == "chat.openai.com" {
        Some(Site::ChatGpt)
    } else if within("claude.ai") {
        Some(Site::Claude)
    } else if host == "gemini.google.com" {
        Some(Site::Gemini)
    } else if within("grok.com") {
        Some(Site::Grok)
    } else if within("reddit.com") {
        Some(Site::Reddit)
    } else if within("medium.com") {
        Some(Site::Medium)
    } else if within("substack.com") {
        Some(Site::Substack)
    } else if within("wikipedia.org")
        || within("wikisource.org")
        || within("wikibooks.org")
        || within("wiktionary.org")
    {
        Some(Site::Wikipedia)
    } else if within("bsky.app") {
        Some(Site::Bluesky)
    } else if within("threads.net") || within("threads.com") {
        Some(Site::Threads)
    } else if within("linkedin.com") {
        Some(Site::LinkedIn)
    } else if within("nytimes.com") {
        Some(Site::Nytimes)
    } else if within("lwn.net") {
        Some(Site::Lwn)
    } else if within("leetcode.com") || within("leetcode.cn") {
        Some(Site::LeetCode)
    } else if host == "wiki.c2.com" {
        Some(Site::C2Wiki)
    } else {
        None
    }
}

/// The site a full URL belongs to (adds path-scoped checks such as `x.com/i/grok`
/// and `c2.com/cgi/wiki`).
fn site_for_url(url: &Url) -> Option<Site> {
    let host = url.host_str()?;
    if let Some(site) = site_of(host) {
        return Some(site);
    }
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    let path = url.path();
    if (lower == "x.com"
        || lower.ends_with(".x.com")
        || lower == "twitter.com"
        || lower.ends_with(".twitter.com"))
        && (path == "/i/grok" || path.starts_with("/i/grok/"))
    {
        return Some(Site::Grok);
    }
    // V2EX topic pages (`/t/<id>`); its node lists and member pages are left
    // to the generic reader.
    if (lower == "v2ex.com" || lower.ends_with(".v2ex.com")) && path.starts_with("/t/") {
        return Some(Site::V2ex);
    }
    if (lower == "c2.com" || lower == "www.c2.com")
        && (path == "/cgi/wiki" || path.starts_with("/cgi/wiki/"))
    {
        return Some(Site::C2Wiki);
    }
    None
}

fn web_address(value: &str) -> Option<Url> {
    Url::parse(value.trim())
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
}

/// The address in a `saved from url=(0043)https://...` comment, as Chrome,
/// Firefox's "Save Page As" and SingleFile write it.
pub(super) fn saved_from(comment: &str) -> Option<Url> {
    let lower = comment.to_ascii_lowercase();
    let at = lower.find("saved from url=")? + "saved from url=".len();
    let rest = comment[at..].trim_start();
    let rest = match rest.strip_prefix('(') {
        Some(after) => after.split_once(')')?.1,
        None => rest,
    };
    web_address(rest.split_whitespace().next()?)
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn is_substack_cdn_url(raw: &str) -> bool {
    if !contains_ascii_case_insensitive(raw, b"substackcdn.com") {
        return false;
    }
    Url::parse(raw.trim())
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
        })
        .is_some_and(|h| h == "substackcdn.com" || h.ends_with(".substackcdn.com"))
}

fn script_text_matches(element: ElementRef<'_>, mut check: impl FnMut(&str) -> bool) -> bool {
    let mut chunks = element.children().filter_map(|child| match child.value() {
        Node::Text(text) => Some(&**text),
        _ => None,
    });
    let Some(first_chunk) = chunks.next() else {
        return false;
    };
    let Some(second_chunk) = chunks.next() else {
        return check(first_chunk);
    };
    let mut combined = String::with_capacity(first_chunk.len() + second_chunk.len());
    combined.push_str(first_chunk);
    combined.push_str(second_chunk);
    for chunk in chunks {
        combined.push_str(chunk);
    }
    check(&combined)
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// All custom-domain and address-less site signals collected in a single linear
/// walk over `document.tree.nodes()`, replacing ~25 separate CSS selector scans.
#[derive(Default)]
struct SiteSignals {
    marked: bool,
    generator: Option<String>,
    og_site_name: Option<String>,
    android_app_name: Option<String>,
    ios_app_name: Option<String>,
    has_topic_post: bool,
    /// Discourse's server-rendered crawler view (`.topic-body.crawler-post`).
    has_crawler_post: bool,
    /// The crawler view inside a `<noscript>` (modern Discourse serves it as
    /// `<noscript data-path="/t/...">`, which a scripting parser keeps as text).
    has_noscript_crawler_post: bool,
    mastodon_status: bool,
    mastodon_id: bool,
    mastodon_initial_state: bool,
    mastodon_statuses_state: bool,
    mastodon_stylesheet: bool,
    has_medium_article: bool,
    has_article: bool,
    has_preloads_json: bool,
    has_substack_preloads: bool,
    has_body_markup: bool,
    has_substack_cdn: bool,
    has_pre_newpage: bool,
    // Address-less site markers (only populated when `collect_addressless` is true)
    zhihu_data: bool,
    wechat_content: bool,
    bilibili_opus: bool,
    youtube_watch: bool,
    chatgpt: bool,
    claude_user: bool,
    claude_resp: bool,
    gemini: bool,
    shreddit: bool,
    old_reddit_thing: bool,
    old_reddit_comments: bool,
    bluesky: bool,
    threads: bool,
    linkedin: bool,
    lwn_headline: bool,
    lwn_text: bool,
    leetcode: bool,
    mastodon_display_name: bool,
    has_social_posting_ld: bool,
    has_og_article: bool,
}

impl SiteSignals {
    fn scan(document: &Html, collect_addressless: bool) -> Self {
        let mut s = Self::default();
        // Walk the attached tree from `document.root_element()` so detached
        // fallback subtrees left in the arena cannot hijack site recognition,
        // while carrying `in_gemini_container` downwards in strict O(N) time.
        let mut stack: Vec<(ElementRef<'_>, bool)> = vec![(document.root_element(), false)];
        while let Some((element, in_gemini_container)) = stack.pop() {
            let value = element.value();
            let tag = value.name();
            if tag == "article" {
                s.has_article = true;
            } else if collect_addressless {
                match tag {
                    "ytd-watch-flexy" => s.youtube_watch = true,
                    "shreddit-post" => s.shreddit = true,
                    "user-query" if in_gemini_container => s.gemini = true,
                    "deep-research-immersive-panel" | "extended-response-panel" => s.gemini = true,
                    _ => {}
                }
            }

            if tag == "noscript" && !s.has_noscript_crawler_post {
                s.has_noscript_crawler_post =
                    script_text_matches(element, |t| t.contains("crawler-post"));
            }

            let mut next_in_gemini = in_gemini_container;
            if value.attrs.is_empty() {
                if matches!(tag, "math" | "pre" | "svg") {
                    continue;
                }
                if tag == "script" && !s.has_substack_preloads {
                    s.has_substack_preloads = script_text_matches(element, |t| {
                        t.contains("window._preloads") && t.contains("body_html")
                    });
                }
                stack.extend(
                    element
                        .children()
                        .rev()
                        .filter_map(ElementRef::wrap)
                        .map(|child| (child, next_in_gemini)),
                );
                continue;
            }

            // When `collect_addressless` is false, pure prose/table/inline tags
            // never hold custom-domain site markers; push their children directly
            // without inspecting attributes.
            if !collect_addressless
                && matches!(
                    tag,
                    "p" | "td"
                        | "th"
                        | "tr"
                        | "em"
                        | "strong"
                        | "b"
                        | "i"
                        | "code"
                        | "img"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "br"
                        | "hr"
                        | "sup"
                        | "sub"
                        | "small"
                        | "time"
                        | "label"
                        | "dt"
                        | "dd"
                        | "figcaption"
                        | "tbody"
                        | "thead"
                        | "tfoot"
                        | "table"
                        | "ul"
                        | "ol"
                )
            {
                stack.extend(
                    element
                        .children()
                        .rev()
                        .filter_map(ElementRef::wrap)
                        .map(|child| (child, next_in_gemini)),
                );
                continue;
            }

            // Single scan over this element's attributes. Most elements on large
            // pages (`span`, `td`, `mrow`, `mi`, `p`, `a`) are not `meta`/`link`/
            // `script`, so avoid matching metadata-only attribute names on them.
            let mut id_val: Option<&str> = None;
            let mut class_val: Option<&str> = None;
            let mut href_val: Option<&str> = None;
            let mut src_val: Option<&str> = None;
            let mut rel_val: Option<&str> = None;
            let mut name_val: Option<&str> = None;
            let mut prop_val: Option<&str> = None;
            let mut content_val: Option<&str> = None;
            let mut type_val: Option<&str> = None;
            let mut data_testid: Option<&str> = None;
            let mut data_pagelet: Option<&str> = None;
            let mut data_track_load: Option<&str> = None;
            let mut role_val: Option<&str> = None;

            let is_meta_like = matches!(tag, "meta" | "link" | "script");
            for (key, val) in &value.attrs {
                if key.prefix.is_some() || !key.ns.is_empty() {
                    continue;
                }
                match &*key.local {
                    "id" => id_val = Some(&**val),
                    "class" => class_val = Some(&**val),
                    "href" if is_meta_like => href_val = Some(&**val),
                    "src" if is_meta_like => src_val = Some(&**val),
                    "rel" if is_meta_like => rel_val = Some(&**val),
                    "name" if is_meta_like => name_val = Some(&**val),
                    "property" if is_meta_like => prop_val = Some(&**val),
                    "content" if is_meta_like => content_val = Some(&**val),
                    "type" if is_meta_like => type_val = Some(&**val),
                    "data-testid" if collect_addressless => data_testid = Some(&**val),
                    "data-pagelet" if collect_addressless => data_pagelet = Some(&**val),
                    "data-track-load" if collect_addressless => data_track_load = Some(&**val),
                    "role" if collect_addressless => role_val = Some(&**val),
                    _ => {}
                }
            }

            match tag {
                "meta" => {
                    if name_val == Some(MARKER) {
                        s.marked = true;
                    }
                    if let Some(raw_content) = content_val {
                        let matches_key = |target: &str| {
                            prop_val.is_some_and(|v| v.trim().eq_ignore_ascii_case(target))
                                || name_val.is_some_and(|v| v.trim().eq_ignore_ascii_case(target))
                        };
                        if s.generator.is_none() && matches_key("generator") {
                            let collapsed = collapse_whitespace(raw_content);
                            if !collapsed.is_empty() {
                                s.generator = Some(collapsed);
                            }
                        }
                        if s.og_site_name.is_none() && matches_key("og:site_name") {
                            let collapsed = collapse_whitespace(raw_content);
                            if !collapsed.is_empty() {
                                s.og_site_name = Some(collapsed);
                            }
                        }
                        if s.android_app_name.is_none() && matches_key("al:android:app_name") {
                            let collapsed = collapse_whitespace(raw_content);
                            if !collapsed.is_empty() {
                                s.android_app_name = Some(collapsed);
                            }
                        }
                        if s.ios_app_name.is_none() && matches_key("al:ios:app_name") {
                            let collapsed = collapse_whitespace(raw_content);
                            if !collapsed.is_empty() {
                                s.ios_app_name = Some(collapsed);
                            }
                        }
                        if !s.has_og_article
                            && matches_key("og:type")
                            && raw_content.trim().eq_ignore_ascii_case("article")
                        {
                            s.has_og_article = true;
                        }
                    }
                }
                "link" => {
                    if let Some(href) = href_val {
                        if !s.has_substack_cdn && is_substack_cdn_url(href) {
                            s.has_substack_cdn = true;
                        }
                        if !s.mastodon_stylesheet
                            && rel_val == Some("stylesheet")
                            && contains_ascii_case_insensitive(href, b"mastodon")
                        {
                            s.mastodon_stylesheet = true;
                        }
                    }
                }
                "script" => {
                    // Evaluate ID-based markers independently of `src` (matching
                    // `script#preloads-json`, `script#js-initialData`, `script#initial-state`).
                    if id_val == Some("preloads-json") {
                        s.has_preloads_json = true;
                    }
                    if collect_addressless && id_val == Some("js-initialData") {
                        s.zhihu_data = true;
                    }
                    if id_val == Some("initial-state")
                        && (!s.mastodon_initial_state || !s.mastodon_statuses_state)
                    {
                        script_text_matches(element, |t| {
                            if t.contains("mastodon/mastodon") || t.contains("\"mastodon\"") {
                                s.mastodon_initial_state = true;
                            }
                            if t.contains("\"statuses\"") {
                                s.mastodon_statuses_state = true;
                            }
                            false
                        });
                    }
                    if !s.has_social_posting_ld
                        && type_val
                            .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/ld+json"))
                        && script_text_matches(element, |t| t.contains("SocialMediaPosting"))
                    {
                        s.has_social_posting_ld = true;
                    }
                    if let Some(src) = src_val {
                        if !s.has_substack_cdn && is_substack_cdn_url(src) {
                            s.has_substack_cdn = true;
                        }
                    } else if !s.has_substack_preloads
                        && script_text_matches(element, |t| {
                            t.contains("window._preloads") && t.contains("body_html")
                        })
                    {
                        s.has_substack_preloads = true;
                    }
                }
                _ => {}
            }

            if let Some(id) = id_val {
                if id == "mastodon" {
                    s.mastodon_id = true;
                } else if collect_addressless && id == "js_content" {
                    s.wechat_content = true;
                }
            }

            if let Some(classes) = class_val {
                let should_split_classes = if collect_addressless {
                    true
                } else if tag == "pre" {
                    classes.contains("newpage")
                } else if tag == "article" {
                    classes.contains("meteredContent")
                        || classes.contains("topic-post")
                        || classes.contains("crawler-post")
                        || classes.contains("detailed-status")
                } else if tag == "div" {
                    classes.contains("body")
                        || classes.contains("topic-post")
                        || classes.contains("crawler-post")
                        || classes.contains("detailed-status")
                } else {
                    classes.contains("topic-post")
                        || classes.contains("crawler-post")
                        || classes.contains("detailed-status")
                };
                if should_split_classes {
                    let mut has_body = false;
                    let mut has_markup = false;
                    let mut has_thing = false;
                    let mut has_link = false;
                    let mut has_linkedin_feed = false;
                    for class in classes.split_ascii_whitespace() {
                        match class {
                            "topic-post" => s.has_topic_post = true,
                            "crawler-post" => s.has_crawler_post = true,
                            "detailed-status__wrapper" => s.mastodon_status = true,
                            "detailed-status__display-name" => s.mastodon_display_name = true,
                            "meteredContent" if tag == "article" => s.has_medium_article = true,
                            "body" if tag == "div" => has_body = true,
                            "markup" if tag == "div" => has_markup = true,
                            "conversation-container" if collect_addressless && tag == "div" => {
                                next_in_gemini = true;
                            }
                            "newpage" if tag == "pre" => s.has_pre_newpage = true,
                            "bili-opus-view" if collect_addressless => s.bilibili_opus = true,
                            "font-claude-response" if collect_addressless && tag == "div" => {
                                s.claude_resp = true;
                            }
                            "thing" if collect_addressless => has_thing = true,
                            "link" if collect_addressless => has_link = true,
                            "commentarea" if collect_addressless => s.old_reddit_comments = true,
                            "feed-shared-update-v2" if collect_addressless => {
                                has_linkedin_feed = true;
                            }
                            "PageHeadline" if collect_addressless => s.lwn_headline = true,
                            "ArticleText" if collect_addressless => s.lwn_text = true,
                            _ => {}
                        }
                    }
                    if has_body && has_markup {
                        s.has_body_markup = true;
                    }
                    if has_thing && has_link {
                        s.old_reddit_thing = true;
                    }
                    if has_linkedin_feed && role_val == Some("article") {
                        s.linkedin = true;
                    }
                }
            }

            if collect_addressless {
                if let Some(testid) = data_testid {
                    if testid.starts_with("conversation-turn-") {
                        s.chatgpt = true;
                    } else if testid == "user-message" && tag == "div" {
                        s.claude_user = true;
                    } else if testid == "postThreadScreen" {
                        s.bluesky = true;
                    }
                }
                if data_pagelet.is_some_and(|p| p.starts_with("threads_post_page_")) {
                    s.threads = true;
                }
                if data_track_load == Some("description_content") {
                    s.leetcode = true;
                }
            }

            if matches!(tag, "math" | "pre" | "svg") {
                continue;
            }
            stack.extend(
                element
                    .children()
                    .rev()
                    .filter_map(ElementRef::wrap)
                    .map(|child| (child, next_in_gemini)),
            );
        }
        s
    }

    fn custom_domain_site(&self, document: &Html) -> Option<Site> {
        if (self.has_topic_post || self.has_crawler_post || self.has_noscript_crawler_post)
            && self
                .generator
                .as_deref()
                .is_some_and(|g| g.starts_with("Discourse"))
        {
            return Some(Site::Discourse);
        }
        let is_mastodon_instance = self.mastodon_id
            || self
                .generator
                .as_deref()
                .is_some_and(|g| g.to_ascii_lowercase().starts_with("mastodon"))
            || self.mastodon_initial_state
            || self.mastodon_stylesheet;
        if (self.mastodon_status && (is_mastodon_instance || self.mastodon_display_name))
            || (is_mastodon_instance
                && (self.has_social_posting_ld
                    || self.has_og_article
                    || self.mastodon_statuses_state))
        {
            return Some(Site::Mastodon);
        }
        if self.has_medium_article
            || (self.has_article
                && (self.og_site_name.as_deref() == Some("Medium")
                    || self.android_app_name.as_deref() == Some("Medium")
                    || self.ios_app_name.as_deref() == Some("Medium")))
        {
            return Some(Site::Medium);
        }
        if self.has_preloads_json
            || self.has_substack_preloads
            || (self.has_body_markup && self.has_substack_cdn)
        {
            return Some(Site::Substack);
        }
        if self.has_pre_newpage && rfcmarkup::is_rfcmarkup_document(document) {
            return Some(Site::RfcMarkup);
        }
        None
    }

    fn addressless_site(&self) -> Option<Site> {
        if self.zhihu_data {
            Some(Site::Zhihu)
        } else if self.wechat_content {
            Some(Site::WeChat)
        } else if self.bilibili_opus {
            Some(Site::Bilibili)
        } else if self.youtube_watch {
            Some(Site::YouTube)
        } else if self.chatgpt {
            Some(Site::ChatGpt)
        } else if self.claude_user && self.claude_resp {
            Some(Site::Claude)
        } else if self.gemini {
            Some(Site::Gemini)
        } else if self.shreddit || (self.old_reddit_thing && self.old_reddit_comments) {
            Some(Site::Reddit)
        } else if self.bluesky {
            Some(Site::Bluesky)
        } else if self.threads {
            Some(Site::Threads)
        } else if self.linkedin {
            Some(Site::LinkedIn)
        } else if self.lwn_headline && self.lwn_text {
            Some(Site::Lwn)
        } else if self.leetcode {
            Some(Site::LeetCode)
        } else {
            None
        }
    }
}

/// Recover a page's authoritative source URL from a `saved from url=` comment
/// or `<base href="...">` when an `.html` file is converted locally without an
/// explicit `base_url`.
pub(super) fn head_source_url(document: &Html) -> Option<Url> {
    let mut base_href: Option<Url> = None;
    for node in document.tree.nodes() {
        match node.value() {
            Node::Comment(comment) => {
                if let Some(url) = saved_from(comment) {
                    return Some(url);
                }
            }
            Node::Element(element) => match element.name() {
                "body" => break,
                "base" if base_href.is_none() => {
                    base_href = element.attribute("href").and_then(web_address);
                }
                _ => {}
            },
            _ => {}
        }
    }
    base_href
}

/// Collect the addresses declared in the head (and comments before `<body>`).
fn head_addresses(document: &Html) -> Vec<Url> {
    let mut addresses = Vec::new();
    for node in document.tree.nodes() {
        match node.value() {
            Node::Comment(comment) => {
                if let Some(url) = saved_from(comment) {
                    addresses.push(url);
                }
            }
            Node::Element(element) => match element.name() {
                "body" => break,
                "link" if element.attribute("rel").is_some_and(super::canonical_rel) => {
                    addresses.extend(element.attribute("href").and_then(web_address));
                }
                "meta"
                    if element
                        .attribute("property")
                        .or_else(|| element.attribute("name"))
                        .is_some_and(|name| name.trim().eq_ignore_ascii_case("og:url")) =>
                {
                    addresses.extend(element.attribute("content").and_then(web_address));
                }
                "base" => {
                    addresses.extend(element.attribute("href").and_then(web_address));
                }
                _ => {}
            },
            _ => {}
        }
    }
    addresses
}

/// A page's own address and the site it belongs to (skipping already-built
/// reader pages).
fn recognize(document: &Html, base: Option<&Url>) -> Option<(Site, Option<Url>)> {
    if let Some(base) = base {
        if let Some(site) = site_for_url(base) {
            return (!marked(document)).then(|| (site, Some(base.clone())));
        }
        let signals = SiteSignals::scan(document, false);
        if signals.marked {
            return None;
        }
        return signals
            .custom_domain_site(document)
            .map(|site| (site, Some(base.clone())));
    }
    let addresses = head_addresses(document);
    if let Some((site, url)) = addresses
        .iter()
        .find_map(|url| Some((site_for_url(url)?, url.clone())))
    {
        return (!marked(document)).then_some((site, Some(url)));
    }
    let signals = SiteSignals::scan(document, addresses.is_empty());
    if signals.marked {
        return None;
    }
    if let Some(site) = signals.custom_domain_site(document) {
        return Some((site, addresses.into_iter().next()));
    }
    if addresses.is_empty()
        && let Some(site) = signals.addressless_site()
    {
        return Some((site, None));
    }
    None
}

/// What the site's reader makes of the page, or nothing when the page is not
/// one of the site's, or has none of the markers the reader needs.
pub(super) fn read<'a>(document: &'a Html, base: Option<&Url>) -> Option<Reading<'a>> {
    let (site, address) = recognize(document, base)?;
    let address = address.as_ref();
    match site {
        Site::Zhihu => zhihu::read(document, address).map(Article::build),
        Site::WeChat => wechat::read(document, address).map(Article::build),
        Site::Cnblogs => blogs::cnblogs(document).map(Article::build),
        Site::Jianshu => blogs::jianshu(document).map(Article::build),
        Site::Kr36 => blogs::kr36(document),
        Site::Bilibili => bilibili::read(document, address).map(Article::build),
        Site::Oschina => blogs::oschina(document).map(Article::build),
        Site::Douban => douban::read(document).map(Article::build),
        Site::YouTube => youtube::read(document, address).map(Article::build),
        Site::ChatGpt => conversations::read_chatgpt(document).map(Article::build),
        Site::Claude => conversations::read_claude(document).map(Article::build),
        Site::Gemini => conversations::read_gemini(document).map(Article::build),
        Site::Grok => conversations::read_grok(document).map(Article::build),
        Site::Reddit => forums::read_reddit(document, address).map(Article::build),
        Site::Discourse => forums::read_discourse(document, address).map(Article::build),
        Site::V2ex => forums::read_v2ex(document, address).map(Article::build),
        Site::Medium => publishers::read_medium(document, address).map(Article::build),
        Site::Substack => publishers::read_substack(document, address).map(Article::build),
        Site::Wikipedia => publishers::read_wikipedia_in_tree(document, address),
        Site::Bluesky => social_feeds::read_bluesky(document).map(Article::build),
        Site::Mastodon => social_feeds::read_mastodon(document, address).map(Article::build),
        Site::Threads => social_feeds::read_threads(document).map(Article::build),
        Site::LinkedIn => social_feeds::read_linkedin(document).map(Article::build),
        Site::Nytimes => publishers::read_nytimes(document).map(Article::build),
        Site::Lwn => forums::read_lwn(document).map(Article::build),
        Site::LeetCode => publishers::read_leetcode(document).map(Article::build),
        Site::C2Wiki => c2_wiki::read(document).map(Article::build),
        Site::RfcMarkup => rfcmarkup::read_direct(document, address),
    }
}

/// Whether the page was built by a reader.
fn marked(document: &Html) -> bool {
    document.tree.nodes().any(|node| {
        matches!(node.value(), Node::Element(element)
            if element.name() == "meta" && element.attribute("name") == Some(MARKER))
    })
}

/// An article a reader found, as the generic reader will read it.
#[derive(Default)]
struct Article {
    reader: &'static str,
    title: String,
    author: Option<String>,
    published: Option<String>,
    site: Option<String>,
    canonical: Option<String>,
    /// Lines under the title: author, account, date and the like.
    byline: Vec<String>,
    /// The article's own markup.
    body: String,
    metadata: Map<String, Value>,
}

impl Article {
    fn build(self) -> Reading<'static> {
        let mut page = String::from("<!doctype html><html><head><meta charset=\"utf-8\">");
        let mut meta = |name: &str, value: &str, property: bool| {
            page.push_str(if property {
                "<meta property=\""
            } else {
                "<meta name=\""
            });
            page.push_str(name);
            page.push_str("\" content=\"");
            escaped(value, &mut page);
            page.push_str("\">");
        };
        meta(MARKER, self.reader, false);
        meta("og:title", &self.title, true);
        if let Some(author) = &self.author {
            meta("author", author, false);
        }
        if let Some(published) = &self.published {
            meta("article:published_time", published, true);
        }
        if let Some(site) = &self.site {
            meta("og:site_name", site, true);
        }
        page.push_str("<title>");
        escaped(&self.title, &mut page);
        page.push_str("</title>");
        if let Some(canonical) = &self.canonical {
            page.push_str("<link rel=\"canonical\" href=\"");
            escaped(canonical, &mut page);
            page.push_str("\">");
        }
        page.push_str("</head><body><article><h1>");
        escaped(&self.title, &mut page);
        page.push_str("</h1>");
        let byline: Vec<&str> = self
            .byline
            .iter()
            .map(String::as_str)
            .filter(|part| !part.is_empty())
            .collect();
        if !byline.is_empty() {
            page.push_str("<p>");
            escaped(&byline.join(" · "), &mut page);
            page.push_str("</p>");
        }
        page.push_str(&self.body);
        page.push_str("</article></body></html>");
        Reading {
            markdown: None,
            in_tree: None,
            page: Some(page),
            metadata: self.metadata,
        }
    }
}

/// The text of an element with its whitespace collapsed.
fn text_of(element: ElementRef<'_>) -> String {
    element
        .text()
        .flat_map(str::split_whitespace)
        .collect::<Vec<_>>()
        .join(" ")
}

fn first<'a>(scope: ElementRef<'a>, query: &str) -> Option<ElementRef<'a>> {
    scope.select(&super::selector(query)).next()
}

/// The text of the first element the query finds, when it has any.
fn text_at(scope: ElementRef<'_>, query: &str) -> Option<String> {
    first(scope, query)
        .map(text_of)
        .filter(|text| !text.is_empty())
}

/// A time as a page shows it: `2018-07-11 23:46`, or only the day for midnight.
fn show_time(iso: &str) -> String {
    let (day, time) = iso.split_once('T').unwrap_or((iso, ""));
    let time = time.get(..5).unwrap_or_default();
    if time.is_empty() || time == "00:00" {
        day.to_owned()
    } else {
        format!("{day} {time}")
    }
}

/// The first non-empty `content` of the `meta` with this `property` or `name`,
/// its whitespace (a non-breaking space between two names) collapsed.
fn meta_content(document: &Html, key: &str) -> Option<String> {
    document
        .select(&super::selector("meta"))
        .filter(|meta| {
            ["property", "name"].iter().any(|attribute| {
                meta.value()
                    .attribute(attribute)
                    .is_some_and(|name| name.trim().eq_ignore_ascii_case(key))
            })
        })
        .filter_map(|meta| meta.value().attribute("content"))
        .map(|content| content.split_whitespace().collect::<Vec<_>>().join(" "))
        .find(|content| !content.is_empty())
}

// ---- dates -------------------------------------------------------------

/// A Unix time in seconds as an ISO 8601 time in China Standard Time, the
/// zone these sites show their dates in.
fn iso_from_seconds(seconds: i64) -> Option<String> {
    let zone = chrono::FixedOffset::east_opt(8 * 3600)?;
    chrono::DateTime::from_timestamp(seconds, 0).map(|time| {
        time.with_timezone(&zone)
            .to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
    })
}

/// A Unix time written in seconds or in milliseconds.
fn iso_from_unix(value: i64) -> Option<String> {
    iso_from_seconds(if value > 100_000_000_000 {
        value / 1000
    } else {
        value
    })
}

/// A date a page shows (`2018年7月11日 23:46`, `2020-03-27 17:38`,
/// `2022-04-14`) as ISO 8601 in China Standard Time.
fn iso_from_text(text: &str) -> Option<String> {
    static DATE: OnceLock<regex::Regex> = OnceLock::new();
    let date = DATE.get_or_init(|| {
        regex::Regex::new(
            r"(\d{4})\D{1,2}(\d{1,2})\D{1,2}(\d{1,2})\D{0,2}(?:(\d{1,2}):(\d{2})(?::(\d{2}))?)?",
        )
        .expect("static pattern")
    });
    let found = date.captures(text)?;
    let number = |index: usize| found.get(index)?.as_str().parse::<u32>().ok();
    let (year, month, day) = (number(1)?, number(2)?, number(3)?);
    if !(1990..=2100).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}+08:00",
        number(4).unwrap_or(0),
        number(5).unwrap_or(0),
        number(6).unwrap_or(0)
    ))
}

// ---- markup ------------------------------------------------------------

/// How a site writes the parts the generic reader cannot read as they are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Zhihu,
    WeChat,
    Jianshu,
    Cnblogs,
    Bilibili,
    ChatGpt,
    Gemini,
    Grok,
    Discourse,
    Medium,
    Substack,
    Wikipedia,
    Mastodon,
    LinkedIn,
    Lwn,
    /// Markup with nothing site-specific beyond what every dialect does.
    Plain,
}

const VOID: [&str; 14] = [
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

/// Elements that are never article text.
const DROPPED: &[&str] = &[
    "script", "style", "template", "iframe", "object", "embed", "form", "button", "input",
    "select", "textarea", "svg", "canvas", "audio", "video", "link", "meta", "head", "title",
    "nav", "dialog", "map", "source",
];

fn hidden(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if value.attribute("hidden").is_some() || value.attribute("aria-hidden") == Some("true") {
        return true;
    }
    value.attribute("style").is_some_and(|style| {
        let compact: String = style
            .chars()
            .filter(|ch| !ch.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        compact.contains("display:none") || compact.contains("visibility:hidden")
    })
}

fn has_class(element: ElementRef<'_>, class: &str) -> bool {
    element.value().class_names().any(|name| name == class)
}

/// The address an image shows: the lazy-loading attributes sites keep the real
/// address in, before a placeholder `src`.
fn image_source<'a>(element: ElementRef<'a>) -> Option<&'a str> {
    [
        "data-original",
        "data-actualsrc",
        "data-src",
        "data-original-src",
        "data-lazy-src",
        "src",
    ]
    .iter()
    .filter_map(|name| element.value().attribute(name))
    .map(str::trim)
    .find(|value| !value.is_empty() && !value.to_ascii_lowercase().starts_with("data:"))
}

fn alt_text(element: ElementRef<'_>) -> String {
    element
        .value()
        .attribute("alt")
        .or_else(|| element.value().attribute("data-alt"))
        .unwrap_or_default()
        .trim()
        .to_owned()
}

/// The TeX of a formula Zhihu serves as an image or a marked span.
fn formula(element: ElementRef<'_>) -> Option<String> {
    let value = element.value();
    let marked = value.attribute("eeimg").is_some()
        || value
            .attribute("src")
            .is_some_and(|src| src.contains("/equation?tex="))
        || has_class(element, "ztext-math");
    if !marked {
        return None;
    }
    let tex = value
        .attribute("data-tex")
        .map(str::to_owned)
        .or_else(|| (!alt_text(element).is_empty()).then(|| alt_text(element)))
        .or_else(|| {
            let src = value.attribute("src")?;
            Url::parse(src)
                .or_else(|_| Url::parse(&format!("https:{src}")))
                .ok()?
                .query_pairs()
                .find(|(key, _)| key == "tex")
                .map(|(_, tex)| tex.into_owned())
        })?;
    let tex = tex.trim().trim_end_matches("\\\\").trim().to_owned();
    (!tex.is_empty() && !tex.contains('$')).then_some(tex)
}

/// The code of a `pre`, one line per `br`, block or per-line `code` child.
fn code_text(pre: ElementRef<'_>) -> String {
    fn walk(element: ElementRef<'_>, out: &mut String, depth: usize) {
        if depth > super::MAX_DEPTH {
            // As the generic reader does: the rest keeps its text.
            out.extend(element.text());
            super::FLATTENED.with(|flattened| flattened.set(true));
            return;
        }
        for child in element.children() {
            match child.value() {
                Node::Text(text) => out.push_str(text),
                Node::Element(value) => {
                    let Some(child) = ElementRef::wrap(child) else {
                        continue;
                    };
                    match value.name() {
                        "br" => out.push('\n'),
                        // A copy button or line-number gutter is not code.
                        _ if is_gutter(child) => {}
                        "script" | "style" | "button" => {}
                        _ => walk(child, out, depth + 1),
                    }
                }
                _ => {}
            }
        }
    }
    let lines: Vec<ElementRef<'_>> = pre
        .children()
        .filter_map(ElementRef::wrap)
        .filter(|child| child.value().name() == "code")
        .collect();
    let mut out = String::new();
    // WeChat writes each line of a block as a `code` of its own.
    if lines.len() > 1 {
        for (index, line) in lines.iter().enumerate() {
            if index > 0 {
                out.push('\n');
            }
            walk(*line, &mut out, 0);
        }
    } else {
        walk(pre, &mut out, 0);
    }
    out.trim_end_matches(['\n', '\r']).to_owned()
}

fn is_gutter(element: ElementRef<'_>) -> bool {
    element.value().class_names().any(|class| {
        class.contains("line-index")
            || class.contains("line-numbers")
            || class == "copy-code-btn"
            || class == "hljs-button"
            || class == "code-block-extension-header"
    })
}

fn validated_code_language(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("plain")
    {
        return None;
    }
    super::code::safe_language(trimmed)
}

fn is_code_wrapper(element: ElementRef<'_>) -> bool {
    super::code::explicit_wrapper(element)
        || element.value().class_names().any(|class| {
            class.starts_with("code-snippet")
                || matches!(
                    class,
                    "wp-block-code" | "sourceCode" | "code-container" | "code-wrapper"
                )
        })
}

/// SyntaxHighlighter's `class="brush:csharp;gutter:true;"` (also written
/// `brush: csharp; gutter: true`) names the language up to the first `;`.
fn syntaxhighlighter_brush(class: &str) -> Option<String> {
    let (at, _) = class.match_indices("brush:").find(|&(at, _)| {
        class[..at]
            .chars()
            .next_back()
            .is_none_or(|c| c == ';' || c.is_whitespace())
    })?;
    let rest = class[at + "brush:".len()..].trim_start();
    let end = rest
        .find(|c: char| c == ';' || c.is_whitespace())
        .unwrap_or(rest.len());
    validated_code_language(&rest[..end])
}

fn code_language_on(element: ElementRef<'_>, allow_plain_lang: bool) -> Option<String> {
    let value = element.value();
    let attrs: &[&str] = if allow_plain_lang {
        &[
            "data-code-block-lang",
            "data-lang",
            "lang",
            "data-language",
            "data-highlight-language",
            "data-code-lang",
        ]
    } else {
        &[
            "data-code-block-lang",
            "data-lang",
            "data-language",
            "data-highlight-language",
            "data-code-lang",
        ]
    };
    for name in attrs {
        if let Some(lang) = value.attribute(name).and_then(validated_code_language) {
            return Some(lang);
        }
    }
    if let Some(lang) = value.attribute("class").and_then(syntaxhighlighter_brush) {
        return Some(lang);
    }
    value.class_names().find_map(|class| {
        class
            .strip_prefix("language-")
            .or_else(|| {
                allow_plain_lang
                    .then(|| class.strip_prefix("lang-"))
                    .flatten()
            })
            .or_else(|| class.strip_prefix("mw-highlight-lang-"))
            .or_else(|| class.strip_prefix("highlight-source-"))
            .or_else(|| class.strip_prefix("highlight-text-"))
            .and_then(validated_code_language)
    })
}

fn code_language(pre: ElementRef<'_>) -> Option<String> {
    if let Some(lang) = code_language_on(pre, true) {
        return Some(lang);
    }
    for child in pre
        .children()
        .filter_map(ElementRef::wrap)
        .filter(|child| child.value().name() == "code")
    {
        if let Some(lang) = code_language_on(child, true) {
            return Some(lang);
        }
    }
    if let Some(parent) = pre.parent().and_then(ElementRef::wrap) {
        return code_language_on(parent, is_code_wrapper(parent));
    }
    None
}

struct Cleaner {
    dialect: Dialect,
    out: String,
    /// How many elements deep the cleaning is.
    depth: usize,
    /// Inside a math container (`<math>`, `.mwe-math-element`, `.katex`, `mjx-container`),
    /// keep accessibility-hidden MathML/annotations and math attributes intact.
    in_math: bool,
}

/// Whether a `div`/`span` is a visual section divider (`role="separator"` with
/// empty or dot/asterisk-only content, such as Medium's `· · ·` break).
fn is_section_separator(element: ElementRef<'_>) -> bool {
    if !matches!(element.value().name(), "div" | "span") {
        return false;
    }
    let has_role = element
        .value()
        .attribute("role")
        .is_some_and(|r| r.trim().eq_ignore_ascii_case("separator"));
    if !has_role {
        return false;
    }
    let text = text_of(element);
    text.chars().count() <= 12
        && text.chars().all(|ch| {
            ch.is_whitespace() || matches!(ch, '.' | '·' | '•' | '*' | '-' | '—' | '–' | '…')
        })
}

fn is_math_container(element: ElementRef<'_>) -> bool {
    let value = element.value();
    if matches!(value.name(), "math" | "mjx-container" | "mjx-assistive-mml") {
        return true;
    }
    if value.attribute("data-mathml").is_some()
        || value.attribute("data-math").is_some()
        || value.attribute("data-latex").is_some()
    {
        return true;
    }
    value.class_names().any(|c| {
        matches!(
            c,
            "mwe-math-element"
                | "mwe-math-mathml-inline"
                | "mwe-math-mathml-display"
                | "katex"
                | "katex-display"
                | "katex-mathml"
                | "math-inline"
                | "math-block"
        )
    })
}

impl Cleaner {
    /// Text between tags. A non-breaking space, which these sites pad lines
    /// and headings with, is a space.
    fn text(&mut self, text: &str) {
        if text.contains('\u{a0}') {
            escaped(&text.replace('\u{a0}', " "), &mut self.out);
        } else {
            escaped(text, &mut self.out);
        }
    }

    fn children(&mut self, element: ElementRef<'_>) {
        if self.depth > super::MAX_DEPTH {
            // As the generic reader does: the rest keeps its words.
            self.text(&super::flat_text(element));
            super::FLATTENED.with(|flattened| flattened.set(true));
            return;
        }
        self.depth += 1;
        for child in element.children() {
            match child.value() {
                Node::Text(text) => self.text(text),
                Node::Element(_) => {
                    if let Some(child) = ElementRef::wrap(child) {
                        self.element(child);
                    }
                }
                _ => {}
            }
        }
        self.depth -= 1;
    }

    /// A `noscript` that repeats an image its siblings show.
    fn redundant_noscript(element: ElementRef<'_>) -> bool {
        element
            .parent()
            .and_then(ElementRef::wrap)
            .is_some_and(|parent| {
                parent
                    .children()
                    .filter_map(ElementRef::wrap)
                    .any(|sibling| sibling.value().name() == "img")
            })
    }

    fn dropped(&self, element: ElementRef<'_>) -> bool {
        let name = element.value().name();
        if DROPPED.contains(&name) {
            return true;
        }
        let math_node = self.in_math || is_math_container(element);
        if !math_node && hidden(element) {
            return true;
        }
        if name == "noscript" {
            return Self::redundant_noscript(element);
        }
        match self.dialect {
            // A code block's line-number gutter. (The `js_img_placeholder`
            // class is on the article's own images, which are not dropped.)
            Dialect::WeChat => has_class(element, "code-snippet__line-index"),
            Dialect::Jianshu => has_class(element, "image-container-fill"),
            // The outlining icons of a collapsed code listing.
            // and the copy-button toolbar / "View Code" collapse label.
            Dialect::Cnblogs => {
                has_class(element, "code_img_closed")
                    || has_class(element, "code_img_opened")
                    || has_class(element, "cnblogs_code_toolbar")
                    || (has_class(element, "cnblogs_code_collapse") && {
                        let label = super::plain(element);
                        let trimmed = label.trim();
                        trimmed.is_empty()
                            || trimmed.eq_ignore_ascii_case("view code")
                            || trimmed == "查看代码"
                    })
            }
            Dialect::ChatGpt => {
                (matches!(name, "h4" | "h5" | "h6") && has_class(element, "sr-only"))
                    || has_class(element, "sr-only")
                    || has_class(element, "visually-hidden")
                    || (name == "span" && element.value().attribute("data-state") == Some("closed"))
                    || matches!(
                        element.value().attribute("role"),
                        Some("toolbar" | "menubar" | "menu")
                    )
                    || element
                        .value()
                        .attribute("data-testid")
                        .is_some_and(|id| id.contains("action-button") || id == "thinking-block")
            }
            Dialect::Gemini => {
                has_class(element, "cdk-visually-hidden")
                    || has_class(element, "sr-only")
                    || has_class(element, "visually-hidden")
                    || matches!(
                        name,
                        "mat-toolbar"
                            | "deep-research-header"
                            | "immersive-panel-header"
                            | "source-footnote"
                            | "source-inline-chip"
                            | "sources-carousel-inline"
                            | "sources-carousel"
                            | "deep-research-confirmation-widget"
                            | "research-plan"
                            | "deep-research-plan"
                            | "research-steps"
                            | "confirmation-card"
                            | "immersive-entry-chip"
                            | "deep-research-entry-chip"
                            | "extended-response-entry-chip"
                            | "gem-processing-card"
                            | "deep-research-source-lists"
                            | "thinking-panel"
                            | "thinking-panel-skeleton-loader"
                            | "toc-menu"
                            | "canvas-create-button"
                            | "immersive-content-actions"
                            | "tts-control"
                            | "feedback-buttons"
                            | "message-actions"
                            | "model-thoughts"
                            | "suggested-prompts"
                            | "suggested-follow-up"
                            | "suggested-follow-ups"
                            | "follow-up-prompts"
                            | "follow-up-suggestions"
                            | "prompt-suggestions"
                            | "related-prompts"
                            | "response-suggestions"
                            | "suggestion-chips"
                            | "suggestion-chip"
                            | "next-step-prompts"
                            | "freemium-upsell"
                            | "mat-chip-listbox"
                            | "mat-chip-set"
                    )
                    || matches!(
                        element.value().attribute("role"),
                        Some("toolbar" | "menubar" | "menu")
                    )
                    || has_class(element, "immersive-panel-toolbar")
                    || has_class(element, "panel-header")
                    || has_class(element, "toolbar-container")
                    || has_class(element, "toc-container")
                    || has_class(element, "table-of-contents")
                    || has_class(element, "source-chip-container")
                    || has_class(element, "citation-chip")
                    || has_class(element, "action-buttons")
                    || has_class(element, "suggested-prompts")
                    || has_class(element, "follow-up-prompts")
                    || has_class(element, "follow-up-suggestions")
                    || has_class(element, "prompt-suggestions")
                    || has_class(element, "related-prompts")
                    || has_class(element, "response-suggestions")
                    || has_class(element, "suggestion-chips")
                    || has_class(element, "suggestion-chip")
                    || has_class(element, "suggested-prompt")
                    || has_class(element, "suggested-prompt-chip")
                    || has_class(element, "follow-up-chip")
                    || has_class(element, "follow-up-button")
                    || has_class(element, "next-step-prompt")
                    || element.value().attribute("data-test-id").is_some_and(|id| {
                        let lower = id.to_ascii_lowercase();
                        lower.contains("suggestion")
                            || lower.contains("follow-up")
                            || lower.contains("suggested-prompt")
                    })
            }
            Dialect::Grok => {
                (has_class(element, "bg-surface-base") && has_class(element, "border-border-l1"))
                    || has_class(element, "sr-only")
                    || has_class(element, "visually-hidden")
                    || matches!(
                        element.value().attribute("role"),
                        Some("toolbar" | "menubar" | "menu")
                    )
                    || element
                        .value()
                        .attribute("data-testid")
                        .is_some_and(|id| id.contains("deepsearch") || id.contains("thinking"))
            }
            Dialect::Discourse => {
                has_class(element, "cooked-selection-barrier")
                    || has_class(element, "topic-statuses")
                    || (name == "a" && has_class(element, "anchor"))
            }
            Dialect::Medium => publishers::is_medium_chrome(element),
            Dialect::Substack => publishers::is_substack_chrome(element),
            Dialect::Wikipedia => publishers::is_wikipedia_chrome(element),
            Dialect::Mastodon => name == "span" && has_class(element, "invisible"),
            Dialect::LinkedIn => {
                has_class(element, "visually-hidden")
                    || has_class(
                        element,
                        "feed-shared-inline-show-more-text__see-more-less-toggle",
                    )
            }
            Dialect::Lwn => {
                (name == "details" && has_class(element, "CommentBox"))
                    || (name == "a"
                        && element
                            .value()
                            .attribute("name")
                            .is_some_and(|n| n.starts_with("Comm")))
            }
            Dialect::Zhihu | Dialect::Bilibili | Dialect::Plain => false,
        }
    }

    fn element(&mut self, element: ElementRef<'_>) {
        let name = element.value().name();
        if self.dropped(element) {
            return;
        }
        let entered_math = !self.in_math && is_math_container(element);
        if entered_math {
            self.in_math = true;
        }
        match name {
            "img" => {
                self.image(element, None);
                if entered_math {
                    self.in_math = false;
                }
                return;
            }
            "pre" => {
                self.code(element);
                if entered_math {
                    self.in_math = false;
                }
                return;
            }
            _ => {}
        }
        if is_section_separator(element) {
            self.out.push_str("<hr>");
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        if self.dialect == Dialect::Zhihu
            && let Some(tex) = formula(element)
        {
            self.formula(element, &tex);
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        if self.dialect == Dialect::Jianshu && name == "div" && has_class(element, "image-package")
        {
            self.jianshu_image(element);
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        // A custom element (WeChat's cards and players) has no markup to keep,
        // except MathJax containers (`mjx-container`, `mjx-assistive-mml`);
        // a `picture` is its image. Parsoid MediaWiki wraps each heading and
        // its paragraphs in `<section data-mw-section-id="…">`, which otherwise
        // lets `furniture::beside_body` pick one large section as the body and
        // prune shorter sibling sections.
        let keep_math_custom = matches!(name, "mjx-container" | "mjx-assistive-mml");
        let unwrap_parsoid_section = self.dialect == Dialect::Wikipedia
            && name == "section"
            && element.value().attribute("data-mw-section-id").is_some();
        if (!keep_math_custom && name.contains('-'))
            || name == "noscript"
            || name == "picture"
            || unwrap_parsoid_section
        {
            self.children(element);
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        if name == "a" {
            match element.value().attribute("href") {
                Some(href) => {
                    self.out.push_str("<a href=\"");
                    escaped(href.trim(), &mut self.out);
                    self.out.push('"');
                    if let Some(id) = element.value().attribute("id") {
                        self.out.push_str(" id=\"");
                        escaped(id, &mut self.out);
                        self.out.push('"');
                    }
                    self.out.push('>');
                    self.children(element);
                    self.out.push_str("</a>");
                }
                None => self.children(element),
            }
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        let tag_start = self.out.len();
        self.out.push('<');
        self.out.push_str(name);
        let kept_attrs: &[&str] = if self.in_math {
            &[
                "colspan",
                "rowspan",
                "start",
                "id",
                "class",
                "encoding",
                "alttext",
                "display",
                "data-math",
                "data-latex",
                "data-mathml",
            ]
        } else {
            &["colspan", "rowspan", "start", "id"]
        };
        for attribute in kept_attrs {
            if let Some(value) = element.value().attribute(attribute) {
                self.out.push(' ');
                self.out.push_str(attribute);
                self.out.push_str("=\"");
                escaped(value, &mut self.out);
                self.out.push('"');
            }
        }
        if !self.in_math {
            // Preserve MediaWiki/footnote citation marker on `<sup>` and explicit
            // `<li value>` overrides across site cleaning.
            if name == "sup" && has_class(element, "reference") {
                self.out.push_str(" class=\"reference\"");
            }
            if name == "li"
                && let Some(value) = element.value().attribute("value")
            {
                self.out.push_str(" value=\"");
                escaped(value, &mut self.out);
                self.out.push('"');
            }
        }
        self.out.push('>');
        if VOID.contains(&name) {
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        let inner_start = self.out.len();
        self.children(element);
        if !self.in_math
            && matches!(name, "sup" | "sub")
            && self.out[inner_start..].trim().is_empty()
        {
            self.out.truncate(tag_start);
            if entered_math {
                self.in_math = false;
            }
            return;
        }
        self.out.push_str("</");
        self.out.push_str(name);
        self.out.push('>');
        if entered_math {
            self.in_math = false;
        }
    }

    fn image(&mut self, element: ElementRef<'_>, alt: Option<&str>) {
        if self.dialect == Dialect::Mastodon && has_class(element, "emojione") {
            let emoji = alt_text(element);
            if !emoji.is_empty() {
                self.text(&emoji);
            }
            return;
        }
        if let Some(tex) = (self.dialect == Dialect::Zhihu)
            .then(|| formula(element))
            .flatten()
        {
            return self.formula(element, &tex);
        }
        let Some(src) = image_source(element) else {
            return;
        };
        // WeChat numbers its images with a fragment, which is not part of the address.
        // Bilibili's image service resizes by a directive after `@`; the address
        // without it is the image as uploaded.
        let src = match self.dialect {
            Dialect::WeChat => src
                .split_once("#imgIndex=")
                .map_or(src, |(address, _)| address),
            Dialect::Bilibili => src.split_once('@').map_or(src, |(address, _)| address),
            _ => src,
        };
        self.out.push_str("<img src=\"");
        escaped(src, &mut self.out);
        self.out.push_str("\" alt=\"");
        escaped(alt.unwrap_or(&alt_text(element)), &mut self.out);
        self.out.push('"');
        for dim in ["width", "height"] {
            if let Some(val) = element
                .value()
                .attribute(dim)
                .map(str::trim)
                .filter(|v| !v.is_empty())
            {
                self.out.push(' ');
                self.out.push_str(dim);
                self.out.push_str("=\"");
                escaped(val, &mut self.out);
                self.out.push('"');
            }
        }
        self.out.push('>');
    }

    /// A formula as text between dollar signs; alone in its paragraph it is a
    /// display formula.
    fn formula(&mut self, element: ElementRef<'_>, tex: &str) {
        let alone = element
            .parent()
            .and_then(ElementRef::wrap)
            .is_some_and(|parent| {
                parent.value().name() == "p"
                    && parent.children().all(|child| match child.value() {
                        Node::Text(text) => text.trim().is_empty(),
                        Node::Element(_) => child.id() == element.id(),
                        _ => true,
                    })
            });
        let delimiter = if alone { "$$" } else { "$" };
        self.out.push_str(delimiter);
        self.text(tex);
        self.out.push_str(delimiter);
    }

    fn code(&mut self, pre: ElementRef<'_>) {
        let code = code_text(pre);
        if code.trim().is_empty() {
            return;
        }
        self.out.push_str("<pre><code");
        if let Some(language) = code_language(pre) {
            self.out.push_str(" class=\"language-");
            escaped(&language, &mut self.out);
            self.out.push('"');
        }
        self.out.push('>');
        escaped(&code, &mut self.out);
        self.out.push_str("</code></pre>");
    }

    /// Jianshu's `image-package`: the image and, unless it is the editor's
    /// default, its caption.
    fn jianshu_image(&mut self, package: ElementRef<'_>) {
        let Some(image) = first(package, "img") else {
            return;
        };
        let caption = text_at(package, ".image-caption")
            .filter(|caption| !caption.eq_ignore_ascii_case("image") && caption != "图片");
        self.out.push_str("<figure>");
        self.image(image, caption.as_deref());
        if let Some(caption) = caption {
            self.out.push_str("<figcaption>");
            self.text(&caption);
            self.out.push_str("</figcaption>");
        }
        self.out.push_str("</figure>");
    }
}

/// The markup of an element's content, cleaned the way the site needs.
fn clean_children(element: ElementRef<'_>, dialect: Dialect) -> String {
    let mut cleaner = Cleaner {
        dialect,
        out: String::new(),
        depth: 0,
        in_math: false,
    };
    cleaner.children(element);
    cleaner.out
}

/// The markup of an HTML fragment (JSON a site embeds for its own rendering),
/// cleaned the way the site needs.
fn clean_fragment(fragment: &str, dialect: Dialect) -> String {
    let parsed = super::parse::fragment(fragment);
    clean_children(parsed.root_element(), dialect)
}

/// Sanitize an untrusted HTML fragment (such as a Reddit Atom feed entry) via
/// `Dialect::Plain` so raw scripts, forms, or unbalanced tags cannot leak.
pub(crate) fn clean_plain_fragment(fragment: &str) -> String {
    clean_fragment(fragment, Dialect::Plain)
}

/// Whether there is text or an image to read.
fn substantial(markup: &str) -> bool {
    markup.contains("<img") || markup.contains("<pre") || {
        let fragment = super::parse::fragment(markup);
        fragment
            .root_element()
            .text()
            .any(|text| !text.trim().is_empty())
    }
}

// ---- links the site's own redirect page wraps ---------------------------

/// The page an address on a site's own redirect page (`link.zhihu.com/?target=`)
/// names: the target address, when it is an http(s) page.
pub(super) fn redirect_target(url: &Url) -> Option<String> {
    let host = url.host_str()?.to_ascii_lowercase();
    let path = url.path().trim_end_matches('/');
    let parameter = match (host.as_str(), path) {
        ("link.zhihu.com", "") => "target",
        ("link.juejin.cn", "") => "target",
        ("link.csdn.net", "") => "target",
        ("links.jianshu.com", "/go") => "to",
        ("www.jianshu.com", "/go-wild") => "url",
        ("www.douban.com", "/link2") => "url",
        ("sspai.com" | "www.sspai.com", "/link") => "target",
        ("gitee.com", "/link") => "target",
        ("www.oschina.net", "/action/GoToLink") => "url",
        ("www.infoq.cn" | "xie.infoq.cn", "/link") => "target",
        _ => return None,
    };
    let target = url
        .query_pairs()
        .find(|(key, _)| key == parameter)
        .map(|(_, value)| value.into_owned())?;
    let target = web_address(&target)?;
    // A redirect page that points at another redirect page is not followed.
    site_redirect_host(target.host_str()?).then(|| target.to_string())
}

/// Whether an address may be the target of a redirect: any host but another
/// redirect page of the same kind.
fn site_redirect_host(host: &str) -> bool {
    !matches!(
        host,
        "link.zhihu.com" | "link.juejin.cn" | "link.csdn.net" | "links.jianshu.com"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_name_their_sites_and_only_them() {
        for (host, site) in [
            ("www.zhihu.com", Some(Site::Zhihu)),
            ("zhuanlan.zhihu.com", Some(Site::Zhihu)),
            ("zhihu.com", Some(Site::Zhihu)),
            ("mp.weixin.qq.com", Some(Site::WeChat)),
            ("www.cnblogs.com", Some(Site::Cnblogs)),
            ("www.jianshu.com", Some(Site::Jianshu)),
            ("36kr.com", Some(Site::Kr36)),
            ("www.bilibili.com", Some(Site::Bilibili)),
            ("t.bilibili.com", Some(Site::Bilibili)),
            ("bilibili.com.example.test", None),
            ("my.oschina.net", Some(Site::Oschina)),
            ("book.douban.com", Some(Site::Douban)),
            ("movie.douban.com", Some(Site::Douban)),
            ("en.wikipedia.org", Some(Site::Wikipedia)),
            ("fr.wikipedia.org", Some(Site::Wikipedia)),
            ("en.wikisource.org", Some(Site::Wikipedia)),
            ("en.wikibooks.org", Some(Site::Wikipedia)),
            ("en.wiktionary.org", Some(Site::Wikipedia)),
            ("wikisource.org.example.test", None),
            ("notzhihu.com", None),
            ("zhihu.com.example.test", None),
            ("weixin.qq.com", None),
            ("example.test", None),
        ] {
            assert_eq!(site_of(host), site, "{host}");
        }
    }

    #[test]
    fn saved_pages_name_their_address_in_a_comment_or_the_head() {
        let comment =
            saved_from(" saved from url=(0043)https://www.zhihu.com/question/1/answer/2 ");
        assert_eq!(
            comment.map(String::from).as_deref(),
            Some("https://www.zhihu.com/question/1/answer/2")
        );
        assert!(saved_from(" saved from url=(0014)about:blank ").is_none());
        let document = Html::parse_document(
            "<!-- saved from url=(0030)https://mp.weixin.qq.com/s/abc --><html><head></head><body></body></html>",
        );
        let (site, address) = recognize(&document, None).unwrap();
        assert_eq!(site, Site::WeChat);
        assert_eq!(address.unwrap().as_str(), "https://mp.weixin.qq.com/s/abc");
        let document = Html::parse_document(
            r#"<html><head><link rel="canonical" href="https://www.cnblogs.com/u/p/1.html"></head><body></body></html>"#,
        );
        assert_eq!(recognize(&document, None).unwrap().0, Site::Cnblogs);
        let document = Html::parse_document(
            r#"<html><head><meta property="og:url" content="https://www.jianshu.com/p/abc"></head><body></body></html>"#,
        );
        assert_eq!(recognize(&document, None).unwrap().0, Site::Jianshu);
        // Another site's canonical link is not this site, even with its markers.
        let document = Html::parse_document(
            r#"<html><head><link rel="canonical" href="https://example.test/a"></head><body><div id="js_content"><p>x</p></div></body></html>"#,
        );
        assert!(recognize(&document, None).is_none());
        // Markers identify a page that names no address at all.
        let document = Html::parse_document(
            r#"<html><body><div id="js_content"><p>x</p></div></body></html>"#,
        );
        assert_eq!(recognize(&document, None).unwrap().0, Site::WeChat);
    }

    #[test]
    fn dates_are_read_in_china_standard_time() {
        assert_eq!(
            iso_from_text("2018年7月11日 23:46").as_deref(),
            Some("2018-07-11T23:46:00+08:00")
        );
        assert_eq!(
            iso_from_text("发布于 2022-04-14").as_deref(),
            Some("2022-04-14T00:00:00+08:00")
        );
        assert_eq!(
            iso_from_text("2020-03-27 17:38:09").as_deref(),
            Some("2020-03-27T17:38:09+08:00")
        );
        assert!(iso_from_text("yesterday").is_none());
        assert!(iso_from_text("9999-99-99").is_none());
        assert_eq!(
            iso_from_unix(1_531_324_000).as_deref(),
            Some("2018-07-11T23:46:40+08:00")
        );
        assert_eq!(
            iso_from_unix(1_531_324_000_000).as_deref(),
            Some("2018-07-11T23:46:40+08:00")
        );
    }

    #[test]
    fn redirect_pages_give_their_target() {
        for (wrapped, target) in [
            (
                "https://link.zhihu.com/?target=https%3A//example.test/a%3Fb%3D1",
                "https://example.test/a?b=1",
            ),
            (
                "https://link.juejin.cn?target=https%3A%2F%2Fexample.test%2Fx",
                "https://example.test/x",
            ),
            (
                "https://links.jianshu.com/go?to=https%3A%2F%2Fexample.test%2F",
                "https://example.test/",
            ),
            (
                "https://www.douban.com/link2/?url=http%3A%2F%2Fexample.test%2Fp",
                "http://example.test/p",
            ),
        ] {
            let url = Url::parse(wrapped).unwrap();
            assert_eq!(redirect_target(&url).as_deref(), Some(target), "{wrapped}");
        }
        for kept in [
            "https://link.zhihu.com/?target=javascript%3Aalert(1)",
            "https://link.zhihu.com/?target=%2Frelative",
            "https://link.zhihu.com/?other=https%3A%2F%2Fexample.test",
            "https://link.zhihu.com/?target=https%3A%2F%2Flink.zhihu.com%2F%3Ftarget%3Dhttps%3A%2F%2Fa.test",
            "https://www.zhihu.com/?target=https%3A%2F%2Fexample.test",
            "https://example.test/?target=https%3A%2F%2Fother.test",
        ] {
            assert!(
                redirect_target(&Url::parse(kept).unwrap()).is_none(),
                "{kept}"
            );
        }
    }

    #[test]
    fn the_cleaner_keeps_text_code_and_images_and_drops_chrome() {
        let fragment = r#"<p>Text &amp; <b>bold</b> <a href="https://a.test/?x=1&amp;y=2" class="c">link</a></p>
            <script>bad()</script><div style="display: none">hidden</div>
            <pre lang="python"><code>if a &lt; b:
    pass</code></pre>
            <figure><noscript><img src="https://i.test/small.jpg"></noscript>
            <img src="data:image/svg+xml;utf8,&lt;svg/&gt;" data-original="https://i.test/big.jpg" alt="A picture"></figure>
            <table><tr><td colspan="2">cell</td></tr></table>
            <mp-common-profile><span>card text</span></mp-common-profile>"#;
        let markup = clean_fragment(fragment, Dialect::Zhihu);
        assert!(markup.contains("Text &amp; <b>bold</b>"), "{markup}");
        assert!(
            markup.contains(r#"<a href="https://a.test/?x=1&amp;y=2">link</a>"#),
            "{markup}"
        );
        assert!(
            !markup.contains("bad()") && !markup.contains("hidden"),
            "{markup}"
        );
        assert!(
            markup.contains(
                "<pre><code class=\"language-python\">if a &lt; b:\n    pass</code></pre>"
            ),
            "{markup}"
        );
        assert!(markup.contains(r#"<img src="https://i.test/big.jpg" alt="A picture">"#));
        assert!(!markup.contains("small.jpg"), "{markup}");
        assert!(markup.contains(r#"<td colspan="2">cell</td>"#));
        assert!(markup.contains("card text") && !markup.contains("mp-common"));
        assert!(substantial(&markup));
        assert!(!substantial("<p> </p>"));
    }

    /// Runs `work` on a thread with a fixed 2 MiB stack, so the result does
    /// not depend on the stack the test harness was given.
    fn on_small_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(work)
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn the_cleaner_keeps_nesting_past_the_limit_as_plain_text() {
        let deep = format!(
            "{}<b>deep</b> words{}",
            "<div>".repeat(300),
            "</div>".repeat(300)
        );
        let markup = clean_fragment(&deep, Dialect::WeChat);
        assert!(
            markup.matches("<div>").count() <= super::super::MAX_DEPTH + 1,
            "{markup}"
        );
        assert!(markup.contains("deep words"), "{markup}");
        assert!(!markup.contains("<b>"), "{markup}");
        // A code block's walk is bounded the same way.
        let code = on_small_stack(|| {
            let pre = format!(
                "<pre>{}x = 1{}</pre>",
                "<span>".repeat(100_000),
                "</span>".repeat(100_000)
            );
            clean_fragment(&pre, Dialect::Plain)
        });
        assert!(code.contains("x = 1"), "{code}");
    }

    #[test]
    fn a_site_page_nested_far_too_deep_converts_with_a_warning() {
        // A WeChat page known by its markers alone, as a saved copy is.
        let document = on_small_stack(|| {
            let page = format!(
                "<html><body><h1 id=\"activity-name\">Deep page</h1><div id=\"js_content\"><p>Before</p>{}<p>Deep text</p>{}<p>After</p></div></body></html>",
                "<div>".repeat(10_000),
                "</div>".repeat(10_000)
            );
            super::super::extract_html(&page, None).unwrap()
        });
        assert!(
            document.markdown.contains("Before"),
            "{}",
            document.markdown
        );
        assert!(
            document.markdown.contains("Deep text"),
            "{}",
            document.markdown
        );
        assert!(document.markdown.contains("After"), "{}", document.markdown);
        assert_eq!(
            document.warnings,
            [super::super::flattened_warning()],
            "{:?}",
            document.warnings
        );
    }

    #[test]
    fn non_breaking_spaces_become_spaces_outside_code() {
        let markup = clean_fragment(
            "<p>a&nbsp;&nbsp;b</p><pre><code>x&nbsp;y</code></pre>",
            Dialect::Bilibili,
        );
        assert!(markup.contains("<p>a  b</p>"), "{markup:?}");
        assert!(markup.contains("x\u{a0}y"), "{markup:?}");
    }

    #[test]
    fn formulas_become_dollar_delimited_text() {
        let markup = clean_fragment(
            r#"<p>Energy <img src="https://www.zhihu.com/equation?tex=E%3Dmc%5E2" alt="E=mc^2" eeimg="1"> is mass.</p>
               <p><img src="https://www.zhihu.com/equation?tex=x%5E2%5C%5C" alt="x^2\\" eeimg="1"></p>"#,
            Dialect::Zhihu,
        );
        assert!(markup.contains("Energy $E=mc^2$ is mass."), "{markup}");
        assert!(markup.contains("<p>$$x^2$$</p>"), "{markup}");
    }

    #[test]
    fn wechat_code_blocks_join_their_line_elements() {
        let markup = clean_fragment(
            r#"<section class="code-snippet__fix"><ul class="code-snippet__line-index"><li></li><li></li></ul>
               <pre class="code-snippet__js" data-lang="javascript"><code><span leaf="">const a = 1;</span></code><code><span leaf="">log(a);</span></code></pre></section>"#,
            Dialect::WeChat,
        );
        assert!(
            markup.contains(
                "<pre><code class=\"language-javascript\">const a = 1;\nlog(a);</code></pre>"
            ),
            "{markup}"
        );
        assert!(!markup.contains("<li>"), "{markup}");
    }

    #[test]
    fn inherited_code_language_is_bounded_and_ignores_document_lang() {
        let huge = "a".repeat(65_536);
        let pres = "<pre><code>x = 1</code></pre>".repeat(64);
        let amplified = format!(r#"<div data-code-block-lang="{huge}">{pres}</div>"#);
        let cleaned = clean_fragment(&amplified, Dialect::Plain);
        assert!(
            cleaned.len() < 8_192,
            "oversized language attribute must not amplify across sibling pre blocks (len={})",
            cleaned.len()
        );
        assert!(!cleaned.contains("language-"), "{cleaned}");

        // Ordinary document container `lang="en"` must not label code fences.
        let doc_lang = clean_fragment(
            r#"<div lang="en"><pre><code>fn main() {}</code></pre></div>"#,
            Dialect::Plain,
        );
        assert!(
            doc_lang.contains("<pre><code>fn main() {}</code></pre>"),
            "ordinary parent lang should not leak into code fence: {doc_lang}"
        );

        // Recognized code wrappers and explicit code-language attributes still work.
        let wrapper = clean_fragment(
            r#"<div class="highlight" lang="rust"><pre><code>fn main() {}</code></pre></div>
               <div data-code-block-lang="python"><pre><code>x = 1</code></pre></div>"#,
            Dialect::Plain,
        );
        assert!(
            wrapper.contains(r#"<pre><code class="language-rust">fn main() {}</code></pre>"#),
            "{wrapper}"
        );
        assert!(
            wrapper.contains(r#"<pre><code class="language-python">x = 1</code></pre>"#),
            "{wrapper}"
        );
    }

    #[test]
    fn cleaner_preserves_reference_sup_class_and_li_value() {
        let cleaned = clean_fragment(
            r#"<p>Text<sup class="reference extra"><a href="./Article#cite_note-1">[Note 1]</a></sup></p>
               <ol><li value="5" id="cite_note-1">Note body</li></ol>"#,
            Dialect::Wikipedia,
        );
        assert!(
            cleaned.contains(
                r#"<sup class="reference"><a href="./Article#cite_note-1">[Note 1]</a></sup>"#
            ),
            "{cleaned}"
        );
        assert!(
            cleaned.contains(r#"<li id="cite_note-1" value="5">Note body</li>"#),
            "{cleaned}"
        );
    }
}
