//! Bilibili opus pages, columns (`bilibili.com/opus/<id>`, `read/cv<id>`),
//! and video pages (`bilibili.com/video/BV<id>`).
//!
//! Opus/column pages extract `.opus-module-content` and strip image resize
//! directives (`@516w_494h.webp`). Video pages read enriched subtitle/view
//! payloads (embedded by `fetch::bilibili` via `<script id="markitai-bilibili-video">`)
//! or inline `window.__INITIAL_STATE__` and format Defuddle-style transcripts
//! with clickable Bilibili video timestamp links.

use super::youtube::{
    Chapter, RawSegment, TranscriptPayload, append_transcript_html_with_links,
    extract_chapters_from_description, extract_inline_json_from_html,
};
use super::{
    Article, Dialect, clean_children, escaped, first, iso_from_text, show_time, substantial,
    text_at, text_of,
};
use scraper::Html;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

pub(crate) const VIDEO_SCRIPT_ID: &str = "markitai-bilibili-video";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct BilibiliVideoPayload {
    pub bvid: String,
    pub page: u32,
    pub title: String,
    pub author: Option<String>,
    pub description: Option<String>,
    pub pubdate: Option<i64>,
    pub part: Option<String>,
    pub language: Option<String>,
    pub segments: Vec<RawSegment>,
    pub chapters: Vec<Chapter>,
}

/// Extract a validated Bilibili `BV...` video ID and 1-based page number from a URL.
pub(crate) fn bvid_from_url(url: &Url) -> Option<(String, u32)> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    if !(host == "bilibili.com" || host.ends_with(".bilibili.com")) {
        return None;
    }
    let segments: Vec<&str> = url
        .path_segments()
        .map(|s| s.filter(|p| !p.is_empty()).collect())
        .unwrap_or_default();
    let bvid = match segments.as_slice() {
        ["video", id, ..] => *id,
        _ => return None,
    };
    if !bvid.starts_with("BV")
        || bvid.len() < 6
        || bvid.len() > 24
        || !bvid.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return None;
    }
    let page = url
        .query_pairs()
        .find_map(|(k, v)| (k == "p").then(|| v.parse::<u32>().ok()).flatten())
        .filter(|&p| p >= 1)
        .unwrap_or(1);
    Some((bvid.to_owned(), page))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubtitleTrack {
    pub lan: String,
    pub lan_doc: Option<String>,
    pub subtitle_url: String,
    pub id: Option<u64>,
    pub is_ai: bool,
}

/// Parse subtitle track candidates from Bilibili's `/x/player/wbi/v2` or `/x/player/v2` JSON.
pub(crate) fn parse_subtitle_tracks(json: &Value) -> Vec<SubtitleTrack> {
    let candidates = [
        json.pointer("/data/subtitle/subtitles"),
        json.pointer("/data/subtitle/list"),
        json.pointer("/data/subtitle/tracks"),
    ];
    for cand in candidates.into_iter().flatten() {
        let Some(arr) = cand.as_array() else {
            continue;
        };
        let tracks: Vec<SubtitleTrack> = arr
            .iter()
            .filter_map(|t| {
                let lan = t
                    .get("lan")
                    .or_else(|| t.get("lang"))
                    .or_else(|| t.get("language"))
                    .and_then(Value::as_str)?
                    .trim();
                let url = t
                    .get("subtitle_url")
                    .or_else(|| t.get("subtitleUrl"))
                    .or_else(|| t.get("url"))
                    .and_then(Value::as_str)?
                    .trim();
                if lan.is_empty() || url.is_empty() {
                    return None;
                }
                let lan_doc = t
                    .get("lan_doc")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty());
                let id = t
                    .get("id")
                    .or_else(|| t.get("subtitle_id"))
                    .and_then(Value::as_u64);
                let is_ai = t
                    .get("is_ai_subtitle")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| {
                        let lan_lower = lan.to_ascii_lowercase();
                        lan_lower.starts_with("ai-")
                            || t.get("ai_type")
                                .and_then(Value::as_i64)
                                .is_some_and(|v| v > 0)
                            || lan_doc.as_deref().is_some_and(|d| {
                                let lower = d.to_ascii_lowercase();
                                d.contains("自动")
                                    || lower
                                        .split(|c: char| !c.is_ascii_alphanumeric())
                                        .any(|tok| matches!(tok, "ai" | "auto"))
                            })
                    });
                Some(SubtitleTrack {
                    lan: lan.to_owned(),
                    lan_doc,
                    subtitle_url: url.to_owned(),
                    id,
                    is_ai,
                })
            })
            .collect();
        if !tracks.is_empty() {
            return tracks;
        }
    }
    Vec::new()
}

/// Deterministic Bilibili subtitle selection (adapted from Defuddle's `bilibili.ts`):
/// manual over AI/auto, then `zh-cn`/`zh-hans` -> `zh` -> `zh-*` -> `en` -> others.
pub(crate) fn pick_subtitle_track(tracks: &[SubtitleTrack]) -> Option<SubtitleTrack> {
    if tracks.is_empty() {
        return None;
    }
    let lang_priority = |lan: &str| -> u8 {
        let code = lan.trim().replace('_', "-").to_ascii_lowercase();
        if code == "zh-cn" || code == "zh-hans" {
            0
        } else if code == "zh" {
            1
        } else if code.starts_with("zh-") {
            2
        } else if code == "en" || code.starts_with("en-") {
            3
        } else {
            4
        }
    };
    tracks
        .iter()
        .enumerate()
        .min_by_key(|(idx, t)| {
            (
                u8::from(t.is_ai),
                lang_priority(&t.lan),
                t.id.unwrap_or(u64::MAX),
                *idx,
            )
        })
        .map(|(_, t)| t.clone())
}

/// Parse Bilibili subtitle JSON (`{"body": [{"from": 1.2, "to": 3.5, "content": "..."}]}`).
pub(crate) fn parse_subtitle_json(json: &Value) -> Vec<RawSegment> {
    let Some(lines) = json.get("body").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut segments: Vec<RawSegment> = lines
        .iter()
        .filter_map(|item| {
            let start = item.get("from").and_then(Value::as_f64)?;
            let text = item
                .get("content")
                .and_then(Value::as_str)?
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            (start.is_finite() && !text.is_empty()).then_some(RawSegment { start, text })
        })
        .collect();
    segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    segments
}

fn injected_video(document: &Html) -> Option<BilibiliVideoPayload> {
    let script = document
        .select(&super::super::selector(&format!(
            "script#{VIDEO_SCRIPT_ID}"
        )))
        .next()?;
    let raw: String = script.text().collect();
    serde_json::from_str::<BilibiliVideoPayload>(&raw).ok()
}

fn inline_initial_state_video(
    document: &Html,
    address: Option<&Url>,
) -> Option<BilibiliVideoPayload> {
    let (bvid, page) = address.and_then(bvid_from_url)?;
    let state = document
        .select(&super::super::selector("script"))
        .find_map(|script| {
            let raw: String = script.text().collect();
            extract_inline_json_from_html(&raw, "__INITIAL_STATE__")
        })?;
    let vdata = state.get("videoData")?;
    let title = vdata
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_owned();
    let author = vdata
        .pointer("/owner/name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let description = vdata
        .get("desc")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !matches!(*s, "" | "-"))
        .map(str::to_owned)
        .or_else(|| {
            let mut text = String::new();
            for part in vdata.get("desc_v2")?.as_array()? {
                if let Some(raw) = part.get("raw_text").and_then(Value::as_str) {
                    // Type 2 stores a mention without its leading @.
                    if part["type"] == 2 && !raw.is_empty() && !raw.starts_with('@') {
                        text.push('@');
                    }
                    text.push_str(raw);
                }
            }
            let text = text.trim();
            (!matches!(text, "" | "-")).then(|| text.to_owned())
        });
    let pubdate = vdata.get("pubdate").and_then(Value::as_i64);
    let part = vdata
        .get("pages")
        .and_then(Value::as_array)
        .and_then(|pages| {
            let idx = page.saturating_sub(1) as usize;
            if page <= 1 {
                pages.get(idx).or_else(|| pages.first())
            } else {
                pages.get(idx)
            }
        })
        .and_then(|p| p.get("part"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    Some(BilibiliVideoPayload {
        bvid,
        page,
        title,
        author,
        description,
        pubdate,
        part,
        language: None,
        segments: Vec::new(),
        chapters: Vec::new(),
    })
}

fn read_video(document: &Html, address: Option<&Url>) -> Option<Article> {
    let mut payload =
        injected_video(document).or_else(|| inline_initial_state_video(document, address))?;
    if payload.title.trim().is_empty() {
        return None;
    }

    let published = payload.pubdate.and_then(|ts| {
        chrono::DateTime::<chrono::Utc>::from_timestamp(ts, 0)
            .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
    });

    let mut body = String::new();
    let mut meta_parts = Vec::new();
    if let Some(author) = &payload.author {
        meta_parts.push(author.clone());
    }
    if let Some(date) = &published {
        meta_parts.push(show_time(date));
    }
    if let Some(part) = &payload.part
        && payload.page > 1
    {
        meta_parts.push(format!("P{}: {part}", payload.page));
    }
    if !meta_parts.is_empty() {
        body.push_str("<p>");
        escaped(&meta_parts.join(" · "), &mut body);
        body.push_str("</p>");
    }

    if let Some(desc) = &payload.description {
        for para in desc.split("\n\n") {
            let lines: Vec<&str> = para
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if lines.is_empty() {
                continue;
            }
            body.push_str("<p>");
            for (i, line) in lines.iter().enumerate() {
                if i > 0 {
                    body.push_str("<br>");
                }
                escaped(line, &mut body);
            }
            body.push_str("</p>");
        }
    }

    if !payload.segments.is_empty() {
        if payload.chapters.is_empty()
            && let Some(desc) = &payload.description
        {
            payload.chapters = extract_chapters_from_description(desc);
        }
        let bvid = payload.bvid.clone();
        let page = payload.page;
        let transcript = TranscriptPayload {
            language: payload.language.clone(),
            segments: payload.segments,
            chapters: payload.chapters,
        };
        append_transcript_html_with_links(&mut body, &transcript, |secs| {
            if page > 1 {
                Some(format!(
                    "https://www.bilibili.com/video/{bvid}?p={page}&t={secs}"
                ))
            } else {
                Some(format!("https://www.bilibili.com/video/{bvid}?t={secs}"))
            }
        });
    }

    let mut metadata = Map::new();
    metadata.insert("video_id".into(), payload.bvid.into());
    if let Some(lang) = payload.language {
        metadata.insert("language".into(), lang.into());
    }

    Some(Article {
        reader: "bilibili",
        title: payload.title,
        byline: Vec::new(),
        author: payload.author,
        published,
        site: Some("Bilibili".into()),
        body,
        metadata,
        ..Article::default()
    })
}

fn read_opus(document: &Html) -> Option<Article> {
    let root = document.root_element();
    let content = first(root, ".opus-module-content")?;
    let body = clean_children(content, Dialect::Bilibili);
    if !substantial(&body) {
        return None;
    }
    let title = text_at(root, ".opus-module-title__text")
        .or_else(|| text_at(root, ".opus-module-title"))?;
    let author = text_at(root, ".opus-module-author__name");
    let published = first(root, ".opus-module-author__pub__text")
        .map(text_of)
        .and_then(|text| iso_from_text(&text));
    let mut byline = vec![author.clone().unwrap_or_default()];
    byline.push(published.as_deref().map(show_time).unwrap_or_default());
    Some(Article {
        reader: "bilibili",
        title,
        byline,
        author,
        published,
        site: Some("哔哩哔哩".into()),
        body,
        ..Article::default()
    })
}

pub(super) fn read(document: &Html, address: Option<&Url>) -> Option<Article> {
    read_opus(document).or_else(|| read_video(document, address))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::html::extract_html;

    const OPUS: &str = r#"<html><head><title>Riddle - bilibili</title></head><body>
        <div class="bili-header"><a href="/">首页</a><a href="/anime/">番剧</a></div>
        <div class="opus-detail"><div class="opus-toc"><div class="opus-toc__list">TOC chrome</div></div>
        <div class="bili-opus-view">
          <div class="opus-module-top"><div class="opus-module-top__album">album chrome</div></div>
          <div class="opus-module-title"><div class="opus-module-title__inner"><span class="opus-module-title__text">The Opus</span></div></div>
          <div class="opus-module-author"><div class="opus-module-author__name">Writer</div>
            <div class="opus-module-author__pub"><div class="opus-module-author__pub__text">2018年01月29日 09:38</div></div></div>
          <div class="opus-module-content opus-paragraph-children">
            <p><span>First paragraph of the opus.</span></p>
            <div class="opus-para-pic center"><div class="opus-pic-view"><div class="bili-dyn-pic"><div class="bili-dyn-pic__img"><div class="b-img"><picture class="b-img__inner">
              <source type="image/avif" srcset="//i0.hdslb.com/bfs/article/abc.png@516w_494h.avif">
              <img src="//i0.hdslb.com/bfs/article/abc.png@516w_494h.webp" loading="lazy"></picture></div></div></div></div></div>
            <h1><strong>CAST</strong></h1><ul><li><p>Actor one</p></li></ul>
          </div>
          <div class="opus-module-extend">tag chrome</div><div class="opus-module-bottom">share chrome</div>
        </div></div>
        <div class="bili-tabs opus-tabs">Comment chrome</div></body></html>"#;

    #[test]
    fn an_opus_is_read_without_the_page_around_it() {
        let document = extract_html(
            OPUS,
            Some("https://www.bilibili.com/opus/78819216888318323"),
        )
        .unwrap();
        let markdown = &document.markdown;
        assert!(markdown.starts_with("# The Opus"), "{markdown}");
        assert!(markdown.contains("Writer · 2018-01-29 09:38"), "{markdown}");
        assert!(
            markdown.contains("First paragraph of the opus."),
            "{markdown}"
        );
        assert!(
            markdown.contains("(https://i0.hdslb.com/bfs/article/abc.png)"),
            "{markdown}"
        );
        assert!(
            markdown.contains("# **CAST**") && markdown.contains("* Actor one"),
            "{markdown}"
        );
        for chrome in [
            "TOC chrome",
            "album chrome",
            "tag chrome",
            "share chrome",
            "Comment chrome",
            "番剧",
        ] {
            assert!(!markdown.contains(chrome), "{chrome}: {markdown}");
        }
        assert_eq!(document.metadata["author"], "Writer");
        assert_eq!(document.metadata["published"], "2018-01-29T09:38:00+08:00");
        let other = extract_html(OPUS, Some("https://example.test/opus/1")).unwrap();
        assert!(
            other.markdown.contains("Comment chrome") || other.markdown.contains("TOC chrome"),
            "{}",
            other.markdown
        );
    }

    #[test]
    fn a_page_that_scripts_have_not_rendered_is_left_to_the_generic_reader() {
        let shell = r#"<html><head><title>哔哩哔哩专栏</title></head><body><div id="app"><p>首页 番剧 直播 游戏中心 会员购 漫画 赛事 下载客户端 登录 大会员 消息 动态 收藏 历史 创作中心 投稿</p></div></body></html>"#;
        let document = extract_html(shell, Some("https://www.bilibili.com/read/cv1/")).unwrap();
        assert!(document.markdown.contains("首页"), "{}", document.markdown);
        assert!(!document.metadata.contains_key("published"));
    }

    #[test]
    fn a_video_page_renders_metadata_description_chapters_and_clickable_timestamps() {
        let payload = BilibiliVideoPayload {
            bvid: "BV1xx411c7mD".into(),
            page: 1,
            title: "Rust 异步原理".into(),
            author: Some("技术UP".into()),
            description: Some("0:00 概述\n1:05 Future 状态机".into()),
            pubdate: Some(1_700_000_000),
            part: Some("上篇".into()),
            language: Some("zh-CN".into()),
            segments: vec![
                RawSegment {
                    start: 2.0,
                    text: "大家好，今天聊聊 Rust 异步。".into(),
                },
                RawSegment {
                    start: 68.0,
                    text: "编译器会把 async 函数展开为状态机。".into(),
                },
            ],
            chapters: Vec::new(),
        };
        let json = serde_json::to_string(&payload).unwrap();
        let page = format!(
            r#"<html><head><title>Rust 异步原理_哔哩哔哩</title></head><body>
            <script type="application/json" id="{VIDEO_SCRIPT_ID}">{json}</script>
            </body></html>"#
        );
        let doc = extract_html(&page, Some("https://www.bilibili.com/video/BV1xx411c7mD")).unwrap();
        let md = &doc.markdown;
        assert!(md.starts_with("# Rust 异步原理"), "{md}");
        assert!(md.contains("技术UP"), "{md}");
        assert!(md.contains("## Transcript"), "{md}");
        assert!(md.contains("### 概述"), "{md}");
        assert!(md.contains("### Future 状态机"), "{md}");
        assert!(
            md.contains("**[0:02](https://www.bilibili.com/video/BV1xx411c7mD?t=2)** · 大家好，今天聊聊 Rust 异步。"),
            "{md}"
        );
        assert!(
            md.contains("**[1:08](https://www.bilibili.com/video/BV1xx411c7mD?t=68)** · 编译器会把 async 函数展开为状态机。"),
            "{md}"
        );
        assert_eq!(doc.metadata["video_id"], "BV1xx411c7mD");
    }

    #[test]
    fn inline_description_falls_back_to_rich_segments_only_for_placeholders() {
        let url = Url::parse("https://www.bilibili.com/video/BV1xx411c7mD").unwrap();
        for (desc, expected) in [
            ("", "Thanks @Ada!"),
            (" - ", "Thanks @Ada!"),
            ("Original", "Original"),
        ] {
            let state = serde_json::json!({"videoData": {"title": "Demo", "desc": desc,
                "desc_v2": [{"type":1,"raw_text":"Thanks "},{"type":2,"raw_text":"Ada"},{"type":1,"raw_text":"!"}]
            }});
            let html = Html::parse_document(&format!(
                "<script>window.__INITIAL_STATE__={state};</script>"
            ));
            let video = inline_initial_state_video(&html, Some(&url)).unwrap();
            assert_eq!(video.description.as_deref(), Some(expected));
        }
        let html = Html::parse_document(
            r#"<script>window.__INITIAL_STATE__={"videoData":{
            "title":"Demo","desc":"-","desc_v2":[{"raw_text":"-"}]}};</script>"#,
        );
        assert!(
            inline_initial_state_video(&html, Some(&url))
                .unwrap()
                .description
                .is_none()
        );
    }

    #[test]
    fn picks_manual_zh_cn_subtitle_over_ai_tracks() {
        let tracks = vec![
            SubtitleTrack {
                lan: "ai-zh".into(),
                lan_doc: Some("中文（自动生成）".into()),
                subtitle_url: "//i0.hdslb.com/ai.json".into(),
                id: Some(1),
                is_ai: true,
            },
            SubtitleTrack {
                lan: "en-US".into(),
                lan_doc: Some("English".into()),
                subtitle_url: "//i0.hdslb.com/en.json".into(),
                id: Some(2),
                is_ai: false,
            },
            SubtitleTrack {
                lan: "zh-CN".into(),
                lan_doc: Some("中文（简体）".into()),
                subtitle_url: "//i0.hdslb.com/zh.json".into(),
                id: Some(3),
                is_ai: false,
            },
        ];
        assert_eq!(pick_subtitle_track(&tracks).unwrap().lan, "zh-CN");

        // Ensure `Français` / `Thai` manual subtitles are not misclassified as AI.
        let parsed = parse_subtitle_tracks(&serde_json::json!({
            "data": {
                "subtitle": {
                    "subtitles": [
                        {"lan": "fr", "lan_doc": "Français", "subtitle_url": "//i0.hdslb.com/fr.json"},
                        {"lan": "ai-zh", "lan_doc": "中文", "subtitle_url": "//i0.hdslb.com/ai.json"}
                    ]
                }
            }
        }));
        assert!(!parsed[0].is_ai, "French track must stay manual");
        assert!(parsed[1].is_ai, "ai-zh track must be flagged AI");
    }
}
