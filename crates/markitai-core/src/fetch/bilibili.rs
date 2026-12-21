//! Same-origin Bilibili video metadata & subtitle enrichment.
//!
//! Modeled on Obsidian's MIT-licensed Defuddle Bilibili extractor: queries
//! `api.bilibili.com/x/web-interface/view` and `/x/player/wbi/v2` (falling
//! back to `/x/player/v2`) to obtain video metadata and subtitle JSON from
//! `*.hdslb.com` / `*.bilibili.com`. Bounded in time and size, SSRF-guarded,
//! and fails open so pages without public subtitles still convert cleanly.

use crate::formats::bilibili as bili;
use serde_json::Value;
use url::Url;

const BILIBILI_API_ORIGIN: &str = "https://api.bilibili.com";
const TIMEOUT_SECS: u64 = 6;
const MAX_RESPONSE_BYTES: u64 = 4 << 20;

fn default_origin() -> Option<&'static str> {
    if cfg!(test) {
        None
    } else {
        Some(BILIBILI_API_ORIGIN)
    }
}

pub(super) fn video_script(url: &Url) -> Option<String> {
    let origin = default_origin()?;
    video_script_from(origin, url)
}

fn allowed_subtitle_url(sub_url: &Url, allowed_origin: &str) -> bool {
    if let Ok(origin_url) = Url::parse(allowed_origin)
        && sub_url.scheme() == origin_url.scheme()
        && sub_url.host_str() == origin_url.host_str()
        && sub_url.port_or_known_default() == origin_url.port_or_known_default()
    {
        return true;
    }
    if sub_url.scheme() != "https" {
        return false;
    }
    let Some(host) = sub_url.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "hdslb.com"
        || host.ends_with(".hdslb.com")
        || host == "bilibili.com"
        || host.ends_with(".bilibili.com")
}

fn fetch_json(client: &reqwest::blocking::Client, url: &str) -> Option<Value> {
    let resp = client
        .get(url)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn video_script_from(origin: &str, url: &Url) -> Option<String> {
    let (bvid, page) = bili::bvid_from_url(url)?;
    let client = super::client(TIMEOUT_SECS).ok()?;
    let base = origin.trim_end_matches('/');

    let view_json = fetch_json(&client, &format!("{base}/x/web-interface/view?bvid={bvid}"))?;
    if view_json.get("code").and_then(Value::as_i64) != Some(0) {
        return None;
    }
    let data = view_json.get("data")?;
    let title = data
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_owned();
    let author = data
        .pointer("/owner/name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let description = data
        .get("desc")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let pubdate = data.get("pubdate").and_then(Value::as_i64);
    let aid = data.get("aid").and_then(Value::as_u64);
    let page_info = data
        .get("pages")
        .and_then(Value::as_array)
        .and_then(|pages| {
            pages
                .get(page.saturating_sub(1) as usize)
                .or_else(|| pages.first())
        });
    let cid = page_info.and_then(|p| p.get("cid")).and_then(Value::as_u64);
    let part = page_info
        .and_then(|p| p.get("part"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut language = None;
    let mut segments = Vec::new();
    if let (Some(aid), Some(cid)) = (aid, cid) {
        let player_urls = [
            format!("{base}/x/player/wbi/v2?bvid={bvid}&aid={aid}&cid={cid}"),
            format!("{base}/x/player/v2?bvid={bvid}&cid={cid}"),
            format!("{base}/x/player/v2?aid={aid}&cid={cid}"),
        ];
        let mut tracks = Vec::new();
        for player_url in &player_urls {
            if let Some(pjson) = fetch_json(&client, player_url)
                && pjson.get("code").and_then(Value::as_i64) == Some(0)
            {
                tracks = bili::parse_subtitle_tracks(&pjson);
                if !tracks.is_empty() {
                    break;
                }
            }
        }
        if let Some(picked) = bili::pick_subtitle_track(&tracks) {
            let normalized = if picked.subtitle_url.starts_with("//") {
                format!("https:{}", picked.subtitle_url)
            } else {
                picked.subtitle_url.clone()
            };
            if let Ok(sub_url) = Url::parse(&normalized)
                && allowed_subtitle_url(&sub_url, origin)
                && let Some(sub_json) = fetch_json(&client, sub_url.as_str())
            {
                let parsed = bili::parse_subtitle_json(&sub_json);
                if !parsed.is_empty() {
                    language = Some(picked.lan);
                    segments = parsed;
                }
            }
        }
    }

    let payload = bili::BilibiliVideoPayload {
        bvid,
        page,
        title,
        author,
        description,
        pubdate,
        part,
        language,
        segments,
        chapters: Vec::new(),
    };
    let json = serde_json::to_string(&payload).ok()?;
    let safe_json = json.replace("</", "<\\/");
    Some(format!(
        "<script type=\"application/json\" id=\"{}\">{safe_json}</script>",
        bili::VIDEO_SCRIPT_ID
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn enriches_bilibili_video_and_subtitles_from_mock_api() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");
        let origin_clone = origin.clone();

        let handle = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let line = req.lines().next().unwrap_or("");
                let body = if line.contains("/x/web-interface/view") {
                    json!({
                        "code": 0,
                        "data": {
                            "bvid": "BV1xx411c7mD",
                            "aid": 12345,
                            "title": "Rust 深入理解",
                            "desc": "视频简介",
                            "pubdate": 1700000000,
                            "owner": {"name": "技术频道"},
                            "pages": [{"cid": 67890, "page": 1, "part": "第一讲"}]
                        }
                    })
                    .to_string()
                } else if line.contains("/x/player/") {
                    json!({
                        "code": 0,
                        "data": {
                            "subtitle": {
                                "subtitles": [{
                                    "lan": "zh-CN",
                                    "lan_doc": "中文（简体）",
                                    "subtitle_url": format!("{origin_clone}/sub.json"),
                                    "id": 1,
                                    "is_ai_subtitle": false
                                }]
                            }
                        }
                    })
                    .to_string()
                } else {
                    json!({
                        "body": [
                            {"from": 1.0, "to": 4.0, "content": "欢迎来到本期视频。"},
                            {"from": 5.0, "to": 9.0, "content": "今天介绍所有权模型。"}
                        ]
                    })
                    .to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let url = Url::parse("https://www.bilibili.com/video/BV1xx411c7mD").unwrap();
        let script = video_script_from(&origin, &url).expect("bilibili script");
        let html = format!("<html><body><div id=\"app\">placeholder</div>{script}</body></html>");
        let doc = crate::formats::extract_html(&html, Some(url.as_str())).unwrap();
        assert!(
            doc.markdown.starts_with("# Rust 深入理解"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("## Transcript"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains(
                "**[0:01](https://www.bilibili.com/video/BV1xx411c7mD?t=1)** · 欢迎来到本期视频。"
            ),
            "{}",
            doc.markdown
        );
        let _ = handle.join();
    }

    #[test]
    fn rejects_untrusted_subtitle_host() {
        assert!(!allowed_subtitle_url(
            &Url::parse("https://evil.example/sub.json").unwrap(),
            BILIBILI_API_ORIGIN
        ));
        assert!(allowed_subtitle_url(
            &Url::parse("https://aisubtitle.hdslb.com/bfs/subtitle/1.json").unwrap(),
            BILIBILI_API_ORIGIN
        ));
    }
}
