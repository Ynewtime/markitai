//! Same-origin YouTube caption & chapter enrichment for fetched watch pages.
//!
//! Modeled on Obsidian's MIT-licensed Defuddle YouTube extractor: queries
//! YouTube's InnerTube `/youtubei/v1/player` (iOS -> Android -> Web -> inline
//! `ytInitialPlayerResponse`) to obtain fresh caption track URLs, downloads
//! the selected TimedText XML track, and optionally fetches video chapters
//! from `/youtubei/v1/next` (when not already inline in `ytInitialData`).
//! All requests are bounded in time and size, restricted to YouTube hosts,
//! and fail open so a page without captions still converts cleanly.

use crate::formats::youtube as yt;
use serde_json::{Value, json};
use url::Url;

const YOUTUBE_ORIGIN: &str = "https://www.youtube.com";
const TIMEOUT_SECS: u64 = 6;
const MAX_RESPONSE_BYTES: u64 = 4 << 20;

const ANDROID_UA: &str = "com.google.android.youtube/20.10.38 (Linux; U; Android 14)";

/// Default YouTube API origin; disabled in unit tests so tests never touch the
/// live network (unit tests pass a loopback origin via `transcript_script_from`).
fn default_origin() -> Option<&'static str> {
    if cfg!(test) {
        None
    } else {
        Some(YOUTUBE_ORIGIN)
    }
}

/// Fetch YouTube captions and chapters for `url` and return an injectable
/// `<script id="markitai-youtube-transcript">` element, or `None` when the URL
/// is not a YouTube video, the HTML already carries a rendered DOM transcript,
/// or no captions are available.
pub(super) fn transcript_script(url: &Url, html: &str) -> Option<String> {
    let origin = default_origin()?;
    transcript_script_from(origin, url, html)
}

fn allowed_caption_url(track_url: &Url, allowed_origin: &str) -> bool {
    if !track_url.username().is_empty() || track_url.password().is_some() {
        return false;
    }
    if let Ok(origin_url) = Url::parse(allowed_origin)
        && track_url.scheme() == origin_url.scheme()
        && track_url.host_str() == origin_url.host_str()
        && track_url.port_or_known_default() == origin_url.port_or_known_default()
    {
        return true;
    }
    if track_url.scheme() != "https" || track_url.port().is_some() {
        return false;
    }
    let Some(host) = track_url.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "youtube.com"
        || host.ends_with(".youtube.com")
        || host == "youtu.be"
        || host.ends_with(".googlevideo.com")
}

fn fetch_player_data(
    client: &reqwest::blocking::Client,
    origin: &str,
    video_id: &str,
    html: &str,
) -> Option<(Value, Option<&'static str>)> {
    let endpoint = format!(
        "{}/youtubei/v1/player?prettyPrint=false",
        origin.trim_end_matches('/')
    );
    let contexts: [(&str, &str, Option<&'static str>); 3] = [
        ("IOS", "20.10.3", None),
        ("ANDROID", "20.10.38", Some(ANDROID_UA)),
        ("WEB", "2.20240101.00.00", None),
    ];

    for (client_name, client_version, user_agent) in contexts {
        let body = json!({
            "context": {
                "client": {
                    "clientName": client_name,
                    "clientVersion": client_version,
                }
            },
            "videoId": video_id,
        });
        let mut req = client.post(&endpoint).json(&body);
        if let Some(ua) = user_agent {
            req = req.header(reqwest::header::USER_AGENT, ua);
        }
        let Ok(resp) = req.send() else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(bytes) = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES) else {
            continue;
        };
        let Ok(data) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        if yt::pick_caption_track(&data, None).is_some() {
            return Some((data, user_agent));
        }
    }

    // Fallback to inline `ytInitialPlayerResponse` already present in the HTML.
    let inline = yt::extract_inline_json_from_html(html, "ytInitialPlayerResponse")?;
    yt::pick_caption_track(&inline, None).map(|_| (inline, None))
}

fn fetch_chapters(
    client: &reqwest::blocking::Client,
    origin: &str,
    video_id: &str,
    html: &str,
) -> Vec<yt::Chapter> {
    if let Some(inline) = yt::extract_inline_json_from_html(html, "ytInitialData") {
        let chapters = yt::extract_chapters_from_next(&inline);
        if !chapters.is_empty() {
            return chapters;
        }
    }
    let endpoint = format!(
        "{}/youtubei/v1/next?prettyPrint=false",
        origin.trim_end_matches('/')
    );
    let body = json!({
        "context": {
            "client": {
                "clientName": "WEB",
                "clientVersion": "2.20240101.00.00",
            }
        },
        "videoId": video_id,
    });
    let Ok(resp) = client.post(&endpoint).json(&body).send() else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(bytes) = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES) else {
        return Vec::new();
    };
    let Ok(data) = serde_json::from_slice::<Value>(&bytes) else {
        return Vec::new();
    };
    yt::extract_chapters_from_next(&data)
}

fn transcript_script_from(origin: &str, url: &Url, html: &str) -> Option<String> {
    let video_id = yt::video_id_from_url(url)?;
    if yt::has_dom_transcript(html) {
        return None;
    }
    let origin_owned = origin.to_owned();
    let client = super::enrichment_client(TIMEOUT_SECS, move |hop| {
        allowed_caption_url(hop, &origin_owned)
    })
    .ok()?;
    let (player_data, user_agent) = fetch_player_data(&client, origin, &video_id, html)?;
    let track = yt::pick_caption_track(&player_data, None)?;
    let track_url = Url::parse(&track.base_url).ok()?;
    if !allowed_caption_url(&track_url, origin) {
        return None;
    }

    let mut req = client.get(track_url);
    if let Some(ua) = user_agent {
        req = req.header(reqwest::header::USER_AGENT, ua);
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES).ok()?;
    let xml = String::from_utf8_lossy(&bytes);
    let segments = yt::parse_transcript_xml(&xml);
    if segments.is_empty() {
        return None;
    }

    let chapters = fetch_chapters(&client, origin, &video_id, html);
    let payload = yt::TranscriptPayload {
        language: (!track.language_code.is_empty()).then_some(track.language_code),
        segments,
        chapters,
    };
    let json = serde_json::to_string(&payload).ok()?;
    // Escape `<` so the embedded JSON cannot trigger `</script>` or HTML5 `<!-- <script` states.
    let safe_json = json.replace('<', "\\u003c");
    Some(format!(
        "<script type=\"application/json\" id=\"{}\">{safe_json}</script>",
        yt::TRANSCRIPT_SCRIPT_ID
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn spawn_mock_youtube() -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");
        let origin_clone = origin.clone();

        let handle = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let (status, content_type, body) = if first_line.contains("/youtubei/v1/player") {
                    let body = json!({
                        "captions": {
                            "playerCaptionsTracklistRenderer": {
                                "audioTracks": [
                                    {"captionTrackIndices": [0, 1], "audioTrackId": "fr.10"},
                                    {"captionTrackIndices": [0, 1], "audioTrackId": "en-US.4"}
                                ],
                                "captionTracks": [
                                    {
                                        "baseUrl": format!("{origin_clone}/api/timedtext?lang=fr"),
                                        "languageCode": "fr",
                                        "kind": "asr"
                                    },
                                    {
                                        "baseUrl": format!("{origin_clone}/api/timedtext?lang=en"),
                                        "languageCode": "en",
                                        "kind": "asr"
                                    }
                                ]
                            }
                        }
                    })
                    .to_string();
                    ("200 OK", "application/json", body)
                } else if first_line.contains("/api/timedtext?lang=en") {
                    (
                        "200 OK",
                        "application/xml",
                        r#"<?xml version="1.0" encoding="utf-8"?><transcript><text start="2.0" dur="3.0">Hello from InnerTube.</text></transcript>"#.to_owned(),
                    )
                } else if first_line.contains("/youtubei/v1/next") {
                    let body = json!({
                        "playerOverlays": {
                            "playerOverlayRenderer": {
                                "decoratedPlayerBarRenderer": {
                                    "decoratedPlayerBarRenderer": {
                                        "playerBar": {
                                            "multiMarkersPlayerBarRenderer": {
                                                "markersMap": [{
                                                    "value": {
                                                        "chapters": [{
                                                            "chapterRenderer": {
                                                                "title": {"simpleText": "Overview"},
                                                                "timeRangeStartMillis": 0
                                                            }
                                                        }]
                                                    }
                                                }]
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    })
                    .to_string();
                    ("200 OK", "application/json", body)
                } else {
                    ("404 Not Found", "text/plain", "not found".to_owned())
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        (origin, handle)
    }

    #[test]
    fn enriches_youtube_watch_page_from_innertube_and_renders_transcript() {
        let (origin, handle) = spawn_mock_youtube();
        let url = Url::parse("https://www.youtube.com/watch?v=pDpmOVHI0ls").unwrap();
        let html = r#"<html><head><title>Bun v1.5</title></head><body>
            <script>var ytInitialPlayerResponse = {"videoDetails":{"videoId":"pDpmOVHI0ls","title":"Bun v1.5","author":"Bun","shortDescription":"Fast toolkit."}};</script>
        </body></html>"#;

        let script = transcript_script_from(&origin, &url, html).expect("transcript script");
        let combined = format!("{html}{script}");
        let doc = crate::formats::extract_html(&combined, Some(url.as_str())).unwrap();
        assert!(doc.markdown.contains("## Transcript"), "{}", doc.markdown);
        assert!(doc.markdown.contains("### Overview"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains(
                "**[0:02](https://www.youtube.com/watch?v=pDpmOVHI0ls&t=2s)** · Hello from InnerTube."
            ),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["language"], "en");
        let _ = handle.join();
    }

    #[test]
    fn rejects_caption_track_on_untrusted_host() {
        assert!(!allowed_caption_url(
            &Url::parse("https://evil.example/caption.xml").unwrap(),
            YOUTUBE_ORIGIN
        ));
        assert!(!allowed_caption_url(
            &Url::parse("http://www.youtube.com/api/timedtext").unwrap(),
            YOUTUBE_ORIGIN
        ));
        assert!(allowed_caption_url(
            &Url::parse("https://www.youtube.com/api/timedtext?v=abc").unwrap(),
            YOUTUBE_ORIGIN
        ));
    }
}
