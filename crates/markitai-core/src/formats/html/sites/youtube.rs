//! YouTube watch pages (`youtube.com/watch?v=<id>`, `youtu.be/<id>`, `youtube.com/shorts/<id>`).
//!
//! A page a browser rendered (the local browser's result, or a page saved from
//! a browser) carries the video's title, channel, description, counts, optional
//! opened transcript panel, and loaded comments in its `ytd-*` elements; the
//! guide, the masthead and the like, dislike, share and save buttons beside
//! them are not part of it.
//! A page as the server sends it carries `ytInitialPlayerResponse` (and
//! `ytInitialData`) in its inline scripts. When the fetch layer enriches the
//! page with a fetched caption track (modeled on Obsidian's MIT-licensed
//! Defuddle YouTube extractor), it embeds a `<script id="markitai-youtube-transcript">`
//! JSON payload that this module formats into chapters, grouped paragraphs, and
//! clickable video timestamp links.

use super::{Article, escaped, first, text_at, text_of};
use scraper::{ElementRef, Html};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

/// The player/initial JSON is read from at most this many bytes of its script.
const MAX_SCRIPT: usize = 4 * 1024 * 1024;
/// At most this many loaded comments are kept.
const MAX_COMMENTS: usize = 200;
/// Script element id carrying fetched transcript data from the fetch layer.
pub(crate) const TRANSCRIPT_SCRIPT_ID: &str = "markitai-youtube-transcript";

// Transcript grouping thresholds (adapted from Defuddle's YouTube extractor).
const TRANSCRIPT_GROUP_GAP_SECONDS: f64 = 20.0;
const TRANSCRIPT_MAX_GROUP_SECONDS: f64 = 30.0;
const TURN_MERGE_MAX_WORDS: usize = 80;
const TURN_MERGE_MAX_SPAN_SECONDS: f64 = 45.0;
const SHORT_UTTERANCE_MAX_WORDS: usize = 3;
const FIRST_GROUP_MERGE_MIN_WORDS: usize = 8;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct RawSegment {
    pub start: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Chapter {
    pub title: String,
    pub start: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TranscriptPayload {
    pub language: Option<String>,
    pub segments: Vec<RawSegment>,
    pub chapters: Vec<Chapter>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CaptionTrack {
    pub base_url: String,
    pub language_code: String,
    pub is_asr: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct GroupedSegment {
    start: f64,
    text: String,
    speaker_change: bool,
    speaker: Option<u8>,
}

/// Extract a validated YouTube video ID from a watch, shorts, live, embed, or youtu.be URL.
pub(crate) fn video_id_from_url(url: &Url) -> Option<String> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    let is_youtu_be = host == "youtu.be";
    let is_youtube = host == "youtube.com" || host.ends_with(".youtube.com");
    if !is_youtu_be && !is_youtube {
        return None;
    }
    let raw = if is_youtu_be {
        url.path_segments()?.next()?.to_owned()
    } else {
        let segments: Vec<&str> = url
            .path_segments()
            .map(|iter| iter.filter(|s| !s.is_empty()).collect())
            .unwrap_or_default();
        match segments.as_slice() {
            ["watch", ..] => url
                .query_pairs()
                .find_map(|(k, v)| (k == "v").then(|| v.into_owned()))?,
            ["shorts" | "live" | "embed", id, ..] => (*id).to_owned(),
            _ => return None,
        }
    };
    is_valid_video_id(&raw).then_some(raw)
}

fn is_valid_video_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 32
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Quick check whether the HTML already contains a rendered DOM transcript panel.
pub(crate) fn has_dom_transcript(html: &str) -> bool {
    html.contains("ytd-transcript-segment-renderer")
        || html.contains("transcript-segment-view-model")
}

/// Parse a top-level JS assignment (`var ytInitialPlayerResponse = {...}`) from raw HTML.
pub(crate) fn extract_inline_json_from_html(html: &str, var_name: &str) -> Option<Value> {
    let mut offset = 0;
    while let Some(pos) = html[offset..].find(var_name) {
        let abs = offset + pos;
        let rest = &html[abs + var_name.len()..];
        let trimmed = rest.trim_start();
        if let Some(after_eq) = trimmed.strip_prefix('=') {
            let after_ws = after_eq.trim_start();
            if after_ws.starts_with('{') {
                let mut end = after_ws.len().min(MAX_SCRIPT);
                while !after_ws.is_char_boundary(end) {
                    end -= 1;
                }
                if let Some(Ok(val)) = serde_json::Deserializer::from_str(&after_ws[..end])
                    .into_iter::<Value>()
                    .next()
                {
                    return Some(val);
                }
            }
        }
        offset = abs + var_name.len();
    }
    None
}

/// Normalize a BCP-47 language code to lowercase hyphen-separated form.
fn normalize_lang(code: &str) -> String {
    code.trim().replace('_', "-").to_ascii_lowercase()
}

fn lang_base(code: &str) -> &str {
    code.split('-').next().unwrap_or(code)
}

/// Pick the best caption track from YouTube player JSON (porting Defuddle's
/// language, audio-track, original-spoken-language, and manual-over-ASR rules).
pub(crate) fn pick_caption_track(
    player_data: &Value,
    preferred_lang: Option<&str>,
) -> Option<CaptionTrack> {
    let renderer = player_data.pointer("/captions/playerCaptionsTracklistRenderer")?;
    let raw_tracks = renderer.get("captionTracks")?.as_array()?;
    let tracks: Vec<CaptionTrack> = raw_tracks
        .iter()
        .filter_map(|item| {
            let base_url = item.get("baseUrl")?.as_str()?.trim();
            if base_url.is_empty() {
                return None;
            }
            let language_code = item
                .get("languageCode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let is_asr = item.get("kind").and_then(Value::as_str) == Some("asr");
            Some(CaptionTrack {
                base_url: base_url.to_owned(),
                language_code,
                is_asr,
            })
        })
        .collect();
    if tracks.is_empty() {
        return None;
    }

    let find_preferred = |pool: &[CaptionTrack], target: &str| -> Option<CaptionTrack> {
        let norm = normalize_lang(target);
        if norm.is_empty() {
            return None;
        }
        let base = lang_base(&norm).to_owned();
        let pick_matching = |pred: &dyn Fn(&str) -> bool| -> Option<CaptionTrack> {
            let mut first_match: Option<&CaptionTrack> = None;
            for t in pool {
                let code = normalize_lang(&t.language_code);
                if pred(&code) {
                    if !t.is_asr {
                        return Some(t.clone());
                    }
                    if first_match.is_none() {
                        first_match = Some(t);
                    }
                }
            }
            first_match.cloned()
        };
        pick_matching(&|code| code == norm)
            .or_else(|| pick_matching(&|code| code == base))
            .or_else(|| pick_matching(&|code| lang_base(code) == base))
    };

    // 1. Explicit preferred language.
    if let Some(pref) = preferred_lang
        && let Some(found) = find_preferred(&tracks, pref)
    {
        return Some(found);
    }

    // 2. Default caption track from default audio track or renderer.
    let audio_tracks = renderer
        .get("audioTracks")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let default_audio = renderer
        .get("defaultAudioTrackIndex")
        .and_then(Value::as_u64)
        .and_then(|idx| audio_tracks.get(idx as usize))
        .or_else(|| {
            // Auto-dubbed videos mark the original spoken audio track with `.4`
            // (vs `.10` for dubbed tracks) or `audioIsDefault: true`.
            audio_tracks.iter().find(|track| {
                track
                    .get("audioIsDefault")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || track
                        .get("audioTrackId")
                        .and_then(Value::as_str)
                        .is_some_and(|id| id.ends_with(".4"))
            })
        })
        .or_else(|| (audio_tracks.len() == 1).then(|| &audio_tracks[0]));

    let explicit_audio = default_audio.or_else(|| audio_tracks.first());
    if let Some(idx) = explicit_audio
        .and_then(|a| a.get("defaultCaptionTrackIndex"))
        .and_then(Value::as_u64)
        .or_else(|| {
            renderer
                .get("defaultCaptionTrackIndex")
                .and_then(Value::as_u64)
        })
        && let Some(track) = tracks.get(idx as usize)
    {
        return Some(track.clone());
    }

    // Match the default/original audio track's language (preferring manual over ASR).
    if let Some(audio_lang) = default_audio
        .and_then(|a| a.get("audioTrackId"))
        .and_then(Value::as_str)
        .and_then(|id| id.split('.').next())
        && let Some(found) = find_preferred(&tracks, audio_lang)
    {
        return Some(found);
    }

    // 3. Infer original language from ASR track (preferring manual in same family).
    let associated_indices: Vec<usize> = default_audio
        .and_then(|a| a.get("captionTrackIndices"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .map(|i| i as usize)
                .filter(|&i| i < tracks.len())
                .collect()
        })
        .unwrap_or_default();
    let asr_track = associated_indices
        .iter()
        .map(|&i| &tracks[i])
        .find(|t| t.is_asr)
        .or_else(|| tracks.iter().find(|t| t.is_asr));
    if let Some(asr) = asr_track {
        if let Some(found) = find_preferred(&tracks, &asr.language_code) {
            return Some(found);
        }
        return Some(asr.clone());
    }

    // 4. English fallback, preferring non-ASR.
    if let Some(en) = find_preferred(&tracks, "en") {
        return Some(en);
    }

    // 5. First non-ASR, else first track.
    tracks
        .iter()
        .find(|t| !t.is_asr)
        .cloned()
        .or_else(|| tracks.into_iter().next())
}

/// Decode XML/HTML entities including decimal, hex, and double-encoded TimedText entities.
fn decode_xml_entities(input: &str) -> String {
    fn decode_once(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'&'
                && let Some(semi_rel) = bytes[i + 1..].iter().take(13).position(|&b| b == b';')
            {
                let entity = &s[i + 1..i + 1 + semi_rel];
                let decoded = match entity {
                    "amp" => Some("&".to_owned()),
                    "lt" => Some("<".to_owned()),
                    "gt" => Some(">".to_owned()),
                    "quot" => Some("\"".to_owned()),
                    "apos" => Some("'".to_owned()),
                    "nbsp" => Some(" ".to_owned()),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string())
                    }
                    _ if entity.starts_with('#') => entity[1..]
                        .parse::<u32>()
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string()),
                    _ => None,
                };
                if let Some(rep) = decoded {
                    out.push_str(&rep);
                    i += semi_rel + 2;
                    continue;
                }
            }
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    let first = decode_once(input);
    // YouTube's simple `<text>` XML often double-encodes apostrophes/quotes (`&amp;#39;`).
    if first.contains('&') {
        decode_once(&first)
    } else {
        first
    }
}

fn strip_xml_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn read_xml_attr<'a>(open_tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=\"");
    let start = open_tag.find(&needle)? + needle.len();
    let end = open_tag[start..].find('"')?;
    Some(&open_tag[start..start + end])
}

/// Parse YouTube TimedText XML (`srv3` `<p t="ms"><s>...</s></p>` or simple `<text start="s">...</text>`).
pub(crate) fn parse_transcript_xml(xml: &str) -> Vec<RawSegment> {
    let mut segments = Vec::new();

    // Pass 1: srv3 `<p t="ms" ...>...</p>`
    let mut cursor = 0;
    while let Some(rel) = xml[cursor..].find("<p ") {
        let start_idx = cursor + rel;
        let Some(tag_end_rel) = xml[start_idx..].find('>') else {
            break;
        };
        let open_tag = &xml[start_idx..start_idx + tag_end_rel];
        let body_start = start_idx + tag_end_rel + 1;
        let Some(close_rel) = xml[body_start..].find("</p>") else {
            break;
        };
        let inner = &xml[body_start..body_start + close_rel];
        cursor = body_start + close_rel + 4;

        let Some(t_ms) = read_xml_attr(open_tag, "t").and_then(|v| v.parse::<f64>().ok()) else {
            continue;
        };
        // Collect `<s>...</s>` children if present, otherwise strip tags from inner.
        let mut text = String::new();
        let mut s_pos = 0;
        while let Some(s_rel) = inner[s_pos..].find("<s") {
            let s_abs = s_pos + s_rel;
            let after = inner.as_bytes().get(s_abs + 2).copied();
            if !matches!(after, Some(b'>' | b' ' | b'\t' | b'\n')) {
                s_pos = s_abs + 2;
                continue;
            }
            let Some(s_gt) = inner[s_abs..].find('>') else {
                break;
            };
            let content_start = s_abs + s_gt + 1;
            let Some(s_close) = inner[content_start..].find("</s>") else {
                break;
            };
            text.push_str(&inner[content_start..content_start + s_close]);
            s_pos = content_start + s_close + 4;
        }
        if text.is_empty() {
            text = strip_xml_tags(inner);
        }
        let cleaned = collapse_ws(&decode_xml_entities(&text));
        if !cleaned.is_empty() {
            segments.push(RawSegment {
                start: t_ms / 1000.0,
                text: cleaned,
            });
        }
    }

    // Pass 2: simple `<text start="s" ...>...</text>`
    if segments.is_empty() {
        let mut cursor = 0;
        while let Some(rel) = xml[cursor..].find("<text ") {
            let start_idx = cursor + rel;
            let Some(tag_end_rel) = xml[start_idx..].find('>') else {
                break;
            };
            let open_tag = &xml[start_idx..start_idx + tag_end_rel];
            let body_start = start_idx + tag_end_rel + 1;
            let Some(close_rel) = xml[body_start..].find("</text>") else {
                break;
            };
            let inner = &xml[body_start..body_start + close_rel];
            cursor = body_start + close_rel + 7;

            let Some(start_s) =
                read_xml_attr(open_tag, "start").and_then(|v| v.parse::<f64>().ok())
            else {
                continue;
            };
            let cleaned = collapse_ws(&decode_xml_entities(&strip_xml_tags(inner)));
            if !cleaned.is_empty() {
                segments.push(RawSegment {
                    start: start_s,
                    text: cleaned,
                });
            }
        }
    }

    segments
}

/// Extract chapters from YouTube `ytInitialData` or `/youtubei/v1/next` response JSON.
pub(crate) fn extract_chapters_from_next(data: &Value) -> Vec<Chapter> {
    let mut chapters = Vec::new();

    // 1. Player bar explicit chapters (`chapterRenderer`).
    if let Some(panels) = data
        .pointer(
            "/playerOverlays/playerOverlayRenderer/decoratedPlayerBarRenderer/\
             decoratedPlayerBarRenderer/playerBar/multiMarkersPlayerBarRenderer/markersMap",
        )
        .and_then(Value::as_array)
    {
        for panel in panels {
            let Some(markers) = panel.pointer("/value/chapters").and_then(Value::as_array) else {
                continue;
            };
            for marker in markers {
                let Some(ch) = marker.get("chapterRenderer") else {
                    continue;
                };
                let title = ch
                    .pointer("/title/simpleText")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                let start_ms = ch.get("timeRangeStartMillis").and_then(Value::as_f64);
                if !title.is_empty()
                    && let Some(ms) = start_ms
                {
                    chapters.push(Chapter {
                        title: title.to_owned(),
                        start: ms / 1000.0,
                    });
                }
            }
        }
    }
    if !chapters.is_empty() {
        return chapters;
    }

    // 2. Engagement panel key moments (`macroMarkersListItemRenderer`).
    if let Some(panels) = data.get("engagementPanels").and_then(Value::as_array) {
        for panel in panels {
            let Some(items) = panel
                .pointer(
                    "/engagementPanelSectionListRenderer/content/macroMarkersListRenderer/contents",
                )
                .and_then(Value::as_array)
            else {
                continue;
            };
            for item in items {
                let Some(renderer) = item.get("macroMarkersListItemRenderer") else {
                    continue;
                };
                let title = renderer
                    .pointer("/title/simpleText")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                let ts = renderer
                    .pointer("/timeDescription/simpleText")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if !title.is_empty()
                    && let Some(secs) = parse_timestamp(ts)
                {
                    chapters.push(Chapter {
                        title: title.to_owned(),
                        start: secs,
                    });
                }
            }
        }
    }
    chapters
}

/// Extract timestamped chapters written directly in a video's description (`0:00 Intro`).
pub(crate) fn extract_chapters_from_description(description: &str) -> Vec<Chapter> {
    let mut found = Vec::new();
    for line in description.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cleaned = trimmed.trim_start_matches(['[', '(', '-', '*', '•', ' ']);
        let mut parts = cleaned.splitn(2, |c: char| c.is_whitespace() || c == ']' || c == ')');
        let Some(token) = parts.next() else {
            continue;
        };
        let Some(start) = parse_timestamp(token) else {
            continue;
        };
        let rest = parts
            .next()
            .unwrap_or("")
            .trim_start_matches(|c: char| {
                c.is_whitespace() || matches!(c, ']' | ')' | '-' | '–' | '—' | ':' | '·' | '|')
            })
            .trim();
        if rest.is_empty() || rest.len() > 140 {
            continue;
        }
        if found
            .last()
            .is_some_and(|prev: &Chapter| start <= prev.start)
        {
            continue;
        }
        found.push(Chapter {
            title: rest.to_owned(),
            start,
        });
    }
    if found.len() >= 2 && found[0].start <= 60.0 {
        found
    } else {
        Vec::new()
    }
}

fn parse_timestamp(ts: &str) -> Option<f64> {
    let parts: Vec<&str> = ts.trim().split(':').collect();
    if !(parts.len() == 2 || parts.len() == 3) {
        return None;
    }
    let nums: Vec<u64> = parts
        .iter()
        .map(|p| {
            (!p.is_empty() && p.len() <= 2 && p.bytes().all(|b| b.is_ascii_digit()))
                .then(|| p.parse::<u64>().ok())
                .flatten()
        })
        .collect::<Option<Vec<_>>>()?;
    match nums.as_slice() {
        [m, s] if *s < 60 => Some((*m * 60 + *s) as f64),
        [h, m, s] if *m < 60 && *s < 60 => Some((*h * 3600 + *m * 60 + *s) as f64),
        _ => None,
    }
}

fn format_timestamp(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xAC00..=0xD7AF
            | 0x20000..=0x2FFFF
    )
}

fn count_words(text: &str) -> usize {
    let mut cjk = 0usize;
    let mut latin = 0usize;
    let mut in_word = false;
    for ch in text.chars() {
        if is_cjk(ch) {
            cjk += 1;
            in_word = false;
        } else if ch.is_whitespace() {
            in_word = false;
        } else if !in_word {
            latin += 1;
            in_word = true;
        }
    }
    cjk + latin
}

fn is_sentence_punct(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '。' | '！' | '？')
}

fn is_close_quote_or_paren(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | '\u{2019}' | '\u{201D}' | ')' | '」' | '』' | '）'
    )
}

fn ends_with_sentence(text: &str) -> bool {
    let trimmed = text.trim_end();
    let trimmed = trimmed.trim_end_matches(is_close_quote_or_paren);
    trimmed.chars().next_back().is_some_and(is_sentence_punct)
}

fn ends_with_question(text: &str) -> bool {
    let trimmed = text.trim_end().trim_end_matches(is_close_quote_or_paren);
    matches!(trimmed.chars().next_back(), Some('?' | '？'))
}

fn ends_with_comma(text: &str) -> bool {
    matches!(text.trim_end().chars().next_back(), Some(',' | '，'))
}

fn has_speaker_marker(text: &str) -> bool {
    text.starts_with(">>") || text.starts_with("- ")
}

fn strip_speaker_marker(text: &str) -> &str {
    if let Some(rest) = text.strip_prefix(">>") {
        rest.trim_start()
    } else if let Some(rest) = text.strip_prefix("- ") {
        rest.trim_start()
    } else {
        text
    }
}

/// Find the last mid-text sentence boundary (`". Next"` or `"。次"`), returning `(before, after)`.
fn split_mid_text_sentence(text: &str) -> Option<(String, String)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for i in (0..chars.len()).rev() {
        let (_, ch) = chars[i];
        if !is_sentence_punct(ch) {
            continue;
        }
        let mut end_idx = i + 1;
        while end_idx < chars.len() && is_close_quote_or_paren(chars[end_idx].1) {
            end_idx += 1;
        }
        if end_idx >= chars.len() {
            continue;
        }
        if matches!(ch, '。' | '！' | '？') {
            let mut next_idx = end_idx;
            while next_idx < chars.len() && chars[next_idx].1.is_whitespace() {
                next_idx += 1;
            }
            if next_idx < chars.len() && is_cjk(chars[next_idx].1) {
                let before = text[..chars[end_idx].0].trim().to_owned();
                let after = text[chars[next_idx].0..].trim().to_owned();
                if !before.is_empty() && !after.is_empty() {
                    return Some((before, after));
                }
            }
        } else {
            // Latin sentence boundary: punctuation (+ optional quotes) + whitespace + uppercase letter.
            let mut ws_end = end_idx;
            while ws_end < chars.len() && chars[ws_end].1.is_whitespace() {
                ws_end += 1;
            }
            if ws_end > end_idx && ws_end < chars.len() && chars[ws_end].1.is_ascii_uppercase() {
                let before = text[..chars[end_idx].0].trim().to_owned();
                let after = text[chars[ws_end].0..].trim().to_owned();
                if !before.is_empty() && !after.is_empty() {
                    return Some((before, after));
                }
            }
        }
    }
    None
}

fn find_natural_break(pending: &mut Vec<RawSegment>) -> Option<usize> {
    if pending.len() <= 1 {
        return None;
    }
    let min_start = pending[0].start + TRANSCRIPT_MAX_GROUP_SECONDS / 2.0;

    // Priority 1: last segment after `min_start` with a mid-text sentence boundary.
    for i in (0..pending.len()).rev() {
        if pending[i].start < min_start {
            break;
        }
        if let Some((before, after)) = split_mid_text_sentence(&pending[i].text) {
            let start = pending[i].start;
            pending.splice(
                i..=i,
                [
                    RawSegment {
                        start,
                        text: before,
                    },
                    RawSegment { start, text: after },
                ],
            );
            return Some(i + 1);
        }
    }

    // Priority 2: largest inter-segment time gap after `min_start`.
    let mut best_idx = None;
    let mut best_gap = -1.0f64;
    for i in 1..pending.len() {
        if pending[i].start < min_start {
            continue;
        }
        let gap = pending[i].start - pending[i - 1].start;
        if gap >= best_gap {
            best_gap = gap;
            best_idx = Some(i);
        }
    }
    best_idx
}

fn is_cjk_or_punct(ch: char) -> bool {
    is_cjk(ch) || matches!(ch as u32, 0x3000..=0x303f | 0xff00..=0xffef)
}

fn join_segments(segments: &[RawSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            let prev_cjk = out.chars().next_back().is_some_and(is_cjk_or_punct);
            let next_cjk = text.chars().next().is_some_and(is_cjk_or_punct);
            if !(prev_cjk && next_cjk) {
                out.push(' ');
            }
        }
        out.push_str(text);
    }
    out
}

fn group_by_sentence(segments: &[RawSegment]) -> Vec<GroupedSegment> {
    let mut groups = Vec::new();
    let mut pending: Vec<RawSegment> = Vec::new();

    let flush_up_to =
        |pending: &mut Vec<RawSegment>, groups: &mut Vec<GroupedSegment>, count: usize| {
            if count == 0 || pending.is_empty() {
                return;
            }
            let n = count.min(pending.len());
            let chunk: Vec<RawSegment> = pending.drain(..n).collect();
            let text = join_segments(&chunk);
            if !text.is_empty() {
                groups.push(GroupedSegment {
                    start: chunk[0].start,
                    text,
                    speaker_change: false,
                    speaker: None,
                });
            }
        };

    for seg in segments {
        if let Some(last) = pending.last()
            && seg.start - last.start >= TRANSCRIPT_GROUP_GAP_SECONDS
        {
            let n = pending.len();
            flush_up_to(&mut pending, &mut groups, n);
        }
        pending.push(seg.clone());
        if ends_with_sentence(&seg.text) {
            let n = pending.len();
            flush_up_to(&mut pending, &mut groups, n);
            continue;
        }
        if seg.start - pending[0].start >= TRANSCRIPT_MAX_GROUP_SECONDS {
            let break_idx = find_natural_break(&mut pending);
            match break_idx {
                Some(idx) if idx > 0 && idx < pending.len() => {
                    flush_up_to(&mut pending, &mut groups, idx);
                }
                _ => {
                    let n = pending.len();
                    flush_up_to(&mut pending, &mut groups, n);
                }
            }
        }
    }
    let remaining = pending.len();
    flush_up_to(&mut pending, &mut groups, remaining);
    groups
}

fn is_short_standalone(text: &str, words: usize) -> bool {
    words > 0 && words <= SHORT_UTTERANCE_MAX_WORDS && ends_with_sentence(text)
}

fn should_merge_within_turn(
    current: &GroupedSegment,
    next: &GroupedSegment,
    current_is_first: bool,
) -> bool {
    let current_words = count_words(&current.text);
    let next_words = count_words(&next.text);
    if is_short_standalone(&current.text, current_words)
        || is_short_standalone(&next.text, next_words)
    {
        return false;
    }
    if current_is_first && current_words < FIRST_GROUP_MERGE_MIN_WORDS {
        return false;
    }
    if ends_with_question(&current.text) || ends_with_question(&next.text) {
        return false;
    }
    if current_words + next_words > TURN_MERGE_MAX_WORDS {
        return false;
    }
    if next.start - current.start > TURN_MERGE_MAX_SPAN_SECONDS {
        return false;
    }
    true
}

fn merge_sentence_groups_within_turn(groups: Vec<GroupedSegment>) -> Vec<GroupedSegment> {
    if groups.len() <= 1 {
        return groups;
    }
    let mut merged = Vec::with_capacity(groups.len());
    let mut iter = groups.into_iter();
    let mut current = iter.next().unwrap();
    let mut current_is_first = true;
    for next in iter {
        if should_merge_within_turn(&current, &next, current_is_first) {
            let prev_cjk = current
                .text
                .chars()
                .next_back()
                .is_some_and(is_cjk_or_punct);
            let next_cjk = next.text.chars().next().is_some_and(is_cjk_or_punct);
            if !(prev_cjk && next_cjk) {
                current.text.push(' ');
            }
            current.text.push_str(&next.text);
        } else {
            merged.push(current);
            current = next;
            current_is_first = false;
        }
    }
    merged.push(current);
    merged
}

struct Turn {
    start: f64,
    segments: Vec<RawSegment>,
    speaker_change: bool,
    speaker: Option<u8>,
}

fn match_affirmative_prefix(text: &str) -> Option<(&str, &str)> {
    const WORDS: &[&str] = &[
        "mhm",
        "yeah",
        "yes",
        "yep",
        "right",
        "okay",
        "ok",
        "absolutely",
        "sure",
        "exactly",
        "uh-huh",
        "mm-hmm",
    ];
    let lower = text.to_ascii_lowercase();
    for word in WORDS {
        let Some(after) = lower.strip_prefix(word) else {
            continue;
        };
        let mut prefix_len = word.len();
        let after_orig = &text[prefix_len..];
        let mut chars = after_orig.chars();
        match chars.next() {
            Some(',') => return None, // Comma means same speaker continues.
            Some('.' | '!') => {
                prefix_len += 1;
                let rest = &text[prefix_len..];
                if !rest.starts_with(char::is_whitespace) {
                    continue;
                }
                return Some((text[..prefix_len].trim_end(), rest.trim()));
            }
            Some(c) if c.is_whitespace() => {
                let _ = after;
                return Some((text[..prefix_len].trim_end(), after_orig.trim()));
            }
            _ => continue,
        }
    }
    None
}

fn split_affirmative_turns(turns: &mut Vec<Turn>) {
    let mut i = 0;
    while i < turns.len() {
        let split_data = (|| {
            let turn = &turns[i];
            let speaker = turn.speaker?;
            let first_seg = turn.segments.first()?;
            let (affirmative, remainder) = match_affirmative_prefix(&first_seg.text)?;
            let rest_words = count_words(remainder)
                + turn.segments[1..]
                    .iter()
                    .map(|s| count_words(&s.text))
                    .sum::<usize>();
            if rest_words < 30 {
                return None;
            }
            let mut new_rest = Vec::new();
            if !remainder.is_empty() {
                new_rest.push(RawSegment {
                    start: first_seg.start,
                    text: remainder.to_owned(),
                });
            }
            new_rest.extend_from_slice(&turn.segments[1..]);
            let rest_start = new_rest.first()?.start;
            Some((
                Turn {
                    start: turn.start,
                    segments: vec![RawSegment {
                        start: first_seg.start,
                        text: affirmative.to_owned(),
                    }],
                    speaker_change: turn.speaker_change,
                    speaker: Some(speaker),
                },
                Turn {
                    start: rest_start,
                    segments: new_rest,
                    speaker_change: true,
                    speaker: Some(if speaker == 0 { 1 } else { 0 }),
                },
            ))
        })();
        if let Some((aff_turn, rest_turn)) = split_data {
            turns.splice(i..=i, [aff_turn, rest_turn]);
            i += 2;
        } else {
            i += 1;
        }
    }
}

fn group_by_speaker(segments: &[RawSegment]) -> Vec<GroupedSegment> {
    let mut turns: Vec<Turn> = Vec::new();
    let mut current: Option<Turn> = None;
    let mut speaker_idx: Option<u8> = None;
    let mut prev_text = String::new();

    for seg in segments {
        let is_marker = has_speaker_marker(&seg.text);
        let clean = strip_speaker_marker(&seg.text).to_owned();
        let prev_ended = (ends_with_sentence(&prev_text) || prev_text.is_empty())
            && !ends_with_comma(&prev_text);
        if is_marker && prev_ended {
            if let Some(done) = current.take() {
                turns.push(done);
            }
            let next_speaker = match speaker_idx {
                None => 0,
                Some(0) => 1,
                Some(_) => 0,
            };
            speaker_idx = Some(next_speaker);
            current = Some(Turn {
                start: seg.start,
                segments: vec![RawSegment {
                    start: seg.start,
                    text: clean.clone(),
                }],
                speaker_change: true,
                speaker: Some(next_speaker),
            });
        } else {
            let turn = current.get_or_insert_with(|| Turn {
                start: seg.start,
                segments: Vec::new(),
                speaker_change: false,
                speaker: None,
            });
            turn.segments.push(RawSegment {
                start: seg.start,
                text: clean.clone(),
            });
        }
        prev_text = clean;
    }
    if let Some(done) = current {
        turns.push(done);
    }

    split_affirmative_turns(&mut turns);

    let mut groups = Vec::new();
    for turn in turns {
        let sentence_groups = match turn.speaker {
            None => group_by_sentence(&turn.segments),
            Some(_) => merge_sentence_groups_within_turn(group_by_sentence(&turn.segments)),
        };
        for (i, mut g) in sentence_groups.into_iter().enumerate() {
            g.speaker_change = i == 0 && turn.speaker_change;
            g.speaker = turn.speaker;
            groups.push(g);
        }
    }
    groups
}

fn group_segments(segments: &[RawSegment]) -> (Vec<GroupedSegment>, bool) {
    if segments.is_empty() {
        return (Vec::new(), false);
    }
    let has_speakers = segments.iter().any(|s| has_speaker_marker(&s.text));
    if has_speakers {
        (group_by_speaker(segments), true)
    } else {
        (group_by_sentence(segments), false)
    }
}

/// Format transcript HTML following Defuddle's clean layout (`## Transcript`,
/// `### Chapter`, bold clickable timestamps `**[M:SS](url&t=Ns)** · text`).
fn append_transcript_html(body: &mut String, payload: &TranscriptPayload, video_id: Option<&str>) {
    append_transcript_html_with_links(body, payload, |secs| {
        video_id.map(|id| format!("https://www.youtube.com/watch?v={id}&t={secs}s"))
    });
}

/// Shared transcript formatter usable by any video site (YouTube, Bilibili, etc.).
pub(super) fn append_transcript_html_with_links<F>(
    body: &mut String,
    payload: &TranscriptPayload,
    mut link_for_second: F,
) where
    F: FnMut(u64) -> Option<String>,
{
    let (groups, has_speakers) = group_segments(&payload.segments);
    if groups.is_empty() {
        return;
    }
    let mut chapters = payload.chapters.clone();
    chapters.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut chapter_idx = 0usize;

    body.push_str("<h2>Transcript</h2>");

    let mut write_segment = |out: &mut String, seg: &GroupedSegment| {
        let ts = format_timestamp(seg.start);
        let secs = seg.start.max(0.0).floor() as u64;
        out.push_str("<strong>");
        if let Some(href) = link_for_second(secs) {
            out.push_str("<a href=\"");
            escaped(&href, out);
            out.push_str("\">");
            escaped(&ts, out);
            out.push_str("</a>");
        } else {
            escaped(&ts, out);
        }
        out.push_str("</strong> · ");
        escaped(&seg.text, out);
    };

    if has_speakers {
        // Keep consecutive lines of the same speaker turn in one paragraph (`<br>`),
        // inserting a blank line (new `<p>`) on speaker change or chapter boundary.
        let mut open_p = false;
        for seg in &groups {
            let mut emitted_chapter = false;
            while chapter_idx < chapters.len() && chapters[chapter_idx].start <= seg.start {
                if open_p {
                    body.push_str("</p>");
                    open_p = false;
                }
                body.push_str("<h3>");
                escaped(&chapters[chapter_idx].title, body);
                body.push_str("</h3>");
                chapter_idx += 1;
                emitted_chapter = true;
            }
            if seg.speaker_change || emitted_chapter || !open_p {
                if open_p {
                    body.push_str("</p>");
                }
                body.push_str("<p>");
                open_p = true;
            } else {
                body.push_str("<br>");
            }
            write_segment(body, seg);
        }
        if open_p {
            body.push_str("</p>");
        }
    } else {
        for seg in &groups {
            while chapter_idx < chapters.len() && chapters[chapter_idx].start <= seg.start {
                body.push_str("<h3>");
                escaped(&chapters[chapter_idx].title, body);
                body.push_str("</h3>");
                chapter_idx += 1;
            }
            body.push_str("<p>");
            write_segment(body, seg);
            body.push_str("</p>");
        }
    }
}

/// Read an injected `<script id="markitai-youtube-transcript">` payload if present.
fn injected_transcript(document: &Html) -> Option<TranscriptPayload> {
    let script = document
        .select(&super::super::selector(&format!(
            "script#{TRANSCRIPT_SCRIPT_ID}"
        )))
        .next()?;
    let raw: String = script.text().collect();
    serde_json::from_str::<TranscriptPayload>(&raw)
        .ok()
        .filter(|payload| !payload.segments.is_empty())
}

/// Read an already-expanded transcript panel from browser-rendered YouTube DOM.
fn dom_transcript(document: &Html) -> Option<TranscriptPayload> {
    let root = document.root_element();
    let mut segments = Vec::new();
    let mut chapters = Vec::new();

    // Desktop YouTube transcript segments.
    for seg in root.select(&super::super::selector("ytd-transcript-segment-renderer")) {
        let Some(ts) = text_at(seg, ".segment-timestamp") else {
            continue;
        };
        let Some(start) = parse_timestamp(&ts) else {
            continue;
        };
        let Some(text) = text_at(seg, ".segment-text") else {
            continue;
        };
        segments.push(RawSegment { start, text });
    }

    // Mobile YouTube transcript segments.
    if segments.is_empty() {
        for seg in root.select(&super::super::selector("transcript-segment-view-model")) {
            let Some(ts) = text_at(seg, ".ytwTranscriptSegmentViewModelTimestamp") else {
                continue;
            };
            let Some(start) = parse_timestamp(&ts) else {
                continue;
            };
            let Some(text) = text_at(seg, "span.yt-core-attributed-string") else {
                continue;
            };
            segments.push(RawSegment { start, text });
        }
    }

    if segments.is_empty() {
        return None;
    }

    // Inline chapters from ytInitialData if present.
    if let Some(initial) = inline_script_json(document, "ytInitialData") {
        chapters = extract_chapters_from_next(&initial);
    }

    Some(TranscriptPayload {
        language: None,
        segments,
        chapters,
    })
}

/// Linkify bare `http://` / `https://` URLs inside plain description text.
fn escaped_with_links(line: &str, body: &mut String) {
    let mut rest = line;
    let mut has_https = true;
    let mut has_http = true;
    while has_https || has_http {
        let https_pos = if has_https {
            let p = rest.find("https://");
            if p.is_none() {
                has_https = false;
            }
            p
        } else {
            None
        };
        let http_pos = if has_http {
            let p = rest.find("http://");
            if p.is_none() {
                has_http = false;
            }
            p
        } else {
            None
        };
        let Some(pos) = (match (https_pos, http_pos) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }) else {
            break;
        };
        let (before, after) = rest.split_at(pos);
        escaped(before, body);
        let url_end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\''))
            .unwrap_or(after.len());
        let raw_url = &after[..url_end];
        let trimmed = raw_url.trim_end_matches(['.', ',', ';', ')', ']']);
        let trailing = &raw_url[trimmed.len()..];
        let min_len = if trimmed.starts_with("https://") {
            "https://".len()
        } else {
            "http://".len()
        };
        if trimmed.len() > min_len {
            body.push_str("<a href=\"");
            escaped(trimmed, body);
            body.push_str("\">");
            escaped(trimmed, body);
            body.push_str("</a>");
            escaped(trailing, body);
        } else {
            escaped(raw_url, body);
        }
        rest = &after[url_end..];
    }
    escaped(rest, body);
}

/// A description as paragraphs, its line breaks kept and bare URLs clickable.
fn description(text: &str, body: &mut String) {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    for paragraph in lines.split(|line| line.is_empty()) {
        if paragraph.is_empty() {
            continue;
        }
        body.push_str("<p>");
        for (index, line) in paragraph.iter().enumerate() {
            if index > 0 {
                body.push_str("<br>");
            }
            escaped_with_links(line, body);
        }
        body.push_str("</p>");
    }
}

/// The text of an element with its line breaks, each line's whitespace
/// collapsed.
fn lines_of(element: ElementRef<'_>) -> String {
    element
        .text()
        .collect::<String>()
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Parse a script-assigned JSON object (e.g. `ytInitialPlayerResponse`, `ytInitialData`).
fn inline_script_json(document: &Html, var_name: &str) -> Option<Value> {
    document
        .select(&super::super::selector("script"))
        .find_map(|script| {
            let text: String = script.text().collect();
            let at = text.find(var_name)?;
            let rest = &text[at..];
            let start = rest.find('{')?;
            // The read limit may fall inside a character; end before it.
            let mut end = rest.len().min(start + MAX_SCRIPT);
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            let rest = &rest[start..end];
            serde_json::Deserializer::from_str(rest)
                .into_iter::<Value>()
                .next()?
                .ok()
        })
}

fn video_id_from_document(document: &Html, address: Option<&Url>) -> Option<String> {
    address.and_then(video_id_from_url).or_else(|| {
        super::meta_content(document, "og:url")
            .and_then(|u| Url::parse(&u).ok())
            .and_then(|u| video_id_from_url(&u))
    })
}

fn resolve_transcript(
    document: &Html,
    description_text: Option<&str>,
) -> Option<TranscriptPayload> {
    let mut payload = dom_transcript(document).or_else(|| injected_transcript(document))?;
    if payload.chapters.is_empty()
        && let Some(desc) = description_text
    {
        payload.chapters = extract_chapters_from_description(desc);
    }
    Some(payload)
}

fn rendered(document: &Html, address: Option<&Url>) -> Option<Article> {
    let root = document.root_element();
    let metadata_el = first(root, "ytd-watch-metadata")?;
    let title = text_at(metadata_el, "h1").or_else(|| super::meta_content(document, "og:title"))?;
    let channel = first(metadata_el, "#channel-name a, ytd-channel-name a");
    let author = channel.map(text_of).filter(|name| !name.is_empty());
    let mut body = String::new();
    if let Some(channel) = channel
        && let Some(name) = &author
    {
        body.push_str("<p>");
        match channel.value().attr("href") {
            Some(href) => {
                body.push_str("<a href=\"");
                escaped(href, &mut body);
                body.push_str("\">");
                escaped(name, &mut body);
                body.push_str("</a>");
            }
            None => escaped(name, &mut body),
        }
        if let Some(subscribers) = text_at(metadata_el, "#owner-sub-count") {
            body.push_str(" · ");
            escaped(&subscribers, &mut body);
        }
        body.push_str("</p>");
    }
    let desc_text = first(
        metadata_el,
        "#description-inner, ytd-text-inline-expander, #description",
    )
    .map(lines_of);
    if let Some(text) = &desc_text {
        description(text, &mut body);
    }
    // The counts and dates under the description.
    for panel in root.select(&super::super::selector(
        "ytd-watch-info-panel-renderer, #info-strings",
    )) {
        for line in lines_of(panel).lines().filter(|line| !line.is_empty()) {
            body.push_str("<p>");
            escaped(line, &mut body);
            body.push_str("</p>");
        }
    }

    let video_id = video_id_from_document(document, address);
    let mut extra_metadata = Map::new();
    if let Some(id) = &video_id {
        extra_metadata.insert("video_id".into(), id.clone().into());
    }
    if let Some(transcript) = resolve_transcript(document, desc_text.as_deref()) {
        if let Some(lang) = &transcript.language {
            extra_metadata.insert("language".into(), lang.clone().into());
        }
        append_transcript_html(&mut body, &transcript, video_id.as_deref());
    }

    let comments: Vec<_> = root
        .select(&super::super::selector("ytd-comment-thread-renderer"))
        .filter_map(|thread| {
            let text = text_at(thread, "#content-text")?;
            Some((text_at(thread, "#author-text"), text))
        })
        .take(MAX_COMMENTS)
        .collect();
    if !comments.is_empty() {
        body.push_str("<h2>Comments</h2>");
        for (author, text) in comments {
            body.push_str("<p>");
            if let Some(author) = author {
                body.push_str("<strong>");
                escaped(&author, &mut body);
                body.push_str("</strong>: ");
            }
            escaped(&text, &mut body);
            body.push_str("</p>");
        }
    }
    Some(Article {
        reader: "youtube",
        title,
        author,
        site: Some("YouTube".into()),
        body,
        metadata: extra_metadata,
        ..Article::default()
    })
}

fn served(document: &Html, address: Option<&Url>) -> Option<Article> {
    let response = inline_script_json(document, "ytInitialPlayerResponse")?;
    let details = response.get("videoDetails")?;
    let text = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    let title = text(details, "title")?;
    let author = text(details, "author");
    let video_id = text(details, "videoId")
        .filter(|id| is_valid_video_id(id))
        .or_else(|| video_id_from_document(document, address));
    let microformat = response.pointer("/microformat/playerMicroformatRenderer");
    let published =
        microformat.and_then(|m| text(m, "publishDate").or_else(|| text(m, "uploadDate")));

    let mut body = String::new();
    // Single concise metadata line (channel link · published · views) instead of
    // repeating the channel name twice.
    let mut meta_parts = Vec::new();
    if let Some(name) = &author {
        let mut part = String::new();
        match text(details, "channelId") {
            Some(id) => {
                part.push_str("<a href=\"https://www.youtube.com/channel/");
                escaped(&id, &mut part);
                part.push_str("\">");
                escaped(name, &mut part);
                part.push_str("</a>");
            }
            None => escaped(name, &mut part),
        }
        meta_parts.push(part);
    }
    if let Some(date) = &published {
        let mut part = String::new();
        escaped(&super::show_time(date), &mut part);
        meta_parts.push(part);
    }
    if let Some(views) = text(details, "viewCount") {
        let mut part = String::from("Views: ");
        escaped(&views, &mut part);
        meta_parts.push(part);
    }
    if !meta_parts.is_empty() {
        body.push_str("<p>");
        body.push_str(&meta_parts.join(" · "));
        body.push_str("</p>");
    }

    let desc_text = text(details, "shortDescription");
    if let Some(desc) = &desc_text {
        description(desc, &mut body);
    }

    let mut extra_metadata = Map::new();
    if let Some(id) = &video_id {
        extra_metadata.insert("video_id".into(), id.clone().into());
    }
    if let Some(transcript) = resolve_transcript(document, desc_text.as_deref()) {
        if let Some(lang) = &transcript.language {
            extra_metadata.insert("language".into(), lang.clone().into());
        }
        append_transcript_html(&mut body, &transcript, video_id.as_deref());
    }

    Some(Article {
        reader: "youtube",
        title,
        author,
        published,
        byline: Vec::new(),
        site: Some("YouTube".into()),
        body,
        metadata: extra_metadata,
        ..Article::default()
    })
}

/// Fast pre-parse path for server-rendered YouTube watch/shorts/youtu.be pages:
/// extracts `ytInitialPlayerResponse` directly from raw HTML without parsing
/// 1.5 MB of Polymer shell DOM through `html5ever`. Falls back to the full DOM
/// pipeline whenever browser-rendered `ytd-*` elements or an injected transcript
/// script are present.
pub(in super::super) fn try_extract_raw(
    source: &str,
    address: &Url,
) -> Option<super::Reading<'static>> {
    let host = address
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let is_youtube = host == "youtu.be" || host == "youtube.com" || host.ends_with(".youtube.com");
    if !is_youtube {
        return None;
    }
    let bytes = source.as_bytes();
    if memchr::memmem::find(bytes, b"ytInitialPlayerResponse").is_none()
        || memchr::memmem::find(bytes, b"ytd-watch-metadata").is_some()
        || memchr::memmem::find(bytes, b"ytd-transcript-segment-renderer").is_some()
        || memchr::memmem::find(bytes, b"transcript-segment-view-model").is_some()
        || memchr::memmem::find(bytes, b"ytd-comment-thread-renderer").is_some()
        || memchr::memmem::find(bytes, TRANSCRIPT_SCRIPT_ID.as_bytes()).is_some()
        || memchr::memmem::find(bytes, super::MARKER.as_bytes()).is_some()
    {
        return None;
    }
    let response = extract_inline_json_from_html(source, "ytInitialPlayerResponse")?;
    let details = response.get("videoDetails")?;
    let text = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    let title = text(details, "title")?;
    let author = text(details, "author");
    let video_id = text(details, "videoId")
        .filter(|id| is_valid_video_id(id))
        .or_else(|| video_id_from_url(address));
    let microformat = response.pointer("/microformat/playerMicroformatRenderer");
    let published =
        microformat.and_then(|m| text(m, "publishDate").or_else(|| text(m, "uploadDate")));

    let mut body = String::new();
    let mut meta_parts = Vec::new();
    if let Some(name) = &author {
        let mut part = String::new();
        match text(details, "channelId") {
            Some(id) => {
                part.push_str("<a href=\"https://www.youtube.com/channel/");
                escaped(&id, &mut part);
                part.push_str("\">");
                escaped(name, &mut part);
                part.push_str("</a>");
            }
            None => escaped(name, &mut part),
        }
        meta_parts.push(part);
    }
    if let Some(date) = &published {
        let mut part = String::new();
        escaped(&super::show_time(date), &mut part);
        meta_parts.push(part);
    }
    if let Some(views) = text(details, "viewCount") {
        let mut part = String::from("Views: ");
        escaped(&views, &mut part);
        meta_parts.push(part);
    }
    if !meta_parts.is_empty() {
        body.push_str("<p>");
        body.push_str(&meta_parts.join(" · "));
        body.push_str("</p>");
    }

    let desc_text = text(details, "shortDescription");
    if let Some(desc) = &desc_text {
        description(desc, &mut body);
    }

    let mut extra_metadata = Map::new();
    if let Some(id) = &video_id {
        extra_metadata.insert("video_id".into(), id.clone().into());
    }

    Some(
        Article {
            reader: "youtube",
            title,
            author,
            published,
            byline: Vec::new(),
            site: Some("YouTube".into()),
            body,
            metadata: extra_metadata,
            ..Article::default()
        }
        .build(),
    )
}

pub(super) fn read(document: &Html, address: Option<&Url>) -> Option<Article> {
    rendered(document, address).or_else(|| served(document, address))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::html::extract_html;

    #[test]
    fn a_rendered_watch_page_is_read_without_its_buttons_and_guide() {
        let page = r#"<html><head><meta property="og:url" content="https://www.youtube.com/watch?v=abc"><title>Video - YouTube</title></head><body>
            <div id="masthead-container"><nav>YouTube Navigation</nav></div>
            <ytd-watch-flexy><div id="primary"><ytd-watch-metadata>
              <h1><yt-formatted-string>The Video Title</yt-formatted-string></h1>
              <div id="info"><yt-formatted-string id="channel-name"><a href="/channel/UC1">The Channel</a></yt-formatted-string>
                <span id="owner-sub-count">1.2M subscribers</span></div>
              <div id="menu-container"><yt-formatted-string id="like-button">42K</yt-formatted-string><span>Dislike</span><span>Share</span><span>Save</span></div>
              <div id="description-inner"><yt-attributed-string>
                First line of the description.
                Chapters:
                00:00 Introduction

                - A link line
              </yt-attributed-string></div>
            </ytd-watch-metadata>
            <ytd-watch-info-panel-renderer><div>Views: 1,234</div><div>Published: Mar 15, 2024</div></ytd-watch-info-panel-renderer></div>
            <div id="secondary"><ytd-comments><ytd-comment-thread-renderer><div id="comment"><span id="author-text">@fan</span>
              <div id="content-text">Great explanation!</div></div></ytd-comment-thread-renderer></ytd-comments></div></ytd-watch-flexy>
            <div id="masthead-portal"><div id="guide"><a href="/">Home</a><a href="/feed/trending">Trending</a></div></div>
            </body></html>"#;
        let document = extract_html(page, None).unwrap();
        let markdown = &document.markdown;
        assert!(markdown.starts_with("# The Video Title"), "{markdown}");
        assert!(
            markdown.contains("[The Channel](/channel/UC1) · 1.2M subscribers"),
            "{markdown}"
        );
        assert!(
            markdown.contains("First line of the description.  \nChapters:  \n00:00 Introduction"),
            "{markdown}"
        );
        assert!(markdown.contains("Views: 1,234"), "{markdown}");
        assert!(markdown.contains("Published: Mar 15, 2024"), "{markdown}");
        assert!(
            markdown.contains("**@fan**: Great explanation!"),
            "{markdown}"
        );
        for chrome in [
            "Dislike",
            "Share",
            "Save",
            "42K",
            "Trending",
            "Home",
            "YouTube Navigation",
        ] {
            assert!(!markdown.contains(chrome), "{chrome}: {markdown}");
        }
        assert_eq!(document.metadata["author"], "The Channel");
    }

    #[test]
    fn a_served_watch_page_is_read_from_its_player_response() {
        let page = r#"<html><head><title>Video - YouTube</title></head><body><div id="shell">Before you continue</div>
            <script>var ytInitialPlayerResponse = {"videoDetails":{"videoId":"abc","title":"Served Title","author":"Served Channel","channelId":"UC2","shortDescription":"Line one.\nLine two.","viewCount":"42"},"microformat":{"playerMicroformatRenderer":{"publishDate":"2024-03-15T07:00:00-07:00"}}};var meta = {};</script>
            </body></html>"#;
        let document = extract_html(page, Some("https://www.youtube.com/watch?v=abc")).unwrap();
        let markdown = &document.markdown;
        assert!(markdown.starts_with("# Served Title"), "{markdown}");
        assert!(
            markdown.contains("[Served Channel](https://www.youtube.com/channel/UC2)"),
            "{markdown}"
        );
        assert!(markdown.contains("Line one.  \nLine two."), "{markdown}");
        assert!(markdown.contains("Views: 42"), "{markdown}");
        assert!(!markdown.contains("Before you continue"), "{markdown}");
        assert_eq!(document.metadata["published"], "2024-03-15T07:00:00-07:00");
        // Channel name is not duplicated as a separate plain-text line above the link.
        assert_eq!(markdown.matches("Served Channel").count(), 1, "{markdown}");
    }

    #[test]
    fn a_player_response_longer_than_the_read_limit_is_cut_at_a_character() {
        // The limit falls inside a two-byte character of an oversized script.
        let filler = "é".repeat(super::MAX_SCRIPT / 2 + 1);
        let page = format!(
            r#"<html><body><p>Page text</p><script>var ytInitialPlayerResponse = {{"ab":"{filler}"}};</script></body></html>"#
        );
        let document = extract_html(&page, Some("https://www.youtube.com/watch?v=abc")).unwrap();
        assert!(
            document.markdown.contains("Page text"),
            "{}",
            document.markdown
        );
    }

    #[test]
    fn parses_srv3_and_simple_timedtext_xml_and_double_encoded_entities() {
        let srv3 = r#"<?xml version="1.0" encoding="utf-8"?><timedtext><body>
            <p t="0" d="5000"><s>Hello </s><s>world.</s></p>
            <p t="65000" d="2000"><s>it&apos;s &amp; that&#39;s &#x2019;ok&#x2019;.</s></p>
        </body></timedtext>"#;
        let segs = parse_transcript_xml(srv3);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].start, 0.0);
        assert_eq!(segs[0].text, "Hello world.");
        assert_eq!(segs[1].start, 65.0);
        assert_eq!(segs[1].text, "it's & that's \u{2019}ok\u{2019}.");

        let simple =
            r#"<transcript><text start="1.62" dur="3">We&amp;#39;re live.</text></transcript>"#;
        let segs = parse_transcript_xml(simple);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "We're live.");
    }

    #[test]
    fn picks_original_audio_language_on_auto_dubbed_videos() {
        let player = serde_json::json!({
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "audioTracks": [
                        {"captionTrackIndices": [0, 1], "audioTrackId": "it.10"},
                        {"captionTrackIndices": [0, 1], "audioTrackId": "en-US.4"}
                    ],
                    "captionTracks": [
                        {"baseUrl": "https://www.youtube.com/api/timedtext?lang=it", "languageCode": "it", "kind": "asr"},
                        {"baseUrl": "https://www.youtube.com/api/timedtext?lang=en", "languageCode": "en", "kind": "asr"}
                    ]
                }
            }
        });
        let picked = pick_caption_track(&player, None).unwrap();
        assert_eq!(picked.language_code, "en");
    }

    #[test]
    fn injected_transcript_renders_chapters_and_clickable_timestamps_in_defuddle_layout() {
        let payload = TranscriptPayload {
            language: Some("en".into()),
            segments: vec![
                RawSegment {
                    start: 1.6,
                    text: "Bun 1.5 is out.".into(),
                },
                RawSegment {
                    start: 65.2,
                    text: "It compiles TypeScript ahead of time.".into(),
                },
            ],
            chapters: vec![
                Chapter {
                    title: "Introduction".into(),
                    start: 0.0,
                },
                Chapter {
                    title: "AOT Compiler".into(),
                    start: 60.0,
                },
            ],
        };
        let payload_json = serde_json::to_string(&payload).unwrap();
        let page = format!(
            r#"<html><head><title>Bun v1.5 - YouTube</title></head><body>
            <script>var ytInitialPlayerResponse = {{"videoDetails":{{"videoId":"pDpmOVHI0ls","title":"Bun v1.5","author":"Bun","channelId":"UCbun","shortDescription":"Release notes: https://bun.com/blog/bun-v1.5","viewCount":"1000"}},"microformat":{{"playerMicroformatRenderer":{{"publishDate":"2026-12-18T13:51:00Z"}}}}}};</script>
            <script type="application/json" id="{TRANSCRIPT_SCRIPT_ID}">{payload_json}</script>
            </body></html>"#
        );
        let doc = extract_html(&page, Some("https://www.youtube.com/watch?v=pDpmOVHI0ls")).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("## Transcript"), "{md}");
        assert!(md.contains("### Introduction"), "{md}");
        assert!(md.contains("### AOT Compiler"), "{md}");
        assert!(
            md.contains(
                "**[0:01](https://www.youtube.com/watch?v=pDpmOVHI0ls&t=1s)** · Bun 1.5 is out."
            ),
            "{md}"
        );
        assert!(
            md.contains("**[1:05](https://www.youtube.com/watch?v=pDpmOVHI0ls&t=65s)** · It compiles TypeScript ahead of time."),
            "{md}"
        );
        assert!(
            md.contains("[https://bun.com/blog/bun-v1.5](https://bun.com/blog/bun-v1.5)"),
            "{md}"
        );
        assert_eq!(doc.metadata["language"], "en");
        assert_eq!(doc.metadata["video_id"], "pDpmOVHI0ls");
    }

    #[test]
    fn speaker_turns_separate_speakers_with_blank_lines_and_group_same_speaker() {
        let segments = vec![
            RawSegment {
                start: 0.0,
                text: "Welcome to the show.".into(),
            },
            RawSegment {
                start: 3.0,
                text: ">> Tell me about your work.".into(),
            },
            RawSegment {
                start: 6.0,
                text: "Well I started".into(),
            },
            RawSegment {
                start: 9.0,
                text: "back in 2010.".into(),
            },
            RawSegment {
                start: 12.0,
                text: ">> That's interesting.".into(),
            },
        ];
        let payload = TranscriptPayload {
            language: Some("en".into()),
            segments,
            chapters: Vec::new(),
        };
        let mut html = String::new();
        append_transcript_html(&mut html, &payload, Some("vid1"));
        assert!(
            html.contains(
                "<p><strong><a href=\"https://www.youtube.com/watch?v=vid1&amp;t=0s\">0:00</a></strong> · Welcome to the show.</p>\
                 <p><strong><a href=\"https://www.youtube.com/watch?v=vid1&amp;t=3s\">0:03</a></strong> · Tell me about your work.<br>\
                 <strong><a href=\"https://www.youtube.com/watch?v=vid1&amp;t=6s\">0:06</a></strong> · Well I started back in 2010.</p>\
                 <p><strong><a href=\"https://www.youtube.com/watch?v=vid1&amp;t=12s\">0:12</a></strong> · That's interesting.</p>"
            ),
            "{html}"
        );
    }

    #[test]
    fn extracts_chapters_from_description_and_dom_transcript() {
        let page = r#"<html><head><meta property="og:url" content="https://www.youtube.com/watch?v=xyz123"></head><body>
            <ytd-watch-metadata>
                <h1>Demo Video</h1>
                <div id="description-inner">0:00 Intro
1:05 Deep Dive</div>
            </ytd-watch-metadata>
            <ytd-transcript-segment-renderer>
                <div class="segment-timestamp">0:02</div>
                <div class="segment-text">Opening words.</div>
            </ytd-transcript-segment-renderer>
            <ytd-transcript-segment-renderer>
                <div class="segment-timestamp">1:10</div>
                <div class="segment-text">Deeper details.</div>
            </ytd-transcript-segment-renderer>
        </body></html>"#;
        let doc = extract_html(page, None).unwrap();
        let md = &doc.markdown;
        assert!(md.contains("## Transcript"), "{md}");
        assert!(md.contains("### Intro"), "{md}");
        assert!(md.contains("### Deep Dive"), "{md}");
        assert!(
            md.contains("**[0:02](https://www.youtube.com/watch?v=xyz123&t=2s)** · Opening words."),
            "{md}"
        );
        assert!(
            md.contains(
                "**[1:10](https://www.youtube.com/watch?v=xyz123&t=70s)** · Deeper details."
            ),
            "{md}"
        );
    }
}
