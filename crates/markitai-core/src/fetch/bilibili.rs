//! Same-origin Bilibili video metadata, official chapters (`view_points`),
//! and subtitle enrichment with WBI request signing.
//!
//! Queries `api.bilibili.com/x/web-interface/view`, optional WBI keys from
//! `/x/web-interface/nav`, and `/x/player/wbi/v2` (falling back to unsigned
//! `wbi/v2` and `/x/player/v2`) to obtain video metadata, official chapter
//! markers (`view_points`), and subtitle JSON from `*.hdslb.com` /
//! `*.bilibili.com`. Bounded in time and size, SSRF-guarded, zero extra crate
//! dependencies, and fails open so pages without public subtitles still
//! convert cleanly.

use crate::formats::bilibili as bili;
use crate::formats::youtube::Chapter;
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};
use url::Url;

const BILIBILI_API_ORIGIN: &str = "https://api.bilibili.com";
const TIMEOUT_SECS: u64 = 6;
const MAX_RESPONSE_BYTES: u64 = 4 << 20;

/// Official Bilibili WBI mixin permutation table (first 32 indices form the key).
const MIXIN_KEY_ENC_TAB: [usize; 64] = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29,
    28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25,
    54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
];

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
    if !sub_url.username().is_empty() || sub_url.password().is_some() {
        return false;
    }
    if let Ok(origin_url) = Url::parse(allowed_origin)
        && sub_url.scheme() == origin_url.scheme()
        && sub_url.host_str() == origin_url.host_str()
        && sub_url.port_or_known_default() == origin_url.port_or_known_default()
    {
        return true;
    }
    if sub_url.scheme() != "https" || sub_url.port().is_some() {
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

/// Pure-Rust RFC 1321 MD5 returning a 32-char lowercase hex digest (used solely
/// for Bilibili's non-cryptographic WBI query parameter signature).
fn md5_hex(input: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    for chunk in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            m[i] = u32::from_le_bytes(*word);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = tmp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut digest = [0u8; 16];
    digest[0..4].copy_from_slice(&a0.to_le_bytes());
    digest[4..8].copy_from_slice(&b0.to_le_bytes());
    digest[8..12].copy_from_slice(&c0.to_le_bytes());
    digest[12..16].copy_from_slice(&d0.to_le_bytes());
    let mut hex = String::with_capacity(32);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn wbi_key_stem(url: &str) -> Option<&str> {
    let file = url.rsplit('/').next()?;
    let stem = file.split('.').next()?;
    (!stem.is_empty()).then_some(stem)
}

fn wbi_mixin_key(img_url: &str, sub_url: &str) -> Option<String> {
    let raw = format!("{}{}", wbi_key_stem(img_url)?, wbi_key_stem(sub_url)?);
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(32);
    for &idx in MIXIN_KEY_ENC_TAB.iter().take(32) {
        let &ch = bytes.get(idx)?;
        out.push(ch as char);
    }
    Some(out)
}

fn wbi_percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if matches!(byte, b'!' | b'\'' | b'(' | b')' | b'*') {
            continue;
        }
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

fn sign_wbi_query(params: &[(&str, String)], mixin_key: &str, wts: u64) -> String {
    let mut all: Vec<(&str, String)> = params.to_vec();
    all.push(("wts", wts.to_string()));
    all.sort_by(|a, b| a.0.cmp(b.0));
    let query = all
        .iter()
        .map(|(k, v)| format!("{}={}", wbi_percent_encode(k), wbi_percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&");
    let w_rid = md5_hex(format!("{query}{mixin_key}").as_bytes());
    format!("{query}&w_rid={w_rid}")
}

fn fetch_wbi_mixin_key(client: &reqwest::blocking::Client, base: &str) -> Option<String> {
    let nav = fetch_json(client, &format!("{base}/x/web-interface/nav"))?;
    let img = nav
        .pointer("/data/wbi_img/img_url")
        .and_then(Value::as_str)?;
    let sub = nav
        .pointer("/data/wbi_img/sub_url")
        .and_then(Value::as_str)?;
    wbi_mixin_key(img, sub)
}

fn parse_view_points(player_json: &Value) -> Vec<Chapter> {
    let Some(arr) = player_json
        .pointer("/data/view_points")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut chapters = Vec::new();
    for item in arr {
        let Some(title) = item
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let Some(start) = item
            .get("from")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite() && *s >= 0.0)
        else {
            continue;
        };
        chapters.push(Chapter {
            title: title.to_owned(),
            start,
        });
    }
    chapters.sort_by(|a, b| a.start.total_cmp(&b.start));
    chapters
}

fn fetch_json(client: &reqwest::blocking::Client, url: &str) -> Option<Value> {
    let resp = client
        .get(url)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(reqwest::header::REFERER, "https://www.bilibili.com/")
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
    let origin_owned = origin.to_owned();
    let client = super::enrichment_client(TIMEOUT_SECS, move |hop| {
        allowed_subtitle_url(hop, &origin_owned)
    })
    .ok()?;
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
            let idx = page.saturating_sub(1) as usize;
            if page <= 1 {
                pages.get(idx).or_else(|| pages.first())
            } else {
                pages.get(idx)
            }
        });
    if page > 1 && page_info.is_none() {
        return None;
    }
    let cid = page_info.and_then(|p| p.get("cid")).and_then(Value::as_u64);
    let part = page_info
        .and_then(|p| p.get("part"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut language = None;
    let mut segments = Vec::new();
    let mut chapters = Vec::new();
    if let (Some(aid), Some(cid)) = (aid, cid) {
        let mut player_urls = Vec::with_capacity(4);
        if let Some(mixin_key) = fetch_wbi_mixin_key(&client, base) {
            let wts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let signed = sign_wbi_query(
                &[
                    ("bvid", bvid.clone()),
                    ("aid", aid.to_string()),
                    ("cid", cid.to_string()),
                ],
                &mixin_key,
                wts,
            );
            player_urls.push(format!("{base}/x/player/wbi/v2?{signed}"));
        }
        player_urls.push(format!(
            "{base}/x/player/wbi/v2?bvid={bvid}&aid={aid}&cid={cid}"
        ));
        player_urls.push(format!("{base}/x/player/v2?bvid={bvid}&cid={cid}"));
        player_urls.push(format!("{base}/x/player/v2?aid={aid}&cid={cid}"));

        let mut tracks = Vec::new();
        for (idx, player_url) in player_urls.iter().enumerate() {
            if let Some(pjson) = fetch_json(&client, player_url)
                && pjson.get("code").and_then(Value::as_i64) == Some(0)
            {
                if chapters.is_empty() {
                    chapters = parse_view_points(&pjson);
                }
                tracks = bili::parse_subtitle_tracks(&pjson);
                if !tracks.is_empty()
                    || (idx == 0
                        && player_url.contains("w_rid=")
                        && pjson.pointer("/data/subtitle").is_some())
                {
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
        chapters,
    };
    let json = serde_json::to_string(&payload).ok()?;
    let safe_json = json.replace('<', "\\u003c");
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
    fn md5_matches_rfc1321_vectors_and_wbi_signing_is_deterministic() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(b"message digest"),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        let key = wbi_mixin_key(
            "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
            "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
        )
        .expect("mixin key");
        assert_eq!(key, "ea1db124af3c7062474693fa704f4ff8");
        let signed = sign_wbi_query(
            &[("foo", "114".into()), ("bar", "514".into())],
            &key,
            1_700_000_000,
        );
        assert!(signed.starts_with("bar=514&foo=114&wts=1700000000&w_rid="));
        assert_eq!(signed.rsplit_once("w_rid=").unwrap().1.len(), 32);
    }

    #[test]
    fn enriches_bilibili_video_with_wbi_signing_view_points_and_subtitles() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");
        let origin_clone = origin.clone();

        let handle = thread::spawn(move || {
            for _ in 0..4 {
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
                } else if line.contains("/x/web-interface/nav") {
                    json!({
                        "code": 0,
                        "data": {
                            "wbi_img": {
                                "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                                "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png"
                            }
                        }
                    })
                    .to_string()
                } else if line.contains("/x/player/wbi/v2") && line.contains("w_rid=") {
                    json!({
                        "code": 0,
                        "data": {
                            "view_points": [
                                {"type": 2, "from": 0, "to": 60, "content": "开场导览"}
                            ],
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
        assert!(doc.markdown.contains("### 开场导览"), "{}", doc.markdown);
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
