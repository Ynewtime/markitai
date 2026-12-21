//! Same-origin C2 Wiki (`wiki.c2.com` / `c2.com`) JSON page enrichment.
//!
//! Ward Cunningham's C2 Wiki renders its page text client-side from
//! `https://c2.com/wiki/remodel/pages/<PageTitle>`. This fetcher retrieves that
//! same-origin JSON and embeds it in `<script id="markitai-c2-wiki">` for the
//! offline HTML reader in `formats::html::sites::publishers`.

use crate::formats::c2_wiki as c2;
use serde_json::Value;
use url::Url;

const C2_API_ORIGIN: &str = "https://c2.com";
const TIMEOUT_SECS: u64 = 5;
const MAX_RESPONSE_BYTES: u64 = 2 << 20;

fn default_origin() -> Option<&'static str> {
    if cfg!(test) {
        None
    } else {
        Some(C2_API_ORIGIN)
    }
}

pub(super) fn page_script(url: &Url) -> Option<String> {
    let origin = default_origin()?;
    page_script_from(origin, url)
}

fn allowed_c2_hop(hop: &Url, allowed_origin: &str) -> bool {
    if !hop.username().is_empty() || hop.password().is_some() {
        return false;
    }
    if let Ok(origin_url) = Url::parse(allowed_origin)
        && hop.scheme() == origin_url.scheme()
        && hop.host_str() == origin_url.host_str()
        && hop.port_or_known_default() == origin_url.port_or_known_default()
    {
        return true;
    }
    if hop.scheme() != "https" || hop.port().is_some() {
        return false;
    }
    hop.host_str()
        .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
        .is_some_and(|h| h == "c2.com" || h == "wiki.c2.com" || h == "www.c2.com")
}

fn page_script_from(origin: &str, url: &Url) -> Option<String> {
    let page_title = c2::page_title_from_url(url)?;
    let origin_owned = origin.to_owned();
    let client =
        super::enrichment_client(TIMEOUT_SECS, move |hop| allowed_c2_hop(hop, &origin_owned))
            .ok()?;
    let api_url = format!(
        "{}/wiki/remodel/pages/{page_title}",
        origin.trim_end_matches('/')
    );
    let resp = client
        .get(&api_url)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .ok()?;
    if !resp.status().is_success() || !allowed_c2_hop(resp.url(), origin) {
        return None;
    }
    let bytes = super::read_body_limited(resp, None, MAX_RESPONSE_BYTES).ok()?;
    let json: Value = serde_json::from_slice(&bytes).ok()?;
    let text = json
        .get("text")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let date = json
        .get("date")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let payload = c2::C2WikiPayload {
        title: page_title,
        text: text.to_owned(),
        date,
    };
    let encoded = serde_json::to_string(&payload).ok()?;
    let safe = encoded.replace('<', "\\u003c");
    Some(format!(
        "<script type=\"application/json\" id=\"{}\">{safe}</script>",
        c2::SCRIPT_ID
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
    fn enriches_c2_wiki_page_from_mock_api() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");

        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let body = json!({
                "date": "April 1, 2026",
                "text": "WikiWikiWeb is the '''first''' ''wiki''.\n\n* First item\n* Second item\n\n----\nSee https://c2.com/"
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        });

        let url = Url::parse("https://wiki.c2.com/?WikiWikiWeb").unwrap();
        let script = page_script_from(&origin, &url).expect("c2 script");
        let html = format!("<html><body><div id=\"root\"></div>{script}</body></html>");
        let doc = crate::formats::extract_html(&html, Some(url.as_str())).unwrap();
        assert!(
            doc.markdown.starts_with("# Wiki Wiki Web"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("**first**"), "{}", doc.markdown);
        assert!(doc.markdown.contains("*wiki*"), "{}", doc.markdown);
        assert!(doc.markdown.contains("* First item"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Last edit April 1, 2026"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["site"], "C2 Wiki");
        let _ = handle.join();
    }
}
