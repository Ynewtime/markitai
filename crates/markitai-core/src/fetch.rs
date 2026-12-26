use crate::{
    Asset, Document, Error, Result, browser, config, fetch_cache, formats, output, public_net,
    spa_domains,
};
use reqwest::blocking::{Client, Response};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::Read;
#[cfg(test)]
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::time::Duration;
use url::Url;

mod bilibili;
mod c2_wiki;
mod chain;
pub(crate) mod cloudflare;
pub(crate) mod consent;
mod policy;
mod reddit;
mod remote;
mod shortlinks;
mod sites;
mod youtube;

pub(crate) use policy::{
    credential_material, secret_parameter, secret_path_segments, secret_value,
};
use remote::{Service, Services};

/// A fetched response body at most: the limit of a local input file
/// ([`crate::MAX_INPUT_BYTES`]), as Python markitai caps both.
const MAX_RESPONSE: u64 = crate::MAX_INPUT_BYTES;

/// The User-Agent of markitai's own requests: name, version and the contact
/// address Wikimedia's User-Agent policy asks automated clients for. The
/// project page is the contact because Akamai (npr.org) resets connections
/// from agents that name other addresses.
pub(crate) const USER_AGENT: &str = concat!(
    "markitai/",
    env!("CARGO_PKG_VERSION"),
    " (+https://github.com/Ynewtime/markitai)"
);

/// The headers of a desktop Chrome request, for the one repeat of a page
/// request a site refused with 401 or 403: some sites serve browsers only.
const BROWSER_HEADERS: [(reqwest::header::HeaderName, &str); 3] = [
    (
        reqwest::header::USER_AGENT,
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    ),
    (
        reqwest::header::ACCEPT,
        "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    ),
    (reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9"),
];

pub(crate) fn client(timeout: u64) -> Result<Client> {
    build_client(crate::trust::client_builder(), timeout)
}

fn page_client() -> Result<Client> {
    build_client(crate::trust::page_builder(), 30)
}

/// Whether same-origin auxiliary enrichment (YouTube/Bilibili transcripts,
/// C2 Wiki JSON, Reddit same-origin fallback) may fire for `url`.
/// Refuses non-HTTPS, custom ports, embedded credentials, local-only URLs,
/// `Level::Open` non-public fetches, and authenticated browser sessions.
pub(super) fn enrichment_allowed(url: &Url, cfg: &Value, is_browser: bool) -> bool {
    if url.scheme() != "https"
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || policy::credential_material(url)
        || public_net::level() == public_net::Level::Open
    {
        return false;
    }
    if is_browser && browser::identity_configured(cfg) {
        return false;
    }
    let vars: std::collections::HashMap<String, String> = std::env::vars().collect();
    !policy::local_only(url, cfg, &vars)
}

/// HTTP client for same-origin auxiliary enrichers: uses `trust::page_builder()`,
/// preserves the active `public_net` DNS/proxy posture, and re-validates every
/// redirect hop against both `public_net` and the caller's host allowlist.
pub(super) fn enrichment_client<F>(timeout: u64, allow_hop: F) -> Result<Client>
where
    F: Fn(&Url) -> bool + Send + Sync + 'static,
{
    let builder = crate::trust::page_builder()
        .timeout(Duration::from_secs(timeout))
        .connect_timeout(Duration::from_secs(timeout))
        .user_agent(USER_AGENT);
    let level = public_net::level();
    let builder = match level {
        public_net::Level::PublicOnly => public_net::following_client(builder),
        public_net::Level::PublicHost => public_net::proxied_following_client(builder)?,
        public_net::Level::Open => crate::proxy::http(builder)?,
    };
    let policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects");
        }
        let target = attempt.url();
        let net_ok = match level {
            public_net::Level::PublicOnly => public_net::url_allowed(target),
            public_net::Level::PublicHost => public_net::hop_allowed(target, true),
            public_net::Level::Open => true,
        };
        if net_ok && allow_hop(target) {
            attempt.follow()
        } else {
            attempt.error("enrichment redirect refused")
        }
    });
    builder.redirect(policy).build().map_err(request_error)
}

/// Whether an error from static Reddit fetch is a refusal/throttle suitable for
/// same-origin `old.reddit.com` / Atom `.rss` fallback (never SSRF refusal or 404).
fn reddit_error_eligible(err: &Error) -> bool {
    let Error::Fetch(msg) = err else {
        return false;
    };
    if msg == public_net::PAGE_REFUSED || msg.contains("HTTP 404") || msg.contains("404 Not Found")
    {
        return false;
    }
    msg.contains("401")
        || msg.contains("403")
        || msg.contains("429")
        || msg.contains("refused")
        || msg.contains("blocked")
        || msg.contains("challenge")
        || msg.contains("login")
        || msg.contains("sign in")
        || msg.contains("JavaScript")
        || msg.contains("no extractable content")
}

fn build_client(builder: reqwest::blocking::ClientBuilder, timeout: u64) -> Result<Client> {
    let builder = builder
        .timeout(Duration::from_secs(timeout))
        .connect_timeout(Duration::from_secs(15))
        .user_agent(USER_AGENT);
    // A restricted fetch reaches public addresses only, with every redirect
    // target checked: a user token's job connects directly, any other fetch
    // whose requested host is public keeps the proxy (each target checked
    // here before the proxy is asked for it). Others keep the proxy and
    // follow up to ten redirects.
    let builder = match public_net::level() {
        public_net::Level::PublicOnly => public_net::following_client(builder),
        public_net::Level::PublicHost => public_net::proxied_following_client(builder)?,
        public_net::Level::Open => {
            crate::proxy::http(builder.redirect(reqwest::redirect::Policy::limited(10)))?
        }
    };
    builder.build().map_err(request_error)
}

/// A request failure with the causes reqwest keeps behind its summary
/// ("error sending request" alone gives no reason, such as a refused
/// connection or a name that does not resolve), without the URL, which can
/// carry credentials.
pub(crate) fn request_error(error: reqwest::Error) -> Error {
    if public_net::refused(&error) {
        return Error::Fetch(public_net::PAGE_REFUSED.into());
    }
    // A public site that could not be reached in time is often one this
    // network reaches only through a proxy: say which route was taken.
    let route = (error.is_connect()
        && error.is_timeout()
        && public_net::level() != public_net::Level::Open)
        .then(|| {
            error
                .url()
                .map(|url| route_hint(crate::proxy::describe(url.as_str())))
        })
        .flatten();
    let error = error.without_url();
    let mut message = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        let cause_text = cause_text(cause);
        if !message.contains(&cause_text) {
            message.push_str(": ");
            message.push_str(&cause_text);
        }
        source = cause.source();
    }
    if let Some(route) = route {
        message.push_str("; ");
        message.push_str(&route);
    }
    Error::Fetch(message)
}

/// What a connect timeout says about its route: the proxy that carried it
/// (from [`crate::proxy::describe`]), or that it went direct and how to set one.
fn route_hint(proxy: Option<String>) -> String {
    match proxy {
        Some(proxy) => format!("it went through the proxy {proxy}"),
        None => "it went direct: if this network needs a proxy, set HTTPS_PROXY or turn on the system proxy".into(),
    }
}

/// What a cause of a failed request says. An operating-system error carries
/// the system's own wording, which is in the user's language on Windows
/// ("由于目标计算机积极拒绝，无法连接。 (os error 10061)") and so differs from
/// machine to machine; a kind Rust names is worded by Rust instead, followed
/// by the system's code, which is the same everywhere.
fn cause_text(cause: &(dyn std::error::Error + 'static)) -> String {
    let Some(io) = cause.downcast_ref::<std::io::Error>() else {
        return cause.to_string();
    };
    let kind = io.kind().to_string();
    match io.raw_os_error() {
        Some(code) if kind != "uncategorized error" && kind != "other error" => {
            format!("{kind} (os error {code})")
        }
        _ => cause.to_string(),
    }
}

/// The kind and code of the operating-system error behind a failed request.
#[cfg(test)]
fn os_cause(error: &reqwest::Error) -> Option<(std::io::ErrorKind, i32)> {
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<std::io::Error>()
            && let Some(code) = io.raw_os_error()
        {
            return Some((io.kind(), code));
        }
        source = cause.source();
    }
    None
}

/// Pauses before the second and third attempt of a GET whose connection failed
/// before the server replied (see [`send`]).
const RETRY_PAUSES: [Duration; 2] = [Duration::from_millis(250), Duration::from_millis(750)];

/// Send a body-less GET, repeating it when the connection could not be
/// established because the peer reset it or cut it off, such as a TLS handshake
/// that ends early. Nothing was sent then, so the repeat cannot duplicate
/// work. Nothing else is retried: not a timeout, a refused connection, a name
/// that does not resolve, a certificate failure, a connection that fails after
/// the request went out or any HTTP status, so a 4xx or 5xx answer is reported
/// at once.
fn send(request: reqwest::blocking::RequestBuilder) -> Result<Response> {
    let mut request = request;
    let mut pauses = RETRY_PAUSES.iter();
    loop {
        let spare = request.try_clone();
        match request.send() {
            Ok(response) => return Ok(response),
            Err(error) => match (connection_dropped(&error), pauses.next(), spare) {
                (true, Some(pause), Some(spare)) => {
                    std::thread::sleep(*pause);
                    request = spare;
                }
                _ => return Err(request_error(error)),
            },
        }
    }
}

/// Whether a request failed while connecting (TCP or TLS) because the peer
/// reset the connection or cut it off early, which the next attempt usually
/// does not repeat.
fn connection_dropped(error: &reqwest::Error) -> bool {
    if !error.is_connect() || error.is_timeout() {
        return false;
    }
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = cause {
        if current.downcast_ref::<std::io::Error>().is_some_and(|io| {
            use std::io::ErrorKind::{
                BrokenPipe, ConnectionAborted, ConnectionReset, UnexpectedEof,
            };
            matches!(
                io.kind(),
                BrokenPipe | ConnectionAborted | ConnectionReset | UnexpectedEof
            )
        }) {
            return true;
        }
        // Windows words a reset or an abort by its Winsock code
        // (WSAECONNRESET 10054, WSAECONNABORTED 10053) when the I/O error is
        // not reachable through the source chain.
        let text = current.to_string().to_ascii_lowercase();
        if text.contains("connection reset")
            || text.contains("connection aborted")
            || text.contains("broken pipe")
            || text.contains("os error 10053")
            || text.contains("os error 10054")
            || text
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|word| word == "eof")
        {
            return true;
        }
        cause = current.source();
    }
    false
}

/// A URL for an error message: no userinfo or fragment, and no query value
/// that is a known or probable secret.
fn shown_url(url: &Url) -> String {
    const SECRET_NAMES: [&str; 10] = [
        "auth", "sig", "sid", "code", "pass", "pwd", "jwt", "otp", "sess", "ssid",
    ];
    const SECRET_PARTS: [&str; 7] = [
        "session", "bearer", "cookie", "ticket", "nonce", "access", "oauth",
    ];
    let mut url = url.clone();
    url.set_fragment(None);
    // The project's own redaction covers the names the fetch policy treats
    // as secret; the rest of the query is screened more strictly here.
    let Ok(mut url) = Url::parse(&output::redact_url(url.as_str())) else {
        return String::new();
    };
    let pairs: Vec<(String, String)> = url
        .query_pairs()
        .map(|(key, value)| {
            let name = key.to_ascii_lowercase();
            let opaque = value.len() >= 24
                && value.bytes().any(|byte| byte.is_ascii_digit())
                && value.bytes().any(|byte| byte.is_ascii_alphabetic())
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_+/=.%".contains(&byte));
            let secret = opaque
                || SECRET_NAMES.contains(&name.as_str())
                || SECRET_PARTS.iter().any(|part| name.contains(part));
            (
                key.into_owned(),
                if secret {
                    "REDACTED".into()
                } else {
                    value.into_owned()
                },
            )
        })
        .collect();
    if !pairs.is_empty() {
        url.query_pairs_mut().clear().extend_pairs(pairs);
    }
    let shown = url.to_string();
    if shown.chars().count() > 200 {
        let cut: String = shown.chars().take(199).collect();
        format!("{cut}…")
    } else {
        shown
    }
}

/// What a failed response showed besides its status.
#[derive(Default)]
struct Evidence {
    /// The answer says it is a Cloudflare bot check (`cf-mitigated: challenge`).
    cloudflare_challenge: bool,
    /// The words of a JSON refusal body.
    said: Option<String>,
}

/// Bytes of a failed answer read to find what it says.
const EVIDENCE_BYTES: u64 = 8 * 1024;

/// `HTTP <status>`, then what was asked and a short hint. The status stays
/// first: the web interface recognizes the message by it. A site that is
/// known to turn automated clients away is named, with what works instead
/// (see [`sites`]).
fn http_failure(
    status: reqwest::StatusCode,
    service: Option<&str>,
    url: &Url,
    evidence: &Evidence,
) -> Error {
    let mut message = format!("HTTP {}", status.as_u16());
    match service {
        Some(service) => message.push_str(&format!(" from the {service} service")),
        None => {
            message.push_str(" for ");
            message.push_str(&shown_url(url));
            let hint = status_hint(status.as_u16(), url, evidence.cloudflare_challenge);
            let said = evidence
                .said
                .as_ref()
                .map(|said| format!("the site said: {said}"));
            let parts: Vec<String> = hint.into_iter().chain(said).collect();
            if !parts.is_empty() {
                message.push_str(": ");
                message.push_str(&parts.join("; "));
            }
        }
    }
    Error::Fetch(message)
}

/// Whether a page's status is the site turning the reader away.
fn refusal_status(status: u16) -> bool {
    matches!(status, 401 | 403 | 418 | 429)
}

/// What a page's failed status means for the reader: the site's own advice
/// for a refusal from a site that is known (see [`sites`]), else a short hint.
fn status_hint(status: u16, url: &Url, cloudflare_challenge: bool) -> Option<String> {
    let site = (refusal_status(status) || (status == 503 && cloudflare_challenge))
        .then(|| sites::refusal_hint(url, cloudflare_challenge))
        .flatten();
    match status {
        _ if site.is_some() => site,
        404 | 410 => Some("the page may have been removed or is not public".into()),
        401 | 403 => {
            Some("the site refused access; it may block automated clients or need a login".into())
        }
        429 => Some("rate limited; try again later".into()),
        500..=599 => Some("the site had a server error".into()),
        _ => None,
    }
}

/// The evidence a refused answer gives: its Cloudflare header and, for a
/// client error other than "not found", the words of a JSON body.
fn failure_evidence(response: Response) -> Evidence {
    let cloudflare_challenge = response
        .headers()
        .get("cf-mitigated")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("challenge"));
    let status = response.status().as_u16();
    let said = if matches!(status, 400..=499) && !matches!(status, 404 | 410) {
        let mut bytes = Vec::new();
        response
            .take(EVIDENCE_BYTES)
            .read_to_end(&mut bytes)
            .ok()
            .and_then(|_| sites::json_refusal(&bytes))
    } else {
        None
    };
    Evidence {
        cloudflare_challenge,
        said,
    }
}

/// A browser's `Browser navigation returned HTTP <status>` as the failure a
/// static request reports, so a refused page reads alike on either route and
/// names the site (the browser does not give the answer's words).
fn browser_failure(url: &str, error: Error) -> Error {
    if let Error::Fetch(message) = &error
        && let Some(status) = sites::browser_status(message)
        && let Ok(status) = reqwest::StatusCode::from_u16(status)
        && let Ok(url) = Url::parse(url)
    {
        let evidence = Evidence {
            cloudflare_challenge: message.contains("(bot challenge)"),
            said: None,
        };
        return http_failure(status, None, &url, &evidence);
    }
    error
}

pub(crate) fn body(response: Response) -> Result<Vec<u8>> {
    read_body(response, None)
}

/// The body of a response, or the failure its status reports. `service` names
/// a remote extraction service whose own status is not about the page.
fn read_body(response: Response, service: Option<&str>) -> Result<Vec<u8>> {
    read_body_limited(response, service, MAX_RESPONSE)
}

fn read_body_limited(response: Response, service: Option<&str>, limit: u64) -> Result<Vec<u8>> {
    if !response.status().is_success() {
        let status = response.status();
        let url = response.url().clone();
        let evidence = if service.is_none() {
            failure_evidence(response)
        } else {
            Evidence::default()
        };
        return Err(http_failure(status, service, &url, &evidence));
    }
    let limit_mib = limit >> 20;
    if response.content_length().is_some_and(|n| n > limit) {
        return Err(Error::Fetch(format!("Response exceeds {limit_mib} MiB")));
    }
    crate::platform::read_limited(response, limit)
        .map_err(|e| Error::Fetch(format!("Cannot read HTTP response: {e}")))?
        .ok_or_else(|| Error::Fetch(format!("Response exceeds {limit_mib} MiB")))
}

/// Whether an address is outside the public internet. IPv6 forms that carry
/// an IPv4 address (mapped, compatible, NAT64 and 6to4) are judged by it.
pub(crate) fn is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let [a, b, c, _] = v.octets();
            v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.is_documentation()
                || v.is_multicast()
                || a == 0
                || a >= 240
                || (a == 100 && (64..=127).contains(&b))
                // Benchmarking 198.18.0.0/15 and IETF protocol assignments 192.0.0.0/24.
                || (a == 198 && b & 0xfe == 18)
                || (a == 192 && b == 0 && c == 0)
        }
        IpAddr::V6(v) => {
            let [first, second, third, ..] = v.segments();
            v.is_loopback()
                || v.is_unspecified()
                || v.is_unique_local()
                || v.is_unicast_link_local()
                || v.is_multicast()
                // Site-local fec0::/10, documentation 2001:db8::/32,
                // benchmarking 2001:2::/48 and local-use NAT64 64:ff9b:1::/48.
                || first & 0xffc0 == 0xfec0
                || (first == 0x2001 && second == 0xdb8)
                || (first == 0x2001 && second == 2 && third == 0)
                || (first == 0x64 && second == 0xff9b && third == 1)
                || embedded_ipv4(v).is_some_and(|v| is_private(IpAddr::V4(v)))
        }
    }
}

/// Whether an address is in a benchmarking range (198.18.0.0/15,
/// 2001:2::/48), which TUN proxies (Clash/mihomo, Surge, sing-box) hand out
/// as Fake-IP answers for every public name they carry. Never a LAN, but a
/// name answered with one says nothing about where the proxy will connect.
pub(crate) fn is_proxy_dns(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let [a, b, ..] = v.octets();
            a == 198 && b & 0xfe == 18
        }
        IpAddr::V6(v) => match v.to_ipv4_mapped() {
            Some(v) => is_proxy_dns(IpAddr::V4(v)),
            None => matches!(v.segments(), [0x2001, 2, 0, ..]),
        },
    }
}

fn embedded_ipv4(v: Ipv6Addr) -> Option<Ipv4Addr> {
    let [first, second, third, fourth, fifth, sixth, ..] = v.segments();
    let low = |octets: &[u8]| Ipv4Addr::new(octets[0], octets[1], octets[2], octets[3]);
    if first == 0x2002 {
        Some(low(&v.octets()[2..6]))
    } else if [first, second, third, fourth, fifth, sixth] == [0x64, 0xff9b, 0, 0, 0, 0] {
        Some(low(&v.octets()[12..]))
    } else {
        v.to_ipv4()
    }
}

/// Whether a URL may be sent to a remote extraction service at all: no
/// credential material, no local or private host name, and a host that
/// resolves only to public addresses. `Ok(true)`: the name resolved to a TUN
/// proxy's Fake-IP addresses, which say nothing about the host, so
/// [`Services::public_dns`] must confirm it after consent (it sends the name
/// to a public resolver).
fn remote_target(url: &Url, services: &Services<'_>) -> Result<bool> {
    if policy::credential_material(url) {
        return Err(Error::Fetch(
            "Credentialed URLs cannot be sent to remote extraction services".into(),
        ));
    }
    if (services.private_name)(url) {
        return Err(Error::Fetch(
            "Local URLs cannot be sent to remote extraction services".into(),
        ));
    }
    (services.public_addresses)(url)
}

const PRIVATE_FOR_REMOTE: &str = "Private URLs cannot be sent to remote extraction services";

/// The host's addresses are all public (`Ok(false)`), or public and TUN
/// Fake-IP answers, at least one of them (`Ok(true)`, see [`remote_target`]).
/// An address written in the URL is judged as written.
fn public_addresses(url: &Url) -> Result<bool> {
    let host = url
        .host_str()
        .ok_or_else(|| Error::Fetch("URL has no hostname".into()))?;
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    let addresses: Vec<_> = (host, url.port_or_known_default().unwrap_or(443))
        .to_socket_addrs()
        .map_err(|_| Error::Fetch("Cannot resolve URL hostname for remote policy check".into()))?
        .map(|address| address.ip())
        .collect();
    let named = host.parse::<IpAddr>().is_err();
    let proxy_dns = named && addresses.iter().any(|address| is_proxy_dns(*address));
    if addresses.is_empty()
        || addresses
            .iter()
            .any(|address| is_private(*address) && !(named && is_proxy_dns(*address)))
    {
        return Err(Error::Fetch(PRIVATE_FOR_REMOTE.into()));
    }
    Ok(proxy_dns)
}

/// The public resolver a TUN proxy's Fake-IP answer is checked with
/// (DNS over HTTPS, JSON form), as the reference does.
const PUBLIC_DNS: &str = "https://cloudflare-dns.com/dns-query";

/// [`public_dns_at`] with the public resolver.
fn public_dns(url: &Url) -> Result<()> {
    public_dns_at(url, PUBLIC_DNS)
}

/// Whether `url`'s host, which resolved here to Fake-IP addresses, resolves
/// to public addresses only at `resolver`: its A and AAAA records, two
/// requests of five seconds at most, through the shared proxy decision and
/// without redirects. Only the host name is sent.
fn public_dns_at(url: &Url, resolver: &str) -> Result<()> {
    let unverified = || Error::Fetch("Cannot verify the URL's host through public DNS".into());
    let host = url.host_str().ok_or_else(unverified)?;
    let client = crate::proxy::http(
        crate::trust::client_builder()
            .timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT),
    )?
    .build()
    .map_err(|_| unverified())?;
    let mut addresses = Vec::new();
    for record in [1, 28] {
        let mut query = Url::parse(resolver).map_err(|_| unverified())?;
        query
            .query_pairs_mut()
            .append_pair("name", host)
            .append_pair("type", &record.to_string());
        let response = client
            .get(query)
            .header(reqwest::header::ACCEPT, "application/dns-json")
            .send()
            .ok()
            .filter(|response| response.status().is_success())
            .ok_or_else(unverified)?;
        let mut body = String::new();
        response
            .take(64 * 1024)
            .read_to_string(&mut body)
            .map_err(|_| unverified())?;
        addresses.extend(dns_answers(&body, record).ok_or_else(unverified)?);
    }
    if addresses.is_empty() || addresses.iter().any(|address| is_private(*address)) {
        return Err(Error::Fetch(PRIVATE_FOR_REMOTE.into()));
    }
    Ok(())
}

/// The addresses of `record` type (1 = A, 28 = AAAA) in a DNS JSON answer,
/// or `None` for a failed query or a malformed answer.
fn dns_answers(body: &str, record: u64) -> Option<Vec<IpAddr>> {
    let answer: Value = serde_json::from_str(body).ok()?;
    if answer.get("Status")?.as_u64()? != 0 {
        return None;
    }
    let Some(records) = answer.get("Answer") else {
        return Some(Vec::new());
    };
    let mut addresses = Vec::new();
    for entry in records.as_array()? {
        if entry.get("type")?.as_u64()? != record {
            continue;
        }
        let address: IpAddr = entry.get("data")?.as_str()?.parse().ok()?;
        if address.is_ipv4() != (record == 1) {
            return None;
        }
        addresses.push(address);
    }
    Some(addresses)
}

/// A remote service's failure because the site turned it away, followed by
/// what works instead unless the message says it already.
fn with_what_works(error: Error, url: &Url) -> Error {
    match error {
        Error::Fetch(message)
            if sites::refused_reading(&message) && !sites::says_what_works(&message) =>
        {
            Error::Fetch(format!("{message}; {}", sites::what_works(url)))
        }
        other => other,
    }
}

/// The question for the person at the terminal, naming the page and the
/// services this run may try.
fn consent_request(url: &Url, services: &[Service]) -> consent::ConsentRequest {
    consent::ConsentRequest {
        url: shown_url(url),
        services: services.iter().map(|service| service.name()).collect(),
    }
}

pub(crate) enum FetchContent {
    Document(Document),
    Pdf(DownloadedPdf),
}

pub(crate) struct DownloadedPdf {
    pub bytes: Vec<u8>,
    pub final_url: String,
    pub warnings: Vec<String>,
    pub strategy: &'static str,
}

impl FetchContent {
    fn warnings_mut(&mut self) -> &mut Vec<String> {
        match self {
            Self::Document(document) => &mut document.warnings,
            Self::Pdf(pdf) => &mut pdf.warnings,
        }
    }
}

const MAX_ATTEMPT_REASON_CHARS: usize = 160;

/// Produce a concise, sanitized, single-line failure/fallback reason suitable
/// for persisting in `fetch_attempts` and showing in the workbench UI:
/// - collapses newlines/control chars to single spaces;
/// - strips redundant leading prefixes (`"Fetch failed: "`, etc.);
/// - compacts `"HTTP <status> for <url>: ..."` (avoiding long URLs and query
///   tokens from crowding out or leaking into the reason);
/// - strips userinfo, query parameters, and fragments from any remaining URLs;
/// - drops verbose remediation advice clauses while keeping HTTP status codes,
///   Cloudflare/verification/login/JS/timeout/network/browser error causes;
/// - caps cleanly around 160 characters.
pub fn summarize_attempt_reason(raw: &str) -> String {
    let collapsed = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut text = collapsed.as_str();
    loop {
        let lowered = text.to_ascii_lowercase();
        let stripped = ["fetch failed:", "conversion failed:", "error:"]
            .iter()
            .find_map(|prefix| {
                lowered
                    .starts_with(prefix)
                    .then(|| text[prefix.len()..].trim_start())
            });
        match stripped {
            Some(rest) => text = rest,
            None => break,
        }
    }
    let text = compact_http_status_url(text);
    let text = sanitize_embedded_urls(&text);
    let clauses: Vec<&str> = text.split("; ").collect();
    let kept: Vec<&str> = clauses
        .iter()
        .copied()
        .filter(|clause| !is_remediation_clause(clause))
        .collect();
    let text = if kept.is_empty() {
        text
    } else {
        kept.join("; ")
    };
    if text.chars().count() <= MAX_ATTEMPT_REASON_CHARS {
        return text;
    }
    let mut cut: String = text.chars().take(MAX_ATTEMPT_REASON_CHARS - 1).collect();
    if let Some(space) = cut.rfind(' ')
        && cut[..space].chars().count() >= MAX_ATTEMPT_REASON_CHARS - 28
    {
        cut.truncate(space);
    }
    let trimmed = cut
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ';' | ',' | ':' | '-' | '('));
    let prefix = if trimmed.is_empty() {
        cut.trim_end()
    } else {
        trimmed
    };
    format!("{prefix}…")
}

/// Rewrite leading `"HTTP <3-digit> for http(s)://<url>..."` as
/// `"HTTP <3-digit>..."` so URLs and query parameters never leak or crowd out
/// the diagnostic cue.
fn compact_http_status_url(text: &str) -> String {
    let bytes = text.as_bytes();
    if bytes.len() >= 13
        && text.starts_with("HTTP ")
        && bytes[5..8].iter().all(u8::is_ascii_digit)
        && text[8..].starts_with(" for ")
    {
        let after_for = &text[13..];
        if after_for.starts_with("http://") || after_for.starts_with("https://") {
            let url_end = after_for
                .find(char::is_whitespace)
                .unwrap_or(after_for.len());
            let token = &after_for[..url_end];
            let rest = if token.ends_with(':') {
                &after_for[url_end - 1..]
            } else {
                &after_for[url_end..]
            };
            return format!("{}{}", &text[..8], rest);
        }
    }
    text.to_owned()
}

/// Strip userinfo, query parameters, and fragments from any `http(s)://` URLs
/// embedded in a failure message.
fn sanitize_embedded_urls(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut remaining = input;
    while let Some(pos) = find_http_scheme(remaining) {
        out.push_str(&remaining[..pos]);
        let after = &remaining[pos..];
        let mut end = after
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ',' | ';')
            })
            .unwrap_or(after.len());
        while end > 0 && matches!(after.as_bytes()[end - 1], b'.' | b':') {
            end -= 1;
        }
        let candidate = &after[..end];
        if let Ok(mut parsed) = Url::parse(candidate) {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
            out.push_str(parsed.as_str());
        } else {
            let no_query = candidate.split(['?', '#']).next().unwrap_or(candidate);
            if let Some(scheme_end) = no_query.find("://") {
                let auth_start = scheme_end + 3;
                let rest = &no_query[auth_start..];
                let path_start = rest.find('/').unwrap_or(rest.len());
                let authority = &rest[..path_start];
                let host = authority
                    .rsplit_once('@')
                    .map_or(authority, |(_, host)| host);
                out.push_str(&no_query[..auth_start]);
                out.push_str(host);
                out.push_str(&rest[path_start..]);
            } else {
                out.push_str(no_query);
            }
        }
        remaining = &after[end..];
    }
    out.push_str(remaining);
    out
}

fn find_http_scheme(text: &str) -> Option<usize> {
    match (text.find("https://"), text.find("http://")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn is_remediation_clause(clause: &str) -> bool {
    let lower = clause.trim().to_ascii_lowercase();
    [
        "open the page in your browser",
        "or give the local browser",
        "or attach your running signed-in browser",
        "a running local browser with remote debugging",
        "live browser attach fallback is enabled",
        "a remote reader (",
        "the remote fallback (",
        "install one or set markitai_browser_executable",
        "use -s playwright",
        "set fetch.remote_consent",
        "see 'markitai doctor'",
        "browser challenge fallback is not implemented",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

/// Ordered trace of fetch strategy attempts during one URL fetch, recording
/// each step's outcome (`"ok"` or `"failed"`) and concise sanitized failure reason.
#[derive(Default)]
pub(super) struct Trace(std::cell::RefCell<Vec<crate::FetchAttempt>>);

impl Trace {
    pub(super) fn len(&self) -> usize {
        self.0.borrow().len()
    }

    pub(super) fn record_ok(&self, step: &str) {
        let mut attempts = self.0.borrow_mut();
        if let Some(last) = attempts.last()
            && last.strategy == step
            && last.outcome == "ok"
            && last.code.is_none()
        {
            return;
        }
        attempts.push(crate::FetchAttempt::ok(step));
    }

    pub(super) fn record_ok_code(&self, step: &str, code: &str) {
        let code_opt = (!code.trim().is_empty()).then(|| code.to_owned());
        let mut attempts = self.0.borrow_mut();
        if let Some(last) = attempts.last_mut()
            && last.strategy == step
            && last.outcome == "ok"
        {
            if last.code.is_none() && code_opt.is_some() {
                last.code = code_opt;
            }
            return;
        }
        attempts.push(crate::FetchAttempt::ok_with_code(step, code));
    }

    pub(super) fn record_failed(&self, step: &str, reason: impl AsRef<str>) {
        let summarized = summarize_attempt_reason(reason.as_ref());
        let reason = (!summarized.is_empty()).then_some(summarized);
        let mut attempts = self.0.borrow_mut();
        if let Some(last) = attempts.last_mut()
            && last.strategy == step
            && last.outcome == "failed"
        {
            if last.reason.is_none() && reason.is_some() {
                last.reason = reason;
            }
            return;
        }
        attempts.push(crate::FetchAttempt::failed(step, reason));
    }

    pub(super) fn record_failed_code(&self, step: &str, code: &str, reason: impl AsRef<str>) {
        let summarized = summarize_attempt_reason(reason.as_ref());
        let reason = (!summarized.is_empty()).then_some(summarized);
        let code_opt = (!code.trim().is_empty()).then(|| code.to_owned());
        let mut attempts = self.0.borrow_mut();
        if let Some(last) = attempts.last_mut()
            && last.strategy == step
            && last.outcome == "failed"
        {
            if last.code.is_none() && code_opt.is_some() {
                last.code = code_opt;
            }
            if last.reason.is_none() && reason.is_some() {
                last.reason = reason;
            }
            return;
        }
        attempts.push(crate::FetchAttempt::failed_with_code(step, code, reason));
    }

    pub(super) fn record_error(&self, step: &str, error: &Error) {
        self.record_failed(step, error.to_string());
    }

    /// Promote the last recorded attempt for `step` to `"ok"` with a structured
    /// `code` when no later fallback step ran after it (e.g., keeping a static
    /// JS shell under a static-only order).
    pub(super) fn promote_last_to_ok_code(&self, step: &str, code: &str) {
        let code_opt = (!code.trim().is_empty()).then(|| code.to_owned());
        let mut attempts = self.0.borrow_mut();
        if let Some(last) = attempts.last_mut()
            && last.strategy == step
        {
            last.outcome = "ok".into();
            last.code = code_opt;
            last.reason = None;
        } else {
            attempts.push(crate::FetchAttempt::ok_with_code(step, code));
        }
    }

    #[cfg(test)]
    pub(super) fn replace_last_if(&self, expected: &str, replacement: &str) {
        let mut attempts = self.0.borrow_mut();
        if attempts.last().map(|a| a.strategy.as_str()) == Some(expected) {
            let outcome = attempts.last().unwrap().outcome.clone();
            let len = attempts.len();
            if len >= 2
                && attempts[len - 2].strategy == replacement
                && attempts[len - 2].outcome == outcome
            {
                attempts.pop();
            } else {
                attempts[len - 1].strategy = replacement.to_owned();
            }
        } else if attempts.is_empty() {
            attempts.push(crate::FetchAttempt::ok(replacement));
        }
    }

    pub(super) fn into_attempts(self) -> Vec<crate::FetchAttempt> {
        self.0.into_inner()
    }
}

pub(super) fn outcome_strategy(outcome: &FetchOutcome) -> Option<&str> {
    match &outcome.content {
        FetchContent::Document(document) => document
            .metadata
            .get("fetch_strategy")
            .and_then(Value::as_str)
            .filter(|strategy| !strategy.is_empty()),
        FetchContent::Pdf(pdf) => Some(pdf.strategy),
    }
}

fn browser_step(cfg: &Value) -> &'static str {
    if browser::attach::attach_mode(cfg) == browser::attach::AttachMode::Always {
        "attach"
    } else {
        "playwright"
    }
}

pub(crate) struct FetchOutcome {
    pub content: FetchContent,
    /// Mail downloads that must stay byte-for-byte intact during asset preparation.
    pub original_attachments: HashSet<String>,
    pub cache_hit: bool,
    pub screenshots: Vec<Asset>,
    /// The HTML this process converted the page content from (static or
    /// browser fetch), when it is at most [`MAX_KEPT_HTML`] bytes; or the
    /// DOM of the browser that took the screenshots when nothing else was.
    pub html: Option<String>,
    /// The address `html` was read from.
    pub html_url: Option<String>,
    /// The raw PDF bytes when a static fetch converted a PDF inline without
    /// deferring it (at most [`crate::page_capture::MAX_CAPTURED_PDF_BYTES`]).
    pub pdf: Option<Vec<u8>>,
    /// What the browser showed when it took the page's screenshots.
    pub view: Option<browser::ShotView>,
    /// Whether this outcome was read through an authenticated live browser session
    /// (must never trigger anonymous post-processing requests such as t.co expansion).
    pub authenticated: bool,
    /// Ordered fetch strategies attempted to produce this outcome.
    pub strategy_chain: Vec<String>,
    /// Ordered fetch strategy attempts with per-step outcomes and failure reasons.
    pub strategy_attempts: Vec<crate::FetchAttempt>,
}

/// The largest page HTML an outcome keeps for a caller's snapshot.
pub(crate) const MAX_KEPT_HTML: usize = 10 * 1024 * 1024;

fn kept(html: String) -> Option<String> {
    (html.len() <= MAX_KEPT_HTML).then_some(html)
}

#[cfg(test)]
pub fn fetch(source: &str, cfg: &Value) -> Result<Document> {
    match fetch_with_context(source, cfg, None, true)?.content {
        FetchContent::Document(document) => Ok(document),
        FetchContent::Pdf(_) => Err(Error::Unsupported(
            "The document-only test helper cannot consume deferred PDF bytes".into(),
        )),
    }
}

/// Explicit strategy provenance scopes page-cache keys and suppresses learned
/// routing hints for explicitly selected auto, matching the reference caller.
#[cfg(test)]
fn fetch_with_context(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
) -> Result<FetchOutcome> {
    fetch_with_runtime(
        source,
        cfg,
        explicit_strategy,
        output_available,
        None,
        false,
        false,
    )
}

#[cfg(test)]
pub(crate) fn fetch_with_runtime(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    remote_services_refused: bool,
) -> Result<FetchOutcome> {
    let mut attempts = Vec::new();
    fetch_with_runtime_traced(
        source,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        public_only,
        remote_services_refused,
        &mut attempts,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch_with_runtime_traced(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    remote_services_refused: bool,
    out_attempts: &mut Vec<crate::FetchAttempt>,
) -> Result<FetchOutcome> {
    let mut services = Services::production();
    services.refused = remote_services_refused;
    let trace = Trace::default();
    let result = fetch_with_services_traced(
        source,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        public_only,
        &services,
        &trace,
    );
    let attempts = trace.into_attempts();
    let chain = crate::fetch_chain_from_attempts(&attempts);
    *out_attempts = attempts.clone();
    result.map(|mut outcome| {
        outcome.strategy_chain = chain;
        outcome.strategy_attempts = attempts;
        outcome
    })
}

/// Like [`fetch_with_runtime`] for on-demand Compare capture: always defers
/// PDF responses as raw bytes (`FetchContent::Pdf`) so Compare captures a PDF
/// URL without running full PDF text extraction.
pub(crate) fn fetch_for_capture(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    remote_services_refused: bool,
) -> Result<FetchOutcome> {
    let mut services = Services::production();
    services.refused = remote_services_refused;
    services.defer_pdf = true;
    services.prefer_html = true;
    fetch_with_services(
        source,
        cfg,
        explicit_strategy,
        false,
        runtime,
        public_only,
        &services,
    )
}

/// A remote service as a reader knows it.
pub(crate) fn service_label(service: &str) -> &str {
    match service {
        "defuddle" => "defuddle.md",
        "jina" => "Jina Reader",
        "cloudflare" => "Cloudflare",
        other => other,
    }
}

/// The refusal of a remote strategy or backend in a conversion that may use
/// no remote service (a user token's serve job).
pub(crate) fn refused_service_message(service: &str) -> String {
    format!(
        "{} is not available to a user token's conversion: it never sends its URL to remote services. Choose auto, static or playwright.",
        service_label(service)
    )
}

/// The local fetch after a chosen remote strategy (`-s jina`, a job's
/// strategy) was refused or failed: `auto` with its local steps only
/// (static, then the browser), so the page reaches no other remote service.
/// A page read so carries a warning naming the service and why; when the
/// local steps fail too, their failure leads and the service's follows.
#[allow(clippy::too_many_arguments)]
fn local_after(
    source: &str,
    cfg: &Value,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    services: &Services<'_>,
    strategy: &str,
    failure: Error,
    trace: &Trace,
) -> Result<FetchOutcome> {
    trace.record_error(strategy, &failure);
    let label = service_label(strategy);
    let mut local_cfg = cfg.clone();
    local_cfg["fetch"]["strategy"] = json!("auto");
    let mut local = services.clone();
    local.local_only = true;
    match fetch_with_services_traced(
        source,
        &local_cfg,
        None,
        output_available,
        runtime,
        public_only,
        &local,
        trace,
    ) {
        Ok(mut outcome) => {
            outcome.content.warnings_mut().push(format!(
                "{label}, the chosen strategy, could not read the page ({failure}); it was read locally instead, and no other remote service was asked."
            ));
            Ok(outcome)
        }
        Err(Error::Fetch(local)) => Err(Error::Fetch(format!(
            "{local}; {label}, the chosen strategy, could not read it either ({failure})"
        ))),
        Err(Error::Conversion(local)) => Err(Error::Conversion(format!(
            "{local}; {label}, the chosen strategy, could not read it either ({failure})"
        ))),
        // A local configuration or input problem is its own failure.
        Err(other) => Err(other),
    }
}

/// What a user token's failed `auto` fetch says when its remote fallbacks
/// were left out.
pub(crate) const REMOTE_FALLBACK_SKIPPED: &str = "the remote fallback (defuddle.md, Jina Reader, Cloudflare) was skipped: a user token's conversion never sends its URL to remote services";

/// Strip admin-configured browser identity (cookies, HTTP credentials, extra
/// headers, persistent session mode) before running a user-token (`public_only`)
/// fetch so user tokens can never exfiltrate or exercise admin credentials.
fn strip_browser_identity(cfg: &Value) -> Value {
    let mut sanitized = cfg.clone();
    if let Some(playwright) = sanitized
        .pointer_mut("/fetch/playwright")
        .and_then(Value::as_object_mut)
    {
        playwright.remove("cookies");
        playwright.remove("http_credentials");
        playwright.remove("extra_http_headers");
        playwright.insert("session_mode".into(), json!("isolated"));
        playwright.insert("attach".into(), json!("off"));
    }
    sanitized
}

fn fetch_with_services(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    services: &Services<'_>,
) -> Result<FetchOutcome> {
    let trace = Trace::default();
    let result = fetch_with_services_traced(
        source,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        public_only,
        services,
        &trace,
    );
    let attempts = trace.into_attempts();
    let chain = crate::fetch_chain_from_attempts(&attempts);
    result.map(|mut outcome| {
        outcome.strategy_chain = chain;
        outcome.strategy_attempts = attempts;
        outcome
    })
}

#[allow(clippy::too_many_arguments)]
fn fetch_with_services_traced(
    source: &str,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    services: &Services<'_>,
    trace: &Trace,
) -> Result<FetchOutcome> {
    let url = Url::parse(source).map_err(|_| Error::InvalidInput("Invalid URL".into()))?;
    if !["http", "https"].contains(&url.scheme()) || url.host_str().is_none() {
        return Err(Error::InvalidInput(
            "An HTTP(S) URL with a hostname is required".into(),
        ));
    }
    // A user token's URL job (`public_only`) reaches public addresses only, and
    // its requested host must itself be public. Any fetch of a public host is
    // held to public addresses for the rest of its hops, so a public page can
    // no longer redirect, meta-refresh or navigate into this machine or its
    // network; a deliberately local URL (loopback, LAN) stays unrestricted.
    if public_only && !public_net::url_allowed(&url) {
        return Err(Error::Fetch(public_net::PAGE_REFUSED.into()));
    }
    let sanitized_cfg;
    let cfg = if public_only {
        sanitized_cfg = strip_browser_identity(cfg);
        &sanitized_cfg
    } else {
        cfg
    };
    let _restriction = public_net::restrict(if public_only {
        public_net::Level::PublicOnly
    } else if public_net::public_host(&url) {
        public_net::Level::PublicHost
    } else {
        public_net::Level::Open
    });
    // Capture whether the caller's input URL carried credential material
    // before canonicalizing X tracking/mirror URLs (which strips query params).
    let input_credentialed = policy::credential_material(&url);
    // An X post named through a mirror host answers with a redirect page; fetch the post itself.
    let canonical = formats::canonical_status_url(&url);
    let (url, source) = match &canonical {
        Some(canonical) => (canonical.clone(), canonical.as_str()),
        None => (url, source),
    };
    let mut result = fetch_strategies(
        source,
        url.clone(),
        input_credentialed,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        public_only,
        services,
        trace,
    );
    // Links X left as t.co shortlinks: their destinations. Never expand via
    // anonymous HEAD requests when the document came from an authenticated session,
    // is restricted to local-only fetching, or was already expanded during static fetch.
    if let Ok(FetchOutcome {
        content: FetchContent::Document(document),
        authenticated: false,
        ..
    }) = &mut result
        && !policy::local_only(&url, cfg, &services.vars)
        && document
            .metadata
            .get("fetch_strategy")
            .and_then(Value::as_str)
            != Some("static")
        && shortlinks::is_x_page(&url)
        && let Some(expanded) = shortlinks::expand(&document.markdown)
    {
        document.markdown = expanded;
    }
    result
}

/// [`fetch_with_services`] of the canonical address, under its restriction.
#[allow(clippy::too_many_arguments)]
fn fetch_strategies(
    source: &str,
    url: Url,
    input_credentialed: bool,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    public_only: bool,
    services: &Services<'_>,
    trace: &Trace,
) -> Result<FetchOutcome> {
    let strategy = cfg
        .pointer("/fetch/strategy")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let capture = config::enabled(cfg, "/screenshot/enabled")
        || config::enabled(cfg, "/screenshot/screenshot_only");
    let anonymous = !browser::identity_configured(cfg)
        && url.username().is_empty()
        && url.password().is_none()
        && cfg
            .pointer("/fetch/playwright/session_mode")
            .and_then(Value::as_str)
            .unwrap_or("isolated")
            == "isolated"
        && !url.query_pairs().any(|(key, _)| {
            [
                "token",
                "secret",
                "password",
                "signature",
                "credential",
                "api_key",
            ]
            .iter()
            .any(|part| key.to_ascii_lowercase().contains(part))
        });
    let learn = strategy == "auto" && anonymous;
    let mut learning_unavailable = false;
    let mut learned_route = false;
    let x_video_mirror = XVideoMirror::default_for(input_credentialed, services);
    // A configured priority, or a policy that is off, decides the order instead.
    let mut learned_capture_result: Option<Result<FetchOutcome>> = None;
    if learn
        && explicit_strategy.is_none()
        && policy::learned_routes_apply(&url, cfg)
        && (services.browser_ready)(cfg)
    {
        match spa_domains::take_hint(cfg, &url) {
            Ok(true) if capture => {
                let step = browser_step(cfg);
                learned_capture_result = Some(
                    match fetch_browser(
                        source,
                        cfg,
                        capture,
                        output_available,
                        runtime,
                        Some(x_video_mirror),
                    ) {
                        Ok(outcome) => {
                            trace.record_ok(outcome_strategy(&outcome).unwrap_or(step));
                            Ok(outcome)
                        }
                        Err(error) => past_refusal_with_credentials(
                            source,
                            &url,
                            input_credentialed,
                            cfg,
                            output_available,
                            runtime,
                            services,
                            step,
                            error,
                            trace,
                        ),
                    },
                );
            }
            Ok(true) => learned_route = true,
            Ok(false) => {}
            Err(_) => learning_unavailable = true,
        }
    }
    let mut result = if let Some(learned_result) = learned_capture_result {
        learned_result
    } else {
        match strategy {
            "playwright" => {
                let step = browser_step(cfg);
                match fetch_browser(
                    source,
                    cfg,
                    capture,
                    output_available,
                    runtime,
                    Some(x_video_mirror),
                ) {
                    Ok(outcome) => {
                        trace.record_ok(outcome_strategy(&outcome).unwrap_or(step));
                        Ok(outcome)
                    }
                    Err(error) => {
                        trace.record_error(step, &error);
                        Err(error)
                    }
                }
            }
            // A configured browser identity must not read an anonymous cache entry
            // or send an unauthenticated PDF probe before challenge authentication.
            "auto" if browser::identity_configured(cfg) => {
                let step = browser_step(cfg);
                match fetch_browser(
                    source,
                    cfg,
                    capture,
                    output_available,
                    runtime,
                    Some(x_video_mirror),
                ) {
                    Ok(outcome) => {
                        trace.record_ok(outcome_strategy(&outcome).unwrap_or(step));
                        Ok(outcome)
                    }
                    Err(error) => {
                        trace.record_error(step, &error);
                        Err(error)
                    }
                }
            }
            "auto" if capture => match probe_pdf(source, &url, cfg, explicit_strategy, learn) {
                Ok((Some(outcome), _)) => {
                    trace.record_ok("static");
                    Ok(outcome)
                }
                Ok((None, needs_javascript)) => {
                    require_capture_output(cfg, output_available)?;
                    match fetch_browser_and_learn(
                        source,
                        &url,
                        cfg,
                        true,
                        output_available,
                        learn && needs_javascript,
                        runtime,
                        Some(x_video_mirror),
                    ) {
                        Ok(outcome) => {
                            trace.record_ok(outcome_strategy(&outcome).unwrap_or("playwright"));
                            Ok(outcome)
                        }
                        Err(error) => past_refusal_with_credentials(
                            source,
                            &url,
                            input_credentialed,
                            cfg,
                            output_available,
                            runtime,
                            services,
                            "playwright",
                            error,
                            trace,
                        ),
                    }
                }
                Err(error) => {
                    trace.record_error("static", &error);
                    Err(error)
                }
            },
            "static" if capture => {
                // Explicit static keeps its chosen text representation, even when
                // Chromium is additionally needed for a rendered screenshot.
                let mut outcome = match fetch_static(
                    source,
                    &url,
                    cfg,
                    explicit_strategy,
                    services.defer_pdf,
                    services.prefer_html,
                ) {
                    Ok(outcome) => outcome,
                    Err(error) if visual_only(cfg) && browser_quality_failure(&error) => {
                        trace.record_error("static", &error);
                        require_capture_output(cfg, output_available)?;
                        let step = browser_step(cfg);
                        return match fetch_browser(
                            source,
                            cfg,
                            true,
                            output_available,
                            runtime,
                            Some(x_video_mirror),
                        ) {
                            Ok(outcome) => {
                                trace.record_ok(outcome_strategy(&outcome).unwrap_or(step));
                                Ok(outcome)
                            }
                            Err(browser_error) => {
                                trace.record_error(step, &browser_error);
                                Err(browser_error)
                            }
                        };
                    }
                    Err(error) => {
                        let error = static_javascript_error(error);
                        trace.record_error("static", &error);
                        return Err(error);
                    }
                };
                let static_step = if outcome.cache_hit {
                    outcome_strategy(&outcome).unwrap_or("static").to_owned()
                } else {
                    "static".to_owned()
                };
                if matches!(&outcome.content, FetchContent::Document(_)) {
                    if let Err(error) = require_capture_output(cfg, output_available) {
                        trace.record_error(&static_step, &error);
                        return Err(error);
                    }
                    if let Err(error) = attach_screenshot(source, cfg, &mut outcome, runtime) {
                        trace.record_error(&static_step, &error);
                        return Err(error);
                    }
                }
                trace.record_ok(&static_step);
                Ok(outcome)
            }
            "auto" => auto_chain(
                source,
                &url,
                input_credentialed,
                cfg,
                explicit_strategy,
                output_available,
                runtime,
                learn,
                learned_route,
                services,
                trace,
            ),
            "static" => match fetch_static(
                source,
                &url,
                cfg,
                explicit_strategy,
                services.defer_pdf,
                services.prefer_html,
            ) {
                Ok(outcome) => {
                    let step = if outcome.cache_hit {
                        outcome_strategy(&outcome).unwrap_or("static")
                    } else {
                        "static"
                    };
                    trace.record_ok(step);
                    Ok(outcome)
                }
                Err(error) => {
                    let error = static_javascript_error(error);
                    trace.record_error("static", &error);
                    Err(error)
                }
            },
            // serve refuses the option for a user token; this guards any other
            // way a remote strategy could reach its fetch.
            "defuddle" | "jina" | "cloudflare" if services.refused => {
                let error = Error::Fetch(refused_service_message(strategy));
                trace.record_error(strategy, &error);
                Err(error)
            }
            "defuddle" | "jina" | "cloudflare" => {
                require_capture_output(cfg, output_available)?;
                let service = Service::named(strategy).expect("a remote strategy name");
                // `-s` for this run answers `ask`; a strategy from the
                // configuration does not, and honours local-only patterns.
                let chosen = explicit_strategy == Some(strategy);
                let remote = (|| {
                    services.gate.selected(cfg, &services.vars, chosen, || {
                        consent_request(&url, &[service])
                    })?;
                    if service == Service::Cloudflare {
                        cloudflare::credentials(cfg, &services.vars, true)?
                            .ok_or_else(cloudflare::missing_credentials)?;
                    }
                    if !chosen && policy::local_only(&url, cfg, &services.vars) {
                        return Err(Error::Fetch(format!(
                            "{} cannot fetch a URL that fetch.policy.local_only_patterns (or NO_PROXY) keeps local; use static or playwright, or select it with -s for this run",
                            service.name()
                        )));
                    }
                    if remote_target(&url, services)? {
                        (services.public_dns)(&url)?;
                    }
                    services.gate.strategy(service.name());
                    let document = remote::fetch(service, source, &url, cfg, services)
                        .map_err(|error| with_what_works(error, &url))?;
                    let mut outcome = remote::outcome(document);
                    if capture {
                        attach_screenshot(source, cfg, &mut outcome, runtime)?;
                    }
                    Ok(outcome)
                })();
                match remote {
                    Ok(outcome) => {
                        trace.record_ok(service.name());
                        Ok(outcome)
                    }
                    // A chosen service that was refused or failed: the page is
                    // read locally, and no other remote service is asked. A
                    // configuration or input error stays what it is.
                    Err(error @ (Error::Fetch(_) | Error::Conversion(_)))
                        if chosen && services.local_fallback =>
                    {
                        local_after(
                            source,
                            cfg,
                            output_available,
                            runtime,
                            public_only,
                            services,
                            strategy,
                            error,
                            trace,
                        )
                    }
                    Err(error) => {
                        trace.record_error(service.name(), &error);
                        Err(error)
                    }
                }
            }
            _ => Err(Error::Unsupported(format!(
                "Fetch strategy '{strategy}' is not implemented in this development build"
            ))),
        }
    };
    if matches!(strategy, "auto" | "playwright")
        && !public_only
        && let Err(ref error) = result
        && should_attach_fallback(error)
    {
        match browser::attach::attach_mode(cfg) {
            browser::attach::AttachMode::Fallback => {
                let inventory = browser::attach::inspect_live_browsers();
                if let Some(endpoint) = inventory.live_browsers.into_iter().next() {
                    match fetch_attached_browser_endpoint(
                        &endpoint,
                        source,
                        cfg,
                        capture,
                        output_available,
                        runtime,
                    ) {
                        Ok(outcome) => {
                            trace.record_ok("attach");
                            result = Ok(outcome);
                        }
                        Err(Error::Fetch(message))
                            if message.starts_with("Live browser connection was rejected") =>
                        {
                            trace.record_failed("attach", &message);
                            result = Err(Error::Fetch(message));
                        }
                        Err(attach_error) => {
                            trace.record_error("attach", &attach_error);
                        }
                    }
                } else if !inventory.permission_blocked.is_empty()
                    && let Err(Error::Fetch(message)) = result
                {
                    let note = browser::attach::attach_fallback_permission_note(
                        &inventory.permission_blocked,
                        inventory.debugging_port_open,
                    );
                    result = Err(Error::Fetch(format!("{message}; {note}")));
                } else if let Err(Error::Fetch(message)) = result {
                    result = Err(Error::Fetch(format!(
                        "{message}; {ATTACH_FALLBACK_NO_BROWSER}"
                    )));
                }
            }
            browser::attach::AttachMode::Off => {
                let message = error.to_string();
                if sites::says_what_works(&message)
                    && let Err(Error::Fetch(message)) = result
                {
                    let inventory = browser::attach::inspect_live_browsers();
                    let hint = if !inventory.live_browsers.is_empty() {
                        ATTACH_BROWSER_AVAILABLE
                    } else {
                        ATTACH_BROWSER_HINT
                    };
                    result = Err(Error::Fetch(format!("{message}; {hint}")));
                }
            }
            browser::attach::AttachMode::Always => {}
        }
    }
    if learning_unavailable && let Ok(outcome) = &mut result {
        add_learning_warning(outcome);
    }
    result
}

const ATTACH_FALLBACK_NO_BROWSER: &str = "live browser attach fallback is enabled, but no running browser with remote debugging was found (enable remote debugging at chrome://inspect/#remote-debugging)";
const ATTACH_BROWSER_AVAILABLE: &str = "a running local browser with remote debugging was detected: retry with --attach fallback (or 'markitai config set fetch.playwright.attach fallback')";
const ATTACH_BROWSER_HINT: &str = "or attach your running signed-in browser: enable remote debugging at chrome://inspect/#remote-debugging and run with --attach fallback (or 'markitai config set fetch.playwright.attach fallback')";

const LEARNING_WARNING: &str =
    "Learned browser-domain store is unavailable; routing knowledge could not be used or saved.";
/// The page asks for JavaScript in its visible text.
const JS_REQUIRED: &str = "The page needs JavaScript to show its content";
/// The page has no text of its own and builds its content with scripts.
const JS_EMPTY: &str = "The page has no text without JavaScript";
/// Static extraction kept the little text there was, and the page's markup
/// says it is rendered by scripts.
const JS_SHELL: &str = "The page needs JavaScript to show most of its content, so this text may be incomplete; use -s playwright, or the default auto strategy with Chrome or Chromium installed, to render it.";
const STATIC_NEEDS_JAVASCRIPT: &str =
    "The page needs JavaScript; use -s playwright or the default auto strategy";
const NO_BROWSER_FOR_JAVASCRIPT: &str = "The page needs JavaScript, and no local browser (Chrome or Chromium) was found; install one or set MARKITAI_BROWSER_EXECUTABLE (see 'markitai doctor')";

fn needs_javascript(error: &Error) -> bool {
    matches!(error, Error::Fetch(reason) if reason == JS_REQUIRED || reason == JS_EMPTY)
}

/// An explicit `static` fetch cannot render the page; say what to use.
fn static_javascript_error(error: Error) -> Error {
    if needs_javascript(&error) {
        Error::Fetch(STATIC_NEEDS_JAVASCRIPT.into())
    } else {
        error
    }
}

/// What `auto` makes of its static result with only the local steps (see
/// [`chain::run`]). A page that needs JavaScript goes to the local browser,
/// learning the authority when the page said so in its own text; one that
/// merely looks like a script-rendered shell keeps its static text, with a
/// warning, whenever the browser is missing or fails.
#[cfg(test)]
fn auto_result(
    result: Result<FetchOutcome>,
    browser_ready: impl FnOnce() -> bool,
    render: impl FnOnce(bool) -> Result<FetchOutcome>,
) -> Result<FetchOutcome> {
    let mut result = Some(result);
    let browser_ready = std::cell::Cell::new(Some(browser_ready));
    let mut render = Some(render);
    chain::run(
        &[policy::Step::Static, policy::Step::Browser],
        chain::Attempts {
            static_fetch: &mut || result.take().expect("one static result"),
            browser_ready: &|| browser_ready.take().expect("asked once")(),
            browser_strategy: "playwright",
            render: &mut |learn| render.take().expect("rendered once")(learn),
            remote_ready: &mut |_| chain::Readiness::SkipAll(None),
            remote: &mut |_| unreachable!("no remote step"),
            what_works: String::new(),
        },
    )
}

/// The order `auto` tries for this URL, with what the host knows about the
/// user's configuration: consent, and whether `fetch.fallback_patterns` was
/// written (the contract's default list is not applied).
fn auto_order(
    url: &Url,
    cfg: &Value,
    learned_route: bool,
    services: &Services<'_>,
) -> Vec<policy::Step> {
    policy::order(
        url,
        cfg,
        &policy::Facts {
            vars: &services.vars,
            learned_route,
            remote_possible: services.gate.peek(cfg, &services.vars) != Some(false),
            private_name: (services.private_name)(url),
            fallback_patterns: services.gate.fallback_patterns_configured(),
        },
    )
}

/// `auto` for an anonymous page without a capture: the strategy order of
/// [`policy::order`], local steps first, remote services after them when
/// consent and the target allow.
#[allow(clippy::too_many_arguments)]
fn auto_chain(
    source: &str,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    learn: bool,
    learned_route: bool,
    services: &Services<'_>,
    trace: &Trace,
) -> Result<FetchOutcome> {
    chain_after(
        source,
        url,
        input_credentialed,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        learn,
        learned_route,
        services,
        None,
        trace,
    )
}

/// `auto` for a page whose capture the local browser was turned away from
/// (`refusal`, a verification page): the remote services of the strategy
/// order may still read its text, as after any local failure, when consent
/// and the target allow. The browser is not asked again, and nothing it was
/// shown is kept. Any other failure stays what it was.
#[cfg(test)]
fn past_refusal(
    source: &str,
    url: &Url,
    cfg: &Value,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    services: &Services<'_>,
    refusal: Error,
) -> Result<FetchOutcome> {
    let trace = Trace::default();
    let result = past_refusal_with_credentials(
        source,
        url,
        false,
        cfg,
        output_available,
        runtime,
        services,
        browser_step(cfg),
        refusal,
        &trace,
    );
    let attempts = trace.into_attempts();
    let chain = crate::fetch_chain_from_attempts(&attempts);
    result.map(|mut outcome| {
        outcome.strategy_chain = chain;
        outcome.strategy_attempts = attempts;
        outcome
    })
}

#[allow(clippy::too_many_arguments)]
fn past_refusal_with_credentials(
    source: &str,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    services: &Services<'_>,
    prior_step: &str,
    refusal: Error,
    trace: &Trace,
) -> Result<FetchOutcome> {
    if !matches!(&refusal, Error::Fetch(message) if sites::refusal_page(message))
        || browser::identity_configured(cfg)
    {
        trace.record_error(prior_step, &refusal);
        return Err(refusal);
    }
    chain_after(
        source,
        url,
        input_credentialed,
        cfg,
        None,
        output_available,
        runtime,
        false,
        false,
        services,
        Some(refusal),
        trace,
    )
}

/// The `auto` chain; with `rendered`, the local steps already ran and the
/// browser failed so, and only the remote steps remain.
#[allow(clippy::too_many_arguments)]
fn chain_after(
    source: &str,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    learn: bool,
    learned_route: bool,
    services: &Services<'_>,
    rendered: Option<Error>,
    trace: &Trace,
) -> Result<FetchOutcome> {
    chain_after_with_vxtwitter_traced(
        source,
        url,
        input_credentialed,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        learn,
        learned_route,
        services,
        rendered,
        default_vxtwitter_api(),
        trace,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn chain_after_with_vxtwitter(
    source: &str,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    learn: bool,
    learned_route: bool,
    services: &Services<'_>,
    rendered: Option<Error>,
    vxtwitter_api: Option<&str>,
) -> Result<FetchOutcome> {
    let trace = Trace::default();
    let result = chain_after_with_vxtwitter_traced(
        source,
        url,
        input_credentialed,
        cfg,
        explicit_strategy,
        output_available,
        runtime,
        learn,
        learned_route,
        services,
        rendered,
        vxtwitter_api,
        &trace,
    );
    let attempts = trace.into_attempts();
    let chain = crate::fetch_chain_from_attempts(&attempts);
    result.map(|mut outcome| {
        outcome.strategy_chain = chain;
        outcome.strategy_attempts = attempts;
        outcome
    })
}

#[allow(clippy::too_many_arguments)]
fn chain_after_with_vxtwitter_traced(
    source: &str,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    learn: bool,
    learned_route: bool,
    services: &Services<'_>,
    rendered: Option<Error>,
    vxtwitter_api: Option<&str>,
    trace: &Trace,
) -> Result<FetchOutcome> {
    let mut steps = auto_order(url, cfg, learned_route, services);
    // A user token's job: the remote readers are off for it.
    let remote_left_out = services.refused && steps.iter().any(|step| step.remote().is_some());
    if services.refused || services.local_only {
        steps.retain(|step| step.remote().is_none());
    }
    let mut rendered = rendered;
    let browser_ran = rendered.is_some();
    if browser_ran {
        steps.retain(|step| step.remote().is_some());
        steps.insert(0, policy::Step::Browser);
    }
    let remote: Vec<Service> = steps.iter().filter_map(|step| step.remote()).collect();
    // The target and consent are settled once, at the first remote step.
    let mut settled: Option<std::result::Result<(), Option<String>>> = None;
    let x_tombstone_tried = std::cell::Cell::new(false);
    let browser_name = browser_step(cfg);
    let result = chain::run_traced(
        &steps,
        chain::Attempts {
            static_fetch: &mut || match fetch_static(
                source,
                url,
                cfg,
                explicit_strategy,
                services.defer_pdf,
                services.prefer_html,
            ) {
                Err(error)
                    if !x_tombstone_tried.get()
                        && matches!(&error, Error::Fetch(message) if sites::is_x_login_refusal(message)) =>
                {
                    x_tombstone_tried.set(true);
                    match try_x_tombstone_fallback_at(
                        vxtwitter_api,
                        url,
                        input_credentialed,
                        cfg,
                        services,
                        "static",
                        &error,
                        trace,
                    ) {
                        Some(outcome) => Ok(outcome),
                        None => Err(error),
                    }
                }
                other => other,
            },
            browser_ready: &|| browser_ran || (services.browser_ready)(cfg),
            browser_strategy: browser_name,
            render: &mut |javascript_said| {
                let x_video_mirror = XVideoMirror {
                    vxtwitter_api,
                    fxtwitter_api: default_fxtwitter_api(),
                    input_credentialed,
                    services,
                };
                let result = match rendered.take() {
                    Some(failure) => Err(failure),
                    None => fetch_browser_and_learn(
                        source,
                        url,
                        cfg,
                        false,
                        output_available,
                        learn && javascript_said,
                        runtime,
                        Some(x_video_mirror),
                    ),
                };
                match result {
                    Err(error)
                        if !x_tombstone_tried.get()
                            && matches!(&error, Error::Fetch(message) if sites::is_x_login_refusal(message)) =>
                    {
                        x_tombstone_tried.set(true);
                        match try_x_tombstone_fallback_at(
                            vxtwitter_api,
                            url,
                            input_credentialed,
                            cfg,
                            services,
                            browser_name,
                            &error,
                            trace,
                        ) {
                            Some(outcome) => Ok(outcome),
                            None => Err(error),
                        }
                    }
                    other => other,
                }
            },
            remote_ready: &mut |service| {
                if service == Service::Cloudflare && !cloudflare::configured(cfg, &services.vars) {
                    return chain::Readiness::SkipService;
                }
                let settled = settled.get_or_insert_with(|| {
                    let proxy_dns =
                        remote_target(url, services).map_err(|error| Some(error.to_string()))?;
                    let available: Vec<Service> = remote
                        .iter()
                        .copied()
                        .filter(|service| {
                            *service != Service::Cloudflare
                                || cloudflare::configured(cfg, &services.vars)
                        })
                        .collect();
                    if services
                        .gate
                        .fallback(cfg, &services.vars, || consent_request(url, &available))
                    {
                        // Only after consent: the check sends the host name
                        // to a public resolver.
                        if proxy_dns {
                            (services.public_dns)(url).map_err(|error| Some(error.to_string()))?;
                        }
                        Ok(())
                    } else {
                        Err(None)
                    }
                });
                match settled {
                    Ok(()) => chain::Readiness::Ready,
                    Err(reason) => chain::Readiness::SkipAll(reason.clone()),
                }
            },
            remote: &mut |service| {
                remote::fetch(service, source, url, cfg, services).map(remote::outcome)
            },
            what_works: sites::what_works(url),
        },
        trace,
    );
    match result {
        // Said where it mattered: the local strategies did not get the page.
        Err(error) if remote_left_out => Err(chain::remote_skipped(error)),
        // Remote fetching stays opt-in: a failure a remote reader could have
        // repaired says how to allow one, when the user has not allowed it
        // (the default `always` not written, or an `ask` not answered yes)
        // and the order would try one for this URL.
        Err(error) if remote_could_help(url, cfg, learned_route, services) => {
            Err(chain::with_opt_in(error))
        }
        result => result,
    }
}

/// Whether allowing remote fallback (`fetch.remote_consent: always`) would
/// make `auto` try a remote service for this URL: the user has neither
/// allowed nor refused it, the host can act on a written `always`, and the
/// order keeps a remote step once consent is given (no local or private
/// host, local-only pattern, credential material or local priority).
fn remote_could_help(url: &Url, cfg: &Value, learned_route: bool, services: &Services<'_>) -> bool {
    !services.refused
        && !services.local_only
        && services.gate.could_opt_in(cfg, &services.vars)
        && policy::order(
            url,
            cfg,
            &policy::Facts {
                vars: &services.vars,
                learned_route,
                remote_possible: true,
                private_name: (services.private_name)(url),
                fallback_patterns: services.gate.fallback_patterns_configured(),
            },
        )
        .iter()
        .any(|step| step.remote().is_some())
}

fn add_learning_warning(outcome: &mut FetchOutcome) {
    let warnings = outcome.content.warnings_mut();
    if !warnings.iter().any(|warning| warning == LEARNING_WARNING) {
        warnings.push(LEARNING_WARNING.into());
    }
}

#[allow(clippy::too_many_arguments)]
fn fetch_browser_and_learn(
    source: &str,
    url: &Url,
    cfg: &Value,
    capture: bool,
    output_available: bool,
    learn: bool,
    runtime: Option<&crate::BrowserRuntime>,
    mirror: Option<XVideoMirror<'_>>,
) -> Result<FetchOutcome> {
    let response = browser::fetch_with_runtime(source, cfg, capture, runtime)
        .map_err(|error| browser_failure(source, error))?;
    // A challenge or still-unrendered shell is not evidence that this domain
    // has a usable browser representation. PDFs never teach HTML routing.
    let admissible = learn
        && matches!(&response, browser::BrowserResponse::Page(page) if html_rejection(url, &page.html).is_none());
    let mut outcome =
        browser_response_outcome_with_mirror(response, cfg, output_available, mirror)?;
    if admissible
        && matches!(&outcome.content, FetchContent::Document(document) if !document.markdown.trim().is_empty())
        && spa_domains::record_success(cfg, url).is_err()
    {
        add_learning_warning(&mut outcome);
    }
    Ok(outcome)
}

fn require_capture_output(cfg: &Value, output_available: bool) -> Result<()> {
    if visual_only(cfg) && !config::enabled(cfg, "/llm/enabled") && !output_available {
        return Err(Error::InvalidInput(
            "Screenshot-only conversion without LLM requires output_dir to retain captured images"
                .into(),
        ));
    }
    Ok(())
}

fn visual_only(cfg: &Value) -> bool {
    config::enabled(cfg, "/screenshot/screenshot_only")
        && !(config::enabled(cfg, "/llm/enabled") && config::enabled(cfg, "/llm/pure"))
}

fn browser_quality_failure(error: &Error) -> bool {
    match error {
        Error::Fetch(message) => {
            message == JS_REQUIRED
                || message == JS_EMPTY
                || message.contains("HTML challenge page cannot be extracted")
                || message.contains(sites::VERIFICATION_PAGE)
                || message == "URL returned no extractable content"
        }
        Error::Conversion(message) => message == "HTML contains no extractable content",
        _ => false,
    }
}

fn fetch_browser_response(
    source: &str,
    cfg: &Value,
    capture: bool,
    runtime: Option<&crate::BrowserRuntime>,
) -> Result<(browser::BrowserResponse, bool, bool)> {
    if browser::attach::attach_mode(cfg) == browser::attach::AttachMode::Always {
        let response = browser::attach::fetch_attached(
            source,
            cfg,
            capture,
            runtime.is_some_and(|r| r.compare_screenshots),
        )?;
        Ok((response, true, true))
    } else {
        let response = browser::fetch_with_runtime(source, cfg, capture, runtime)?;
        Ok((response, browser::identity_configured(cfg), false))
    }
}

fn attach_screenshot(
    source: &str,
    cfg: &Value,
    outcome: &mut FetchOutcome,
    runtime: Option<&crate::BrowserRuntime>,
) -> Result<()> {
    match fetch_browser_response(source, cfg, true, runtime) {
        // A verification or error page is not the page: no screenshot of it.
        Ok((browser::BrowserResponse::Page(page), _, _)) if browser_refusal(&page).is_some() => {
            let refusal = browser_refusal(&page).expect("a refusal");
            if visual_only(cfg) {
                return Err(Error::Fetch(refusal));
            }
            let warning = if refusal
                .starts_with("The server returned an HTTP success response containing a ")
            {
                "The browser was shown an error page instead of the page, so no screenshot was kept; open the page itself to compare."
            } else {
                "The browser was shown a verification page instead of the page, so no screenshot was kept; open the page itself to compare."
            };
            outcome.content.warnings_mut().push(warning.into());
        }
        Ok((browser::BrowserResponse::Page(page), authenticated, _)) => {
            outcome.authenticated |= authenticated;
            outcome.screenshots = page.screenshots;
            outcome.view = page.view;
            // The text came from elsewhere; the page this browser loaded
            // stands in when no other HTML was kept, so the kept page and
            // the screenshots show the same load.
            if outcome.html.is_none()
                && let Some(html) = kept(page.html)
            {
                outcome.html = Some(html);
                outcome.html_url = Some(page.final_url);
            }
            outcome.content.warnings_mut().extend(page.warnings);
        }
        Ok((browser::BrowserResponse::Pdf(_), _, _)) if visual_only(cfg) => {
            return Err(Error::Fetch("Browser received a PDF instead of the selected webpage; use the playwright strategy to convert that PDF".into()));
        }
        Ok((browser::BrowserResponse::Pdf(_), _, _)) => outcome.content.warnings_mut().push(
            "Browser received a PDF instead of a webpage screenshot; retained the selected text representation.".into(),
        ),
        Err(error) if visual_only(cfg) => return Err(error),
        Err(_) => outcome
            .content
            .warnings_mut()
            .push("Browser screenshot failed; retained the selected text representation.".into()),
    }
    Ok(())
}

/// Only site refusals (verification/CAPTCHA, login wall, bot challenge, HTTP 401/403/418/429,
/// or explicit Cloudflare/bot-challenge HTTP 503) trigger automatic fallback to the user's
/// running signed-in browser. Ordinary HTTP 503 server errors stay excluded.
fn should_attach_fallback(error: &Error) -> bool {
    match error {
        Error::Fetch(message) => {
            sites::refusal_page(message)
                || message.starts_with(CHALLENGE_PAGE)
                || message.contains("Cloudflare bot check")
                || message.contains("(bot challenge)")
                || (message.starts_with("HTTP 503 ") && sites::says_what_works(message))
                || message.starts_with("HTTP 401 ")
                || message.starts_with("HTTP 403 ")
                || message.starts_with("HTTP 418 ")
                || message.starts_with("HTTP 429 ")
                || message.starts_with("Browser navigation returned HTTP 401")
                || message.starts_with("Browser navigation returned HTTP 403")
                || message.starts_with("Browser navigation returned HTTP 418")
                || message.starts_with("Browser navigation returned HTTP 429")
        }
        _ => false,
    }
}

fn fetch_attached_browser_endpoint(
    endpoint: &browser::attach::LiveBrowserEndpoint,
    source: &str,
    cfg: &Value,
    capture: bool,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
) -> Result<FetchOutcome> {
    // Always treat attached-browser outcomes as authenticated: never forward URLs
    // to third-party X mirrors or run anonymous supplementary API requests.
    browser_response_outcome_inner(
        browser::attach::fetch_attached_with_endpoint(
            endpoint,
            source,
            cfg,
            capture,
            runtime.is_some_and(|r| r.compare_screenshots),
        )
        .map_err(|error| browser_failure(source, error))?,
        cfg,
        output_available,
        None,
        true,
        true,
    )
}

fn fetch_browser(
    source: &str,
    cfg: &Value,
    capture: bool,
    output_available: bool,
    runtime: Option<&crate::BrowserRuntime>,
    mirror: Option<XVideoMirror<'_>>,
) -> Result<FetchOutcome> {
    let (response, authenticated, used_attach) =
        fetch_browser_response(source, cfg, capture, runtime)
            .map_err(|error| browser_failure(source, error))?;
    browser_response_outcome_inner(
        response,
        cfg,
        output_available,
        if authenticated { None } else { mirror },
        authenticated,
        used_attach,
    )
}

#[cfg(test)]
fn browser_response_outcome(
    response: browser::BrowserResponse,
    cfg: &Value,
    output_available: bool,
) -> Result<FetchOutcome> {
    browser_response_outcome_inner(response, cfg, output_available, None, false, false)
}

fn browser_response_outcome_with_mirror(
    response: browser::BrowserResponse,
    cfg: &Value,
    output_available: bool,
    mirror: Option<XVideoMirror<'_>>,
) -> Result<FetchOutcome> {
    browser_response_outcome_inner(response, cfg, output_available, mirror, false, false)
}

fn browser_response_outcome_inner(
    response: browser::BrowserResponse,
    cfg: &Value,
    output_available: bool,
    mirror: Option<XVideoMirror<'_>>,
    authenticated: bool,
    used_attach: bool,
) -> Result<FetchOutcome> {
    let strategy = if used_attach { "attach" } else { "playwright" };
    match response {
        browser::BrowserResponse::Page(page) => {
            require_capture_output(cfg, output_available)?;
            browser_outcome_inner(page, cfg, mirror, authenticated, strategy)
        }
        browser::BrowserResponse::Pdf(pdf) => Ok(FetchOutcome {
            content: FetchContent::Pdf(DownloadedPdf {
                bytes: pdf.bytes,
                final_url: pdf.final_url,
                warnings: pdf.warnings,
                strategy,
            }),
            original_attachments: Default::default(),
            cache_hit: false,
            screenshots: Vec::new(),
            html: None,
            html_url: None,
            pdf: None,
            view: None,
            authenticated,
            strategy_chain: Vec::new(),
            strategy_attempts: Vec::new(),
        }),
    }
}

/// The failure a page the browser drew is when it is no page: a site's
/// verification or login page, or a bot challenge on any site.
fn browser_refusal(page: &browser::BrowserPage) -> Option<String> {
    let url = Url::parse(&page.final_url).ok()?;
    let shown = sites::Shown::html(&url, &page.html);
    if let Some(message) = shown.site_refusal().and_then(sites::Refusal::message) {
        return Some(message);
    }
    matches!(shown.notice(), Some(sites::Refusal::Challenge))
        .then(|| sites::challenge_message(&url))
        .or_else(|| shown.error_page())
}

#[cfg(test)]
fn browser_outcome(page: browser::BrowserPage, cfg: &Value) -> Result<FetchOutcome> {
    browser_outcome_inner(page, cfg, None, false, "playwright")
}

#[cfg(test)]
fn browser_outcome_with_mirror(
    page: browser::BrowserPage,
    cfg: &Value,
    mirror: Option<XVideoMirror<'_>>,
) -> Result<FetchOutcome> {
    browser_outcome_inner(page, cfg, mirror, false, "playwright")
}

fn browser_outcome_inner(
    page: browser::BrowserPage,
    cfg: &Value,
    mirror: Option<XVideoMirror<'_>>,
    authenticated: bool,
    strategy: &'static str,
) -> Result<FetchOutcome> {
    // Neither its copy nor its screenshot is kept.
    if let Some(message) = browser_refusal(&page) {
        return Err(Error::Fetch(message));
    }
    let visual_only = visual_only(cfg);
    let mut extras = String::new();
    let mut mirror_video_used = false;
    // Layer B: same-origin X GraphQL video payloads already observed by the
    // browser session (zero extra requests, works with or without cookies).
    if let Some(script) = page.x_video_script.as_deref() {
        extras.push_str(script);
    }
    // Same-origin static SSR fallback when Layer B yielded no MP4 variants.
    if !authenticated
        && extras.is_empty()
        && let Some(scripts) = x_video_data(&page.final_url, &page.html, cfg)
    {
        extras.push_str(&scripts);
    }
    // Layer A: authorized public mirror backfill for missing video direct links
    // only (preserves Playwright's post text, comments, and Compare snapshot).
    if !authenticated
        && extras.is_empty()
        && has_x_video_placeholder(&page.html)
        && !page.html.contains("video/mp4")
        && let Some(mirror) = mirror
        && let Ok(parsed_url) = Url::parse(&page.final_url)
        && x_tombstone_fallback_allowed(
            &parsed_url,
            mirror.input_credentialed,
            cfg,
            mirror.services,
        )
        && let Some(script) =
            x_mirror_video_script(&parsed_url, mirror.vxtwitter_api, mirror.fxtwitter_api)
    {
        extras.push_str(&script);
        mirror_video_used = true;
    }
    if !authenticated
        && let Ok(parsed_url) = Url::parse(&page.final_url)
        && enrichment_allowed(&parsed_url, cfg, true)
    {
        if let Some(script) = youtube::transcript_script(&parsed_url, &page.html) {
            extras.push_str(&script);
        }
        if let Some(script) = bilibili::video_script(&parsed_url) {
            extras.push_str(&script);
        }
        if let Some(script) = c2_wiki::page_script(&parsed_url) {
            extras.push_str(&script);
        }
    }
    let with_extras = (!extras.is_empty()).then(|| format!("{}{extras}", page.html));
    let html = with_extras.as_deref().unwrap_or(&page.html);
    let mut document = match formats::extract_html(html, Some(&page.final_url)) {
        Err(Error::Conversion(message))
            if message == "HTML contains no extractable content"
                && visual_only
                && !page.screenshots.is_empty() =>
        {
            Document::default()
        }
        result => result?,
    };
    if document.markdown.trim().is_empty() && !(visual_only && !page.screenshots.is_empty()) {
        return Err(Error::Fetch(
            "Browser returned no extractable content".into(),
        ));
    }
    if !page.title.is_empty() {
        document
            .metadata
            .entry("title")
            .or_insert_with(|| json!(page.title));
    }
    document
        .metadata
        .insert("fetch_strategy".into(), json!(strategy));
    document.metadata.insert("renderer".into(), json!(strategy));
    document.metadata.insert(
        "source_url".into(),
        json!(output::redact_url(&page.final_url)),
    );
    document.warnings.extend(page.warnings);
    if mirror_video_used {
        document.warnings.push(X_VIDEO_MIRROR_NOTICE.into());
    }
    Ok(FetchOutcome {
        content: FetchContent::Document(document),
        original_attachments: Default::default(),
        cache_hit: false,
        screenshots: page.screenshots,
        html: kept(page.html),
        html_url: Some(page.final_url),
        pdf: None,
        view: page.view,
        authenticated,
        strategy_chain: Vec::new(),
        strategy_attempts: Vec::new(),
    })
}

fn has_x_video_placeholder(html: &str) -> bool {
    html.contains("<video")
        || html.contains("amplify_video_thumb/")
        || html.contains("ext_tw_video_thumb/")
        || html.contains("tweet_video_thumb/")
}

/// The video files of an X post the browser drew. Its player streams each
/// video from a browser-local `blob:` address, and the page's scripts that
/// named the files are gone once it has run; the post's server-rendered page,
/// which the static strategy reads, may still have them. One request for it,
/// without the browser's identity, bounded in time and size; any failure
/// leaves the videos as their posters (or delegates to Layer A mirror backfill).
fn x_video_data(final_url: &str, html: &str, cfg: &Value) -> Option<String> {
    if cfg!(test) {
        return None;
    }
    const LIMIT: u64 = 8 * 1024 * 1024;
    let url = Url::parse(final_url).ok()?;
    let status = formats::status_address(&url).filter(|status| {
        status.host_str() == Some("x.com") && status.path().contains("/status/")
    })?;
    if !enrichment_allowed(&status, cfg, true)
        || !has_x_video_placeholder(html)
        || html.contains("video/mp4")
    {
        return None;
    }
    let client = enrichment_client(15, |hop| {
        hop.scheme() == "https"
            && hop.host_str().is_some_and(|h| {
                matches!(h, "x.com" | "www.x.com" | "twitter.com" | "www.twitter.com")
            })
    })
    .ok()?;
    let response = client
        .get(status)
        .header(reqwest::header::ACCEPT, "text/html")
        .send()
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    response.take(LIMIT).read_to_end(&mut bytes).ok()?;
    let scripts = formats::video_data_scripts(&String::from_utf8_lossy(&bytes));
    (!scripts.is_empty()).then_some(scripts)
}

const VXTWITTER_API: &str = "https://api.vxtwitter.com";
const FXTWITTER_API: &str = "https://api.fxtwitter.com";
const VXTWITTER_MAX_RESPONSE: u64 = 4 << 20;
const VXTWITTER_NOTICE: &str = "X gated this post behind a login prompt, so it was read via the public X mirror (api.vxtwitter.com). Set fetch.remote_consent: never or pass --no-remote-fetch to disable external fallbacks.";
const X_VIDEO_MIRROR_NOTICE: &str = "X video direct links were resolved via public X mirror fallback because the page omitted MP4 streams. Set fetch.remote_consent: never or pass --no-remote-fetch to disable external fallbacks.";

/// Base API for the public X tombstone mirror; disabled in unit tests so tests
/// never reach the real network (unit tests pass a loopback origin explicitly).
fn default_vxtwitter_api() -> Option<&'static str> {
    if cfg!(test) {
        None
    } else {
        Some(VXTWITTER_API)
    }
}

/// Secondary public X mirror API (FxTwitter) for Layer A video-link backfill;
/// disabled in unit tests unless supplied explicitly.
fn default_fxtwitter_api() -> Option<&'static str> {
    if cfg!(test) {
        None
    } else {
        Some(FXTWITTER_API)
    }
}

#[derive(Clone, Copy)]
struct XVideoMirror<'a> {
    vxtwitter_api: Option<&'a str>,
    fxtwitter_api: Option<&'a str>,
    input_credentialed: bool,
    services: &'a Services<'a>,
}

impl<'a> XVideoMirror<'a> {
    fn default_for(input_credentialed: bool, services: &'a Services<'a>) -> Self {
        Self {
            vxtwitter_api: default_vxtwitter_api(),
            fxtwitter_api: default_fxtwitter_api(),
            input_credentialed,
            services,
        }
    }
}

/// Fetch missing X video `(poster, mp4)` direct links from an authorized public
/// X mirror (`api.vxtwitter.com`, falling back to `api.fxtwitter.com`). Never
/// alters post text, comments, or the stored Compare snapshot.
fn x_mirror_video_script(
    url: &Url,
    vxtwitter_api: Option<&str>,
    fxtwitter_api: Option<&str>,
) -> Option<String> {
    for base_api in [vxtwitter_api, fxtwitter_api].into_iter().flatten() {
        if let Some(script) = fetch_x_mirror_video_script(base_api, url) {
            return Some(script);
        }
    }
    None
}

fn fetch_x_mirror_video_script(base_api: &str, url: &Url) -> Option<String> {
    let (user, id) = x_status_parts(url)?;
    let endpoint = Url::parse(&format!(
        "{}/{user}/status/{id}",
        base_api.trim_end_matches('/')
    ))
    .ok()?;
    let expected_scheme = endpoint.scheme().to_owned();
    if expected_scheme != "https" && !(cfg!(test) && expected_scheme == "http") {
        return None;
    }
    let expected_host = endpoint.host_str()?.to_owned();
    let expected_port = endpoint.port();
    let client = enrichment_client(10, move |hop| {
        hop.scheme() == expected_scheme
            && hop.port() == expected_port
            && hop
                .host_str()
                .is_some_and(|h| h.eq_ignore_ascii_case(&expected_host))
    })
    .ok()?;
    let response = client
        .get(endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    response
        .take(VXTWITTER_MAX_RESPONSE)
        .read_to_end(&mut bytes)
        .ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let pairs = formats::extract_x_videos_from_json(&text);
    formats::encode_x_video_script(&pairs)
}

/// The `(user, id)` of a canonical X `/status/<id>` URL; `None` for `/article/`
/// or any non-X URL.
fn x_status_parts(url: &Url) -> Option<(String, String)> {
    let canonical = formats::status_address(url)?;
    if canonical.host_str() != Some("x.com") {
        return None;
    }
    let segments: Vec<&str> = canonical
        .path_segments()?
        .filter(|segment| !segment.is_empty())
        .collect();
    match segments.as_slice() {
        [user, "status", id] => Some(((*user).to_owned(), (*id).to_owned())),
        _ => None,
    }
}

/// Whether X's unauthenticated login tombstone on `url` may fall back to the
/// public X mirror (`api.vxtwitter.com`). Respects every opt-out and local-only
/// privacy boundary: `--no-remote-fetch`, `fetch.remote_consent: never`,
/// `MARKITAI_NO_REMOTE_FETCH`, user-token `serve` jobs, local-only fallback,
/// `fetch.policy.local_only_patterns`, `NO_PROXY`, configured browser identity,
/// URL credentials, and non-public hosts/DNS.
fn x_tombstone_fallback_allowed(
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    services: &Services<'_>,
) -> bool {
    if x_status_parts(url).is_none()
        || input_credentialed
        || services.refused
        || services.local_only
        || browser::identity_configured(cfg)
        || consent::hard_off(&services.vars)
        || consent::configured(cfg) == consent::Consent::Never
        || policy::local_only(url, cfg, &services.vars)
    {
        return false;
    }
    match remote_target(url, services) {
        Ok(true) => (services.public_dns)(url).is_ok(),
        Ok(false) => true,
        Err(_) => false,
    }
}

/// Try reading an X login/age-restricted tombstone post through `base_api`
/// (`api.vxtwitter.com`), returning `None` if disallowed or if the mirror fails
/// so the caller keeps the original error or continues to consented remote
/// readers.
#[allow(clippy::too_many_arguments)]
fn try_x_tombstone_fallback_at(
    base_api: Option<&str>,
    url: &Url,
    input_credentialed: bool,
    cfg: &Value,
    services: &Services<'_>,
    prior_step: &str,
    error: &Error,
    trace: &Trace,
) -> Option<FetchOutcome> {
    let base_api = base_api?;
    if !matches!(error, Error::Fetch(message) if sites::is_x_login_refusal(message)) {
        return None;
    }
    if !x_tombstone_fallback_allowed(url, input_credentialed, cfg, services) {
        return None;
    }
    trace.record_error(prior_step, error);
    match fetch_x_vxtwitter_from(base_api, url, cfg) {
        Ok(outcome) => {
            trace.record_ok("vxtwitter");
            Some(outcome)
        }
        Err(vx_error) => {
            trace.record_error("vxtwitter", &vx_error);
            None
        }
    }
}

/// Fetch an X status JSON document from `base_api/<user>/status/<id>` (respects
/// proxy and `public_net` rules via [`client`]) and convert it into Markitai's
/// X social-post Markdown and frontmatter format.
fn fetch_x_vxtwitter_from(base_api: &str, url: &Url, cfg: &Value) -> Result<FetchOutcome> {
    let (user, id) =
        x_status_parts(url).ok_or_else(|| Error::Fetch("Not a canonical X status URL".into()))?;
    let endpoint = format!("{}/{user}/status/{id}", base_api.trim_end_matches('/'));
    let timeout = cfg
        .pointer("/fetch/timeout")
        .and_then(Value::as_u64)
        .unwrap_or(30)
        .clamp(1, 600);
    let client = client(timeout)?;
    let response = send(
        client
            .get(endpoint)
            .header(reqwest::header::ACCEPT, "application/json"),
    )?;
    let bytes = read_body_limited(response, Some("vxtwitter"), VXTWITTER_MAX_RESPONSE)?;
    let mut document = parse_vxtwitter_document(&bytes, url)?;
    document
        .metadata
        .insert("fetch_strategy".into(), json!("vxtwitter"));
    document.warnings.push(VXTWITTER_NOTICE.into());
    Ok(remote::outcome(document))
}

fn host_matches(host: &str, allowed: &str) -> bool {
    let host = host.trim_end_matches('.');
    host.eq_ignore_ascii_case(allowed)
        || (host.len() > allowed.len()
            && host[host.len() - allowed.len()..].eq_ignore_ascii_case(allowed)
            && host.as_bytes()[host.len() - allowed.len() - 1] == b'.')
}

fn vxtwitter_media_url(value: Option<&str>) -> Option<String> {
    let trimmed = value?.trim();
    let parsed = Url::parse(trimmed).ok()?;
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.port().is_some()
    {
        return None;
    }
    let host = parsed.host_str()?;
    (host_matches(host, "pbs.twimg.com") || host_matches(host, "video.twimg.com"))
        .then(|| parsed.into())
}

fn vxtwitter_quote_url(value: Option<&str>) -> Option<Url> {
    let trimmed = value?.trim();
    let parsed = Url::parse(trimmed).ok()?;
    if parsed.scheme() != "https" {
        return None;
    }
    let host = parsed.host_str()?;
    if !host_matches(host, "x.com") && !host_matches(host, "twitter.com") {
        return None;
    }
    formats::status_address(&parsed)
}

fn vxtwitter_original_image(url: &str) -> String {
    let Ok(mut parsed) = Url::parse(url) else {
        return url.to_owned();
    };
    if parsed.host_str() != Some("pbs.twimg.com") || !parsed.path().starts_with("/media/") {
        return url.to_owned();
    }
    let mut pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    let uploaded = |extension: &str| {
        ["jpg", "jpeg", "png"]
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
    };
    let known = pairs
        .iter()
        .any(|(key, value)| key == "format" && uploaded(value))
        || parsed
            .path()
            .rsplit_once('.')
            .is_some_and(|(_, extension)| uploaded(extension));
    if let Some((_, size)) = pairs.iter_mut().find(|(key, _)| key == "name") {
        if known {
            "orig".clone_into(size);
        } else if ["thumb", "tiny", "small", "medium"].contains(&size.as_str()) {
            "large".clone_into(size);
        } else {
            return url.to_owned();
        }
    } else if known {
        pairs.push(("name".into(), "orig".into()));
    } else {
        return url.to_owned();
    }
    parsed.query_pairs_mut().clear().extend_pairs(pairs);
    parsed.into()
}

fn vxtwitter_clean_alt(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('\\', "\\\\")
        .replace('[', "\\[")
        .replace(']', "\\]")
}

fn vxtwitter_text(post: &Value) -> Option<String> {
    let raw = post
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| {
            let article = post.get("article")?.as_object()?;
            let mut parts = Vec::new();
            if let Some(title) = article
                .get("title")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                parts.push(format!("# {}", title.replace('#', "\\#")));
            }
            if let Some(preview) = article
                .get("preview_text")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                parts.push(preview.to_owned());
            }
            (!parts.is_empty()).then(|| parts.join("\n\n"))
        })?;
    let paragraphs: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    (!paragraphs.is_empty()).then(|| paragraphs.join("\n\n"))
}

fn vxtwitter_media(post: &Value) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut add = |line: String| {
        if !lines.contains(&line) {
            lines.push(line);
        }
    };
    let is_pbs = |url: &str| {
        Url::parse(url)
            .ok()
            .and_then(|u| u.host_str().map(|host| host_matches(host, "pbs.twimg.com")))
            .unwrap_or(false)
    };
    if let Some(items) = post
        .get("media_extended")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        for item in items {
            let kind = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_ascii_lowercase();
            let media_url = vxtwitter_media_url(item.get("url").and_then(Value::as_str));
            let thumb_url = vxtwitter_media_url(item.get("thumbnail_url").and_then(Value::as_str));
            let alt = item
                .get("altText")
                .and_then(Value::as_str)
                .map(vxtwitter_clean_alt)
                .unwrap_or_default();
            match kind.as_str() {
                "image" | "photo" => {
                    if let Some(photo) = media_url {
                        let photo = vxtwitter_original_image(&photo);
                        add(format!("![{alt}]({})", formats::link_destination(&photo)));
                    }
                }
                "video" | "gif" => {
                    let label = if kind == "gif"
                        || media_url
                            .as_deref()
                            .is_some_and(|file| file.contains("/tweet_video/"))
                    {
                        "GIF"
                    } else {
                        "Video"
                    };
                    match (thumb_url, media_url) {
                        (Some(poster), Some(file)) => add(format!(
                            "[![{label}]({})]({})",
                            formats::link_destination(&poster),
                            formats::link_destination(&file)
                        )),
                        (Some(poster), None) => {
                            add(format!(
                                "![{label}]({})",
                                formats::link_destination(&poster)
                            ));
                        }
                        (None, Some(file)) => {
                            add(format!("[{label}]({})", formats::link_destination(&file)));
                        }
                        (None, None) => {}
                    }
                }
                _ => {
                    if let Some(url) = media_url {
                        if is_pbs(&url) {
                            let photo = vxtwitter_original_image(&url);
                            add(format!("![{alt}]({})", formats::link_destination(&photo)));
                        } else {
                            add(format!("[Media]({})", formats::link_destination(&url)));
                        }
                    }
                }
            }
        }
        return lines;
    }
    if let Some(urls) = post.get("mediaURLs").and_then(Value::as_array) {
        for raw in urls.iter().filter_map(Value::as_str) {
            let Some(url) = vxtwitter_media_url(Some(raw)) else {
                continue;
            };
            if is_pbs(&url) {
                let photo = vxtwitter_original_image(&url);
                add(format!("![]({})", formats::link_destination(&photo)));
            } else if url.contains("/tweet_video/") {
                add(format!("[GIF]({})", formats::link_destination(&url)));
            } else {
                add(format!("[Video]({})", formats::link_destination(&url)));
            }
        }
    }
    lines
}

fn vxtwitter_id_date(id: &str) -> Option<String> {
    let id: u64 = id.parse().ok()?;
    if id < 30_000_000_000 {
        return None;
    }
    let millis = i64::try_from((id >> 22) + 1_288_834_974_657).ok()?;
    chrono::DateTime::from_timestamp_millis(millis).map(|time| time.date_naive().to_string())
}

fn vxtwitter_published(post: &Value, fallback_id: Option<&str>) -> Option<String> {
    if let Some(epoch) = post.get("date_epoch").and_then(Value::as_i64)
        && let Some(time) = chrono::DateTime::from_timestamp(epoch, 0)
    {
        return Some(time.date_naive().to_string());
    }
    if let Some(date) = post.get("date").and_then(Value::as_str).map(str::trim) {
        if let Ok(time) = chrono::DateTime::parse_from_str(date, "%a %b %d %H:%M:%S %z %Y") {
            return Some(time.date_naive().to_string());
        }
        if let Ok(time) = chrono::DateTime::parse_from_rfc3339(date) {
            return Some(time.date_naive().to_string());
        }
    }
    post.get("tweetID")
        .and_then(Value::as_str)
        .or(fallback_id)
        .and_then(vxtwitter_id_date)
}

fn vxtwitter_author(post: &Value, fallback_url: Option<&Url>) -> (Option<String>, Option<String>) {
    let name = post
        .get("user_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let handle = post
        .get("user_screen_name")
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_start_matches('@'))
        .filter(|s| !s.is_empty())
        .map(|s| format!("@{s}"))
        .or_else(|| {
            let (user, _) = x_status_parts(fallback_url?)?;
            (!["i", "web"].contains(&user.as_str())).then(|| format!("@{user}"))
        });
    (name, handle)
}

fn vxtwitter_quote_block(qrt: &Value, qrt_url: Option<&str>) -> Option<String> {
    let link = vxtwitter_quote_url(qrt_url)
        .or_else(|| vxtwitter_quote_url(qrt.get("tweetURL").and_then(Value::as_str)));
    let (name, handle) = vxtwitter_author(qrt, link.as_ref());
    let who = match (&name, &handle) {
        (Some(name), Some(handle)) => format!("{name} {handle}"),
        (Some(one), None) | (None, Some(one)) => one.clone(),
        (None, None) => String::new(),
    };
    let mut header = String::new();
    if !who.is_empty() {
        header.push_str("**");
        header.push_str(&who.replace('*', "\\*"));
        header.push_str("**");
    }
    if let Some(date) = vxtwitter_published(qrt, None) {
        if !header.is_empty() {
            header.push_str(" · ");
        }
        header.push_str(&date);
    }
    let mut lines = Vec::new();
    if !header.is_empty() {
        lines.push(header);
    }
    lines.extend(vxtwitter_blocks(qrt, false));
    if let Some(url) = link {
        lines.push(format!(
            "[{url}]({})",
            formats::link_destination(url.as_str())
        ));
    }
    if lines.is_empty() {
        return None;
    }
    Some(
        lines
            .join("\n\n")
            .lines()
            .map(|line| {
                if line.is_empty() {
                    ">".to_owned()
                } else {
                    format!("> {line}")
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

fn vxtwitter_blocks(post: &Value, allow_quote: bool) -> Vec<String> {
    let mut blocks = Vec::new();
    if let Some(text) = vxtwitter_text(post) {
        blocks.push(text);
    }
    blocks.extend(vxtwitter_media(post));
    if allow_quote
        && let Some(qrt) = post.get("qrt").filter(|value| value.is_object())
        && let Some(quote) = vxtwitter_quote_block(qrt, post.get("qrtURL").and_then(Value::as_str))
    {
        blocks.push(quote);
    }
    blocks
}

fn parse_vxtwitter_document(bytes: &[u8], url: &Url) -> Result<Document> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|_| Error::Fetch("The vxtwitter reader returned invalid JSON".into()))?;
    if !value.is_object() {
        return Err(Error::Fetch(
            "The vxtwitter reader returned an unexpected response".into(),
        ));
    }
    let post = if value
        .get("text")
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
        && value
            .get("media_extended")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty)
        && value
            .get("mediaURLs")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty)
        && value.get("qrt").is_none_or(Value::is_null)
        && let Some(retweet) = value.get("retweet").filter(|v| v.is_object())
    {
        retweet
    } else {
        &value
    };
    let blocks = vxtwitter_blocks(post, true);
    if blocks.is_empty() {
        return Err(Error::Fetch(
            "The vxtwitter reader returned no extractable post content".into(),
        ));
    }
    let fallback_id = x_status_parts(url).map(|(_, id)| id);
    let (name, handle) = vxtwitter_author(post, Some(url));
    let mut metadata = serde_json::Map::new();
    let who = handle.clone().or_else(|| name.clone());
    if let Some(who) = &who {
        metadata.insert("title".into(), format!("Post by {who} on X").into());
        metadata.insert("author".into(), who.clone().into());
    }
    if let (Some(name), Some(_)) = (&name, &handle) {
        metadata.insert("author_name".into(), name.clone().into());
    }
    metadata.insert("site".into(), "X (Twitter)".into());
    if let Some(date) = vxtwitter_published(post, fallback_id.as_deref()) {
        metadata.insert("published".into(), date.into());
    }
    if let Some(plain) = post
        .get("text")
        .and_then(Value::as_str)
        .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|text| !text.is_empty())
    {
        let mut description: String = plain.chars().take(200).collect();
        description.truncate(description.trim_end().len());
        metadata.insert("description".into(), Value::String(description));
    }
    metadata.insert("content_profile".into(), "social_post".into());
    Ok(Document {
        markdown: blocks.join("\n\n"),
        metadata,
        ..Default::default()
    })
}

const STATIC_ACCEPT: &str = "text/markdown, text/html;q=0.9, */*;q=0.5";
const CAPTURE_ACCEPT: &str = "text/html, application/xhtml+xml, application/pdf;q=0.9, */*;q=0.5";
const CACHE_WARNING: &str =
    "Persistent URL fetch cache is unavailable; caching could not be completed.";

struct StaticPage {
    content: FetchContent,
    original_attachments: HashSet<String>,
    cache_eligible: bool,
    final_url: String,
    etag: Option<String>,
    last_modified: Option<String>,
    /// Where a nearly empty page sent the reader with a `<meta>` refresh
    /// within two seconds; `content` is then only a placeholder.
    refresh: Option<Url>,
    /// The HTML `content` was converted from (see `FetchOutcome::html`).
    html: Option<String>,
    /// The raw PDF bytes when a PDF was converted inline (see `FetchOutcome::pdf`).
    pdf: Option<Vec<u8>>,
}

/// Meta refreshes followed after one request.
const MAX_REFRESHES: usize = 5;

/// Follow `<meta http-equiv="refresh">` pages, which a browser would have left
/// at once, the way HTTP redirects are followed: only to http(s) URLs, with no
/// credentials (the request carries none, even to the same origin), and a
/// bounded number of times. The cache validators of the first response do
/// not describe the page that was finally read, so none are kept.
fn follow_meta_refresh(
    client: &Client,
    page: &mut StaticPage,
    defer_pdf: bool,
    accept: &str,
    cfg: &Value,
) -> Result<()> {
    let mut hops = 0;
    while let Some(target) = page.refresh.take() {
        hops += 1;
        if hops > MAX_REFRESHES {
            return Err(Error::Fetch(format!(
                "Too many <meta> refresh redirects (more than {MAX_REFRESHES})"
            )));
        }
        let level = public_net::level();
        if level != public_net::Level::Open
            && !public_net::hop_allowed(&target, level == public_net::Level::PublicHost)
        {
            return Err(Error::Fetch(public_net::PAGE_REFUSED.into()));
        }
        *page = decode_static(
            send(client.get(target).header(reqwest::header::ACCEPT, accept))?,
            defer_pdf,
            cfg,
        )?;
        page.etag = None;
        page.last_modified = None;
    }
    Ok(())
}

fn cache_warning(content: &mut FetchContent, unavailable: bool) {
    if unavailable {
        content.warnings_mut().push(CACHE_WARNING.into());
    }
}

fn cached_document(entry: fetch_cache::Entry) -> Document {
    let mut metadata = entry.metadata;
    if let Some(title) = entry.title {
        metadata.entry("title").or_insert_with(|| title.into());
    }
    metadata.insert("fetch_strategy".into(), entry.strategy_used.into());
    Document {
        markdown: entry.content,
        metadata,
        ..Default::default()
    }
}

fn fetch_static(
    source: &str,
    url: &Url,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    always_defer_pdf: bool,
    prefer_html: bool,
) -> Result<FetchOutcome> {
    let defer = always_defer_pdf || defer_pdf(cfg);
    let accept = if prefer_html {
        CAPTURE_ACCEPT
    } else {
        STATIC_ACCEPT
    };
    let cache = fetch_cache::Cache::from_config(cfg);
    let mut cache_unavailable = false;
    let entry = match cache
        .as_ref()
        .map(|cache| cache.get(source, explicit_strategy))
    {
        Some(Ok(entry)) => entry.filter(|entry| !entry.content.trim().is_empty()),
        Some(Err(_)) => {
            cache_unavailable = true;
            None
        }
        None => None,
    };
    let entry = match entry {
        Some(entry)
            if entry.etag.as_deref().is_none_or(str::is_empty)
                && entry.last_modified.as_deref().is_none_or(str::is_empty) =>
        {
            // The store enforces TTL and updates access time on reads.
            let mut content = FetchContent::Document(cached_document(entry));
            cache_warning(&mut content, cache_unavailable);
            return Ok(FetchOutcome {
                content,
                original_attachments: Default::default(),
                cache_hit: true,
                screenshots: Vec::new(),
                html: None,
                html_url: None,
                pdf: None,
                view: None,
                authenticated: false,
                strategy_chain: Vec::new(),
                strategy_attempts: Vec::new(),
            });
        }
        entry => entry,
    };

    let client = page_client()?;
    let mut fresh = None;
    if let Some(entry) = entry {
        let mut request = client
            .get(url.clone())
            .header(reqwest::header::ACCEPT, accept);
        if let Some(etag) = &entry.etag {
            request = request.header(reqwest::header::IF_NONE_MATCH, etag);
        }
        if let Some(modified) = &entry.last_modified {
            request = request.header(reqwest::header::IF_MODIFIED_SINCE, modified);
        }
        if let Ok(response) = request.send() {
            if response.status() == reqwest::StatusCode::NOT_MODIFIED {
                if let Some(cache) = &cache {
                    cache_unavailable |= cache.touch(source, explicit_strategy).is_err();
                }
                let mut content = FetchContent::Document(cached_document(entry));
                cache_warning(&mut content, cache_unavailable);
                return Ok(FetchOutcome {
                    content,
                    original_attachments: Default::default(),
                    cache_hit: true,
                    screenshots: Vec::new(),
                    html: None,
                    html_url: None,
                    pdf: None,
                    view: None,
                    authenticated: false,
                    strategy_chain: Vec::new(),
                    strategy_attempts: Vec::new(),
                });
            }
            // A failed status, unreadable body or unusable extracted page takes
            // the same unconditional path as a failed conditional request.
            fresh = decode_static(response, defer, cfg).ok();
        }
    }
    let mut page = match fresh {
        Some(page) => page,
        None => {
            match get_page(&client, url, accept).and_then(|resp| decode_static(resp, defer, cfg)) {
                Ok(page) => page,
                Err(err) => {
                    if reddit_error_eligible(&err)
                        && enrichment_allowed(url, cfg, false)
                        && let Some(mut doc) = reddit::fallback_document(url)
                    {
                        doc.metadata
                            .insert("fetch_strategy".into(), json!("static"));
                        StaticPage {
                            content: FetchContent::Document(doc),
                            original_attachments: Default::default(),
                            cache_eligible: true,
                            final_url: url.to_string(),
                            etag: None,
                            last_modified: None,
                            refresh: None,
                            html: None,
                            pdf: None,
                        }
                    } else {
                        return Err(err);
                    }
                }
            }
        }
    };
    follow_meta_refresh(&client, &mut page, defer, accept, cfg)?;
    // An X page is stored with its shortlinks' destinations.
    if let FetchContent::Document(document) = &mut page.content
        && Url::parse(&page.final_url).is_ok_and(|url| shortlinks::is_x_page(&url))
        && let Some(expanded) = shortlinks::expand(&document.markdown)
    {
        document.markdown = expanded;
    }
    let html_url = page.html.as_ref().map(|_| page.final_url.clone());
    let input_has_secrets = crate::output::redact_url(source) != source
        || !url.username().is_empty()
        || url.password().is_some();
    if let Some(cache) = cache {
        if page.cache_eligible
            && !input_has_secrets
            && let FetchContent::Document(document) = &page.content
            && document.assets.is_empty()
            && document.warnings.is_empty()
        {
            let entry = fetch_cache::Entry {
                content: document.markdown.clone(),
                metadata: document.metadata.clone(),
                strategy_used: "static".into(),
                title: document
                    .metadata
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                final_url: Some(crate::output::redact_url(&page.final_url)),
                etag: page.etag,
                last_modified: page.last_modified,
                ..Default::default()
            };
            cache_unavailable |= cache.set(source, explicit_strategy, &entry).is_err();
        } else {
            // A successfully changed representation must not leave an old
            // validator or still-fresh TTL row able to replay different content.
            cache_unavailable |= cache.remove(source, explicit_strategy).is_err();
        }
    }
    cache_warning(&mut page.content, cache_unavailable);
    Ok(FetchOutcome {
        content: page.content,
        original_attachments: page.original_attachments,
        cache_hit: false,
        screenshots: Vec::new(),
        html: page.html,
        html_url,
        pdf: page.pdf,
        view: None,
        authenticated: false,
        strategy_chain: Vec::new(),
        strategy_attempts: Vec::new(),
    })
}

fn header_text(response: &Response, name: reqwest::header::HeaderName) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
}

fn response_charset(content_type: &str) -> Option<&str> {
    content_type.split(';').find_map(|parameter| {
        let (key, value) = parameter.trim().split_once('=')?;
        key.trim()
            .eq_ignore_ascii_case("charset")
            .then_some(value.trim())
    })
}

/// The text of a response body and an optional warning about its encoding.
///
/// HTML follows a BOM, then the declarations its bytes fit and, failing them,
/// detection (see `formats::decode_fetched_html`). Plain text follows a BOM,
/// then the HTTP charset, then UTF-8, and malformed sequences become
/// replacement characters.
fn decode_text<'a>(
    bytes: &'a [u8],
    content_type: &str,
    html: bool,
) -> (std::borrow::Cow<'a, str>, Option<String>) {
    let charset = response_charset(content_type);
    if html {
        return formats::decode_fetched_html(bytes, charset);
    }
    let encoding = charset
        .and_then(|label| {
            encoding_rs::Encoding::for_label(label.trim_matches(['\"', '\'']).as_bytes())
        })
        .unwrap_or(encoding_rs::UTF_8);
    (encoding.decode(bytes).0, None)
}

/// The failure a challenge page reads as.
pub(super) const CHALLENGE_PAGE: &str =
    "HTML challenge page cannot be extracted; browser challenge fallback is not implemented";

/// The failure for markup that is a challenge page or only asks for
/// JavaScript (see [`sites::Shown::notice`]).
fn html_rejection(url: &Url, html: &str) -> Option<&'static str> {
    sites::Shown::html(url, html)
        .notice()
        .and_then(notice_failure)
}

/// What a page's markup shows in place of its content, as the workbench
/// names it: `verification` or `login` for a known site's page, `challenge`
/// for a bot check, `javascript` for a page that only asks for JavaScript.
pub(crate) fn shown_instead(url: &Url, html: &str) -> Option<&'static str> {
    let shown = sites::Shown::html(url, html);
    match shown.site_refusal().or_else(|| shown.notice())? {
        sites::Refusal::Verification(_) => Some("verification"),
        sites::Refusal::Login(_) => Some("login"),
        sites::Refusal::Challenge => Some("challenge"),
        sites::Refusal::JavaScript => Some("javascript"),
    }
}

/// What a challenge or a JavaScript notice reads as for a local reader.
fn notice_failure(refusal: sites::Refusal) -> Option<&'static str> {
    match refusal {
        sites::Refusal::Challenge => Some(CHALLENGE_PAGE),
        sites::Refusal::JavaScript => Some(JS_REQUIRED),
        sites::Refusal::Verification(_) | sites::Refusal::Login(_) => None,
    }
}

fn defer_pdf(cfg: &Value) -> bool {
    // These policies must reach the configured PDF reader even without media.
    matches!(
        cfg.pointer("/security/pdf_sanitize")
            .and_then(Value::as_str),
        Some("off" | "remove")
    ) || config::enabled(cfg, "/ocr/enabled")
        || config::enabled(cfg, "/screenshot/enabled")
        || config::enabled(cfg, "/screenshot/screenshot_only")
        || config::keeps_page_markers(cfg)
}

struct StaticResponse {
    effective_url: Url,
    content_type: String,
    mime: String,
    etag: Option<String>,
    last_modified: Option<String>,
    cacheable: bool,
    bytes: Vec<u8>,
}

fn response_is_cacheable(response: &Response, effective_url: &Url) -> bool {
    if !effective_url.username().is_empty()
        || effective_url.password().is_some()
        || crate::output::redact_url(effective_url.as_str()) != effective_url.as_str()
    {
        return false;
    }
    for header in response.headers().get_all(reqwest::header::CACHE_CONTROL) {
        let Ok(value) = header.to_str() else {
            continue;
        };
        for directive in value.split(',') {
            let token = directive
                .split('=')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if matches!(token.as_str(), "private" | "no-store") {
                return false;
            }
        }
    }
    true
}

impl StaticResponse {
    fn read(response: Response) -> Result<Self> {
        let effective_url = response.url().clone();
        let cacheable = response_is_cacheable(&response, &effective_url);
        let content_type =
            header_text(&response, reqwest::header::CONTENT_TYPE).unwrap_or_default();
        let mime = content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let etag = header_text(&response, reqwest::header::ETAG);
        let last_modified = header_text(&response, reqwest::header::LAST_MODIFIED);
        let bytes = body(response)?;
        Ok(Self {
            effective_url,
            content_type,
            mime,
            etag,
            last_modified,
            cacheable,
            bytes,
        })
    }

    fn kind(&self) -> StaticKind {
        // A few download servers use a default text type even for a PDF.
        // Preserve literal examples unless the complete envelope is present.
        if matches!(
            self.mime.as_str(),
            "text/html" | "text/plain" | "application/xhtml+xml"
        ) && formats::pdf_envelope(&self.bytes)
        {
            return StaticKind::Pdf;
        }
        let prefix = self
            .bytes
            .strip_prefix(b"\xef\xbb\xbf")
            .unwrap_or(&self.bytes)
            .trim_ascii_start();
        // Explicit text keeps literal HTML/PDF examples; actual HTML remains
        // authoritative even when a download URL or PDF MIME says otherwise.
        let explicit_text = self.mime.starts_with("text/") && !self.mime.contains("html");
        let html_start = prefix
            .get(..14)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"<!doctype html"))
            || prefix
                .get(..5)
                .is_some_and(|b| b.eq_ignore_ascii_case(b"<html"));
        if self.mime.contains("html")
            || (html_start && (!explicit_text || self.raw_html_file(prefix)))
        {
            StaticKind::Html
        } else if let Some(extension) = self.text_format() {
            StaticKind::Format(extension)
        } else if self.mime.starts_with("text/") && !self.mime.contains("xml") {
            StaticKind::Text
        } else if !self.mime.starts_with("text/") && self.binary_pdf() {
            StaticKind::Pdf
        } else {
            StaticKind::Other
        }
    }

    /// Raw-file hosts can serve complete HTML files as plain text. Require
    /// both the filename and closing tag before interpreting literal markup.
    fn raw_html_file(&self, prefix: &[u8]) -> bool {
        let tag_len = if prefix.starts_with(b"<!") { 14 } else { 5 };
        self.mime == "text/plain"
            && prefix
                .get(tag_len)
                .is_some_and(|&b| b == b'>' || b.is_ascii_whitespace())
            && std::path::Path::new(self.effective_url.path())
                .extension()
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("htm") || ext.eq_ignore_ascii_case("html")
                })
            && self
                .bytes
                .trim_ascii_end()
                .last_chunk::<7>()
                .is_some_and(|end| end.eq_ignore_ascii_case(b"</html>"))
    }

    /// The local reader a text response is read with, as a file of that
    /// extension would be: a CSV, TSV, reStructuredText, Org, LaTeX or
    /// notebook type, or one of those extensions on the URL's path when the
    /// type is the generic `text/plain` that raw-file hosts give every text
    /// file. Plain text, Markdown, JSON and XML keep their own handling.
    fn text_format(&self) -> Option<&'static str> {
        const BY_EXTENSION: [&str; 7] = ["csv", "tsv", "rst", "org", "tex", "latex", "ipynb"];
        let declared = match self.mime.as_str() {
            "text/csv" | "application/csv" | "text/comma-separated-values" => Some("csv"),
            "text/tab-separated-values" => Some("tsv"),
            "text/x-rst" | "text/prs.fallenstein.rst" => Some("rst"),
            "text/org" | "text/x-org" => Some("org"),
            "text/x-tex" | "application/x-tex" => Some("tex"),
            "text/x-latex" | "application/x-latex" => Some("latex"),
            "application/x-ipynb+json" => Some("ipynb"),
            _ => None,
        };
        declared.or_else(|| {
            if self.mime != "text/plain" {
                return None;
            }
            let extension = std::path::Path::new(self.effective_url.path())
                .extension()?
                .to_str()?
                .to_ascii_lowercase();
            BY_EXTENSION.into_iter().find(|known| *known == extension)
        })
    }

    /// The document a text response in a format a local reader knows
    /// becomes: the reader's result, from the body decoded with the
    /// declared charset (without one, the reader detects the encoding as
    /// for a local file). A body the reader rejects stays text.
    fn read_text_format(&self, extension: &str) -> Document {
        let declared_charset = self.content_type.split(';').skip(1).any(|parameter| {
            parameter
                .split_once('=')
                .is_some_and(|(key, _)| key.trim().eq_ignore_ascii_case("charset"))
        });
        let bytes = if declared_charset {
            std::borrow::Cow::Owned(
                decode_text(&self.bytes, &self.content_type, false)
                    .0
                    .into_owned()
                    .into_bytes(),
            )
        } else {
            std::borrow::Cow::Borrowed(self.bytes.as_slice())
        };
        formats::extract_bytes_with_attachments(bytes, extension)
            .map(|(doc, _)| doc)
            .unwrap_or_else(|_| Document {
                markdown: decode_text(&self.bytes, &self.content_type, false)
                    .0
                    .into_owned(),
                ..Default::default()
            })
    }

    fn is_pdf(&self) -> bool {
        self.kind() == StaticKind::Pdf
    }

    /// Check bytes before HTML decoding or a raw-text fallback could mask
    /// a corrupt response. A declared UTF-16 can legitimately contain NULs.
    fn check_text_body(&self) -> Result<()> {
        if let Err(error) = formats::check_text(&self.bytes, "txt") {
            let wide = response_charset(&self.content_type)
                .and_then(|label| {
                    encoding_rs::Encoding::for_label(label.trim_matches(['"', '\'']).as_bytes())
                })
                .is_some_and(|e| e == encoding_rs::UTF_16LE || e == encoding_rs::UTF_16BE);
            if !wide || formats::binary_signature(&self.bytes).is_some() {
                return Err(Error::Fetch(format!("Invalid text response. {error}")));
            }
            let (decoded, _) = decode_text(&self.bytes, &self.content_type, false);
            formats::check_text(decoded.as_bytes(), "txt")
                .map_err(|e| Error::Fetch(e.to_string()))?;
        }
        Ok(())
    }

    fn binary_pdf(&self) -> bool {
        // An authoritative MIME is a representation change even when its bytes
        // are malformed. Its later reader failure must not replay cached HTML
        // or cause another download of the same accepted response.
        if matches!(self.mime.as_str(), "application/pdf" | "application/x-pdf")
            || (!self.mime.starts_with("text/") && self.mime.contains("pdf"))
        {
            return true;
        }
        let generic = matches!(
            self.mime.as_str(),
            "" | "application/octet-stream"
                | "binary/octet-stream"
                | "application/binary"
                | "application/download"
        );
        let path_hint = std::path::Path::new(self.effective_url.path())
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"));
        (generic || path_hint)
            && self.bytes[..self.bytes.len().min(1024)]
                .windows(8)
                .any(|header| {
                    &header[..5] == b"%PDF-"
                        && matches!(header[5], b'1' | b'2')
                        && header[6] == b'.'
                        && header[7].is_ascii_digit()
                })
    }

    fn corrected_pdf_type(&self) -> Option<String> {
        matches!(
            self.mime.as_str(),
            "text/html" | "text/plain" | "application/xhtml+xml"
        )
        .then(|| {
            format!(
                "The server labeled this document {}. Its contents were read as PDF.",
                self.mime
            )
        })
    }

    fn into_pdf(self) -> DownloadedPdf {
        let warnings = self.corrected_pdf_type().into_iter().collect();
        DownloadedPdf {
            strategy: "static",
            bytes: self.bytes,
            final_url: self.effective_url.into(),
            warnings,
        }
    }
}

#[derive(PartialEq, Eq)]
enum StaticKind {
    Pdf,
    Html,
    /// Text in a format a local reader converts (its extension).
    Format(&'static str),
    Text,
    Other,
}

/// GET a page as markitai, and once more with a desktop browser's headers when
/// the site refuses the client (401 or 403): one more request costs far less
/// than the browser `auto` would start next. The second answer, refused or
/// not, is the page's.
fn get_page(client: &Client, url: &Url, accept: &str) -> Result<Response> {
    let response = send(
        client
            .get(url.clone())
            .header(reqwest::header::ACCEPT, accept),
    )?;
    if !matches!(response.status().as_u16(), 401 | 403) {
        return Ok(response);
    }
    drop(response);
    let mut request = client.get(url.clone());
    for (name, value) in BROWSER_HEADERS {
        request = request.header(name, value);
    }
    send(request)
}

/// Auto capture must inspect the response before invoking a browser: extensions
/// and cached HTML cannot identify an opaque URL that now downloads a PDF.
fn probe_pdf(
    source: &str,
    url: &Url,
    cfg: &Value,
    explicit_strategy: Option<&str>,
    inspect_learning: bool,
) -> Result<(Option<FetchOutcome>, bool)> {
    let response = StaticResponse::read(get_page(&page_client()?, url, STATIC_ACCEPT)?)?;
    if !response.is_pdf() {
        let needs_javascript = inspect_learning
            && response.kind() == StaticKind::Html
            && html_rejection(
                &response.effective_url,
                &decode_text(&response.bytes, &response.content_type, true).0,
            ) == Some(JS_REQUIRED);
        return Ok((None, needs_javascript));
    }
    let mut content = FetchContent::Pdf(response.into_pdf());
    if let Some(cache) = fetch_cache::Cache::from_config(cfg) {
        cache_warning(
            &mut content,
            cache.remove(source, explicit_strategy).is_err(),
        );
    }
    Ok((
        Some(FetchOutcome {
            content,
            original_attachments: Default::default(),
            cache_hit: false,
            screenshots: Vec::new(),
            html: None,
            html_url: None,
            pdf: None,
            view: None,
            authenticated: false,
            strategy_chain: Vec::new(),
            strategy_attempts: Vec::new(),
        }),
        false,
    ))
}

fn decode_static(response: Response, defer_pdf: bool, cfg: &Value) -> Result<StaticPage> {
    let response = StaticResponse::read(response)?;
    let kind = response.kind();
    if defer_pdf && kind == StaticKind::Pdf {
        let final_url = response.effective_url.to_string();
        return Ok(StaticPage {
            content: FetchContent::Pdf(response.into_pdf()),
            original_attachments: Default::default(),
            cache_eligible: false,
            final_url,
            etag: None,
            last_modified: None,
            refresh: None,
            html: None,
            pdf: None,
        });
    }
    let cache_eligible = response.cacheable
        && matches!(
            kind,
            StaticKind::Html | StaticKind::Text | StaticKind::Format(_)
        );
    if matches!(
        kind,
        StaticKind::Html | StaticKind::Text | StaticKind::Format(_)
    ) {
        response.check_text_body()?;
    }
    let mut converted_html = None;
    let mut converted_pdf = None;
    let mut original_attachments = HashSet::new();
    let mut composite_representation = false;
    let mut doc = match kind {
        StaticKind::Html => {
            let (html, decode_warning) = decode_text(&response.bytes, &response.content_type, true);
            // A site's verification or login page, a challenge or a notice
            // that asks for JavaScript is a failure, not the page.
            let tree = formats::parse_html(&html);
            let shown = sites::Shown::from_tree(&response.effective_url, &html, &tree);
            if let Some(refusal) = shown.refusal() {
                return Err(Error::Fetch(match refusal.message() {
                    Some(message) => message,
                    None => notice_failure(refusal).unwrap_or(CHALLENGE_PAGE).into(),
                }));
            }
            if let Some(message) = shown.error_page() {
                return Err(Error::Fetch(message));
            }
            drop(shown);
            let allow_enrich = enrichment_allowed(&response.effective_url, cfg, false);
            let enriched = if allow_enrich {
                youtube::transcript_script(&response.effective_url, &html)
                    .or_else(|| bilibili::video_script(&response.effective_url))
                    .or_else(|| c2_wiki::page_script(&response.effective_url))
            } else {
                None
            };
            composite_representation |= enriched.is_some();
            let extracted = match enriched {
                Some(script) => {
                    let combined = format!("{html}{script}");
                    formats::extract_html(&combined, Some(response.effective_url.as_str()))
                }
                None => formats::checked_html(&html, response.effective_url.as_str(), tree),
            };
            // On Reddit comments URLs where static SSR served a shell without comments,
            // try same-origin old.reddit.com / Atom RSS fallback to recover comments.
            let mut substituted_fallback = false;
            let extracted = match extracted {
                Ok(doc)
                    if allow_enrich
                        && reddit::is_reddit_comments_url(&response.effective_url)
                        && !doc.markdown.contains("## Comments") =>
                {
                    let thin = text_words(&doc.markdown) < SHORT_PAGE_WORDS;
                    match reddit::fallback_document(&response.effective_url) {
                        Some(fb)
                            if fb.markdown.contains("## Comments")
                                || (thin
                                    && text_words(&fb.markdown) > text_words(&doc.markdown)) =>
                        {
                            substituted_fallback = true;
                            Ok(fb)
                        }
                        _ => Ok(doc),
                    }
                }
                other => other,
            };
            composite_representation |= substituted_fallback;
            let words = extracted
                .as_ref()
                .ok()
                .map(|document| text_words(&document.markdown));
            let empty =
                matches!(&extracted, Err(Error::Conversion(message)) if message == NO_CONTENT);
            let short = words.is_some_and(|words| words < SHORT_PAGE_WORDS);
            if (empty || short)
                && let Some(target) = meta_refresh(&html, &response.effective_url)
            {
                return Ok(StaticPage {
                    content: FetchContent::Document(Document::default()),
                    original_attachments: Default::default(),
                    cache_eligible: false,
                    final_url: response.effective_url.into(),
                    etag: None,
                    last_modified: None,
                    refresh: Some(target),
                    html: None,
                    pdf: None,
                });
            }
            let mut document = match extracted {
                Err(_) if empty && script_rendered(&html) => {
                    return Err(Error::Fetch(JS_EMPTY.into()));
                }
                extracted => extracted?,
            };
            if !substituted_fallback && short && script_rendered(&html) {
                document.warnings.push(JS_SHELL.into());
            }
            document.warnings.extend(decode_warning);
            if !substituted_fallback && html.len() <= MAX_KEPT_HTML {
                converted_html = Some(html.into_owned());
            }
            document
        }
        StaticKind::Format(extension) => response.read_text_format(extension),
        StaticKind::Text => {
            let mut doc = Document {
                markdown: decode_text(&response.bytes, &response.content_type, false)
                    .0
                    .into_owned(),
                ..Default::default()
            };
            if response.mime == "text/markdown" {
                normalize_discourse_markdown(&mut doc);
            }
            doc
        }
        StaticKind::Pdf | StaticKind::Other => {
            let is_pdf = kind == StaticKind::Pdf;
            let extension = if is_pdf || response.mime.contains("pdf") {
                "pdf"
            } else {
                std::path::Path::new(response.effective_url.path())
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
            };
            if !formats::supports_extension(extension) {
                return Err(Error::Unsupported(format!(
                    "Unsupported URL content type: {}",
                    response.mime
                )));
            }
            let pdf_doc = is_pdf || extension.eq_ignore_ascii_case("pdf");
            let doc = if pdf_doc {
                // The response is already bounded and in memory. Apply the
                // same native reader as local .pdf extraction without a
                // second copy on disk or temporary source path in metadata.
                let mut doc = formats::extract_pdf_bytes(&response.bytes)
                    .map_err(|e| formats::pdf_response_error(&response.bytes, e))?;
                doc.warnings.extend(response.corrected_pdf_type());
                doc.metadata.insert("format".into(), "PDF".into());
                doc
            } else {
                let (doc, originals) = formats::extract_bytes_with_attachments(
                    std::borrow::Cow::Borrowed(&response.bytes),
                    &extension.to_ascii_lowercase(),
                )?;
                original_attachments = originals;
                doc
            };
            if pdf_doc && response.bytes.len() <= crate::page_capture::MAX_CAPTURED_PDF_BYTES {
                converted_pdf = Some(response.bytes);
            }
            doc
        }
    };
    if doc.markdown.trim().is_empty() {
        return Err(Error::Fetch("URL returned no extractable content".into()));
    }
    doc.metadata
        .insert("fetch_strategy".into(), json!("static"));
    Ok(StaticPage {
        content: FetchContent::Document(doc),
        original_attachments,
        cache_eligible,
        final_url: response.effective_url.into(),
        etag: (!composite_representation)
            .then_some(response.etag)
            .flatten(),
        last_modified: (!composite_representation)
            .then_some(response.last_modified)
            .flatten(),
        refresh: None,
        html: converted_html,
        pdf: converted_pdf,
    })
}

/// Parse Discourse's `Accept: text/markdown` topic header (`**URL:**`,
/// `**Category:**`, `**Created:**`, `**Posts on this page:**`, `**Page:**`)
/// and `<div class="post-metadata">` blocks into YAML frontmatter metadata and
/// clean reply dividers instead of leaking raw boilerplate into the body.
fn normalize_discourse_markdown(doc: &mut Document) {
    let raw = doc.markdown.as_str();
    if !raw.contains("<div class=\"post-metadata\">")
        || !raw.contains("**URL:** ")
        || !raw.contains("**Created:** ")
    {
        return;
    }

    fn extract_iso_day(line: &str) -> Option<String> {
        // Matches `"2026-07-21T15:19:10Z"` inside Markdown link title attributes.
        let bytes = line.as_bytes();
        for i in 0..bytes.len().saturating_sub(11) {
            if bytes[i] == b'"'
                && bytes[i + 5] == b'-'
                && bytes[i + 8] == b'-'
                && bytes[i + 11] == b'T'
                && bytes[i + 1..i + 5].iter().all(u8::is_ascii_digit)
                && bytes[i + 6..i + 8].iter().all(u8::is_ascii_digit)
                && bytes[i + 9..i + 11].iter().all(u8::is_ascii_digit)
            {
                return Some(line[i + 1..i + 11].to_owned());
            }
        }
        None
    }

    fn extract_md_link(text: &str) -> Option<(String, String)> {
        // Find the first non-image Markdown link `[label](url...)`.
        let bytes = text.as_bytes();
        let mut idx = 0;
        while idx < bytes.len() {
            let Some(rel) = text[idx..].find('[') else {
                break;
            };
            let start = idx + rel;
            if start > 0 && bytes[start - 1] == b'!' {
                idx = start + 1;
                continue;
            }
            let Some(close_rel) = text[start + 1..].find("](") else {
                break;
            };
            let close = start + 1 + close_rel;
            let label = text[start + 1..close].trim();
            let dest_start = close + 2;
            let Some(end_rel) = text[dest_start..].find(')') else {
                break;
            };
            let dest_raw = text[dest_start..dest_start + end_rel].trim();
            let url = dest_raw
                .split_ascii_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(['<', '>']);
            if !label.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
                return Some((label.to_owned(), url.to_owned()));
            }
            idx = dest_start + end_rel + 1;
        }
        None
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut in_topic_header = true;
    for line in raw.lines() {
        let trimmed = line.trim();
        if in_topic_header {
            if out_lines.is_empty()
                && let Some(title) = trimmed.strip_prefix("# ")
                && !title.trim().is_empty()
            {
                doc.metadata
                    .entry("title")
                    .or_insert_with(|| json!(title.trim()));
                out_lines.push(line.to_owned());
                continue;
            }
            if trimmed.is_empty() {
                if !out_lines.is_empty() {
                    out_lines.push(String::new());
                }
                continue;
            }
            let cleaned = trimmed.trim_end_matches('\\').trim();
            if let Some(cat) = cleaned.strip_prefix("**Category:**") {
                let cat = cat.trim();
                if !cat.is_empty() {
                    doc.metadata.entry("category").or_insert_with(|| json!(cat));
                }
                continue;
            }
            if let Some(created) = cleaned.strip_prefix("**Created:**") {
                if let Some(day) = extract_iso_day(created) {
                    doc.metadata
                        .entry("published")
                        .or_insert_with(|| json!(day));
                }
                continue;
            }
            if let Some(tags) = cleaned.strip_prefix("**Tags:**") {
                let list: Vec<Value> = tags
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| json!(s))
                    .collect();
                if !list.is_empty() {
                    doc.metadata
                        .entry("tags")
                        .or_insert_with(|| Value::Array(list));
                }
                continue;
            }
            if cleaned.starts_with("**URL:**")
                || cleaned.starts_with("**Posts on this page:**")
                || cleaned.starts_with("**Page:**")
            {
                continue;
            }
            in_topic_header = false;
        }
        out_lines.push(line.to_owned());
    }
    doc.metadata
        .entry("site")
        .or_insert_with(|| json!("Discourse"));

    let joined = out_lines.join("\n");
    let open_marker = "<div class=\"post-metadata\">";
    let close_marker = "</div>";
    let mut rewritten = String::with_capacity(joined.len());
    let mut rest = joined.as_str();
    let mut post_index = 0usize;

    while let Some(start) = rest.find(open_marker) {
        rewritten.push_str(&rest[..start]);
        let after_open = &rest[start + open_marker.len()..];
        let Some(end) = after_open.find(close_marker) else {
            rewritten.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = &after_open[..end];
        let mut author: Option<(String, String)> = None;
        let mut post_day: Option<String> = None;
        let mut post_url: Option<String> = None;
        for line in block.lines() {
            let cleaned = line.trim().trim_end_matches('\\').trim();
            if let Some(after) = cleaned.strip_prefix("**Author:**") {
                author = extract_md_link(after);
            } else if let Some(after) = cleaned.strip_prefix("**Post date:**") {
                post_day = extract_iso_day(after);
                if let Some((_, url)) = extract_md_link(after) {
                    post_url = Some(url);
                }
            }
        }
        if post_index == 0 {
            if let Some((handle, _)) = &author {
                let clean_handle = handle.trim_start_matches('@');
                if !clean_handle.is_empty() {
                    doc.metadata
                        .entry("author")
                        .or_insert_with(|| json!(clean_handle));
                }
            }
            if let Some(day) = &post_day {
                doc.metadata
                    .entry("published")
                    .or_insert_with(|| json!(day));
            }
        } else {
            let mut meta_parts = Vec::new();
            if let Some((handle, url)) = author {
                meta_parts.push(format!("**[{handle}]({url})**"));
            }
            if let Some(day) = post_day {
                if let Some(url) = post_url {
                    meta_parts.push(format!("[{day}]({url})"));
                } else {
                    meta_parts.push(day);
                }
            }
            if !meta_parts.is_empty() {
                rewritten.push_str("\n---\n\n");
                rewritten.push_str(&meta_parts.join(" · "));
                rewritten.push('\n');
            }
        }
        post_index += 1;
        rest = &after_open[end + close_marker.len()..];
    }
    rewritten.push_str(rest);

    // Collapse runs of 3+ newlines created by removing metadata blocks.
    let mut compact = String::with_capacity(rewritten.len());
    let mut consecutive_newlines = 0usize;
    for ch in rewritten.chars() {
        if ch == '\n' {
            consecutive_newlines += 1;
            if consecutive_newlines <= 2 {
                compact.push(ch);
            }
        } else {
            consecutive_newlines = 0;
            compact.push(ch);
        }
    }
    doc.markdown = compact.trim().to_owned();
}

const NO_CONTENT: &str = "HTML contains no extractable content";
/// Fewer words than this, in the Markdown a page yields, make it a candidate
/// for a stub that only redirects or a shell that scripts fill in.
const SHORT_PAGE_WORDS: usize = 30;
/// Inline script text, in bytes, that outweighs a page this short: the data
/// or code that builds the page rather than an analytics snippet.
const SHELL_SCRIPT_BYTES: usize = 3000;
/// The longest delay, in seconds, of a `<meta>` refresh that is followed.
const MAX_REFRESH_SECONDS: f64 = 2.0;

/// Words of extracted Markdown; link destinations, images, and markup are not words.
fn text_words(markdown: &str) -> usize {
    crate::word_count::count_markdown(markdown)
}

/// Whether the markup says the page is built by scripts: a large inline
/// script, or beside any script an empty mount point for a front-end
/// framework or a `<noscript>` text about JavaScript.
fn script_rendered(html: &str) -> bool {
    // A tag name cannot be entity encoded. Most short, static pages
    // contain no script at all and don't need another DOM construction.
    static SCRIPT: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new("(?i-u)script").unwrap());
    if !SCRIPT.is_match(html) {
        return false;
    }
    const MOUNTS: [&str; 9] = [
        "root",
        "app",
        "__next",
        "__nuxt",
        "___gatsby",
        "svelte",
        "react-root",
        "q-app",
        "app-root",
    ];
    let tree = crate::formats::parse_html(html);
    let (mut scripts, mut inline, mut mount, mut noscript) = (0, 0, false, false);
    for node in tree.tree.nodes() {
        let Some(element) = scraper::ElementRef::wrap(node) else {
            continue;
        };
        let name = element.value().name();
        match name {
            "script" => {
                scripts += 1;
                let kind = element
                    .value()
                    .attr("type")
                    .unwrap_or("")
                    .to_ascii_lowercase();
                // Structured data and templates describe visible content.
                if element.value().attr("src").is_none()
                    && !kind.contains("ld+json")
                    && !kind.contains("template")
                {
                    inline += element.text().map(str::len).sum::<usize>();
                }
            }
            "noscript" => {
                noscript |= element
                    .text()
                    .any(|text| text.to_ascii_lowercase().contains("javascript"));
            }
            _ => {}
        }
        let mount_point = name == "app-root"
            || element
                .value()
                .id()
                .is_some_and(|id| MOUNTS.contains(&id.to_ascii_lowercase().as_str()));
        if mount_point && !has_page_text(element) {
            mount = true;
        }
    }
    scripts > 0 && (inline >= SHELL_SCRIPT_BYTES || mount || noscript)
}

/// Text of an element that a reader would see, not script or style source.
fn has_page_text(element: scraper::ElementRef<'_>) -> bool {
    element.descendants().any(|node| {
        matches!(node.value(), scraper::Node::Text(text) if !text.trim().is_empty())
            && !node
                .ancestors()
                .filter_map(scraper::ElementRef::wrap)
                .any(|ancestor| {
                    matches!(
                        ancestor.value().name(),
                        "script" | "style" | "noscript" | "template"
                    )
                })
    })
}

/// The target of a `<meta http-equiv="refresh">` that a browser would follow
/// within [`MAX_REFRESH_SECONDS`], when it is another http(s) URL.
fn meta_refresh(html: &str, base: &Url) -> Option<Url> {
    use std::sync::LazyLock;
    static EQUIV: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new("(?i-u)http-equiv").unwrap());
    if !EQUIV.is_match(html) {
        return None;
    }
    static META: LazyLock<scraper::Selector> =
        LazyLock::new(|| scraper::Selector::parse("meta[http-equiv][content]").unwrap());
    let tree = crate::formats::parse_html(html);
    tree.select(&META).find_map(|meta| {
        let element = meta.value();
        element
            .attr("http-equiv")?
            .trim()
            .eq_ignore_ascii_case("refresh")
            .then(|| refresh_target(element.attr("content")?, base))
            .flatten()
    })
}

/// `seconds`, `seconds; url=target` or `seconds, target`, as the HTML standard
/// reads a refresh's `content`: a delay of at most [`MAX_REFRESH_SECONDS`],
/// then a target other than the page itself.
fn refresh_target(content: &str, base: &Url) -> Option<Url> {
    let content = content.trim_start();
    let end = content
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(content.len());
    let seconds: f64 = content[..end].parse().ok()?;
    if seconds > MAX_REFRESH_SECONDS {
        return None;
    }
    let rest =
        content[end..].trim_start_matches(|c: char| c == ';' || c == ',' || c.is_whitespace());
    let rest = if rest.len() >= 3
        && rest.is_char_boundary(3)
        && rest[..3].eq_ignore_ascii_case("url")
        && let Some(after) = rest[3..].trim_start().strip_prefix('=')
    {
        after.trim_start()
    } else {
        rest
    };
    let rest = match rest.chars().next() {
        Some(quote @ ('"' | '\'')) => rest[1..].split(quote).next().unwrap_or_default(),
        _ => rest,
    }
    .trim();
    if rest.is_empty() {
        return None;
    }
    let mut target = base.join(rest).ok()?;
    // Credentials in a page's own markup are not ours to send either.
    let _ = target.set_username("");
    let _ = target.set_password(None);
    (matches!(target.scheme(), "http" | "https") && target.host_str().is_some() && target != *base)
        .then_some(target)
}

#[cfg(test)]
impl FetchOutcome {
    fn document(&self) -> &Document {
        match &self.content {
            FetchContent::Document(document) => document,
            FetchContent::Pdf(_) => panic!("expected extracted text, received deferred PDF"),
        }
    }
    fn document_mut(&mut self) -> &mut Document {
        match &mut self.content {
            FetchContent::Document(document) => document,
            FetchContent::Pdf(_) => panic!("expected extracted text, received deferred PDF"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connect_timeout_names_its_route() {
        assert_eq!(
            route_hint(Some("127.0.0.1:7897 (HTTPS_PROXY)".into())),
            "it went through the proxy 127.0.0.1:7897 (HTTPS_PROXY)"
        );
        assert!(route_hint(None).contains("set HTTPS_PROXY or turn on the system proxy"));
        // A hint ends a failure after "; " and holds none itself, so the
        // terminal can translate each one.
        assert!(!route_hint(None).contains("; "));
    }

    #[test]
    fn public_dns_answers_are_read_by_record_type() {
        let answer = r#"{"Status":0,"Answer":[{"type":5,"data":"x.example."},{"type":1,"data":"104.244.42.1"},{"type":1,"data":"104.244.42.65"}]}"#;
        assert_eq!(
            dns_answers(answer, 1).unwrap(),
            [
                "104.244.42.1".parse::<IpAddr>().unwrap(),
                "104.244.42.65".parse().unwrap()
            ]
        );
        assert_eq!(
            dns_answers(r#"{"Status":0}"#, 28).unwrap(),
            Vec::<IpAddr>::new()
        );
        for malformed in [
            r#"{"Status":3}"#,
            r#"{"Status":0,"Answer":[{"type":1,"data":"::1"}]}"#,
            r#"{"Status":0,"Answer":[{"type":1}]}"#,
            "<html>",
        ] {
            assert!(dns_answers(malformed, 1).is_none(), "{malformed}");
        }
    }

    #[test]
    fn a_fake_ip_host_is_confirmed_by_public_dns_with_its_name_only() {
        use super::cache_tests::{Reply, Server};
        let json = |body: &str| Reply::bytes("application/dns-json", body.as_bytes());
        let url = Url::parse("https://x.example/status/1?secret=a").unwrap();
        let resolver = Server::new(vec![
            json(r#"{"Status":0,"Answer":[{"type":1,"data":"104.244.42.1"}]}"#),
            json(r#"{"Status":0,"Answer":[{"type":28,"data":"2606:4700::1"}]}"#),
        ]);
        public_dns_at(&url, &resolver.url("/dns-query")).unwrap();
        let requests = resolver.requests();
        assert_eq!(requests.len(), 2, "{requests:?}");
        assert!(
            requests[0].contains("/dns-query?name=x.example&type=1"),
            "{requests:?}"
        );
        assert!(
            requests[1].contains("/dns-query?name=x.example&type=28"),
            "{requests:?}"
        );
        assert!(requests.iter().all(|request| !request.contains("secret")));

        // A private address in the public answer, or no answer, refuses it.
        let resolver = Server::new(vec![
            json(r#"{"Status":0,"Answer":[{"type":1,"data":"10.0.0.8"}]}"#),
            json(r#"{"Status":0}"#),
        ]);
        let error = public_dns_at(&url, &resolver.url("/dns-query")).unwrap_err();
        assert_eq!(
            error.to_string(),
            Error::Fetch(PRIVATE_FOR_REMOTE.into()).to_string()
        );
        let resolver = Server::new(vec![json(r#"{"Status":2}"#)]);
        let error = public_dns_at(&url, &resolver.url("/dns-query")).unwrap_err();
        assert!(error.to_string().contains("Cannot verify"), "{error}");
        // An address written in the URL is judged as written.
        assert!(public_addresses(&Url::parse("https://198.18.0.34/").unwrap()).is_err());
    }

    /// A connection to a dead address family (a TUN proxy's IPv4 route that
    /// never answers) does not hold up the other: as in curl and browsers,
    /// the second family starts 300 ms later and wins.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_dead_address_family_falls_back_to_the_other_in_time() {
        use std::os::fd::AsRawFd;
        // The live server on IPv6 loopback, when this machine has one.
        let Ok(live) = std::net::TcpListener::bind("[::1]:0") else {
            return;
        };
        let port = live.local_addr().unwrap().port();
        // On IPv4 loopback at the same port, a listener whose accept queue
        // is full: Linux drops further connection attempts, so they hang.
        let Ok(dead) = std::net::TcpListener::bind(("127.0.0.1", port)) else {
            return;
        };
        assert_eq!(unsafe { libc::listen(dead.as_raw_fd(), 0) }, 0);
        let mut queued = Vec::new();
        while let Ok(stream) = std::net::TcpStream::connect_timeout(
            &(std::net::Ipv4Addr::LOCALHOST, port).into(),
            Duration::from_millis(300),
        ) {
            queued.push(stream);
            assert!(queued.len() < 8, "the accept queue never filled");
        }
        let server = std::thread::spawn(move || {
            let (mut stream, _) = live.accept().unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .unwrap();
        });
        let client = crate::trust::client_builder()
            .connect_timeout(Duration::from_secs(15))
            .no_proxy()
            .resolve_to_addrs(
                "dual.test",
                &[
                    (std::net::Ipv4Addr::LOCALHOST, port).into(),
                    (std::net::Ipv6Addr::LOCALHOST, port).into(),
                ],
            )
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        let body = client
            .get(format!("http://dual.test:{port}/"))
            .send()
            .unwrap()
            .text()
            .unwrap();
        assert_eq!(body, "ok");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        server.join().unwrap();
        drop((queued, dead));
    }

    #[test]
    fn a_failed_request_says_why_without_its_url() {
        // A port nothing listens on: the summary alone would only say that
        // sending the request failed.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let url = format!("http://user:secret@127.0.0.1:{port}/private/path");
        let failure = client(5).unwrap().get(&url).send().unwrap_err();
        // The system's wording differs by language; its kind and code do not.
        let (kind, code) = os_cause(&failure).expect("an operating-system cause");
        assert_eq!(kind, std::io::ErrorKind::ConnectionRefused);
        let Error::Fetch(message) = request_error(failure) else {
            panic!("a fetch error")
        };
        assert!(
            message.contains(&format!("connection refused (os error {code})")),
            "{message}"
        );
        assert!(
            !message.contains("secret") && !message.contains("/private/path"),
            "{message}"
        );
    }
    #[test]
    fn special_ranges_and_embedded_ipv4_addresses_are_private() {
        for address in [
            "198.18.0.1",
            "198.19.255.255",
            "192.0.0.8",
            "192.0.2.1",
            "64:ff9b::7f00:1",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b:1::1",
            "2002:7f00:1::",
            "2002:c0a8:101::1",
            "::7f00:1",
            "::a00:1",
            "fec0::1",
            "2001:db8::1",
            "2001:2::22",
        ] {
            assert!(is_private(address.parse().unwrap()), "{address}");
        }
        for (address, proxy_dns) in [
            ("198.18.0.34", true),
            ("198.19.255.254", true),
            ("::ffff:198.18.0.1", true),
            ("2001:2::22", true),
            ("2001:2:0:ffff::1", true),
            ("198.20.0.1", false),
            ("2001:2:1::1", false),
            ("10.0.0.1", false),
        ] {
            assert_eq!(
                is_proxy_dns(address.parse().unwrap()),
                proxy_dns,
                "{address}"
            );
        }
        for address in [
            "8.8.8.8",
            "198.20.0.1",
            "192.0.1.1",
            "2001:2:1::1",
            "2606:4700:4700::1111",
            "64:ff9b::808:808",
            "2002:808:808::1",
        ] {
            assert!(!is_private(address.parse().unwrap()), "{address}");
        }
    }
    #[test]
    fn private_and_credentialed_remote_targets_are_rejected() {
        let cfg = config::defaults();
        for target in [
            "http://localhost/x",
            "http://127.0.0.1/x",
            "http://[::1]/x",
            "https://user:pass@example.com/x",
            "https://example.com/?api_key=secret",
        ] {
            let fixture = remote::Fixture::new(consent::Gate::new(None, None));
            let services = Services {
                private_name: policy::private_name,
                public_addresses: |_| panic!("refused before any lookup"),
                ..fixture.services("http://127.0.0.1:9")
            };
            let url = Url::parse(target).unwrap();
            assert!(remote_target(&url, &services).is_err(), "{target}");
            let steps = policy::order(
                &url,
                &cfg,
                &policy::Facts {
                    vars: &services.vars,
                    learned_route: false,
                    remote_possible: true,
                    private_name: policy::private_name(&url),
                    fallback_patterns: false,
                },
            );
            assert!(steps.iter().all(|step| step.remote().is_none()), "{target}");
        }
    }
    #[test]
    fn browser_final_url_metadata_is_redacted_without_changing_relative_link_base() {
        let cfg = config::defaults();
        let page = browser::BrowserPage {
            html: "<article><p>Read <a href='next'>next page</a>.</p></article>".into(),
            final_url: "https://example.test/section/current?token=private-value&view=full".into(),
            title: "Result".into(),
            screenshots: Vec::new(),
            view: None,
            x_video_script: None,
            warnings: Vec::new(),
        };
        let mut result = browser_outcome(page, &cfg).unwrap();
        assert!(
            result
                .document()
                .markdown
                .contains("https://example.test/section/next")
        );
        let prepared = output::prepare(
            "https://example.test/start",
            "start",
            result.document_mut(),
            &cfg,
        );
        let metadata = serde_json::to_string(&prepared.frontmatter).unwrap();
        assert!(!metadata.contains("private-value"));
        assert_eq!(
            prepared.frontmatter["source_url"],
            "https://example.test/section/current?token=REDACTED&view=full"
        );
    }

    #[test]
    fn static_html_runs_against_local_http() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request);
            let html = "<html><title>Local title</title><article><h1>Local title</h1><p>Hello native network.</p></article></html>";
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",html.len()).unwrap();
        });
        let mut cfg = config::defaults();
        cfg["cache"]["enabled"] = json!(false);
        let doc = fetch(&format!("http://{addr}/page"), &cfg).unwrap();
        server.join().unwrap();
        assert!(doc.markdown.contains("Hello native network."));
        assert_eq!(doc.metadata["fetch_strategy"], "static");
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    #[derive(Clone)]
    pub(super) struct Reply {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl Reply {
        /// Read the request, then close the connection without answering.
        pub(super) fn dropped() -> Self {
            Self {
                status: 0,
                headers: Vec::new(),
                body: Vec::new(),
            }
        }
        /// Read the request, then reset the connection (an RST, where the
        /// platform allows it) without answering. Only the Unix tests use it.
        #[cfg(unix)]
        pub(super) fn reset() -> Self {
            Self {
                status: 1,
                ..Self::dropped()
            }
        }
        pub(super) fn bytes(mime: &str, bytes: &[u8]) -> Self {
            Self {
                status: 200,
                headers: vec![("Content-Type".into(), mime.into())],
                body: bytes.to_vec(),
            }
        }
        pub(super) fn text(body: &str) -> Self {
            Self {
                status: 200,
                headers: vec![("Content-Type".into(), "text/plain".into())],
                body: body.as_bytes().to_vec(),
            }
        }
        pub(super) fn html(body: &str) -> Self {
            Self::text(body).header("Content-Type", "text/html")
        }
        pub(super) fn header(mut self, name: &str, value: &str) -> Self {
            self.headers
                .retain(|(key, _)| !key.eq_ignore_ascii_case(name));
            self.headers.push((name.into(), value.into()));
            self
        }
        pub(super) fn status(mut self, status: u16) -> Self {
            self.status = status;
            self
        }
    }

    /// Make closing the stream send a reset instead of an orderly shutdown.
    pub(super) fn reset_on_close(stream: &std::net::TcpStream) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let linger = libc::linger {
                l_onoff: 1,
                l_linger: 0,
            };
            // SAFETY: a valid socket descriptor, and a `linger` of the size given.
            let result = unsafe {
                libc::setsockopt(
                    stream.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_LINGER,
                    (&raw const linger).cast(),
                    std::mem::size_of::<libc::linger>() as libc::socklen_t,
                )
            };
            assert_eq!(result, 0);
        }
        #[cfg(not(unix))]
        let _ = stream;
    }

    pub(super) struct Server {
        origin: String,
        requests: Arc<Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl Server {
        pub(super) fn new(replies: Vec<Reply>) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            listener.set_nonblocking(true).unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let log = Arc::clone(&requests);
            let stopped = Arc::clone(&stop);
            let thread = std::thread::spawn(move || {
                while !stopped.load(Ordering::Relaxed) {
                    let (mut stream, _) = match listener.accept() {
                        Ok(connection) => connection,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                            continue;
                        }
                        Err(error) => panic!("loopback server: {error}"),
                    };
                    stream.set_nonblocking(false).unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(5)))
                        .unwrap();
                    let mut request_reader = bounded_fixture_io::Reader::new(
                        &stream,
                        std::time::Instant::now() + Duration::from_secs(5),
                    );
                    let mut request = Vec::new();
                    let mut chunk = [0; 1024];
                    while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                        let size = request_reader.read(&mut chunk).unwrap();
                        if size == 0 {
                            break;
                        }
                        request.extend_from_slice(&chunk[..size]);
                        assert!(request.len() <= 64 * 1024);
                    }
                    // Chromium can close a speculative connection without sending
                    // an HTTP request. Only a request consumes a scripted reply.
                    if request.is_empty() {
                        continue;
                    }
                    let index = {
                        let mut log = log.lock().unwrap();
                        let index = log.len();
                        log.push(String::from_utf8(request).unwrap());
                        index
                    };
                    let reply = replies
                        .get(index)
                        .cloned()
                        .unwrap_or_else(|| Reply::text("unexpected request").status(500));
                    if reply.status < 100 {
                        // No reply is written: the connection is closed cleanly
                        // (0) or reset (1).
                        if reply.status == 1 {
                            reset_on_close(&stream);
                        }
                        continue;
                    }
                    write!(
                        stream,
                        "HTTP/1.1 {} Test\r\nContent-Length: {}\r\nConnection: close\r\n",
                        reply.status,
                        reply.body.len()
                    )
                    .unwrap();
                    for (name, value) in reply.headers {
                        write!(stream, "{name}: {value}\r\n").unwrap();
                    }
                    stream.write_all(b"\r\n").unwrap();
                    stream.write_all(&reply.body).unwrap();
                }
            });
            Self {
                origin,
                requests,
                stop,
                thread: Some(thread),
            }
        }
        pub(super) fn url(&self, path: &str) -> String {
            format!("{}{path}", self.origin)
        }
        pub(super) fn requests(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }
    }
    impl Drop for Server {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            let result = self.thread.take().unwrap().join();
            if !std::thread::panicking() {
                result.expect("loopback server failed");
            }
        }
    }
    pub(super) fn settings() -> (tempfile::TempDir, Value) {
        let directory = tempfile::tempdir().unwrap();
        let mut cfg = config::defaults();
        // These fixtures test HTTP validators and store state, without a browser
        // retry consuming a response intended for the next cache operation.
        cfg["fetch"]["strategy"] = json!("static");
        cfg["cache"]["global_dir"] = json!(directory.path());
        (directory, cfg)
    }
    fn run(server: &Server, cfg: &Value) -> FetchOutcome {
        fetch_with_context(&server.url("/page"), cfg, None, true).unwrap()
    }
    fn header(request: &str, name: &str) -> Option<String> {
        request
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.trim().into())
    }

    #[test]
    fn idle_connection_does_not_consume_a_fixture_reply() {
        let (_directory, cfg) = settings();
        let server = Server::new(vec![Reply::text("expected")]);
        let address = server.origin.strip_prefix("http://").unwrap();
        let idle = std::net::TcpStream::connect(address).unwrap();
        idle.shutdown(std::net::Shutdown::Write).unwrap();
        let mut reader = bounded_fixture_io::Reader::new(
            &idle,
            std::time::Instant::now() + Duration::from_secs(5),
        );
        assert_eq!(reader.read(&mut [0]).unwrap(), 0);
        assert!(server.requests().is_empty());
        assert_eq!(run(&server, &cfg).document().markdown, "expected");
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn only_html_this_process_converted_is_kept_for_a_snapshot() {
        let (_directory, cfg) = settings();
        let page = "<html><title>Kept</title><article><h1>Kept page</h1><p>The body of the page this process converted.</p></article></html>";
        let server = Server::new(vec![Reply::html(page)]);
        let fresh = run(&server, &cfg);
        assert_eq!(fresh.html.as_deref(), Some(page));
        // A page-cache hit holds Markdown only.
        let cached = run(&server, &cfg);
        assert!(cached.cache_hit && cached.html.is_none());
        assert_eq!(server.requests().len(), 1);
        let text = Server::new(vec![Reply::text("A plain text answer.")]);
        assert!(run(&text, &cfg).html.is_none());
        let large = format!(
            "<html><article><p>{}</p></article></html>",
            "word ".repeat(MAX_KEPT_HTML / 5)
        );
        let large_server = Server::new(vec![Reply::html(&large)]);
        let mut uncached = cfg.clone();
        uncached["cache"]["enabled"] = json!(false);
        assert!(run(&large_server, &uncached).html.is_none());
    }

    #[test]
    fn a_url_conversion_writes_its_snapshot_and_a_file_writes_none() {
        let (directory, cfg) = settings();
        let page = "<html><title>Snapshot</title><article><h1>Snapshot page</h1><p>Converted from this very HTML.</p></article></html>";
        let server = Server::new(vec![Reply::html(page)]);
        let snapshot = directory.path().join("page.html");
        let options = || crate::ConvertOptions {
            output_dir: Some(directory.path().join("out")),
            config: Some(cfg.clone()),
            ..Default::default()
        };
        let converted = crate::convert_with_html_snapshot(
            &server.url("/page"),
            options(),
            crate::ConvertContext::default(),
            &snapshot,
        )
        .map_err(|failure| failure.error)
        .unwrap();
        assert!(
            converted
                .markdown
                .contains("Converted from this very HTML.")
        );
        assert_eq!(std::fs::read_to_string(&snapshot).unwrap(), page);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&snapshot).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0);
        }
        let source = directory.path().join("notes.html");
        std::fs::write(&source, page).unwrap();
        let other = directory.path().join("file.html");
        crate::convert_with_html_snapshot(
            source.to_str().unwrap(),
            options(),
            crate::ConvertContext::default(),
            &other,
        )
        .map_err(|failure| failure.error)
        .unwrap();
        assert!(!other.exists());
    }

    #[test]
    fn fresh_unvalidated_hits_reopen_the_store_and_ttl_does_not_restart() {
        let (directory, mut cfg) = settings();
        let server = Server::new(vec![
            Reply::text("first"),
            Reply::text("second"),
            Reply::text("third"),
        ]);
        assert!(!run(&server, &cfg).cache_hit);
        assert!(run(&server, &cfg).cache_hit);
        assert_eq!(server.requests().len(), 1);
        let db = rusqlite::Connection::open(directory.path().join("fetch_cache.db")).unwrap();
        db.execute("UPDATE fetch_cache SET created_at=1", [])
            .unwrap();
        let second = run(&server, &cfg);
        assert!(!second.cache_hit);
        assert_eq!(second.document().markdown, "second");
        cfg["cache"]["fetch_ttl_seconds"] = json!(0);
        let third = run(&server, &cfg);
        assert!(!third.cache_hit);
        assert_eq!(third.document().markdown, "third");
        assert_eq!(server.requests().len(), 3);
        for request in server.requests() {
            assert_eq!(header(&request, "Accept").as_deref(), Some(STATIC_ACCEPT));
            assert!(header(&request, "If-None-Match").is_none());
        }
    }

    #[test]
    fn validators_are_sent_each_time_independent_of_ttl_and_304_keeps_creation() {
        let (directory, mut cfg) = settings();
        cfg["cache"]["fetch_ttl_seconds"] = json!(0);
        let modified = "Mon, 28 Sep 2026 09:00:00 GMT";
        let server = Server::new(vec![
            Reply::html("<title>First title</title><p>First body.</p>")
                .header("ETag", "\"v1\"")
                .header("Last-Modified", modified),
            Reply::text("").status(304).header("ETag", "\"ignored\""),
            Reply::html("<title>Second title</title><p>Second body.</p>").header("ETag", "\"v2\""),
            Reply::text("").status(304),
        ]);
        let first = run(&server, &cfg);
        let db = rusqlite::Connection::open(directory.path().join("fetch_cache.db")).unwrap();
        db.execute("UPDATE fetch_cache SET created_at=1", [])
            .unwrap();
        let cached = run(&server, &cfg);
        assert!(cached.cache_hit);
        assert_eq!(cached.document().markdown, first.document().markdown);
        assert_eq!(cached.document().metadata, first.document().metadata);
        assert_eq!(
            db.query_row("SELECT created_at FROM fetch_cache", [], |row| row
                .get::<_, i64>(0))
                .unwrap(),
            1
        );
        let fresh = run(&server, &cfg);
        assert!(!fresh.cache_hit);
        assert!(fresh.document().markdown.contains("Second body."));
        assert_eq!(fresh.document().metadata["title"], "Second title");
        assert!(run(&server, &cfg).cache_hit);
        let requests = server.requests();
        assert_eq!(requests.len(), 4);
        for request in &requests[1..3] {
            assert_eq!(header(request, "If-None-Match").as_deref(), Some("\"v1\""));
            assert_eq!(
                header(request, "If-Modified-Since").as_deref(),
                Some(modified)
            );
        }
        assert_eq!(
            header(&requests[3], "If-None-Match").as_deref(),
            Some("\"v2\"")
        );
        assert!(header(&requests[3], "If-Modified-Since").is_none());
    }

    #[test]
    fn last_modified_alone_revalidates_and_failed_conditionals_fetch_normally() {
        let (_directory, cfg) = settings();
        let modified = "Mon, 28 Sep 2026 09:00:00 GMT";
        let server = Server::new(vec![
            Reply::text("old").header("Last-Modified", modified),
            Reply::text("failure").status(503),
            Reply::text("replacement"),
        ]);
        assert!(!run(&server, &cfg).cache_hit);
        let fresh = run(&server, &cfg);
        assert!(!fresh.cache_hit);
        assert_eq!(fresh.document().markdown, "replacement");
        assert!(run(&server, &cfg).cache_hit);
        let requests = server.requests();
        assert_eq!(requests.len(), 3);
        assert_eq!(
            header(&requests[1], "If-Modified-Since").as_deref(),
            Some(modified)
        );
        assert!(header(&requests[1], "If-None-Match").is_none());
        assert!(header(&requests[2], "If-Modified-Since").is_none());
    }

    #[test]
    fn redirects_and_declared_charsets_share_the_same_decoder() {
        let (directory, cfg) = settings();
        let mut page = Reply::html("")
            .header("Content-Type", "TEXT/HTML; Charset=\"windows-1252\"")
            .header("ETag", "W/\"page\"");
        page.body =
            b"<title>Caf\xe9</title><article><p>Caf\xe9 <a href=\"child\">link</a></p></article>"
                .to_vec();
        let server = Server::new(vec![
            Reply::text("")
                .status(302)
                .header("Location", "/folder/page"),
            page,
            Reply::text("")
                .status(302)
                .header("Location", "/folder/page"),
            Reply::text("").status(304),
        ]);
        let first = run(&server, &cfg);
        assert!(first.document().markdown.contains("Café"));
        assert!(
            first
                .document()
                .markdown
                .contains(&server.url("/folder/child"))
        );
        let second = run(&server, &cfg);
        assert!(second.cache_hit);
        assert_eq!(second.document().markdown, first.document().markdown);
        let db = rusqlite::Connection::open(directory.path().join("fetch_cache.db")).unwrap();
        let final_url: String = db
            .query_row("SELECT final_url FROM fetch_cache", [], |row| row.get(0))
            .unwrap();
        assert_eq!(final_url, server.url("/folder/page"));
        assert_eq!(server.requests().len(), 4);
    }

    /// A redirect never hands the page's address, and the secrets its query
    /// carries, to the next site as a `Referer` (Python markitai sends none).
    #[test]
    fn a_redirect_to_another_origin_sends_no_referer() {
        let (_directory, mut cfg) = settings();
        cfg["cache"]["enabled"] = json!(false);
        let target = Server::new(vec![Reply::html(
            "<title>Landing</title><article><h1>Landing</h1><p>The page a redirect led to.</p></article>",
        )]);
        // Another port is another origin, as another host is.
        let origin = Server::new(vec![
            Reply::text("")
                .status(302)
                .header("Location", &target.url("/landing")),
        ]);
        let outcome = fetch_with_context(
            &origin.url("/go?token=tok-synthetic-1&api_key=key-synthetic-2"),
            &cfg,
            None,
            true,
        )
        .unwrap();
        assert!(
            outcome
                .document()
                .markdown
                .contains("The page a redirect led to.")
        );
        let requests = target.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(header(&requests[0], "Referer"), None, "{}", requests[0]);
        assert!(!requests[0].contains("synthetic"), "{}", requests[0]);
        assert_eq!(header(&origin.requests()[0], "Referer"), None);
    }

    #[test]
    fn html_meta_charset_applies_without_a_header_charset() {
        let (_directory, mut cfg) = settings();
        cfg["cache"]["enabled"] = json!(false);
        let body = |charset: &str| {
            let mut page = Reply::html("");
            page.body = [
                format!("<meta charset={charset}><title>t</title><article><p>").as_bytes(),
                b"\xd6\xd0\xce\xc4\xc4\xda\xc8\xdd</p></article>",
            ]
            .concat();
            page
        };
        let server = Server::new(vec![
            body("gbk"),
            // The HTTP charset wins over the declaration.
            body("gbk").header("Content-Type", "text/html; charset=windows-1252"),
        ]);
        assert!(run(&server, &cfg).document().markdown.contains("中文内容"));
        assert!(run(&server, &cfg).document().markdown.contains("ÖÐÎÄÄÚÈÝ"));
    }

    #[test]
    fn bypass_refreshes_then_reuses_and_patterns_apply_to_real_requests() {
        let (_directory, mut cfg) = settings();
        let server = Server::new(vec![
            Reply::text("original").header("ETag", "v1"),
            Reply::text("refresh"),
            Reply::text("pattern refresh"),
        ]);
        run(&server, &cfg);
        cfg["cache"]["no_cache"] = json!(true);
        assert_eq!(run(&server, &cfg).document().markdown, "refresh");
        assert!(header(&server.requests()[1], "If-None-Match").is_none());
        cfg["cache"]["no_cache"] = json!(false);
        assert!(run(&server, &cfg).cache_hit);
        cfg["cache"]["no_cache_patterns"] = json!(["**/page"]);
        assert_eq!(run(&server, &cfg).document().markdown, "pattern refresh");
        cfg["cache"]["no_cache_patterns"] = json!([]);
        assert!(run(&server, &cfg).cache_hit);
        assert_eq!(server.requests().len(), 3);
    }

    #[test]
    fn strategy_provenance_uses_distinct_keys_without_bypassing_guards() {
        let (_directory, mut cfg) = settings();
        cfg["fetch"]["strategy"] = json!("auto");
        let server = Server::new(vec![
            Reply::text("unscoped"),
            Reply::text("explicit static"),
        ]);
        assert!(!run(&server, &cfg).cache_hit);
        cfg["fetch"]["strategy"] = json!("static");
        assert!(run(&server, &cfg).cache_hit);
        let explicit =
            fetch_with_context(&server.url("/page"), &cfg, Some("static"), true).unwrap();
        assert!(!explicit.cache_hit);
        assert_eq!(explicit.document().markdown, "explicit static");
        let auto = fetch_with_context(&server.url("/page"), &cfg, Some("auto"), true).unwrap();
        assert!(auto.cache_hit);
        assert_eq!(auto.document().markdown, "unscoped");
        cfg["fetch"]["strategy"] = json!("playwright");
        cfg["fetch"]["playwright"]["session_mode"] = json!("domain_persistent");
        // Persistent sessions are supported; invalid browser settings must
        // still fail before launch instead of reusing the anonymous cache.
        cfg["fetch"]["playwright"]["session_ttl_seconds"] = json!(59);
        assert!(matches!(
            fetch_with_context(&server.url("/page"), &cfg, None, true),
            Err(Error::Config(message)) if message.contains("session_ttl_seconds")
        ));
        cfg["fetch"]["strategy"] = json!("jina");
        assert!(fetch_with_context(&server.url("/page"), &cfg, None, true).is_err());
        assert_eq!(server.requests().len(), 2);
    }

    #[test]
    fn disabled_and_unwritable_storage_never_damage_successful_fetches() {
        let (directory, mut cfg) = settings();
        let blocked = directory.path().join("private-token-path");
        std::fs::write(&blocked, "file instead of directory").unwrap();
        cfg["cache"]["global_dir"] = json!(blocked);
        cfg["cache"]["enabled"] = json!(false);
        let server = Server::new(vec![
            Reply::text("first"),
            Reply::text("second"),
            Reply::text("third"),
        ]);
        let first = run(&server, &cfg);
        assert!(!first.cache_hit);
        assert!(first.document().warnings.is_empty());
        assert_eq!(run(&server, &cfg).document().markdown, "second");
        cfg["cache"]["enabled"] = json!(true);
        let third = run(&server, &cfg);
        assert_eq!(third.document().markdown, "third");
        assert_eq!(third.document().warnings, [CACHE_WARNING]);
        assert!(!third.document().warnings[0].contains("private-token-path"));
        assert!(!directory.path().join("fetch_cache.db").exists());
        assert_eq!(server.requests().len(), 3);
    }

    #[test]
    fn empty_error_and_unsolicited_304_responses_do_not_create_cache() {
        for reply in [
            Reply::text("  \n"),
            Reply::text("failure").status(500),
            Reply::text("").status(304),
        ] {
            let (directory, cfg) = settings();
            let server = Server::new(vec![reply]);
            assert!(fetch_with_context(&server.url("/page"), &cfg, None, true).is_err());
            assert!(!directory.path().join("fetch_cache.db").exists());
            assert_eq!(server.requests().len(), 1);
        }
    }

    #[test]
    fn unusable_revalidation_retains_good_entry_without_silent_stale_success() {
        for invalid in [
            Reply::html(
                "<title>Just a moment...</title><script src=\"/cdn-cgi/challenge-platform/check\"></script><p>Checking your browser before accessing this site.</p>",
            ),
            Reply::html("<p>Please enable JavaScript to continue.</p>"),
            Reply::text(" \n"),
            Reply::text("failure").status(503),
        ] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![
                Reply::text("saved").header("ETag", "v1"),
                invalid.clone(),
                invalid,
                Reply::text("").status(304),
            ]);
            run(&server, &cfg);
            assert!(fetch_with_context(&server.url("/page"), &cfg, None, true).is_err());
            let saved = run(&server, &cfg);
            assert!(saved.cache_hit);
            assert_eq!(saved.document().markdown, "saved");
            let requests = server.requests();
            assert_eq!(requests.len(), 4);
            assert!(header(&requests[2], "If-None-Match").is_none());
            assert_eq!(header(&requests[3], "If-None-Match").as_deref(), Some("v1"));
        }
    }

    #[test]
    fn challenge_signatures_in_documents_and_code_are_not_rejected() {
        for reply in [
            Reply::text("Checking your browser before accessing: g-recaptcha cf_chl_ hcaptcha.com"),
            Reply::html(
                "<title>CAPTCHA guide</title><article><p>Explain CAPTCHA integrations.</p><pre><code>Checking your browser before accessing: cf_chl_</code></pre></article>",
            ),
            Reply::html(
                "<title>Contact us</title><p>Send your message.</p><div class=\"g-recaptcha\"></div>",
            ),
            Reply::html(
                "<article><h1>Verify you are human</h1><p>This tutorial explains how identity challenges work.</p></article>",
            ),
            Reply::html(
                "<article><h1>Please enable JavaScript</h1><p>This guide explains the browser setting and progressive enhancement.</p></article>",
            ),
        ] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![reply]);
            assert!(!run(&server, &cfg).cache_hit);
            assert!(run(&server, &cfg).cache_hit);
            assert_eq!(server.requests().len(), 1);
        }
    }

    #[test]
    fn a_page_is_asked_for_as_markitai_and_a_refusal_once_more_as_a_browser() {
        let (_directory, cfg) = settings();
        let server = Server::new(vec![Reply::html("<p>Served to markitai.</p>")]);
        assert!(
            run(&server, &cfg)
                .document()
                .markdown
                .contains("Served to markitai.")
        );
        let requests = server.requests();
        let agent = header(&requests[0], "User-Agent").unwrap();
        assert!(
            agent.starts_with("markitai/")
                && agent.ends_with(" (+https://github.com/Ynewtime/markitai)"),
            "{agent}"
        );
        // 401 and 403 are asked once more with a browser's headers.
        for status in [401, 403] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![
                Reply::html("<p>No robots.</p>").status(status),
                Reply::html("<p>Served to browsers.</p>"),
            ]);
            assert!(
                run(&server, &cfg)
                    .document()
                    .markdown
                    .contains("Served to browsers.")
            );
            let requests = server.requests();
            assert_eq!(requests.len(), 2);
            assert!(
                header(&requests[0], "User-Agent")
                    .unwrap()
                    .starts_with("markitai/")
            );
            assert!(
                header(&requests[1], "User-Agent")
                    .unwrap()
                    .contains("Chrome/")
            );
            assert_eq!(
                header(&requests[1], "Accept-Language").as_deref(),
                Some("en-US,en;q=0.9")
            );
        }
        // A second refusal is the answer; any other failed status is not repeated.
        let (_directory, cfg) = settings();
        let server = Server::new(vec![
            Reply::html("<p>No.</p>").status(403),
            Reply::html("<p>Still no.</p>").status(403),
        ]);
        let error = fetch_with_context(&server.url("/page"), &cfg, None, true)
            .err()
            .unwrap();
        assert!(error.to_string().contains("403"), "{error}");
        assert_eq!(server.requests().len(), 2);
        let (_directory, cfg) = settings();
        let server = Server::new(vec![Reply::html("<p>Gone.</p>").status(404)]);
        assert!(fetch_with_context(&server.url("/page"), &cfg, None, true).is_err());
        assert_eq!(server.requests().len(), 1);
    }

    /// Bot checks of DataDome, PerimeterX, Incapsula, AWS WAF, Fastly (as
    /// PyPI shows it) and a Chinese check page, as their markup reads.
    const BOT_CHECKS: [&str; 7] = [
        "<html><head><title>example.test</title></head><body><p>Please enable JS and disable any ad blocker</p><iframe src=\"https://geo.captcha-delivery.com/captcha/?initialCid=x\"></iframe></body></html>",
        "<html><head><title>Access to this page has been denied</title></head><body><h1>Before we continue...</h1><p>Press &amp; Hold to confirm you are a human (and not a bot).</p><div id=\"px-captcha\"></div></body></html>",
        "<html><head><META NAME=\"robots\" CONTENT=\"noindex,nofollow\"></head><body><iframe id=\"main-iframe\" src=\"/_Incapsula_Resource?CWUDNSAI=9&xinfo=1\">Request unsuccessful. Incapsula incident ID: 123-456</iframe></body></html>",
        "<html><head><title></title><script src=\"https://abc.token.awswaf.example/abc/challenge.js\"></script></head><body><div id=\"challenge-container\"></div><noscript><h1>JavaScript is disabled</h1></noscript></body></html>",
        "<html><head><title>Client Challenge</title></head><body><noscript>JavaScript is disabled in your browser.</noscript><div id=\"loading-error\" role=\"alert\">A required part of this site couldn't load. This may be due to a browser extension, network issues, or browser settings.</div><script>loadScript('/_fs-ch-1T1wmsGaOgGaSxcX/errors.js')</script></body></html>",
        "<html><head><title>Just a moment...</title></head><body><div><h1>example.test</h1><p>Verifying you are human. This may take a few seconds.</p></div><script src=\"/cdn-cgi/challenge-platform/h/b/orchestrate/chl_page/v1\"></script></body></html>",
        "<html><head><title>访问验证</title></head><body><p>请输入验证码以继续访问</p><form><input name=c></form></body></html>",
    ];

    #[test]
    fn whole_page_bot_checks_are_challenges_and_forms_that_mention_codes_are_pages() {
        for page in BOT_CHECKS {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![Reply::html(page)]);
            let error = fetch_with_context(&server.url("/page"), &cfg, None, true)
                .err()
                .unwrap_or_else(|| panic!("a bot check is no page: {page}"));
            assert_eq!(error.to_string(), CHALLENGE_PAGE, "{page}");
        }
        // A login form and a help article that mention 验证码, a contact form
        // with a reCAPTCHA widget and a security code's name are pages.
        for page in [
            "<html><head><title>登录</title></head><body><h1>帮助</h1><p>账号登录 手机号 请输入验证码 获取验证码 忘记密码？</p></body></html>",
            "<html><head><title>帮助</title></head><body><h1>帮助</h1><p>如何关闭短信验证码？进入设置，在账号与安全里关闭登录时的短信验证码即可。</p></body></html>",
            "<html><head><title>帮助</title></head><body><h1>安全验证码</h1><p>安全验证码是银行卡背面的三位数字，付款时填写。</p></body></html>",
            "<html><head><title>Contact</title></head><body><h1>Contact</h1><p>Write to us with the form below and we answer within two days.</p><form><textarea></textarea><div class=\"g-recaptcha\"></div></form><script src=\"https://www.google.com/recaptcha/api.js\"></script></body></html>",
        ] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![Reply::html(page)]);
            assert!(!run(&server, &cfg).document().markdown.is_empty(), "{page}");
        }
    }

    #[test]
    fn raw_html_downloads_require_an_html_path_and_a_complete_document() {
        let doc =
            "<!DOCTYPE HTML><HTML><body><h1>Instructions</h1><p>First step.</p></body></HTML>";
        for (path, mime, text, html) in [
            ("/example.HTM?raw=1", "text/plain", doc, true),
            ("/guide.html", "text/plain; charset=utf-8", doc, true),
            ("/guide.txt", "text/plain", doc, false),
            ("/guide.html", "text/markdown", doc, false),
            ("/guide.html", "text/plain", "<html>printed example", false),
            (
                "/guide.html",
                "text/plain",
                "<htmlish>example</html>",
                false,
            ),
            (
                "/guide.html",
                "text/plain",
                "<!doctype html5>example</html>",
                false,
            ),
            (
                "/guide.html",
                "text/plain",
                "\u{feff} <html lang='sk'><body><h1>Instructions</h1><p>First step.</p></body></html>\n",
                true,
            ),
        ] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![Reply::text(text).header("Content-Type", mime)]);
            let outcome = fetch_with_context(&server.url(path), &cfg, None, true).unwrap();
            let md = outcome.document().markdown.trim();
            if html {
                assert!(
                    md.contains("# Instructions")
                        && md.contains("First step.")
                        && !md.contains("<HTML>"),
                    "{path}: {md}"
                );
            } else {
                assert_eq!(md, text, "{path}");
            }
        }
    }

    #[test]
    fn explicit_text_types_preserve_literal_html_challenge_examples() {
        for content_type in ["text/plain", "text/markdown"] {
            let (_directory, cfg) = settings();
            let example = "<html><body><p>Checking your browser before accessing this site.</p></body></html>";
            let server = Server::new(vec![
                Reply::text(example).header("Content-Type", content_type),
            ]);
            let fresh = run(&server, &cfg);
            assert_eq!(fresh.document().markdown, example);
            assert!(!fresh.cache_hit);
            let cached = run(&server, &cfg);
            assert_eq!(cached.document().markdown, example);
            assert!(cached.cache_hit);
            assert_eq!(server.requests().len(), 1);
        }
    }

    /// A CSV, TSV or markup response is read by the local reader its type
    /// names, or that its path names when it is served as `text/plain`, as
    /// a file of that format would be; the result is cached like text.
    #[test]
    fn delimited_and_markup_text_go_through_the_local_readers() {
        let table = "| stall | owner | goods | price |\n| --- | --- | --- | --- |\n| 1 | Avery | Bread | 2.50 |\n| 2 | Blake | Fish, chips | 6.00 |";
        let csv = "stall,owner,goods,price\n1,Avery,Bread,2.50\n2,Blake,\"Fish, chips\",6.00\n";
        let tsv =
            "stall\towner\tgoods\tprice\n1\tAvery\tBread\t2.50\n2\tBlake\tFish, chips\t6.00\n";
        for (path, content_type, body) in [
            ("/page", "text/csv", csv),
            ("/page", "application/csv", csv),
            ("/page", "text/tab-separated-values", tsv),
            ("/stalls.csv", "text/plain; charset=utf-8", csv),
            ("/stalls.tsv", "text/plain", tsv),
        ] {
            let (_directory, cfg) = settings();
            let server = Server::new(vec![Reply::text(body).header("Content-Type", content_type)]);
            let fresh = fetch_with_context(&server.url(path), &cfg, None, true).unwrap();
            assert_eq!(
                fresh.document().markdown.trim(),
                table,
                "{path} {content_type}"
            );
            let cached = fetch_with_context(&server.url(path), &cfg, None, true).unwrap();
            assert!(cached.cache_hit, "{path} {content_type}");
            assert_eq!(cached.document().markdown, fresh.document().markdown);
            for response in [fresh, cached] {
                assert!(!response.document().metadata.contains_key("source"));
                assert!(response.document().metadata.contains_key("format"));
            }
        }
        // A declared charset decodes the body before the reader sees it.
        let (_directory, mut cfg) = settings();
        cfg["cache"]["enabled"] = json!(false);
        let mut reply = Reply::text("").header("Content-Type", "text/csv; charset=gbk");
        reply.body = b"name,goods\n\xb5\xcf,\xb7\xe4\xc3\xdb\n".to_vec();
        let server = Server::new(vec![reply]);
        assert_eq!(
            run(&server, &cfg).document().markdown.trim(),
            "| name | goods |\n| --- | --- |\n| 迪 | 蜂蜜 |"
        );
        // reStructuredText becomes Markdown; plain text and Markdown, and a
        // CSV path served as Markdown, stay as written.
        let server = Server::new(vec![
            Reply::text("Market notes\n============\n\nThe stalls open at *eight*.\n")
                .header("Content-Type", "text/x-rst"),
        ]);
        let markdown = run(&server, &cfg).document().markdown.clone();
        assert!(markdown.starts_with("# Market notes"), "{markdown}");
        for (path, content_type) in [
            ("/notes.txt", "text/plain"),
            ("/page", "text/plain"),
            ("/stalls.csv", "text/markdown"),
        ] {
            let server = Server::new(vec![Reply::text(csv).header("Content-Type", content_type)]);
            let outcome = fetch_with_context(&server.url(path), &cfg, None, true).unwrap();
            assert_eq!(outcome.document().markdown, csv, "{path} {content_type}");
        }
    }

    #[test]
    fn downloaded_email_keeps_original_even_when_the_preview_is_filtered() {
        use base64::Engine;
        let (directory, cfg) = settings();
        let pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        let mail = format!(
            "Subject: Download\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=x\r\n\r\n\
             --x\r\nContent-Type: text/plain\r\n\r\nDocument body.\r\n\
             --x\r\nContent-Type: image/png\r\nContent-Disposition: attachment; filename=pixel.png\r\n\
             Content-Transfer-Encoding: base64\r\n\r\n{pixel}\r\n--x--\r\n"
        );
        let server = Server::new(vec![Reply::bytes("message/rfc822", mail.as_bytes())]);
        let result = crate::convert(
            &server.url("/document.EML"),
            crate::ConvertOptions {
                config: Some(cfg),
                output_dir: Some(directory.path().join("out")),
                llm: Some(false),
                ocr: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            result.markdown.contains("- [pixel.png]("),
            "{}",
            result.markdown
        );
        assert!(!result.markdown.contains("![pixel.png]("));
        assert_eq!(result.assets.len(), 1);
        assert_eq!(
            std::fs::read(&result.assets[0]).unwrap(),
            base64::engine::general_purpose::STANDARD
                .decode(pixel)
                .unwrap()
        );
    }

    #[test]
    fn downloaded_documents_with_owned_assets_bypass_the_page_cache() {
        let (directory, cfg) = settings();
        let reply = downloadable_email();
        let server = Server::new(vec![reply.clone(), reply]);
        for _ in 0..2 {
            let outcome =
                fetch_with_context(&server.url("/document.eml"), &cfg, None, true).unwrap();
            assert!(!outcome.cache_hit);
            assert_eq!(outcome.document().assets.len(), 1);
            assert_eq!(outcome.document().assets[0].bytes, [0, 1, 2, 255]);
            assert!(!outcome.document().metadata.contains_key("source"));
            assert!(
                outcome
                    .document()
                    .markdown
                    .contains(&outcome.document().assets[0].name)
            );
        }
        assert_eq!(server.requests().len(), 2);
        assert!(header(&server.requests()[1], "If-None-Match").is_none());
        assert!(!directory.path().join("fetch_cache.db").exists());
    }

    fn downloadable_email() -> Reply {
        let mail = "Subject: Download\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=x\r\n\r\n--x\r\nContent-Type: text/plain\r\n\r\nDocument body.\r\n--x\r\nContent-Type: application/octet-stream\r\nContent-Disposition: attachment; filename=data.bin\r\nContent-Transfer-Encoding: base64\r\n\r\nAAEC/w==\r\n--x--\r\n";
        Reply::text(mail)
            .header("Content-Type", "application/octet-stream")
            .header("ETag", "mail-v1")
    }

    #[test]
    fn successful_binary_transition_invalidates_previous_page_and_validator() {
        for validators in [true, false] {
            let (directory, mut cfg) = settings();
            let mut initial = Reply::text("old page without attachments");
            if validators {
                initial = initial.header("ETag", "old-page");
            }
            let reply = downloadable_email();
            let server = Server::new(vec![initial, reply.clone(), reply]);
            let url = server.url("/document.eml");
            assert!(
                !fetch_with_context(&url, &cfg, None, true)
                    .unwrap()
                    .cache_hit
            );
            // Without validators, force a refresh while the old TTL is fresh.
            cfg["cache"]["no_cache"] = json!(!validators);
            let fresh = fetch_with_context(&url, &cfg, None, true).unwrap();
            assert!(!fresh.cache_hit);
            assert_eq!(fresh.document().assets[0].bytes, [0, 1, 2, 255]);
            cfg["cache"]["no_cache"] = json!(false);
            let next = fetch_with_context(&url, &cfg, None, true).unwrap();
            assert!(!next.cache_hit);
            assert_eq!(next.document().assets[0].bytes, [0, 1, 2, 255]);
            let requests = server.requests();
            assert_eq!(requests.len(), 3);
            assert!(header(&requests[2], "If-None-Match").is_none());
            let db = rusqlite::Connection::open(directory.path().join("fetch_cache.db")).unwrap();
            assert_eq!(
                db.query_row("SELECT COUNT(*) FROM fetch_cache", [], |row| row
                    .get::<_, i64>(0))
                    .unwrap(),
                0
            );
        }
    }

    #[test]
    fn vxtwitter_parser_formats_note_tweet_media_and_quote_like_social_reader() {
        let url = Url::parse("https://x.com/foxshuo/status/2130328664705536184").unwrap();
        let payload = json!({
            "tweetID": "2130328664705536184",
            "tweetURL": "https://twitter.com/foxshuo/status/2130328664705536184",
            "user_name": "阑夕",
            "user_screen_name": "foxshuo",
            "date": "Tue Dec 08 15:48:27 +0000 2026",
            "date_epoch": 1_796_744_907,
            "text": "第一段说明。\n\n第二段展开，含更多细节。\n第三行继续。",
            "media_extended": [
                {
                    "type": "image",
                    "url": "https://pbs.twimg.com/media/HZBynkVboAAOWMs.jpg",
                    "altText": "图 [1]\n说明"
                },
                {
                    "type": "video",
                    "url": "https://video.twimg.com/amplify_video/9/vid/1920x1080/clip.mp4",
                    "thumbnail_url": "https://pbs.twimg.com/amplify_video_thumb/9/img/p.jpg"
                },
                {
                    "type": "gif",
                    "url": "https://video.twimg.com/tweet_video/loop.mp4",
                    "thumbnail_url": "https://pbs.twimg.com/tweet_video_thumb/loop.jpg"
                },
                {
                    "type": "image",
                    "url": "javascript:alert(1)"
                }
            ],
            "qrtURL": "https://twitter.com/grace/status/1894160928502858201",
            "qrt": {
                "tweetID": "1894160928502858201",
                "user_name": "Grace *Hopper*",
                "user_screen_name": "grace",
                "date": "Mon Feb 24 23:00:00 +0000 2025",
                "text": "Quoted line.",
                "media_extended": [
                    {
                        "type": "image",
                        "url": "https://pbs.twimg.com/media/Quote1?format=webp&name=medium"
                    }
                ]
            }
        });
        let doc = parse_vxtwitter_document(payload.to_string().as_bytes(), &url).unwrap();
        assert_eq!(
            doc.markdown,
            concat!(
                "第一段说明。\n\n第二段展开，含更多细节。\n\n第三行继续。\n\n",
                "![图 \\[1\\] 说明](https://pbs.twimg.com/media/HZBynkVboAAOWMs.jpg?name=orig)\n\n",
                "[![Video](https://pbs.twimg.com/amplify_video_thumb/9/img/p.jpg)](https://video.twimg.com/amplify_video/9/vid/1920x1080/clip.mp4)\n\n",
                "[![GIF](https://pbs.twimg.com/tweet_video_thumb/loop.jpg)](https://video.twimg.com/tweet_video/loop.mp4)\n\n",
                "> **Grace \\*Hopper\\* @grace** · 2025-02-24\n>\n",
                "> Quoted line.\n>\n",
                "> ![](https://pbs.twimg.com/media/Quote1?format=webp&name=large)\n>\n",
                "> [https://x.com/grace/status/1894160928502858201](https://x.com/grace/status/1894160928502858201)"
            )
        );
        assert_eq!(doc.metadata["title"], "Post by @foxshuo on X");
        assert_eq!(doc.metadata["author"], "@foxshuo");
        assert_eq!(doc.metadata["author_name"], "阑夕");
        assert_eq!(doc.metadata["site"], "X (Twitter)");
        assert_eq!(doc.metadata["published"], "2026-12-08");
        assert_eq!(doc.metadata["content_profile"], "social_post");
        assert_eq!(
            doc.metadata["description"],
            "第一段说明。 第二段展开，含更多细节。 第三行继续。"
        );

        // Media-only post (via mediaURLs fallback) and Snowflake ID date fallback.
        let media_only = json!({
            "tweetID": "1894221971766084049",
            "user_screen_name": "ada",
            "text": "",
            "mediaURLs": ["https://pbs.twimg.com/media/Only1.png"]
        });
        let doc = parse_vxtwitter_document(media_only.to_string().as_bytes(), &url).unwrap();
        assert_eq!(
            doc.markdown,
            "![](https://pbs.twimg.com/media/Only1.png?name=orig)"
        );
        assert_eq!(doc.metadata["published"], "2025-02-25");
        assert!(doc.metadata.get("description").is_none());

        // Empty or invalid responses fail cleanly.
        for bad in [b"{}".as_slice(), b"[]", b"not json", br#"{"text":"  "}"#] {
            assert!(parse_vxtwitter_document(bad, &url).is_err());
        }
    }

    #[test]
    fn x_tombstone_fallback_respects_all_privacy_and_policy_guards() {
        let status = Url::parse("https://x.com/foxshuo/status/2130328664705536184").unwrap();
        let article = Url::parse("https://x.com/foxshuo/article/2130328664705536184").unwrap();
        let other = Url::parse("https://example.com/posts/1").unwrap();
        let fixture = remote::Fixture::new(consent::Gate::new(None, None));
        let base_services = fixture.services("http://127.0.0.1:9");
        let cfg = config::defaults();

        // Allowed for public X status URL under default unwritten remote_consent.
        assert!(x_tombstone_fallback_allowed(
            &status,
            false,
            &cfg,
            &base_services
        ));
        // Allowed for TUN proxy Fake-IP when public_dns verifies it; refused if not.
        let mut fake_ip_ok = base_services.clone();
        fake_ip_ok.public_addresses = |_| Ok(true);
        fake_ip_ok.public_dns = |_| Ok(());
        assert!(x_tombstone_fallback_allowed(
            &status,
            false,
            &cfg,
            &fake_ip_ok
        ));
        let mut fake_ip_bad = fake_ip_ok.clone();
        fake_ip_bad.public_dns = |_| Err(Error::Fetch("dns failed".into()));
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &cfg,
            &fake_ip_bad
        ));

        // Non-status / non-X URLs never qualify.
        assert!(!x_tombstone_fallback_allowed(
            &article,
            false,
            &cfg,
            &base_services
        ));
        assert!(!x_tombstone_fallback_allowed(
            &other,
            false,
            &cfg,
            &base_services
        ));

        // Credentialed input URLs never qualify.
        assert!(!x_tombstone_fallback_allowed(
            &status,
            true,
            &cfg,
            &base_services
        ));

        // fetch.remote_consent: never / --no-remote-fetch blocks fallback.
        let mut never_cfg = cfg.clone();
        never_cfg["fetch"]["remote_consent"] = json!("never");
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &never_cfg,
            &base_services
        ));

        // MARKITAI_NO_REMOTE_FETCH blocks fallback.
        let mut env_off = base_services.clone();
        env_off
            .vars
            .insert("MARKITAI_NO_REMOTE_FETCH".into(), "1".into());
        assert!(!x_tombstone_fallback_allowed(
            &status, false, &cfg, &env_off
        ));

        // User-token serve jobs (refused) and local-only fallbacks are blocked.
        let mut refused = base_services.clone();
        refused.refused = true;
        assert!(!x_tombstone_fallback_allowed(
            &status, false, &cfg, &refused
        ));
        let mut local_only = base_services.clone();
        local_only.local_only = true;
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &cfg,
            &local_only
        ));

        // local_only_patterns and NO_PROXY block fallback.
        let mut pattern_cfg = cfg.clone();
        pattern_cfg["fetch"]["policy"]["local_only_patterns"] = json!(["x.com"]);
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &pattern_cfg,
            &base_services
        ));
        let mut no_proxy = base_services.clone();
        no_proxy.vars.insert("NO_PROXY".into(), "x.com".into());
        assert!(!x_tombstone_fallback_allowed(
            &status, false, &cfg, &no_proxy
        ));

        // Configured browser identity (user cookies) stays local.
        let mut cookie_cfg = cfg.clone();
        cookie_cfg["fetch"]["playwright"]["cookies"] =
            json!([{"name": "auth_token", "value": "synthetic", "domain": ".x.com"}]);
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &cookie_cfg,
            &base_services
        ));

        // Private host / non-public addresses block fallback.
        let mut private = base_services.clone();
        private.private_name = |_| true;
        assert!(!x_tombstone_fallback_allowed(
            &status, false, &cfg, &private
        ));
        let mut non_public = base_services.clone();
        non_public.public_addresses = |_| Err(Error::Fetch(PRIVATE_FOR_REMOTE.into()));
        assert!(!x_tombstone_fallback_allowed(
            &status,
            false,
            &cfg,
            &non_public
        ));
    }

    #[test]
    fn x_tombstone_fallback_fetches_loopback_vxtwitter_and_chains_cleanly() {
        let status = Url::parse("https://x.com/foxshuo/status/2130328664705536184").unwrap();
        let x_login = sites::Shown::html(
            &status,
            r#"<html><body><main><div>This post is only available in the X app</div></main></body></html>"#,
        )
        .refusal()
        .and_then(sites::Refusal::message)
        .expect("X login refusal");
        let vx_json = json!({
            "tweetID": "2130328664705536184",
            "user_name": "阑夕",
            "user_screen_name": "foxshuo",
            "date_epoch": 1_796_744_907,
            "text": "完整长推文正文第一段。\n\n完整长推文正文第二段。",
            "media_extended": [
                {"type": "image", "url": "https://pbs.twimg.com/media/HZBynkVboAAOWMs.jpg"}
            ]
        })
        .to_string();

        // 1. Default unwritten remote_consent: browser tombstone rescues via loopback vxtwitter.
        let mirror = Server::new(vec![
            Reply::text(&vx_json).header("Content-Type", "application/json"),
        ]);
        let cfg = config::defaults();
        let fixture = remote::Fixture::new(consent::Gate::new(None, None));
        let services = fixture.services("http://127.0.0.1:9");
        let outcome = chain_after_with_vxtwitter(
            status.as_str(),
            &status,
            false,
            &cfg,
            None,
            true,
            None,
            false,
            false,
            &services,
            Some(Error::Fetch(x_login.clone())),
            Some(&mirror.url("")),
        )
        .unwrap();
        let doc = outcome.document();
        assert!(
            doc.markdown.contains("完整长推文正文第一段。"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("完整长推文正文第二段。"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("![](https://pbs.twimg.com/media/HZBynkVboAAOWMs.jpg?name=orig)"),
            "{}",
            doc.markdown
        );
        assert_eq!(doc.metadata["fetch_strategy"], "vxtwitter");
        assert_eq!(outcome.strategy_chain, ["playwright", "vxtwitter"]);
        assert_eq!(outcome.strategy_attempts.len(), 2);
        assert_eq!(outcome.strategy_attempts[0].strategy, "playwright");
        assert_eq!(outcome.strategy_attempts[0].outcome, "failed");
        assert!(
            outcome.strategy_attempts[0]
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("login page")),
            "{:?}",
            outcome.strategy_attempts
        );
        assert_eq!(
            outcome.strategy_attempts[1],
            crate::FetchAttempt::ok("vxtwitter")
        );
        assert_eq!(doc.metadata["author"], "@foxshuo");
        assert_eq!(doc.metadata["author_name"], "阑夕");
        assert_eq!(doc.metadata["published"], "2026-12-08");
        assert!(doc.warnings.iter().any(|w| w == VXTWITTER_NOTICE));
        let requests = mirror.requests();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].starts_with("GET /foxshuo/status/2130328664705536184 "),
            "{}",
            requests[0]
        );
        assert_eq!(
            header(&requests[0], "Accept").as_deref(),
            Some("application/json")
        );

        // 2. fetch.remote_consent: never skips vxtwitter and keeps the X login refusal.
        let mirror_unused = Server::new(vec![]);
        let mut never_cfg = cfg.clone();
        never_cfg["fetch"]["remote_consent"] = json!("never");
        let err = chain_after_with_vxtwitter(
            status.as_str(),
            &status,
            false,
            &never_cfg,
            None,
            true,
            None,
            false,
            false,
            &services,
            Some(Error::Fetch(x_login.clone())),
            Some(&mirror_unused.url("")),
        )
        .err()
        .unwrap();
        assert_eq!(err.to_string(), x_login);
        assert!(mirror_unused.requests().is_empty());

        // 3. When vxtwitter fails (503) and remote_consent is explicitly always,
        //    the chain falls through to defuddle seamlessly.
        let mirror_down = Server::new(vec![Reply::text("down").status(503)]);
        let defuddle_server = Server::new(vec![Reply::text(
            "---\ntitle: \"Post by @foxshuo on X\"\n---\n\nFrom defuddle fallback.",
        )]);
        let explicit_fixture = remote::Fixture::new(consent::Gate::new(
            Some(consent::RemoteFallback {
                explicitly_always: true,
                explicit_fallback_patterns: false,
                ask: None,
                notify: Box::new(|_| true),
            }),
            None,
        ));
        let explicit_services = explicit_fixture.services(&defuddle_server.url(""));
        let outcome = chain_after_with_vxtwitter(
            status.as_str(),
            &status,
            false,
            &cfg,
            None,
            true,
            None,
            false,
            false,
            &explicit_services,
            Some(Error::Fetch(x_login)),
            Some(&mirror_down.url("")),
        )
        .unwrap();
        assert_eq!(outcome.document().markdown, "From defuddle fallback.");
        assert_eq!(outcome.document().metadata["fetch_strategy"], "defuddle");
        assert_eq!(
            outcome.strategy_chain,
            ["playwright", "vxtwitter", "defuddle"]
        );
        assert_eq!(outcome.strategy_attempts.len(), 3);
        assert_eq!(outcome.strategy_attempts[0].strategy, "playwright");
        assert_eq!(outcome.strategy_attempts[0].outcome, "failed");
        assert!(
            outcome.strategy_attempts[0]
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("login page")),
            "{:?}",
            outcome.strategy_attempts
        );
        assert_eq!(outcome.strategy_attempts[1].strategy, "vxtwitter");
        assert_eq!(outcome.strategy_attempts[1].outcome, "failed");
        assert_eq!(
            outcome.strategy_attempts[1].reason.as_deref(),
            Some("HTTP 503 from the vxtwitter service")
        );
        assert_eq!(
            outcome.strategy_attempts[2],
            crate::FetchAttempt::ok("defuddle")
        );
        assert_eq!(mirror_down.requests().len(), 1);
        assert_eq!(defuddle_server.requests().len(), 1);
    }

    #[test]
    fn vxtwitter_hardening_allowlists_hosts_escapes_alt_backslashes_and_caps_body() {
        let status = Url::parse("https://x.com/foxshuo/status/2130328664705536184").unwrap();
        let payload = json!({
            "tweetID": "2130328664705536184",
            "user_name": "Tester",
            "user_screen_name": "foxshuo",
            "text": "Post body.",
            "media_extended": [
                {
                    "type": "image",
                    "url": "https://evil.example/tracker.jpg",
                    "altText": "blocked"
                },
                {
                    "type": "image",
                    "url": "https://evilpbs.twimg.com/media/blocked.jpg"
                },
                {
                    "type": "image",
                    "url": "https://pbs.twimg.com.evil.com/media/blocked.jpg"
                },
                {
                    "type": "image",
                    "url": "https://pbs.twimg.com:8443/media/blocked.jpg"
                },
                {
                    "type": "image",
                    "url": "https://user:pass@pbs.twimg.com/media/blocked.jpg"
                },
                {
                    "type": "image",
                    "url": "https://sub.pbs.twimg.com/media/ok.jpg",
                    "altText": "trail\\ [x]\\"
                },
                {
                    "type": "video",
                    "url": "https://edge.video.twimg.com/vid/clip.mp4",
                    "thumbnail_url": "https://evil.example/poster.jpg"
                }
            ],
            "qrtURL": "https://evil.example/grace/status/1894160928502858201",
            "qrt": {
                "tweetID": "1894160928502858201",
                "tweetURL": "https://x.com/not-a-status",
                "user_screen_name": "grace",
                "text": "Quoted text without untrusted link."
            }
        });
        let doc = parse_vxtwitter_document(payload.to_string().as_bytes(), &status).unwrap();
        assert!(!doc.markdown.contains("evil.example"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("evilpbs.twimg.com"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("blocked.jpg"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("not-a-status"), "{}", doc.markdown);
        assert!(
            doc.markdown
                .contains("![trail\\\\ \\[x\\]\\\\](https://sub.pbs.twimg.com/media/ok.jpg)"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("[Video](https://edge.video.twimg.com/vid/clip.mp4)"),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown
                .contains("> Quoted text without untrusted link."),
            "{}",
            doc.markdown
        );

        // Oversized (> 4 MiB) vxtwitter response is rejected before JSON parsing,
        // both via Content-Length and when streamed without Content-Length.
        let cfg = config::defaults();
        for with_content_length in [true, false] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0_u8; 1024];
                let _ = std::io::Read::read(&mut stream, &mut buf);
                if with_content_length {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        (4_u64 << 20) + 1
                    );
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"text\":\"",
                    );
                    let chunk = vec![b'a'; 64 * 1024];
                    for _ in 0..66 {
                        if stream.write_all(&chunk).is_err() {
                            break;
                        }
                    }
                }
            });
            let origin = format!("http://{addr}");
            let err = fetch_x_vxtwitter_from(&origin, &status, &cfg)
                .err()
                .expect("oversized vxtwitter response must fail");
            handle.join().unwrap();
            assert!(err.to_string().contains("4 MiB"), "unexpected error: {err}");
        }
    }

    #[test]
    fn public_only_strips_admin_browser_identity_from_config() {
        let mut cfg = config::defaults();
        cfg["fetch"]["playwright"] = json!({
            "session_mode": "domain_persistent",
            "attach": "always",
            "cookies": [{"name": "sid", "value": "admin-cookie", "domain": "x.com"}],
            "http_credentials": {"username": "admin", "password": "secret"},
            "extra_http_headers": {"Authorization": "Bearer secret"}
        });
        assert!(browser::identity_configured(&cfg));
        let sanitized = strip_browser_identity(&cfg);
        assert!(!browser::identity_configured(&sanitized));
        assert_eq!(
            sanitized.pointer("/fetch/playwright/session_mode"),
            Some(&json!("isolated"))
        );
        assert_eq!(
            sanitized.pointer("/fetch/playwright/attach"),
            Some(&json!("off"))
        );
        assert!(sanitized.pointer("/fetch/playwright/cookies").is_none());
        assert!(
            sanitized
                .pointer("/fetch/playwright/http_credentials")
                .is_none()
        );
        assert!(
            sanitized
                .pointer("/fetch/playwright/extra_http_headers")
                .is_none()
        );
    }

    #[test]
    fn attach_fallback_triggers_only_on_refusals() {
        assert!(should_attach_fallback(&Error::Fetch(
            "Bilibili served a verification page instead of the content: ...".into()
        )));
        assert!(should_attach_fallback(&Error::Fetch(
            "X served a login page instead of the content: ...".into()
        )));
        assert!(should_attach_fallback(&Error::Fetch(
            "HTTP 403 for https://medium.com/@a/b: Medium refuses automated clients".into()
        )));
        assert!(should_attach_fallback(&Error::Fetch(CHALLENGE_PAGE.into())));
        assert!(!should_attach_fallback(&Error::Unsupported(
            "Chromium is not installed; run 'markitai doctor --fix'".into()
        )));
        assert!(!should_attach_fallback(&Error::Fetch(
            "HTTP 404 for https://example.com/missing".into()
        )));
        assert!(!should_attach_fallback(&Error::Fetch(
            "HTTP 410 for https://example.com/gone".into()
        )));
        assert!(!should_attach_fallback(&Error::InvalidInput(
            "Invalid URL".into()
        )));
    }

    #[test]
    fn public_only_fetch_never_reads_open_cached_private_host_entry() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config::defaults();
        cfg["cache"]["global_dir"] = json!(dir.path().to_string_lossy());
        cfg["fetch"]["strategy"] = json!("static");

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let url = format!("http://localhost:{port}/admin");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = std::io::Read::read(&mut stream, &mut buf);
            let body = "<html><body><article><h1>Admin Secret</h1><p>Private internal dashboard content that must never leak to a public-only user token fetch.</p></article></body></html>";
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        });

        // Admin/CLI (Open) fetch populates the shared fetch cache.
        let admin = fetch_with_services(
            &url,
            &cfg,
            Some("static"),
            false,
            None,
            false,
            &Services::production(),
        )
        .unwrap();
        server.join().unwrap();
        let FetchContent::Document(doc) = admin.content else {
            panic!("expected document");
        };
        assert!(doc.markdown.contains("Admin Secret"));

        // User-token (PublicOnly) fetch of the exact same localhost URL must NOT hit
        // the Open cache entry and must be refused.
        let err = fetch_with_services(
            &url,
            &cfg,
            Some("static"),
            false,
            None,
            true,
            &Services::production(),
        )
        .err()
        .expect("public_only must refuse private host even when cached by Open fetch");
        assert!(
            err.to_string().contains(public_net::PAGE_REFUSED),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn x_video_layers_b_and_a_precedence_fallback_and_privacy_gates() {
        let post_html = concat!(
            r#"<html><head><title>Ada on X</title></head><body><main><article>"#,
            r#"<div><a href="/ada"><div>Ada</div></a><a href="/ada"><span>@ada</span></a></div>"#,
            r#"<div dir="auto">Demo clip</div>"#,
            r#"<div><video poster="https://pbs.twimg.com/amplify_video_thumb/42/img/clip?format=webp&amp;name=medium" src="blob:https://x.com/dead"></video></div>"#,
            r#"<div><a href="/ada/status/2134597610761805880">Dec 20, 2026</a></div>"#,
            r#"<div data-engagement-action="like"><button>10</button></div>"#,
            r#"</article><article>"#,
            r#"<div><a href="/bob"><div>Bob</div></a><a href="/bob"><span>@bob</span></a></div>"#,
            r#"<div dir="auto">Great video!</div>"#,
            r#"<div><a href="/bob/status/2134597610761805881">Dec 20, 2026</a></div>"#,
            r#"<div data-engagement-action="like"><button>2</button></div>"#,
            r#"</article></main></body></html>"#,
        );
        let post_url = "https://x.com/ada/status/2134597610761805880";
        let make_page = |cdp_script: Option<String>| browser::BrowserPage {
            html: post_html.into(),
            final_url: post_url.into(),
            title: "Ada on X".into(),
            screenshots: Vec::new(),
            view: None,
            x_video_script: cdp_script,
            warnings: Vec::new(),
        };
        let mut services = Services::production();
        services.public_dns = |_| Ok(());

        // 1. Layer B (CDP) wins: zero mirror requests, no mirror notice, comments and snapshot preserved.
        let vx_unused = Server::new(vec![]);
        let cdp_script = formats::encode_x_video_script(&[(
            "https://pbs.twimg.com/amplify_video_thumb/42/img/clip.jpg".into(),
            "https://video.twimg.com/amplify_video/42/vid/cdp.mp4?tag=29".into(),
        )]);
        let cfg = config::defaults();
        let outcome = browser_outcome_with_mirror(
            make_page(cdp_script),
            &cfg,
            Some(XVideoMirror {
                vxtwitter_api: Some(&vx_unused.url("")),
                fxtwitter_api: None,
                input_credentialed: false,
                services: &services,
            }),
        )
        .unwrap();
        assert!(vx_unused.requests().is_empty(), "Layer B must skip mirror");
        assert!(
            outcome
                .document()
                .markdown
                .contains("[![Video](https://pbs.twimg.com/amplify_video_thumb/42/img/clip?format=webp&name=medium)](https://video.twimg.com/amplify_video/42/vid/cdp.mp4?tag=29)"),
            "{}",
            outcome.document().markdown
        );
        assert!(outcome.document().markdown.contains("## Comments"));
        assert!(
            !outcome
                .document()
                .warnings
                .iter()
                .any(|w| w.contains("mirror"))
        );
        assert_eq!(outcome.html.as_deref(), Some(post_html));

        // 2. Layer B absent -> Layer A falls back from failing VxTwitter to FxTwitter,
        //    backfilling ONLY the MP4 link while keeping Playwright text, comments, and snapshot.
        let vx_fail = Server::new(vec![Reply::text("down").status(503)]);
        let fx_ok = Server::new(vec![
            Reply::text(
                r#"{"tweet":{"media":{"videos":[{"type":"video","thumbnail_url":"https://pbs.twimg.com/amplify_video_thumb/42/img/clip.jpg","formats":[{"url":"https://video.twimg.com/amplify_video/42/vid/fx-hd.mp4","bitrate":3000000,"container":"mp4"}]}]}}}"#,
            )
            .header("Content-Type", "application/json"),
        ]);
        let outcome = browser_outcome_with_mirror(
            make_page(None),
            &cfg,
            Some(XVideoMirror {
                vxtwitter_api: Some(&vx_fail.url("")),
                fxtwitter_api: Some(&fx_ok.url("")),
                input_credentialed: false,
                services: &services,
            }),
        )
        .unwrap();
        assert_eq!(vx_fail.requests().len(), 1);
        assert_eq!(fx_ok.requests().len(), 1);
        assert!(
            outcome
                .document()
                .markdown
                .contains("[![Video](https://pbs.twimg.com/amplify_video_thumb/42/img/clip?format=webp&name=medium)](https://video.twimg.com/amplify_video/42/vid/fx-hd.mp4)"),
            "{}",
            outcome.document().markdown
        );
        assert!(outcome.document().markdown.contains("Great video!"));
        assert!(
            outcome
                .document()
                .warnings
                .iter()
                .any(|w| w == X_VIDEO_MIRROR_NOTICE)
        );
        assert_eq!(outcome.html.as_deref(), Some(post_html));

        // 3. Privacy opt-out (`fetch.remote_consent: never`) blocks Layer A completely.
        let mut no_remote_cfg = config::defaults();
        no_remote_cfg["fetch"]["remote_consent"] = json!("never");
        let vx_blocked = Server::new(vec![]);
        let outcome = browser_outcome_with_mirror(
            make_page(None),
            &no_remote_cfg,
            Some(XVideoMirror {
                vxtwitter_api: Some(&vx_blocked.url("")),
                fxtwitter_api: None,
                input_credentialed: false,
                services: &services,
            }),
        )
        .unwrap();
        assert!(vx_blocked.requests().is_empty());
        assert!(
            outcome
                .document()
                .markdown
                .contains("![Video](https://pbs.twimg.com/amplify_video_thumb/42/img/clip?format=webp&name=medium)")
        );
        assert!(!outcome.document().markdown.contains("video.twimg.com"));
    }

    #[test]
    fn discourse_text_markdown_moves_header_metadata_to_frontmatter_and_cleans_replies() {
        let mut doc = Document {
            markdown: concat!(
                "# Conform InlineArray to Hashable\n\n",
                "**URL:** <https://forums.swift.org/t/conform-inlinearray-to-hashable/88432>\\\n",
                "**Category:** Pitches\\\n",
                "**Created:** [July 21, 2026, 3:19pm UTC](https://forums.swift.org/t/conform-inlinearray-to-hashable/88432 \"2026-07-21T15:19:10Z\")\\\n",
                "**Posts on this page:** 14\\\n",
                "**Page:** 1\n\n",
                "<div class=\"post-metadata\">\n\n",
                "**Author:** ![scanon](https://sea2.discourse-cdn.com/swift/user_avatar/scanon.png) [@scanon](https://forums.swift.org/u/scanon)\\\n",
                "**Post date:** [July 21, 2026, 3:19pm UTC](https://forums.swift.org/t/conform-inlinearray-to-hashable/88432/1 \"2026-07-21T15:19:10Z\")\n\n",
                "</div>\n\n",
                "Opening proposal body.\n\n",
                "<div class=\"post-metadata\">\n\n",
                "**Author:** ![allevato](https://sea2.discourse-cdn.com/swift/user_avatar/allevato.png) [@allevato](https://forums.swift.org/u/allevato)\\\n",
                "**Post date:** [July 21, 2026, 3:52pm UTC](https://forums.swift.org/t/conform-inlinearray-to-hashable/88432/3 \"2026-07-21T15:52:56Z\")\n\n",
                "</div>\n\n",
                "Reply body."
            )
            .to_owned(),
            ..Default::default()
        };
        normalize_discourse_markdown(&mut doc);
        assert_eq!(doc.metadata["title"], "Conform InlineArray to Hashable");
        assert_eq!(doc.metadata["category"], "Pitches");
        assert_eq!(doc.metadata["published"], "2026-07-21");
        assert_eq!(doc.metadata["author"], "scanon");
        assert_eq!(doc.metadata["site"], "Discourse");
        assert!(!doc.markdown.contains("**URL:**"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("**Category:**"), "{}", doc.markdown);
        assert!(
            !doc.markdown.contains("Posts on this page:"),
            "{}",
            doc.markdown
        );
        assert!(!doc.markdown.contains("post-metadata"), "{}", doc.markdown);
        assert!(!doc.markdown.contains("user_avatar"), "{}", doc.markdown);
        assert!(
            doc.markdown.contains("Opening proposal body."),
            "{}",
            doc.markdown
        );
        assert!(
            doc.markdown.contains("**[@allevato](https://forums.swift.org/u/allevato)** · [2026-07-21](https://forums.swift.org/t/conform-inlinearray-to-hashable/88432/3)"),
            "{}",
            doc.markdown
        );
        assert!(doc.markdown.contains("Reply body."), "{}", doc.markdown);
    }

    #[test]
    fn summarize_attempt_reason_sanitizes_prefixes_urls_remediation_and_length() {
        // Collapses newlines/tabs, strips redundant leading prefixes, compacts HTTP URLs
        // (stripping query tokens) and trims verbose remediation advice.
        let raw = "Fetch failed:  HTTP 403 for https://user:pw@zhihu.com/question/1?token=secret123&x=1#frag:\n\tZhihu refuses automated clients; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file; or give the local browser your own logged-in cookies for zhihu.com; the site said: access denied (code 40362)";
        let summary = summarize_attempt_reason(raw);
        assert!(!summary.contains('\n') && !summary.contains('\t'));
        assert!(!summary.contains("Fetch failed:"));
        assert!(!summary.contains("secret123"));
        assert!(!summary.contains("user:pw"));
        assert!(!summary.contains("open the page in your browser"));
        assert!(
            summary.starts_with("HTTP 403: Zhihu refuses automated clients"),
            "{summary}"
        );
        assert!(
            summary.contains("the site said: access denied (code 40362)"),
            "{summary}"
        );

        // Preserves Cloudflare, login, JS-required, timeout, and network cues.
        assert_eq!(
            summarize_attempt_reason(
                "HTTP 403 for https://example.com/a?api_key=abc: the site's Cloudflare bot check refused this client; open the page in your browser and save it"
            ),
            "HTTP 403: the site's Cloudflare bot check refused this client"
        );
        assert_eq!(
            summarize_attempt_reason(
                "HTTP 401 for https://example.com/p?jwt=eyJ: the site refused access; it may block automated clients or need a login"
            ),
            "HTTP 401: the site refused access; it may block automated clients or need a login"
        );
        assert_eq!(
            summarize_attempt_reason(
                "Error: Redirect to https://alice:pass@example.com/auth?code=secret#top failed"
            ),
            "Redirect to https://example.com/auth failed"
        );
        assert_eq!(
            summarize_attempt_reason(CHALLENGE_PAGE),
            "HTML challenge page cannot be extracted"
        );

        // Caps cleanly at 160 characters with trailing ellipsis.
        let very_long = format!(
            "Browser navigation timed out while waiting for {}",
            "segment ".repeat(40)
        );
        let capped = summarize_attempt_reason(&very_long);
        assert!(
            capped.chars().count() <= 160,
            "len={}: {capped}",
            capped.chars().count()
        );
        assert!(capped.ends_with('…'), "{capped}");
        assert!(
            capped.starts_with("Browser navigation timed out"),
            "{capped}"
        );
    }

    #[test]
    fn fetch_and_convert_record_strategy_chains_for_success_cache_failure_attach_and_files() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config::defaults();
        cfg["cache"]["global_dir"] = json!(dir.path().to_string_lossy().as_ref());
        cfg["cache"]["enabled"] = json!(true);
        cfg["fetch"]["remote_consent"] = json!("never");

        // 1. Direct static hit and subsequent cache hit record [static(ok)].
        let server = Server::new(vec![Reply::html(
            "<html><body><article><h1>Cached Article</h1><p>Static content with enough words to pass extraction cleanly.</p></article></body></html>",
        )]);
        let url = server.url("/article");
        let mut attempts = Vec::new();
        let first =
            fetch_with_runtime_traced(&url, &cfg, None, true, None, false, false, &mut attempts)
                .unwrap();
        assert!(!first.cache_hit);
        assert_eq!(first.strategy_chain, ["static"]);
        assert_eq!(first.strategy_attempts, [crate::FetchAttempt::ok("static")]);
        assert_eq!(attempts, [crate::FetchAttempt::ok("static")]);
        assert_eq!(first.document().metadata["fetch_strategy"], "static");

        let mut cached_attempts = Vec::new();
        let second = fetch_with_runtime_traced(
            &url,
            &cfg,
            None,
            true,
            None,
            false,
            false,
            &mut cached_attempts,
        )
        .unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.strategy_chain, ["static"]);
        assert_eq!(
            second.strategy_attempts,
            [crate::FetchAttempt::ok("static")]
        );
        assert_eq!(cached_attempts, [crate::FetchAttempt::ok("static")]);

        // 2. Failed static fetch propagates static(failed, reason) into ConversionFailure.
        let fail_server = Server::new(vec![Reply::text("not found").status(404)]);
        let fail_url = fail_server.url("/missing?token=secret");
        let failure = crate::convert_with_context_detailed(
            &fail_url,
            crate::ConvertOptions {
                config: Some(cfg.clone()),
                ..Default::default()
            },
            crate::ConvertContext::default(),
        )
        .unwrap_err();
        assert_eq!(failure.fetch_chain(), ["static"]);
        assert_eq!(failure.fetch_attempts.len(), 1);
        assert_eq!(failure.fetch_attempts[0].strategy, "static");
        assert_eq!(failure.fetch_attempts[0].outcome, "failed");
        let reason = failure.fetch_attempts[0].reason.as_deref().unwrap();
        assert!(reason.starts_with("HTTP 404:"), "{reason}");
        assert!(!reason.contains("secret"), "{reason}");

        // 3. Explicit remote strategy failing over locally records [jina(failed, reason), static(ok)].
        let local_server = Server::new(vec![Reply::html(
            "<html><body><article><h1>Local Fallback</h1><p>Read locally after chosen remote strategy was refused.</p></article></body></html>",
        )]);
        let local_url = local_server.url("/local-fallback");
        let mut jina_cfg = cfg.clone();
        jina_cfg["fetch"]["strategy"] = json!("jina");
        jina_cfg["fetch"]["remote_consent"] = json!("never");
        let remote_fixture = remote::Fixture::new(consent::Gate::new(None, None));
        let mut services = remote_fixture.services("http://127.0.0.1:1");
        services.local_fallback = true;
        let outcome = fetch_with_services(
            &local_url,
            &jina_cfg,
            Some("jina"),
            true,
            None,
            false,
            &services,
        )
        .unwrap();
        assert_eq!(outcome.document().metadata["fetch_strategy"], "static");
        assert_eq!(outcome.strategy_chain, ["jina", "static"]);
        assert_eq!(outcome.strategy_attempts.len(), 2);
        assert_eq!(outcome.strategy_attempts[0].strategy, "jina");
        assert_eq!(outcome.strategy_attempts[0].outcome, "failed");
        assert!(
            outcome.strategy_attempts[0].reason.is_some(),
            "{:?}",
            outcome.strategy_attempts
        );
        assert_eq!(
            outcome.strategy_attempts[1],
            crate::FetchAttempt::ok("static")
        );

        // 4. Live CDP attach browser outcomes report "attach" while headless reports "playwright".
        let page = |url: &str| {
            browser::BrowserPage {
            html: "<html><body><article><h1>Browser Page</h1><p>Rendered text with plenty of words for extraction.</p></article></body></html>".into(),
            final_url: url.into(),
            title: "Browser Page".into(),
            screenshots: Vec::new(),
            warnings: Vec::new(),
            view: None,
            x_video_script: None,
        }
        };
        let attached = browser_response_outcome_inner(
            browser::BrowserResponse::Page(page("https://example.test/attached")),
            &cfg,
            true,
            None,
            true,
            true,
        )
        .unwrap();
        assert_eq!(attached.document().metadata["fetch_strategy"], "attach");
        assert_eq!(attached.document().metadata["renderer"], "attach");
        let headless = browser_response_outcome_inner(
            browser::BrowserResponse::Page(page("https://example.test/headless")),
            &cfg,
            true,
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(headless.document().metadata["fetch_strategy"], "playwright");
        assert_eq!(headless.document().metadata["renderer"], "playwright");

        // 5. Local file conversion leaves fetch_strategy None and fetch_chain/fetch_attempts empty.
        let file = dir.path().join("notes.txt");
        std::fs::write(&file, "Plain local text document.").unwrap();
        let file_out = crate::convert_with_context_detailed(
            file.to_str().unwrap(),
            crate::ConvertOptions {
                config: Some(cfg),
                ..Default::default()
            },
            crate::ConvertContext::default(),
        )
        .unwrap();
        assert_eq!(file_out.fetch_strategy(), None);
        assert!(file_out.fetch_chain().is_empty());
        assert!(file_out.fetch_attempts().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn convert_detailed_records_both_static_and_playwright_failure_reasons() {
        let dir = tempfile::tempdir().unwrap();
        let fake_browser = dir.path().join("fake-chromium");
        crate::test_scripts::write_executable(&fake_browser, "#!/bin/sh\nexit 1\n");

        let mut cfg = config::defaults();
        cfg["cache"]["global_dir"] = json!(dir.path().to_string_lossy().as_ref());
        cfg["cache"]["enabled"] = json!(false);
        cfg["fetch"]["remote_consent"] = json!("never");
        cfg["fetch"]["playwright"]["executable_path"] =
            json!(fake_browser.to_string_lossy().as_ref());

        let js_server = Server::new(vec![Reply::html(
            "<html><body><noscript>Please enable JavaScript to view this page.</noscript></body></html>",
        )]);
        let failure = crate::convert_with_context_detailed(
            &js_server.url("/spa"),
            crate::ConvertOptions {
                config: Some(cfg),
                ..Default::default()
            },
            crate::ConvertContext::default(),
        )
        .unwrap_err();
        assert_eq!(failure.fetch_chain(), ["static", "playwright"]);
        assert_eq!(failure.fetch_attempts.len(), 2);
        assert_eq!(failure.fetch_attempts[0].strategy, "static");
        assert_eq!(failure.fetch_attempts[0].outcome, "failed");
        assert!(
            failure.fetch_attempts[0]
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("JavaScript")),
            "{:?}",
            failure.fetch_attempts
        );
        assert_eq!(failure.fetch_attempts[1].strategy, "playwright");
        assert_eq!(failure.fetch_attempts[1].outcome, "failed");
        assert!(
            failure.fetch_attempts[1]
                .reason
                .as_deref()
                .is_some_and(|r| !r.is_empty()),
            "{:?}",
            failure.fetch_attempts
        );
    }

    #[test]
    fn trace_replace_last_dedups_and_auto_capture_probe_pdf_avoids_false_static_step() {
        // 1. Trace::replace_last_if avoids adjacent duplicates when a fallback hits a cached step.
        let dedup = Trace::default();
        dedup.record_ok("jina");
        dedup.record_ok("static");
        dedup.replace_last_if("static", "jina");
        assert_eq!(dedup.into_attempts(), [crate::FetchAttempt::ok("jina")]);

        let replaced = Trace::default();
        replaced.record_ok("static");
        replaced.replace_last_if("static", "playwright");
        assert_eq!(
            replaced.into_attempts(),
            [crate::FetchAttempt::ok("playwright")]
        );

        let empty = Trace::default();
        empty.replace_last_if("static", "static");
        assert_eq!(empty.into_attempts(), [crate::FetchAttempt::ok("static")]);

        let untouched = Trace::default();
        untouched.record_failed("static", JS_REQUIRED);
        untouched.record_ok("playwright");
        untouched.replace_last_if("static", "jina");
        assert_eq!(
            untouched.into_attempts(),
            [
                crate::FetchAttempt::failed("static", Some(JS_REQUIRED.into())),
                crate::FetchAttempt::ok("playwright"),
            ]
        );

        // 2. "auto" with screenshot capture on an HTML page does NOT record "static" for probe_pdf.
        let dir = tempfile::tempdir().unwrap();
        let mut capture_cfg = config::defaults();
        capture_cfg["cache"]["global_dir"] = json!(dir.path().to_string_lossy().as_ref());
        capture_cfg["cache"]["enabled"] = json!(false);
        capture_cfg["screenshot"]["enabled"] = json!(true);
        capture_cfg["fetch"]["remote_consent"] = json!("never");
        capture_cfg["fetch"]["playwright"]["executable_path"] = json!(
            dir.path()
                .join("missing-browser")
                .to_string_lossy()
                .as_ref()
        );

        let html_server = Server::new(vec![Reply::html(
            "<html><body><article><h1>Capture Page</h1><p>Page that will render with browser screenshots.</p></article></body></html>",
        )]);
        let mut html_attempts = Vec::new();
        let html_err = fetch_with_runtime_traced(
            &html_server.url("/page"),
            &capture_cfg,
            None,
            true,
            None,
            false,
            false,
            &mut html_attempts,
        );
        assert!(html_err.is_err());
        assert_eq!(
            crate::fetch_chain_from_attempts(&html_attempts),
            ["playwright"]
        );
        assert_eq!(html_attempts.len(), 1);
        assert_eq!(html_attempts[0].outcome, "failed");
        assert!(html_attempts[0].reason.is_some());

        // 3. "auto" with screenshot capture on a PDF URL records [static(ok)].
        let pdf_server = Server::new(vec![Reply::bytes("application/pdf", b"%PDF-1.4\n%%EOF\n")]);
        let mut pdf_attempts = Vec::new();
        let pdf_outcome = fetch_with_runtime_traced(
            &pdf_server.url("/doc.pdf"),
            &capture_cfg,
            None,
            true,
            None,
            false,
            false,
            &mut pdf_attempts,
        )
        .unwrap();
        assert_eq!(pdf_attempts, [crate::FetchAttempt::ok("static")]);
        assert_eq!(pdf_outcome.strategy_chain, ["static"]);
        assert_eq!(
            pdf_outcome.strategy_attempts,
            [crate::FetchAttempt::ok("static")]
        );

        // 4. "auto" with screenshot capture failing during probe_pdf records [static(failed, reason)].
        let fail_server = Server::new(vec![Reply::text("not found").status(404)]);
        let mut fail_attempts = Vec::new();
        let fail_err = fetch_with_runtime_traced(
            &fail_server.url("/gone"),
            &capture_cfg,
            None,
            true,
            None,
            false,
            false,
            &mut fail_attempts,
        );
        assert!(fail_err.is_err());
        assert_eq!(fail_attempts.len(), 1);
        assert_eq!(fail_attempts[0].strategy, "static");
        assert_eq!(fail_attempts[0].outcome, "failed");
        assert!(
            fail_attempts[0]
                .reason
                .as_deref()
                .is_some_and(|r| r.starts_with("HTTP 404:")),
            "{fail_attempts:?}"
        );
    }
}

#[cfg(test)]
mod pdf_tests;

#[cfg(test)]
mod robustness_tests;

#[cfg(test)]
mod remote_tests;

#[cfg(test)]
mod bounded_fixture_io {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/support/bounded_read.rs"
    ));
}
