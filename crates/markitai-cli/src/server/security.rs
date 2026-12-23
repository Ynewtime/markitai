use super::{
    State,
    types::{ApiError, ApiResult, MAX_REQUEST},
};
use axum::{
    extract::{ConnectInfo, Request, State as ExtractState},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::{
    collections::HashMap,
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub(in crate::server) struct Trusted(pub bool);

/// Snapshot of `State::token_generation` subscribed BEFORE authentication so
/// long-lived SSE streams observe any revocation/rotation that raced with auth.
#[derive(Clone)]
pub(super) struct TokenGeneration(pub tokio::sync::watch::Receiver<u64>);

/// Snapshot of `Tickets` generation observed BEFORE authentication so a
/// concurrent token rotation/revocation prevents stale download ticket issuance.
#[derive(Clone, Copy)]
pub(super) struct TicketGeneration(pub u64);

/// Whether the request carries any reverse-proxy forwarding header.
pub(in crate::server) fn has_forwarding_headers(headers: &axum::http::HeaderMap) -> bool {
    headers.keys().any(|name| {
        let s = name.as_str();
        s == "forwarded" || s == "x-real-ip" || s.starts_with("x-forwarded-")
    })
}

/// Who an API request acts for, resolved once by [`guard`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Principal {
    /// The server token, or a loopback client of a `--no-auth` server.
    Admin,
    /// A user token created in the workbench.
    User { id: String, label: String },
    /// A client of a `--no-auth` server that is not loopback.
    Anonymous,
}

impl Principal {
    /// The user token's id, for a user.
    pub(super) fn user(&self) -> Option<&str> {
        match self {
            Self::User { id, .. } => Some(id),
            _ => None,
        }
    }
    /// Whether this caller may see `job`: a user sees only its own jobs.
    pub(super) fn sees(&self, job: &super::jobs::Job) -> bool {
        self.user()
            .is_none_or(|id| job.owner.as_deref() == Some(id))
    }
    /// The registered job `id` if this caller may see it, else `job_not_found`.
    pub(super) fn job(&self, state: &State, id: &str) -> ApiResult<Arc<super::jobs::Job>> {
        let job = super::jobs::get(state, id)?;
        if self.sees(&job) {
            Ok(job)
        } else {
            Err(super::jobs::not_found())
        }
    }
}

impl<S: Send + Sync> axum::extract::FromRequestParts<S> for Principal {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _: &S,
    ) -> Result<Self, Self::Rejection> {
        // The guard always sets it; without the guard nothing is restricted.
        Ok(parts
            .extensions
            .get::<Self>()
            .cloned()
            .unwrap_or(Self::Anonymous))
    }
}

pub(super) fn equal_secret(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    for (index, byte) in right.iter().enumerate() {
        difference |= usize::from(left.get(index).copied().unwrap_or(0) ^ byte);
    }
    difference == 0
}

pub(super) fn ready_proof(token: &str, challenge: &str) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let mut hasher = Sha256::new();
    hasher.update(b"markitai-ready-v1:");
    hasher.update(token.as_bytes());
    hasher.update(b":");
    hasher.update(challenge.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}
fn hostname(value: &str) -> Option<String> {
    let url = url::Url::parse(&format!("http://{value}/")).ok()?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    Some(
        url.host_str()?
            .trim_matches(['[', ']'])
            .to_ascii_lowercase(),
    )
}
fn origin_url(value: &str) -> Option<url::Url> {
    let url = url::Url::parse(value).ok()?;
    (["http", "https"].contains(&url.scheme())
        && url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none())
    .then_some(url)
}

fn same_authority(origin: &url::Url, host: &str) -> bool {
    // Host carries no scheme. For a TLS-terminating proxy, use the browser's
    // scheme to interpret an omitted default port; never trust forwarding headers.
    origin_url(&format!("{}://{host}/", origin.scheme())).is_some_and(|target| {
        origin.host_str() == target.host_str()
            && origin.port_or_known_default() == target.port_or_known_default()
    })
}
pub(super) fn allowed_host(value: &str) -> ApiResult<String> {
    let host = hostname(value)
        .ok_or_else(|| ApiError::new(400, "invalid_allowed_host", "invalid allowed host"))?;
    if host.is_empty() {
        return Err(ApiError::new(
            400,
            "invalid_allowed_host",
            "invalid allowed host",
        ));
    }
    Ok(host)
}

pub(super) async fn guard(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
    next: Next,
) -> Response {
    let private = admin_path(request.uri().path())
        || me_path(request.uri().path())
        || super::update::control_path(request.uri().path())
        || super::clips::is_ingest_request(request.method(), request.uri().path())
        || request.uri().path() == "/api/convert-defaults";
    let mut response = guard_inner(state, request, next).await;
    if private {
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-store"),
        );
    }
    response
}

/// Every settings route, present or future.
fn settings_path(path: &str) -> bool {
    path == "/api/settings" || path.starts_with("/api/settings/")
}

/// The route that replaces the access token; admin only like the settings.
const REGENERATE: &str = "/api/access-token/regenerate";

/// The user-token routes; admin only like the settings.
fn tokens_path(path: &str) -> bool {
    path == "/api/access-tokens" || path.starts_with("/api/access-tokens/")
}

/// A user token's own routes (`/api/me/…`); never cached either.
fn me_path(path: &str) -> bool {
    path == "/api/me" || path.starts_with("/api/me/")
}

/// Routes only an admin may use.
fn admin_path(path: &str) -> bool {
    settings_path(path)
        || path == REGENERATE
        || tokens_path(path)
        || super::clips::is_admin_path(path)
        || super::update::update_path(path)
}

/// The job a route names in its path: `/api/jobs/{job_id}…`, and
/// `DELETE /api/history/{job_id}`, as the raw segment. Job ids are 12
/// lowercase hex digits, so a percent-encoded segment never names a job.
fn path_job<'a>(method: &axum::http::Method, path: &'a str) -> Option<&'a str> {
    if let Some(rest) = path.strip_prefix("/api/jobs/") {
        return Some(rest.split('/').next().unwrap_or(rest));
    }
    let rest = path.strip_prefix("/api/history/")?;
    (method == axum::http::Method::DELETE && !rest.contains('/')).then_some(rest)
}

/// Unambiguous 32-character Base32 alphabet for interactive access codes
/// (`XXXX-XXXX`, omitting `0`, `1`, `I`, `O`). 8 characters provide 40 bits
/// of entropy (about 1.1 trillion codes), paired with [`AuthRateLimiter`].
const SHORT_TOKEN_ALPHABET: &[u8; 32] = b"23456789ABCDEFGHJKLMNPQRSTUVWXYZ";

const AUTH_MAX_FAILURES: usize = 10;
const AUTH_REMOTE_AGGREGATE_MAX_FAILURES: usize = 100;
const AUTH_WINDOW: Duration = Duration::from_secs(60);
const AUTH_MAX_TRACKED_BUCKETS: usize = 4096;

/// How the active admin token is managed and compared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AdminToken {
    pub(super) value: String,
    /// True only for generated interactive short codes (`XXXX-XXXX`), which
    /// accept case-insensitive and optional-hyphen input and are guarded by
    /// [`AuthRateLimiter`]. Custom `MARKITAI_SERVE_TOKEN` secrets and
    /// supervised machine tokens keep `false` regardless of character shape.
    pub(super) short_code: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RateBucket {
    V4(std::net::Ipv4Addr),
    V6Prefix([u8; 8]),
}

impl RateBucket {
    fn of(ip: IpAddr) -> Self {
        match ip.to_canonical() {
            IpAddr::V4(v4) => Self::V4(v4),
            IpAddr::V6(v6) => {
                let o = v6.octets();
                Self::V6Prefix([o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]])
            }
        }
    }
}

struct FailureWindow {
    start: Instant,
    distinct: Vec<[u8; 32]>,
}

#[derive(Default)]
struct LimiterState {
    peers: HashMap<RateBucket, FailureWindow>,
    remote_aggregate: Option<FailureWindow>,
}

/// Bounded fixed-window failure tracker capping online short-code guessing.
/// Tracks distinct wrong credential digests per IPv4 address or IPv6 `/64`
/// prefix (so repeated retries of one stale token never lock out the owner)
/// plus an aggregate budget across non-loopback clients.
#[derive(Default)]
pub(super) struct AuthRateLimiter {
    state: Mutex<LimiterState>,
}

impl AuthRateLimiter {
    pub(super) fn retry_after(&self, ip: IpAddr, now: Instant) -> Option<u64> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = RateBucket::of(ip);
        if let Some(window) = state.peers.get(&bucket) {
            let elapsed = now.saturating_duration_since(window.start);
            if elapsed >= AUTH_WINDOW {
                state.peers.remove(&bucket);
            } else if window.distinct.len() >= AUTH_MAX_FAILURES {
                return Some(AUTH_WINDOW.saturating_sub(elapsed).as_secs().max(1));
            }
        }
        if !ip.to_canonical().is_loopback()
            && let Some(agg) = &state.remote_aggregate
        {
            let elapsed = now.saturating_duration_since(agg.start);
            if elapsed >= AUTH_WINDOW {
                state.remote_aggregate = None;
            } else if agg.distinct.len() >= AUTH_REMOTE_AGGREGATE_MAX_FAILURES {
                return Some(AUTH_WINDOW.saturating_sub(elapsed).as_secs().max(1));
            }
        }
        None
    }

    pub(super) fn record_failure(&self, ip: IpAddr, digest: [u8; 32], now: Instant) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = RateBucket::of(ip);
        if !state.peers.contains_key(&bucket) && state.peers.len() >= AUTH_MAX_TRACKED_BUCKETS {
            state
                .peers
                .retain(|_, window| now.saturating_duration_since(window.start) < AUTH_WINDOW);
            if state.peers.len() >= AUTH_MAX_TRACKED_BUCKETS
                && let Some(oldest) = state
                    .peers
                    .iter()
                    .min_by_key(|(_, window)| window.start)
                    .map(|(key, _)| *key)
            {
                state.peers.remove(&oldest);
            }
        }
        match state.peers.get_mut(&bucket) {
            Some(window) if now.saturating_duration_since(window.start) < AUTH_WINDOW => {
                if window.distinct.len() < AUTH_MAX_FAILURES && !window.distinct.contains(&digest) {
                    window.distinct.push(digest);
                }
            }
            _ => {
                state.peers.insert(
                    bucket,
                    FailureWindow {
                        start: now,
                        distinct: vec![digest],
                    },
                );
            }
        }
        if !ip.to_canonical().is_loopback() {
            match &mut state.remote_aggregate {
                Some(agg) if now.saturating_duration_since(agg.start) < AUTH_WINDOW => {
                    if agg.distinct.len() < AUTH_REMOTE_AGGREGATE_MAX_FAILURES
                        && !agg.distinct.contains(&digest)
                    {
                        agg.distinct.push(digest);
                    }
                }
                slot => {
                    *slot = Some(FailureWindow {
                        start: now,
                        distinct: vec![digest],
                    });
                }
            }
        }
    }

    /// Clear this peer's failure budget after a verified **Admin** sign-in.
    pub(super) fn clear(&self, ip: IpAddr) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .remove(&RateBucket::of(ip));
    }
}

fn credential_digest(presented: &[&str]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"markitai-auth-fail-v1:");
    for value in presented {
        let trimmed = value.trim();
        hasher.update((trimmed.len() as u64).to_le_bytes());
        hasher.update(trimmed.as_bytes());
    }
    hasher.finalize().into()
}

/// Whether `value` has the shape of a generated 8-character short access code
/// (`XXXX-XXXX`). Used only for validating persisted/handed-over files, never
/// to infer provenance of environment-supplied credentials.
pub(super) fn is_short_token(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 9
        && bytes[4] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(i, b)| i == 4 || SHORT_TOKEN_ALPHABET.contains(b))
}

/// A human-friendly 8-character access code (`XXXX-XXXX`, 40 bits of uniform
/// CSPRNG entropy) for interactive `markitai serve` sign-in.
pub(super) fn new_short_token() -> String {
    let raw = uuid::Uuid::new_v4().into_bytes();
    // Skip RFC 4122 version byte (6) and variant byte (8) so all 8 indices
    // draw from unbiased CSPRNG bits.
    const RANDOM_INDICES: [usize; 8] = [0, 1, 2, 3, 4, 5, 7, 9];
    let mut out = String::with_capacity(9);
    for (pos, idx) in RANDOM_INDICES.into_iter().enumerate() {
        if pos == 4 {
            out.push('-');
        }
        let ch = SHORT_TOKEN_ALPHABET[(raw[idx] & 0x1f) as usize] as char;
        out.push(ch);
    }
    out
}

/// Constant-time admin token match: accepts case-insensitive and optional
/// hyphen/space formatting ONLY when `expected.short_code` is true (generated
/// short access codes), while keeping strict exact comparison for custom
/// `MARKITAI_SERVE_TOKEN` and supervised machine secrets.
fn match_admin_token(presented: &str, expected: &AdminToken) -> bool {
    if !expected.short_code || !is_short_token(&expected.value) {
        return equal_secret(presented.as_bytes(), expected.value.as_bytes());
    }
    let exp = expected.value.as_bytes();
    let expected_code: [u8; 8] = [
        exp[0], exp[1], exp[2], exp[3], exp[5], exp[6], exp[7], exp[8],
    ];
    let mut normalized = [0u8; 8];
    let mut len = 0usize;
    for b in presented.trim().bytes() {
        if b == b'-' || b == b' ' {
            continue;
        }
        if len >= 8 || !b.is_ascii() {
            return false;
        }
        normalized[len] = b.to_ascii_uppercase();
        len += 1;
    }
    len == 8 && equal_secret(&normalized, &expected_code)
}

/// Load the persisted short admin access code from `<serve>/admin-token`
/// (owner-only permissions on Unix and Windows), or atomically create and
/// persist a fresh one on first run.
pub(super) fn load_or_create_admin_token(serve_home: &std::path::Path) -> String {
    let path = serve_home.join("admin-token");
    match markitai_core::platform::load_or_create_private_secret(
        &path,
        256,
        is_short_token,
        new_short_token,
    ) {
        Ok(token) => token,
        Err(error) => {
            eprintln!(
                "Warning: Serve: could not persist admin token at {}: {error}; using an ephemeral token for this run.",
                path.display()
            );
            new_short_token()
        }
    }
}

/// A fresh machine secret: 64 hexadecimal characters from two random UUIDs.
pub(super) fn new_token() -> String {
    format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

/// `POST /api/access-token/regenerate`: replace the admin access token, revoke
/// every download ticket and end every open event stream, so other tabs and
/// devices must sign in again with the new token. Rotations are serialized;
/// for server-managed tokens (`<serve>/admin-token`), the new token is durably
/// written to disk before becoming active in memory (`persistent: true`). When
/// started with `MARKITAI_SERVE_TOKEN`, the replacement is in-memory only
/// (`persistent: false`, `startup_variable: "MARKITAI_SERVE_TOKEN"`).
pub(super) async fn regenerate(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
) -> ApiResult<Response> {
    let admin = request.extensions().get::<Principal>() == Some(&Principal::Admin);
    let bytes = axum::body::to_bytes(request.into_body(), 1024)
        .await
        .map_err(|_| ApiError::new(413, "request_too_large", "request exceeds 1 KiB"))?;
    let empty = bytes.iter().all(u8::is_ascii_whitespace)
        || serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|value| value.as_object().map(serde_json::Map::is_empty))
            == Some(true);
    if !state.issues_tokens() {
        return Err(token_disabled());
    }
    if !admin {
        return Err(settings_forbidden());
    }
    if !empty {
        return Err(ApiError::new(
            422,
            "invalid_json",
            "token regeneration takes no body or {}",
        ));
    }
    let _rotation = state.token_rotation.lock().await;
    if !state.issues_tokens() {
        return Err(token_disabled());
    }
    let token = new_short_token();
    let managed_path = (!state.token_from_environment && !state.supervised)
        .then(|| state.admin_token_path.clone())
        .flatten();
    let persistent = if let Some(path) = managed_path {
        let payload = format!("{token}\n");
        crate::task::blocking(move || {
            markitai_core::platform::write_private(&path, payload.as_bytes(), true)
        })
        .await
        .map_err(|error| {
            ApiError::new(
                500,
                "token_persistence_failed",
                format!("failed to persist regenerated access token: {error}"),
            )
        })?
        .map_err(|error| {
            ApiError::new(
                500,
                "token_persistence_failed",
                format!("failed to persist regenerated access token: {error}"),
            )
        })?;
        true
    } else {
        false
    };
    {
        let mut current = state
            .token
            .write()
            .unwrap_or_else(|error| error.into_inner());
        if current.is_none() {
            return Err(token_disabled());
        }
        *current = Some(AdminToken {
            value: token.clone(),
            short_code: true,
        });
    }
    state.tickets.clear();
    state
        .token_generation
        .send_modify(|generation| *generation += 1);
    crate::app::logging::shaped(
        crate::app::logging::Shape::item(crate::term::Mark::Action),
        "Access token regenerated from the web workbench; other tabs and devices must sign in again.",
        None,
    );
    let network_url = state
        .address
        .get()
        .filter(|address| address.ip().is_unspecified())
        .and_then(|address| {
            markitai_core::platform::network_address().map(|ip| {
                super::launch::address_url(SocketAddr::new(ip, address.port()), Some(&token))
            })
        });
    let mut response = axum::Json(serde_json::json!({
        "token": token,
        "network_url": network_url,
        "persistent": persistent,
        "startup_variable": state.token_from_environment.then_some("MARKITAI_SERVE_TOKEN"),
    }))
    .into_response();
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    Ok(response)
}

fn token_disabled() -> ApiError {
    ApiError::new(
        409,
        "token_disabled",
        "there is no token to regenerate: the server runs without one (--no-auth) or for the app that holds it (--supervised)",
    )
}
fn settings_forbidden() -> ApiError {
    ApiError::new(
        403,
        "settings_forbidden",
        "settings access requires loopback or token authentication",
    )
}

async fn guard_inner(state: Arc<State>, mut request: Request, next: Next) -> Response {
    // Validate Host and reject cross-site requests BEFORE touching auth or the
    // rate limiter so DNS rebinding or a cross-site page cannot consume the
    // loopback failure budget.
    let api = request.uri().path().starts_with("/api/");
    let authority = request.headers().get("host").and_then(|v| v.to_str().ok());
    let host = authority.and_then(hostname);
    if host.as_deref().is_none_or(|host| {
        !(host == "localhost"
            || host.parse::<IpAddr>().is_ok()
            || state.allowed_hosts.contains(host))
    }) {
        return ApiError::new(
            400,
            "host_not_allowed",
            "host is not allowed; use localhost, an IP address, or --allowed-host",
        )
        .into_response();
    }
    let safe_method = matches!(request.method().as_str(), "GET" | "HEAD" | "OPTIONS");
    if (!safe_method || api)
        && let Some(origin) = request.headers().get("origin")
    {
        let origin = origin.to_str().ok().and_then(origin_url);
        if origin.as_ref().is_none_or(|origin| {
            let name = origin
                .host_str()
                .unwrap_or_default()
                .trim_matches(['[', ']']);
            !(state.allowed_hosts.contains(name)
                || authority.is_some_and(|host| same_authority(origin, host)))
        }) {
            return ApiError::new(
                403,
                "origin_not_allowed",
                "cross-site request from this origin is not allowed",
            )
            .into_response();
        }
    }
    if api
        && request
            .headers()
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|site| site.eq_ignore_ascii_case("cross-site"))
    {
        return ApiError::new(
            403,
            "origin_not_allowed",
            "cross-site request to the API is not allowed",
        )
        .into_response();
    }

    let peer = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|info| info.0.ip());
    let forwarded = has_forwarding_headers(request.headers());
    let loopback = !forwarded && peer.is_some_and(|ip| ip.to_canonical().is_loopback());
    let header = request
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, value)| value.trim().to_owned());
    // Owned, so nothing borrowed from the request lives across `next.run`.
    let query_string = request.uri().query().map(str::to_owned);
    let parameter = |name: &str| {
        query_string.as_deref().and_then(|s| {
            url::form_urlencoded::parse(s.as_bytes())
                .filter(|(key, _)| key == name)
                .map(|(_, v)| v.into_owned())
                .last()
        })
    };
    let query = parameter("token");
    // Subscribe BEFORE checking credentials so a concurrent token rotation or
    // user-token revocation is guaranteed to trigger `has_changed()` in handlers.
    let token_generation = state.token_generation.subscribe();
    let ticket_generation = state.tickets.generation();
    let token = state.admin_token();
    let short_code_active = token.as_ref().is_some_and(|t| t.short_code);
    let presented: Vec<&str> = [header.as_deref(), query.as_deref()]
        .into_iter()
        .flatten()
        .collect();
    // The control routes carry the control secret instead (`update.rs`), and
    // `POST /api/clips` carries the scoped bookmarklet clip key (`clips.rs`).
    let control = super::update::control_path(request.uri().path())
        || super::clips::is_ingest_request(request.method(), request.uri().path());
    let client_ip = peer.map(|ip| ip.to_canonical());
    let now = Instant::now();
    if api
        && short_code_active
        && !control
        && !presented.is_empty()
        && let Some(ip) = client_ip
        && let Some(wait) = state.auth_failures.retry_after(ip, now)
    {
        let mut response = ApiError::new(
            429,
            "auth_rate_limited",
            format!("too many failed authentication attempts; retry in {wait}s"),
        )
        .into_response();
        if let Ok(value) = axum::http::HeaderValue::from_str(&wait.to_string()) {
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, value);
        }
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-store"),
        );
        return response;
    }
    // The admin token first, then the stored user-token digests where the
    // server issues them. Without an admin token (`--no-auth`) there are no
    // tokens at all.
    let mut principal = token.as_ref().and_then(|token| {
        if presented
            .iter()
            .any(|value| match_admin_token(value, token))
        {
            return Some(Principal::Admin);
        }
        if !state.issues_tokens() {
            return None;
        }
        presented.iter().find_map(|value| {
            state
                .access
                .authenticate(value)
                .map(|(id, label)| Principal::User { id, label })
        })
    });
    // Only a verified Admin authentication clears this peer's failure budget;
    // a low-privilege user token must never reset admin brute-force limits.
    if principal == Some(Principal::Admin)
        && !presented.is_empty()
        && let Some(ip) = client_ip
    {
        state.auth_failures.clear(ip);
    }
    // A download ticket stands in for the token on exactly one GET of the path
    // it was issued for (see `tickets`), for the caller it was issued to; any
    // other use spends it for nothing.
    if api
        && token.is_some()
        && principal.is_none()
        && let Some(ticket) = parameter("ticket")
    {
        let redeemed =
            state
                .tickets
                .redeem(&ticket, request.uri().path(), std::time::Instant::now());
        match redeemed {
            Some(issuer)
                if request.method() == axum::http::Method::GET
                    && issuer.user().is_none_or(|id| state.access.exists(id)) =>
            {
                principal = Some(issuer);
            }
            _ => {
                return ApiError::new(
                    401,
                    "ticket_invalid",
                    "download ticket is invalid, expired, already used or issued for another path",
                )
                .into_response();
            }
        }
    }
    if api && token.is_some() && principal.is_none() && !control {
        if short_code_active
            && !presented.is_empty()
            && let Some(ip) = client_ip
        {
            state
                .auth_failures
                .record_failure(ip, credential_digest(&presented), now);
        }
        let mut response = ApiError::new(
            401,
            "token_required",
            "authentication required: send the startup token in Authorization: Bearer or ?token=",
        )
        .into_response();
        // When the supervising desktop wrapper verifies endpoint identity before
        // sending the bearer token, prove possession of the shared startup token
        // using a fresh challenge digest without disclosing the token.
        if state.supervised
            && loopback
            && request.method() == axum::http::Method::GET
            && request.uri().path() == "/api/capabilities"
            && let Some(startup_token) = token.as_ref().map(|t| t.value.as_str())
            && let Some(challenge) = request
                .headers()
                .get("x-markitai-challenge")
                .and_then(|v| v.to_str().ok())
                .filter(|c| c.len() == 64 && c.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            let proof = ready_proof(startup_token, challenge);
            if let Ok(value) = axum::http::HeaderValue::from_str(&proof) {
                response.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-markitai-proof"),
                    value,
                );
                response.headers_mut().insert(
                    axum::http::header::CACHE_CONTROL,
                    axum::http::HeaderValue::from_static("no-store"),
                );
            }
        }
        return response;
    }
    let principal = principal.unwrap_or(if token.is_none() && loopback {
        Principal::Admin
    } else {
        Principal::Anonymous
    });
    let trusted = principal != Principal::Anonymous;
    let path = request.uri().path();
    if admin_path(path) && principal != Principal::Admin {
        return settings_forbidden().into_response();
    }
    // A user sees only its own jobs; any other is not there for it.
    if principal.user().is_some()
        && let Some(id) = path_job(request.method(), path)
        && principal.job(&state, id).is_err()
    {
        return super::jobs::not_found().into_response();
    }
    if request
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .is_some_and(|size| size > MAX_REQUEST as u64)
    {
        return ApiError::new(413, "request_too_large", "request exceeds upload limit")
            .into_response();
    }
    request.extensions_mut().insert(Trusted(trusted));
    request.extensions_mut().insert(principal);
    request
        .extensions_mut()
        .insert(TokenGeneration(token_generation));
    request
        .extensions_mut()
        .insert(TicketGeneration(ticket_generation));
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_authorities_and_secret_comparison_are_not_prefix_checks() {
        assert_eq!(hostname("[::1]:3600").as_deref(), Some("::1"));
        assert_eq!(hostname("LOCALHOST:3600").as_deref(), Some("localhost"));
        for bad in [
            "evil.com/path",
            "user@localhost",
            "localhost?query=1",
            "localhost#fragment",
        ] {
            assert!(hostname(bad).is_none(), "{bad}");
        }
        assert!(equal_secret(b"token", b"token"));
        assert!(!equal_secret(b"token-more", b"token"));
        assert!(!equal_secret(b"toke", b"token"));
    }
}

#[cfg(test)]
mod router_tests {
    use super::*;
    use axum::{
        Json, Router,
        body::{Body, to_bytes},
        extract::Extension,
        http::Request,
        middleware,
        routing::{get, post},
    };
    use markitai_core::output::create_private_dir;
    use serde_json::{Value, json};
    use std::{
        collections::{HashMap, HashSet},
        sync::{Mutex, atomic::AtomicBool},
    };
    use tokio::sync::{Semaphore, watch};
    use tower::ServiceExt;

    fn app(root: &std::path::Path, token: Option<&str>) -> Router {
        create_private_dir(root).unwrap();
        let (shutdown, _) = watch::channel(false);
        let state = Arc::new(State {
            settings: super::super::settings::Store::new(
                markitai_core::config::normalize(&json!({"llm":{"enabled":false}})).unwrap(),
                super::super::SettingsSource {
                    path: root.join("config.json"),
                    origin: "default".into(),
                    overrides: None,
                },
            )
            .unwrap(),
            root: root.into(),
            jobs: Mutex::new(HashMap::new()),
            file_slots: Arc::new(Semaphore::new(1)),
            url_slots: Arc::new(Semaphore::new(1)),
            closing: AtomicBool::new(false),
            browser_installing: AtomicBool::new(false),
            persistence_failed: AtomicBool::new(false),
            shutdown,
            tasks: Mutex::new(Vec::new()),
            token: std::sync::RwLock::new(token.map(|value| AdminToken {
                value: value.to_owned(),
                short_code: is_short_token(value),
            })),
            token_rotation: tokio::sync::Mutex::new(()),
            token_generation: watch::channel(0).0,
            token_from_environment: false,
            admin_token_path: None,
            supervised: false,
            address: Default::default(),
            allowed_hosts: HashSet::from(["trusted.example".into()]),
            tickets: Default::default(),
            previews: Default::default(),
            access: super::super::access::Access::load(root.join("access.json")).unwrap(),
            users: super::super::settings::Users::new(root.join("user-models")),
            update: Default::default(),
            clips: super::super::clips::ClipInbox::ephemeral(),
            auth_failures: Default::default(),
        });
        Router::new()
            .route(
                "/api/probe",
                get(|Extension(trust): Extension<Trusted>| async move {
                    Json(json!({"trusted":trust.0}))
                })
                .post(|| async { Json(json!({"ok":true})) }),
            )
            .route(
                "/api/settings/llm",
                get(|| async { Json(json!({"ok":true})) })
                    .post(|| async { Json(json!({"ok":true})) }),
            )
            .route("/api/jobs", post(super::super::http::create))
            .route(
                "/api/jobs/{job_id}/archive",
                get(|Extension(trust): Extension<Trusted>| async move {
                    Json(json!({"trusted":trust.0}))
                })
                .post(|| async { Json(json!({"ok":true})) }),
            )
            .route("/api/download-tickets", post(super::super::tickets::issue))
            .route(
                "/api/jobs/{job_id}/items/{item_id}/archive",
                get(|Extension(trust): Extension<Trusted>| async move {
                    Json(json!({"trusted":trust.0}))
                }),
            )
            .route(
                "/api/jobs/{job_id}/items/{item_id}/original/view",
                get(|Extension(trust): Extension<Trusted>| async move {
                    Json(json!({"trusted":trust.0}))
                }),
            )
            .route("/api/access-token/regenerate", post(regenerate))
            .layer(middleware::from_fn_with_state(state.clone(), guard))
            .with_state(state)
    }
    fn request(
        method: &str,
        path: &str,
        peer: &str,
        headers: &[(&str, &str)],
        body: &str,
    ) -> Request<Body> {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("host", "127.0.0.1:3600");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let mut request = builder.body(Body::from(body.to_owned())).unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        request
    }
    async fn checked(router: Router, request: Request<Body>, status: u16) -> Value {
        let response = router.oneshot(request).await.unwrap();
        assert_eq!(response.status().as_u16(), status);
        serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap()
    }

    #[tokio::test]
    async fn settings_always_require_trust_and_never_cache_success_or_errors() {
        let temp = tempfile::tempdir().unwrap();
        let authenticated = app(temp.path(), Some("settings-test-token"));
        let open = app(temp.path(), None);
        for (router, method, path, peer, headers, expected) in [
            (
                &authenticated,
                "GET",
                "/api/settings/llm",
                "203.0.113.40:1234",
                vec![],
                401,
            ),
            (
                &open,
                "GET",
                "/api/settings/llm",
                "203.0.113.40:1234",
                vec![],
                403,
            ),
            (
                &authenticated,
                "GET",
                "/api/settings/llm",
                "203.0.113.40:1234",
                vec![("authorization", "Bearer settings-test-token")],
                200,
            ),
            (
                &open,
                "GET",
                "/api/settings/llm",
                "127.0.0.1:1234",
                vec![],
                200,
            ),
            (
                &open,
                "POST",
                "/api/settings/llm",
                "127.0.0.1:1234",
                vec![("origin", "https://evil.invalid")],
                403,
            ),
            (
                &open,
                "GET",
                "/api/settings/llm/missing",
                "127.0.0.1:1234",
                vec![],
                404,
            ),
            (
                &open,
                "PUT",
                "/api/settings/llm",
                "127.0.0.1:1234",
                vec![],
                405,
            ),
            (
                &open,
                "POST",
                "/api/settings/llm",
                "127.0.0.1:1234",
                vec![("content-length", "99999999999")],
                413,
            ),
        ] {
            let response = router
                .clone()
                .oneshot(request(method, path, peer, &headers, ""))
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), expected, "{method} {path}");
            assert_eq!(response.headers()["cache-control"], "no-store");
        }
        let mut invalid_host = request("GET", "/api/settings/llm", "127.0.0.1:1234", &[], "");
        invalid_host
            .headers_mut()
            .insert("host", "evil.invalid".parse().unwrap());
        let response = open.oneshot(invalid_host).await.unwrap();
        assert_eq!(response.status().as_u16(), 400);
        assert_eq!(response.headers()["cache-control"], "no-store");
        assert!(!settings_path("/api/settings-other"));
        assert!(settings_path("/api/settings/config"));
    }

    #[tokio::test]
    async fn remote_authentication_uses_peer_and_complete_secret_not_forwarded_headers() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), Some("private-test-token"));
        let peer = "203.0.113.40:4321";
        for headers in [
            vec![],
            vec![("x-forwarded-for", "127.0.0.1")],
            vec![("authorization", "Bearer private-test-token-extra")],
        ] {
            assert_eq!(
                checked(
                    router.clone(),
                    request("GET", "/api/probe", peer, &headers, ""),
                    401
                )
                .await["code"],
                "unauthorized"
            );
        }
        assert_eq!(
            checked(
                router.clone(),
                request(
                    "GET",
                    "/api/probe",
                    peer,
                    &[("authorization", "Bearer private-test-token")],
                    ""
                ),
                200
            )
            .await["trusted"],
            true
        );
        assert_eq!(
            checked(
                router.clone(),
                request("GET", "/api/probe?token=private-test-token", peer, &[], ""),
                200
            )
            .await["trusted"],
            true
        );
        assert_eq!(
            checked(
                router.clone(),
                request("GET", "/api/probe", "127.0.0.1:4321", &[], ""),
                401
            )
            .await["reason"],
            "token_required"
        );
        assert_eq!(
            checked(
                router.clone(),
                request(
                    "POST",
                    "/api/probe",
                    peer,
                    &[
                        ("authorization", "Bearer private-test-token"),
                        ("origin", "https://evil.invalid")
                    ],
                    ""
                ),
                403
            )
            .await["code"],
            "forbidden"
        );
        checked(
            router,
            request(
                "POST",
                "/api/probe",
                peer,
                &[
                    ("authorization", "Bearer private-test-token"),
                    ("origin", "https://trusted.example"),
                ],
                "",
            ),
            200,
        )
        .await;
    }

    #[tokio::test]
    async fn local_and_proxied_clients_authenticate_even_on_a_loopback_listener() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), Some("private-test-token"));
        for peer in ["127.0.0.1:4321", "[::1]:4321", "[::ffff:127.0.0.1]:4321"] {
            for forwarding in [
                None,
                Some("forwarded"),
                Some("x-forwarded-for"),
                Some("x-real-ip"),
            ] {
                let mut headers = Vec::new();
                if let Some(name) = forwarding {
                    headers.push((name, "127.0.0.1"));
                }
                for path in ["/api/probe", "/api/settings/llm"] {
                    let error = checked(
                        router.clone(),
                        request("GET", path, peer, &headers, ""),
                        401,
                    )
                    .await;
                    assert_eq!(error["reason"], "token_required");
                }
                headers.push(("authorization", "Bearer private-test-token"));
                let value = checked(
                    router.clone(),
                    request("GET", "/api/probe", peer, &headers, ""),
                    200,
                )
                .await;
                assert_eq!(value["trusted"], true);
            }
        }
    }

    #[tokio::test]
    async fn no_auth_trust_is_canonical_loopback_without_forwarding_headers() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), None);
        let peer = "[::ffff:127.0.0.1]:4321";
        assert_eq!(
            checked(
                router.clone(),
                request("GET", "/api/probe", peer, &[], ""),
                200
            )
            .await["trusted"],
            true
        );
        for name in ["forwarded", "x-forwarded-for", "x-real-ip"] {
            let headers = [(name, "127.0.0.1")];
            assert_eq!(
                checked(
                    router.clone(),
                    request("GET", "/api/probe", peer, &headers, ""),
                    200
                )
                .await["trusted"],
                false
            );
            checked(
                router.clone(),
                request("GET", "/api/settings/llm", peer, &headers, ""),
                403,
            )
            .await;
        }
    }

    #[tokio::test]
    async fn mutation_origins_are_complete_authorities_not_arbitrary_localhost_ports() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), None);
        for origin in [
            "http://127.0.0.1:3000",
            "http://localhost:3600",
            "http://[::1]:3600",
            "null",
            "file://localhost/",
            "http://user@127.0.0.1:3600",
            "http://127.0.0.1:3600/other",
            "http://127.0.0.1:3600/?x=1",
            "http://127.0.0.1:3600/#fragment",
            "https://user@trusted.example",
        ] {
            let error = checked(
                router.clone(),
                request(
                    "POST",
                    "/api/probe",
                    "127.0.0.1:4321",
                    &[("origin", origin)],
                    "",
                ),
                403,
            )
            .await;
            assert_eq!(error["reason"], "origin_not_allowed", "{origin}");
        }
        for (origin, host) in [
            ("http://127.0.0.1:3600", "127.0.0.1:3600"),
            ("http://localhost", "localhost:80"),
            ("http://[::1]:3600", "[::1]:3600"),
            ("https://trusted.example", "trusted.example"),
        ] {
            let mut req = request(
                "POST",
                "/api/probe",
                "127.0.0.1:4321",
                &[("origin", origin)],
                "",
            );
            req.headers_mut().insert("host", host.parse().unwrap());
            checked(router.clone(), req, 200).await;
        }
    }

    #[tokio::test]
    async fn a_download_ticket_admits_one_remote_get_of_its_path_only() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), Some("private-test-token"));
        let peer = "203.0.113.40:4321";
        let json = [("content-type", "application/json")];
        let bearer = [
            ("content-type", "application/json"),
            ("authorization", "Bearer private-test-token"),
        ];
        let archive = "/api/jobs/0123456789ab/archive";
        let body = format!(r#"{{"path":"{archive}"}}"#);
        // Issuing a ticket needs the token itself.
        checked(
            router.clone(),
            request("POST", "/api/download-tickets", peer, &json, &body),
            401,
        )
        .await;
        let issue = |router: Router| {
            let body = body.clone();
            async move {
                checked(
                    router,
                    request("POST", "/api/download-tickets", peer, &bearer, &body),
                    201,
                )
                .await
            }
        };
        let issued = issue(router.clone()).await;
        let url = issued["url"].as_str().unwrap().to_owned();
        let ticket = issued["ticket"].as_str().unwrap().to_owned();
        assert_eq!(url, format!("{archive}?ticket={ticket}"));
        assert_eq!(issued["expires_in"], 60);
        assert!(!url.contains("private-test-token"));
        assert_eq!(
            checked(router.clone(), request("GET", &url, peer, &[], ""), 200).await["trusted"],
            true
        );
        let reused = checked(router.clone(), request("GET", &url, peer, &[], ""), 401).await;
        assert_eq!(reused["reason"], "ticket_invalid");

        // Shown to another path, or with another method, a ticket is spent.
        let ticket = issue(router.clone()).await["ticket"]
            .as_str()
            .unwrap()
            .to_owned();
        let elsewhere = format!("/api/probe?ticket={ticket}");
        assert_eq!(
            checked(
                router.clone(),
                request("GET", &elsewhere, peer, &[], ""),
                401
            )
            .await["reason"],
            "ticket_invalid"
        );
        let spent = format!("{archive}?ticket={ticket}");
        checked(router.clone(), request("GET", &spent, peer, &[], ""), 401).await;
        let url = issue(router.clone()).await["url"]
            .as_str()
            .unwrap()
            .to_owned();
        checked(router.clone(), request("POST", &url, peer, &[], ""), 401).await;
        checked(router.clone(), request("GET", &url, peer, &[], ""), 401).await;

        // Loopback also redeems a ticket exactly once.
        let url = issue(router.clone()).await["url"]
            .as_str()
            .unwrap()
            .to_owned();
        checked(
            router.clone(),
            request("GET", &url, "127.0.0.1:4321", &[], ""),
            200,
        )
        .await;
        checked(router.clone(), request("GET", &url, peer, &[], ""), 401).await;

        // Only download routes can be named.
        for path in [
            "/api/settings/llm",
            "/api/settings/llm/providers/x/credentials",
            "/api/jobs/0123456789ab/events",
            "/api/history",
        ] {
            let value = checked(
                router.clone(),
                request(
                    "POST",
                    "/api/download-tickets",
                    peer,
                    &bearer,
                    &format!(r#"{{"path":"{path}"}}"#),
                ),
                422,
            )
            .await;
            assert_eq!(value["reason"], "invalid_ticket_path", "{path}");
        }
        for body in [
            "",
            "[]",
            r#"{"path":1}"#,
            r#"{"path":"/api/history/archive","x":1}"#,
        ] {
            checked(
                router.clone(),
                request("POST", "/api/download-tickets", peer, &bearer, body),
                422,
            )
            .await;
        }
        // A path needs a few bytes: a body far past one is refused unread.
        let large = format!(
            r#"{{"path":"/api/history/archive","x":"{}"}}"#,
            "a".repeat(1 << 20)
        );
        let refused = checked(
            router.clone(),
            request("POST", "/api/download-tickets", peer, &bearer, &large),
            413,
        )
        .await;
        assert_eq!(refused["reason"], "request_too_large");
    }

    #[tokio::test]
    async fn a_ticket_admits_an_item_archive_and_a_framed_original_once() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), Some("private-test-token"));
        let peer = "203.0.113.40:4321";
        let bearer = [
            ("content-type", "application/json"),
            ("authorization", "Bearer private-test-token"),
        ];
        for path in [
            "/api/jobs/0123456789ab/items/i1/archive",
            "/api/jobs/0123456789ab/items/i1/original/view",
        ] {
            let issued = checked(
                router.clone(),
                request(
                    "POST",
                    "/api/download-tickets",
                    peer,
                    &bearer,
                    &format!(r#"{{"path":"{path}"}}"#),
                ),
                201,
            )
            .await;
            let url = issued["url"].as_str().unwrap().to_owned();
            assert_eq!(
                checked(router.clone(), request("GET", &url, peer, &[], ""), 200).await["trusted"],
                true,
                "{path}"
            );
            checked(router.clone(), request("GET", &url, peer, &[], ""), 401).await;
        }
    }

    #[tokio::test]
    async fn regenerating_the_token_swaps_it_and_revokes_tickets() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), Some("private-test-token"));
        let peer = "203.0.113.40:4321";
        let old = [("authorization", "Bearer private-test-token")];
        let body = r#"{"path":"/api/jobs/0123456789ab/archive"}"#;
        let headers = [
            ("content-type", "application/json"),
            ("authorization", "Bearer private-test-token"),
        ];
        let url = checked(
            router.clone(),
            request("POST", "/api/download-tickets", peer, &headers, body),
            201,
        )
        .await["url"]
            .as_str()
            .unwrap()
            .to_owned();
        let response = router
            .clone()
            .oneshot(request(
                "POST",
                "/api/access-token/regenerate",
                peer,
                &old,
                "",
            ))
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        assert_eq!(response.headers()["cache-control"], "no-store");
        let answer: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1 << 16).await.unwrap())
                .unwrap();
        let token = answer["token"].as_str().unwrap().to_owned();
        // Not bound to every interface, and not from MARKITAI_SERVE_TOKEN.
        assert_eq!(
            answer,
            json!({"token":token,"network_url":null,"persistent":false,"startup_variable":null})
        );
        assert_eq!(
            checked(
                router.clone(),
                request("GET", "/api/probe", peer, &old, ""),
                401
            )
            .await["reason"],
            "token_required"
        );
        let new = format!("Bearer {token}");
        checked(
            router.clone(),
            request("GET", "/api/probe", peer, &[("authorization", &new)], ""),
            200,
        )
        .await;
        assert_eq!(
            checked(router.clone(), request("GET", &url, peer, &[], ""), 401).await["reason"],
            "ticket_invalid"
        );
        // Only the token's holder may ask; without a token there is none.
        checked(
            router.clone(),
            request("POST", "/api/access-token/regenerate", peer, &[], ""),
            401,
        )
        .await;
        let open = app(temp.path(), None);
        for (peer, status, reason) in [
            ("127.0.0.1:4321", 409, "token_disabled"),
            ("203.0.113.40:4321", 403, "settings_forbidden"),
        ] {
            let value = checked(
                open.clone(),
                request("POST", "/api/access-token/regenerate", peer, &[], ""),
                status,
            )
            .await;
            assert_eq!(value["reason"], reason, "{peer}");
        }
    }

    #[tokio::test]
    async fn no_auth_does_not_grant_remote_url_fetch_trust_and_rolls_back_stage() {
        let temp = tempfile::tempdir().unwrap();
        let router = app(temp.path(), None);
        let peer = "203.0.113.40:4321";
        assert_eq!(
            checked(
                router.clone(),
                request("GET", "/api/probe", peer, &[], ""),
                200
            )
            .await["trusted"],
            false
        );
        let body = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("urls", "[\"http://127.0.0.1/private\"]")
            .finish();
        let result = checked(
            router,
            request(
                "POST",
                "/api/jobs",
                peer,
                &[("content-type", "application/x-www-form-urlencoded")],
                &body,
            ),
            403,
        )
        .await;
        assert!(
            result["detail"]
                .as_str()
                .unwrap()
                .contains("requires loopback or token")
        );
        assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn any_x_forwarded_or_real_ip_header_blocks_loopback_trust() {
        let temp = tempfile::tempdir().unwrap();
        let auth_router = app(temp.path(), Some("secret-token"));
        let open_router = app(temp.path(), None);
        let peer = "127.0.0.1:4321";
        for (name, val) in [
            ("x-forwarded-proto", "https"),
            ("x-forwarded-host", "example.com"),
            ("x-real-ip", "203.0.113.9"),
            ("forwarded", "for=203.0.113.9"),
        ] {
            checked(
                auth_router.clone(),
                request("GET", "/api/probe", peer, &[(name, val)], ""),
                401,
            )
            .await;
            let probe = checked(
                open_router.clone(),
                request("GET", "/api/probe", peer, &[(name, val)], ""),
                200,
            )
            .await;
            assert_eq!(
                probe["trusted"], false,
                "header {name} must untrust loopback"
            );
        }
    }

    #[test]
    fn short_access_token_format_and_case_hyphen_tolerance() {
        let code = new_short_token();
        assert!(is_short_token(&code), "{code}");
        assert_ne!(code, new_short_token());
        let generated = AdminToken {
            value: code.clone(),
            short_code: true,
        };
        assert!(match_admin_token(&code, &generated));
        assert!(match_admin_token(&code.to_ascii_lowercase(), &generated));
        assert!(match_admin_token(&code.replace('-', ""), &generated));
        assert!(match_admin_token(
            &format!(" {} ", code.to_ascii_lowercase().replace('-', " ")),
            &generated
        ));
        assert!(!match_admin_token("AAAA-BBBB", &generated) || code == "AAAA-BBBB");

        // Custom env tokens keep strict exact comparison EVEN IF shaped like XXXX-XXXX.
        let env_shaped = AdminToken {
            value: code.clone(),
            short_code: false,
        };
        assert!(match_admin_token(&code, &env_shaped));
        assert!(!match_admin_token(&code.to_ascii_lowercase(), &env_shaped));
        assert!(!match_admin_token(&code.replace('-', ""), &env_shaped));

        let custom = AdminToken {
            value: "Custom-Secret".into(),
            short_code: false,
        };
        assert!(match_admin_token("Custom-Secret", &custom));
        assert!(!match_admin_token("custom-secret", &custom));
        assert!(!match_admin_token("CustomSecret", &custom));
    }

    #[tokio::test]
    async fn auth_rate_limiter_blocks_repeated_bad_credentials_per_ip() {
        let temp = tempfile::tempdir().unwrap();
        let code = "K7M3-P9W2";
        let router = app(temp.path(), Some(code));
        let attacker = "203.0.113.55:1111";
        let bystander = "203.0.113.56:2222";

        // Requests with no credentials never consume rate-limit attempts.
        for _ in 0..12 {
            assert_eq!(
                checked(
                    router.clone(),
                    request("GET", "/api/probe", attacker, &[], ""),
                    401
                )
                .await["reason"],
                "token_required"
            );
        }

        // Cross-site requests are rejected BEFORE touching the rate limiter so
        // an external webpage cannot lock out loopback.
        for i in 0..15 {
            let bad = format!("Bearer EVIL-X{i:03}");
            assert_eq!(
                checked(
                    router.clone(),
                    request(
                        "GET",
                        "/api/probe",
                        "127.0.0.1:4321",
                        &[("authorization", &bad), ("sec-fetch-site", "cross-site")],
                        ""
                    ),
                    403
                )
                .await["reason"],
                "origin_not_allowed"
            );
        }
        assert_eq!(
            checked(
                router.clone(),
                request(
                    "GET",
                    "/api/probe",
                    "127.0.0.1:4321",
                    &[("authorization", "Bearer K7M3-P9W2")],
                    ""
                ),
                200
            )
            .await["trusted"],
            true
        );

        // Stale tabs retrying the exact same old token only consume ONE slot.
        for _ in 0..15 {
            assert_eq!(
                checked(
                    router.clone(),
                    request(
                        "GET",
                        "/api/probe",
                        attacker,
                        &[("authorization", "Bearer OLD1-OLD2")],
                        ""
                    ),
                    401
                )
                .await["reason"],
                "token_required"
            );
        }

        // Case-insensitive and hyphen-optional short codes authenticate cleanly
        // and clear this peer's failure budget.
        assert_eq!(
            checked(
                router.clone(),
                request(
                    "GET",
                    "/api/probe",
                    attacker,
                    &[("authorization", "Bearer k7m3p9w2")],
                    ""
                ),
                200
            )
            .await["trusted"],
            true
        );

        // Ten DISTINCT wrong tokens trigger temporary lockout for this IP only.
        for i in 0..AUTH_MAX_FAILURES {
            let bad = format!("Bearer AAAA-B{:03}", i + 10);
            assert_eq!(
                checked(
                    router.clone(),
                    request(
                        "GET",
                        "/api/probe",
                        attacker,
                        &[("authorization", &bad)],
                        ""
                    ),
                    401
                )
                .await["reason"],
                "token_required"
            );
        }

        // Even the real code is blocked from the locked-out IP with 429.
        let blocked = router
            .clone()
            .oneshot(request(
                "GET",
                "/api/probe",
                attacker,
                &[("authorization", "Bearer K7M3-P9W2")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(blocked.status().as_u16(), 429);
        assert!(blocked.headers().contains_key("retry-after"));
        assert_eq!(blocked.headers()["cache-control"], "no-store");
        let body: Value =
            serde_json::from_slice(&to_bytes(blocked.into_body(), 1 << 16).await.unwrap()).unwrap();
        assert_eq!(body["code"], "rate_limited");
        assert_eq!(body["reason"], "auth_rate_limited");

        // Another IP is unaffected.
        assert_eq!(
            checked(
                router,
                request(
                    "GET",
                    "/api/probe",
                    bystander,
                    &[("authorization", "Bearer K7M3-P9W2")],
                    ""
                ),
                200
            )
            .await["trusted"],
            true
        );
    }

    #[test]
    fn rate_limiter_buckets_ipv6_by_64_and_never_wipes_on_cap() {
        let limiter = AuthRateLimiter::default();
        let now = Instant::now();
        // Distinct host IDs in the same IPv6 /64 share one bucket.
        for i in 0..AUTH_MAX_FAILURES {
            let ip: IpAddr = format!("2001:db8:abcd:1234::{}", i + 1).parse().unwrap();
            let guess = format!("GUESS-{i:04}");
            limiter.record_failure(ip, credential_digest(&[&guess]), now);
        }
        let sibling: IpAddr = "2001:db8:abcd:1234::ffff".parse().unwrap();
        assert!(limiter.retry_after(sibling, now).is_some());
        let other_net: IpAddr = "2001:db8:abcd:5678::1".parse().unwrap();
        assert!(limiter.retry_after(other_net, now).is_none());
    }
}
