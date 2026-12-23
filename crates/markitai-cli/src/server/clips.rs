//! Scoped Clip Inbox for zero-install Bookmarklet capture.
//!
//! External browsers (Chrome, Safari, Firefox) cannot hold the server's admin
//! bearer token (especially in desktop `--supervised` mode where only the
//! desktop WebView holds it). Instead, the server maintains a dedicated,
//! least-privilege `clip_key` persisted under `<serve>/clip-key` (`0600`) that
//! can ONLY stage unexecuted HTML drafts into this in-memory inbox via same-origin
//! loopback `POST /api/clips` — never read history, read/write settings, or
//! start conversions.
//!
//! Connected authenticated workbenches (the native Desktop app or an already
//! signed-in browser tab) subscribe to `GET /api/clips/events` (SSE) and receive
//! clips immediately without opening an unauthenticated browser tab.

use super::{
    State, security,
    types::{ApiError, ApiResult},
};
use axum::{
    Json,
    extract::{ConnectInfo, Path, Request, State as ExtractState},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use markitai_core::platform;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::VecDeque,
    convert::Infallible,
    net::SocketAddr,
    path::Path as FsPath,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::broadcast;

const MAX_PENDING_CLIPS: usize = 8;
const MAX_PENDING_BYTES: usize = 128 * 1024 * 1024;
const MAX_CLIP_HTML_BYTES: usize = 50 * 1024 * 1024;
const MAX_CLIP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CLIP_URL_BYTES: usize = 8 * 1024;
const MAX_CLIP_TITLE_CHARS: usize = 240;
const CLIP_TTL: Duration = Duration::from_secs(120);
const PURGE_INTERVAL: Duration = Duration::from_secs(30);

api_routes! {
    get "/api/clips/key" => clip_key;
    post "/api/clips" => ingest;
    get "/api/clips/events" => events;
    post "/api/clips/{clip_id}/claim" => claim;
}

/// Whether `method` + `path` is the scoped bookmarklet ingest endpoint
/// authenticated by `X-Markitai-Clip-Key` rather than the admin bearer token.
pub(super) fn is_ingest_request(method: &axum::http::Method, path: &str) -> bool {
    method == axum::http::Method::POST && path == "/api/clips"
}

/// Whether `path` is an admin-only clip management/stream endpoint.
pub(super) fn is_admin_path(path: &str) -> bool {
    path == "/api/clips/key"
        || path == "/api/clips/events"
        || (path.starts_with("/api/clips/") && path.ends_with("/claim"))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct ClipPayload {
    pub id: String,
    pub url: String,
    pub title: String,
    pub html: String,
}

struct PendingClip {
    payload: ClipPayload,
    bytes: usize,
    created: Instant,
}

#[derive(Default)]
struct PendingQueue {
    items: VecDeque<PendingClip>,
    total_bytes: usize,
}

impl PendingQueue {
    fn pop_front(&mut self) -> Option<PendingClip> {
        let entry = self.items.pop_front()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    fn purge_expired(&mut self, now: Instant) {
        while let Some(front) = self.items.front() {
            if now.saturating_duration_since(front.created) > CLIP_TTL {
                self.pop_front();
            } else {
                break;
            }
        }
    }

    fn push(&mut self, payload: ClipPayload, now: Instant) {
        self.purge_expired(now);
        let bytes = payload.html.len() + payload.url.len() + payload.title.len() + payload.id.len();
        while self.items.len() >= MAX_PENDING_CLIPS
            || (!self.items.is_empty()
                && self.total_bytes.saturating_add(bytes) > MAX_PENDING_BYTES)
        {
            self.pop_front();
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.items.push_back(PendingClip {
            payload,
            bytes,
            created: now,
        });
    }

    fn take(&mut self, id: &str, now: Instant) -> Option<ClipPayload> {
        self.purge_expired(now);
        let pos = self.items.iter().position(|entry| entry.payload.id == id)?;
        let entry = self.items.remove(pos)?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        Some(entry.payload)
    }
}

pub(super) struct ClipInbox {
    key: String,
    pending: Mutex<PendingQueue>,
    /// Broadcasts only lightweight clip identifiers (`id`), never raw HTML.
    /// Subscribers atomically claim the single stored copy via `POST /api/clips/{id}/claim`.
    events: broadcast::Sender<String>,
}

impl ClipInbox {
    /// Load or create the persistent `clip-key` file inside `serve_home`
    /// (owner-only permissions on Unix and Windows, no-clobber across CLI/Desktop).
    pub(super) fn load(serve_home: &FsPath) -> Self {
        Self::with_key(load_or_create_key(serve_home))
    }

    /// Ephemeral inbox for unit tests (no filesystem I/O).
    #[cfg(test)]
    pub(super) fn ephemeral() -> Self {
        Self::with_key(security::new_token())
    }

    fn with_key(key: String) -> Self {
        let (events, _) = broadcast::channel(32);
        Self {
            key,
            pending: Mutex::new(PendingQueue::default()),
            events,
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    /// Actively evict expired clips from memory so idle private captures never
    /// outlive `CLIP_TTL`.
    pub(super) fn purge_expired(&self) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .purge_expired(Instant::now());
    }

    /// Store the capture once under the aggregate byte and count budgets, then
    /// broadcast its identifier to any connected admin workbenches so the first
    /// workbench to call `claim` receives single-recipient ownership.
    fn deliver(&self, payload: ClipPayload) -> &'static str {
        let id = payload.id.clone();
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(payload, Instant::now());
        if self.events.receiver_count() > 0 && self.events.send(id).is_ok() {
            "live"
        } else {
            "pending"
        }
    }

    fn take(&self, id: &str) -> Option<ClipPayload> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(id, Instant::now())
    }
}

/// Spawn a lightweight periodic task that purges expired captures even while
/// the inbox is idle.
pub(super) fn start_purge(state: &Arc<State>) {
    let inbox_state = state.clone();
    let mut shutdown = state.shutdown.subscribe();
    let task = crate::task::spawn(async move {
        let mut interval = tokio::time::interval(PURGE_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Consume the immediate first tick.
        interval.tick().await;
        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    inbox_state.clips.purge_expired();
                }
            }
        }
    });
    state.tasks.lock().unwrap().push(task);
}

fn is_valid_key(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

fn load_or_create_key(serve_home: &FsPath) -> String {
    let path = serve_home.join("clip-key");
    match platform::load_or_create_private_secret(&path, 256, is_valid_key, security::new_token) {
        Ok(key) => key,
        Err(error) => {
            eprintln!(
                "Warning: Serve: could not persist clip key at {}: {error}; using an ephemeral key for this run.",
                path.display()
            );
            security::new_token()
        }
    }
}

#[derive(Deserialize)]
struct IngestRequest {
    url: String,
    #[serde(default)]
    title: String,
    html: String,
}

fn is_loopback_request(request: &Request) -> bool {
    if security::has_forwarding_headers(request.headers()) {
        return false;
    }
    request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .is_some_and(|info| info.0.ip().to_canonical().is_loopback())
}

fn validate_clip_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_CLIP_URL_BYTES {
        return None;
    }
    let parsed = url::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    Some(parsed.into())
}

/// `GET /api/clips/key`: return this server's scoped bookmarklet clip key (admin only; enforced by `guard`).
async fn clip_key(ExtractState(state): ExtractState<Arc<State>>) -> ApiResult<Response> {
    let mut response = Json(json!({ "key": state.clips.key() })).into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

/// `POST /api/clips`: accept a captured webpage from the same-origin `/clip` relay.
async fn ingest(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
) -> ApiResult<Response> {
    if !is_loopback_request(&request) {
        return Err(ApiError::new(
            403,
            "client_not_trusted",
            "bookmarklet clip ingest requires a local loopback connection",
        ));
    }
    let presented = request
        .headers()
        .get("x-markitai-clip-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if presented.is_empty()
        || !security::equal_secret(presented.as_bytes(), state.clips.key().as_bytes())
    {
        return Err(ApiError::new(
            401,
            "clip_key_invalid",
            "bookmarklet clip key is missing or does not match this server",
        ));
    }
    let bytes = axum::body::to_bytes(request.into_body(), MAX_CLIP_BODY_BYTES)
        .await
        .map_err(|_| {
            ApiError::new(
                413,
                "request_too_large",
                "captured page exceeds 50 MiB limit",
            )
        })?;
    let input: IngestRequest = serde_json::from_slice(&bytes).map_err(|_| {
        ApiError::new(
            422,
            "invalid_clip",
            "clip payload must be JSON with url and html",
        )
    })?;
    let url = validate_clip_url(&input.url).ok_or_else(|| {
        ApiError::new(422, "invalid_clip", "clip url must be a valid http(s) URL")
    })?;
    let html = input.html.trim();
    if html.is_empty() || html.len() > MAX_CLIP_HTML_BYTES {
        return Err(ApiError::new(
            422,
            "invalid_clip",
            "clip html must be non-empty and at most 50 MiB",
        ));
    }
    let title: String = input
        .title
        .trim()
        .chars()
        .take(MAX_CLIP_TITLE_CHARS)
        .collect();
    let id = uuid::Uuid::new_v4().simple().to_string()[..16].to_owned();
    let payload = ClipPayload {
        id: id.clone(),
        url,
        title,
        html: html.to_owned(),
    };
    let delivered = state.clips.deliver(payload);
    let mut response = (
        StatusCode::OK,
        Json(json!({ "id": id, "delivered": delivered })),
    )
        .into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

/// `GET /api/clips/events`: SSE stream delivering lightweight clip ID notifications
/// to authenticated admin workbenches (admin-only; enforced by `guard`).
async fn events(
    ExtractState(state): ExtractState<Arc<State>>,
    mut request: Request,
) -> ApiResult<Response> {
    let generation = request
        .extensions_mut()
        .remove::<security::TokenGeneration>()
        .map(|g| g.0)
        .unwrap_or_else(|| state.token_generation.subscribe());
    if generation.has_changed().unwrap_or(true) {
        return Err(ApiError::new(
            401,
            "token_required",
            "authentication required: send the startup token in Authorization: Bearer or ?token=",
        ));
    }
    let receiver = state.clips.events.subscribe();
    let stream = stream::unfold(
        (receiver, state.shutdown.subscribe(), generation),
        |(mut receiver, mut shutdown, mut generation)| async move {
            loop {
                if *shutdown.borrow() || generation.has_changed().unwrap_or(true) {
                    return None;
                }
                tokio::select! {
                    _ = shutdown.changed() => return None,
                    _ = generation.changed() => return None,
                    msg = receiver.recv() => match msg {
                        Ok(clip_id) => {
                            let event = Event::default().event("clip").json_data(json!({ "id": clip_id })).ok()?;
                            return Some((Ok::<Event, Infallible>(event), (receiver, shutdown, generation)));
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => return None,
                    }
                }
            }
        },
    );
    let mut response = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(25))
                .text("ping"),
        )
        .into_response();
    let headers: &mut HeaderMap = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    Ok(response)
}

/// `POST /api/clips/{clip_id}/claim`: atomically claim and remove a stored clip
/// (admin-only; enforced by `guard`). First workbench to claim wins; subsequent
/// claims receive 404 `clip_not_found`.
async fn claim(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(clip_id): Path<String>,
) -> ApiResult<Response> {
    let clip = state.clips.take(&clip_id).ok_or_else(|| {
        ApiError::new(
            404,
            "clip_not_found",
            "captured page was already claimed or has expired",
        )
    })?;
    let mut response = Json(clip).into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

/// Minimal CSP-compliant HTML relay page served at `GET /clip`.
pub(super) const CLIP_HTML: &[u8] = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Markitai</title>
<link rel="stylesheet" href="/ui/clip.css">
<script src="/ui/clip.js" defer></script>
</head>
<body>
<main class="card" role="status" aria-live="polite">
  <div class="badge" id="badge" aria-hidden="true">M</div>
  <h1 id="title">Markitai</h1>
  <p id="detail">Connecting…</p>
  <a id="open" class="link" href="/" hidden>Open Markitai</a>
</main>
</body>
</html>
"#
.as_bytes();

/// Stylesheet for `GET /clip` (served at `/ui/clip.css`, satisfies `style-src 'self'`).
pub(super) const CLIP_CSS: &[u8] = br#"* { box-sizing: border-box; margin: 0; }
:root {
  color-scheme: light dark;
  --bg: #fafafa;
  --card: #ffffff;
  --line: #e4e4e7;
  --fg: #18181b;
  --muted: #52525b;
  --ok: #15803d;
  --err: #b91c1c;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f0f11;
    --card: #18181b;
    --line: #27272a;
    --fg: #fafafa;
    --muted: #a1a1aa;
    --ok: #4ade80;
    --err: #f87171;
  }
}
body {
  min-height: 100vh;
  display: grid;
  place-items: center;
  padding: 20px;
  background: var(--bg);
  color: var(--fg);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.card {
  width: 100%;
  max-width: 360px;
  padding: 22px 24px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--card);
  text-align: center;
  display: grid;
  gap: 8px;
  justify-items: center;
}
.badge {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: var(--fg);
  color: var(--card);
  display: grid;
  place-items: center;
  font-weight: 700;
  font-size: 14px;
}
.badge.is-ok { background: var(--ok); color: #fff; }
.badge.is-err { background: var(--err); color: #fff; }
h1 { font-size: 15px; font-weight: 600; }
p { font-size: 13px; color: var(--muted); }
.link {
  margin-top: 6px;
  padding: 6px 12px;
  border: 1px solid var(--line);
  border-radius: 6px;
  color: var(--fg);
  text-decoration: none;
  font-size: 13px;
  font-weight: 500;
}
"#;

/// Zero-dependency relay script served at `/ui/clip.js` (satisfies `script-src 'self'`).
pub(super) const CLIP_JS: &[u8] = r#"(() => {
  const pickLang = () => {
    try {
      const saved = localStorage.getItem("markitai.lang") || "";
      if (saved.startsWith("zh")) return "zh";
      if (saved.startsWith("ja")) return "ja";
      if (saved.startsWith("en")) return "en";
    } catch {}
    const nav = (navigator.language || "en").toLowerCase();
    if (nav.startsWith("zh")) return "zh";
    if (nav.startsWith("ja")) return "ja";
    return "en";
  };
  const COPY = {
    zh: {
      waiting: "正在接收网页内容…",
      sending: "正在发送到 Markitai…",
      sentTitle: "已发送到 Markitai",
      sentDetail: "网页已加入 Markitai 转换队列，此窗口将自动关闭。",
      sentKeepOpen: "网页已加入 Markitai 转换队列，可直接关闭此窗口。",
      keyInvalidTitle: "书签密钥已失效",
      keyInvalidDetail: "请回到 Markitai「设置 → 配置」重新复制或拖入书签小工具。",
      failedTitle: "发送失败",
      directTitle: "Markitai 书签剪藏中继页",
      directDetail: "请从浏览器书签栏点击「剪藏到 Markitai」使用此功能。",
      timeoutDetail: "未收到原网页内容，可能受到站点安全策略限制。",
      open: "打开 Markitai",
    },
    ja: {
      waiting: "ページ内容を受信中…",
      sending: "Markitai に送信中…",
      sentTitle: "Markitai に送信しました",
      sentDetail: "変換キューに追加しました。このウィンドウは自動で閉じます。",
      sentKeepOpen: "変換キューに追加しました。このウィンドウを閉じて構いません。",
      keyInvalidTitle: "ブックマークレットのキーが無効です",
      keyInvalidDetail: "Markitai の「設定 → 構成」からブックマークレットを再取得してください。",
      failedTitle: "送信に失敗しました",
      directTitle: "Markitai ブックマークレット中継ページ",
      directDetail: "ブラウザーのブックマークバーから「Markitai にクリップ」をクリックしてください。",
      timeoutDetail: "元ページからデータを受信できませんでした。",
      open: "Markitai を開く",
    },
    en: {
      waiting: "Receiving page content…",
      sending: "Sending to Markitai…",
      sentTitle: "Sent to Markitai",
      sentDetail: "Added to Markitai's conversion queue. Closing this window…",
      sentKeepOpen: "Added to Markitai's conversion queue. You may close this window.",
      keyInvalidTitle: "Bookmarklet key outdated",
      keyInvalidDetail: "Re-copy or drag the bookmarklet from Markitai Settings → Config.",
      failedTitle: "Could not send page",
      directTitle: "Markitai Clip Relay",
      directDetail: "Click your Clip to Markitai bookmarklet on any webpage to send it here.",
      timeoutDetail: "Did not receive page content from the source tab.",
      open: "Open Markitai",
    },
  };
  const copy = COPY[pickLang()];
  const badge = document.getElementById("badge");
  const titleEl = document.getElementById("title");
  const detailEl = document.getElementById("detail");
  const openEl = document.getElementById("open");
  if (openEl) openEl.textContent = copy.open;

  const show = (kind, title, detail, showOpen) => {
    if (badge) {
      badge.className = kind === "ok" ? "badge is-ok" : kind === "err" ? "badge is-err" : "badge";
      badge.textContent = kind === "ok" ? "✓" : kind === "err" ? "!" : "M";
    }
    if (titleEl) titleEl.textContent = title;
    if (detailEl) detailEl.textContent = detail;
    if (openEl) openEl.hidden = !showOpen;
  };

  const params = new URLSearchParams(location.search);
  const nonce = (params.get("nonce") || "").trim();
  try {
    if (location.search) history.replaceState(null, "", location.pathname);
  } catch {}

  if (!nonce || !window.opener) {
    show("idle", copy.directTitle, copy.directDetail, true);
    return;
  }

  show("idle", "Markitai", copy.waiting, false);
  const opener = window.opener;
  let received = false;

  const ping = () => {
    if (received) return;
    try {
      opener.postMessage({ type: "markitai:clip-ready", nonce }, "*");
    } catch {}
  };

  const onMessage = async (event) => {
    if (received || event.source !== opener) return;
    const data = event.data;
    if (!data || typeof data !== "object" || data.type !== "markitai:clip" || data.nonce !== nonce) return;
    if (typeof data.url !== "string" || typeof data.html !== "string" || typeof data.key !== "string") return;
    try {
      if (new URL(data.url).origin !== event.origin) return;
    } catch {
      return;
    }
    received = true;
    clearInterval(pingTimer);
    clearTimeout(timeoutTimer);
    window.removeEventListener("message", onMessage);
    show("idle", "Markitai", copy.sending, false);
    try {
      const resp = await fetch("/api/clips", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Markitai-Clip-Key": data.key,
        },
        body: JSON.stringify({
          url: data.url,
          title: typeof data.title === "string" ? data.title : "",
          html: data.html,
        }),
      });
      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const reason = resp.status === 401 || body.reason === "clip_key_invalid" ? "clip_key_invalid" : (body.reason || "failed");
        try { opener.postMessage({ type: "markitai:clip-done", nonce, ok: false, reason }, "*"); } catch {}
        if (reason === "clip_key_invalid") {
          show("err", copy.keyInvalidTitle, copy.keyInvalidDetail, true);
        } else {
          show("err", copy.failedTitle, body.detail || `HTTP ${resp.status}`, true);
        }
        return;
      }
      try { opener.postMessage({ type: "markitai:clip-done", nonce, ok: true, delivered: body.delivered || "live" }, "*"); } catch {}
      if (body.delivered === "pending" && typeof body.id === "string" && body.id) {
        location.replace(`/?clip=${encodeURIComponent(body.id)}`);
        return;
      }
      show("ok", copy.sentTitle, copy.sentDetail, false);
      setTimeout(() => {
        try { window.close(); } catch {}
      }, 280);
      setTimeout(() => {
        show("ok", copy.sentTitle, copy.sentKeepOpen, false);
      }, 950);
    } catch (err) {
      try { opener.postMessage({ type: "markitai:clip-done", nonce, ok: false, reason: "network" }, "*"); } catch {}
      show("err", copy.failedTitle, String(err), true);
    }
  };

  window.addEventListener("message", onMessage);
  ping();
  const pingTimer = setInterval(ping, 120);
  const timeoutTimer = setTimeout(() => {
    if (received) return;
    clearInterval(pingTimer);
    window.removeEventListener("message", onMessage);
    show("err", copy.failedTitle, copy.timeoutDetail, true);
  }, 7500);
})();
"#.as_bytes();

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        middleware,
    };
    use futures_util::StreamExt;
    use markitai_core::output::create_private_dir;
    use std::{
        collections::{HashMap, HashSet},
        sync::atomic::AtomicBool,
    };
    use tokio::sync::{Semaphore, watch};
    use tower::ServiceExt;

    fn test_state(root: &FsPath, token: Option<&str>) -> Arc<State> {
        create_private_dir(root).unwrap();
        let (shutdown, _) = watch::channel(false);
        Arc::new(State {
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
            token: std::sync::RwLock::new(token.map(|value| security::AdminToken {
                value: value.to_owned(),
                short_code: false,
            })),
            token_rotation: tokio::sync::Mutex::new(()),
            token_generation: watch::channel(0).0,
            token_from_environment: false,
            admin_token_path: None,
            supervised: true,
            address: Default::default(),
            allowed_hosts: HashSet::new(),
            tickets: Default::default(),
            previews: Default::default(),
            access: super::super::access::Access::load(root.join("access.json")).unwrap(),
            users: super::super::settings::Users::new(root.join("user-models")),
            update: Default::default(),
            clips: ClipInbox::ephemeral(),
            auth_failures: Default::default(),
        })
    }

    fn test_app(state: Arc<State>) -> axum::Router {
        api_routes()
            .layer(middleware::from_fn_with_state(
                state.clone(),
                security::guard,
            ))
            .with_state(state)
    }

    fn req_with_peer(
        method: &str,
        uri: &str,
        peer: [u8; 4],
        headers: &[(&str, &str)],
        body: &str,
    ) -> Request {
        let mut builder = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1:23600");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let mut request = builder.body(Body::from(body.to_owned())).unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from((peer, 54321))));
        request
    }

    #[test]
    fn clip_key_persists_across_reloads() {
        let dir = tempfile::tempdir().unwrap();
        let first = ClipInbox::load(dir.path());
        let second = ClipInbox::load(dir.path());
        assert_eq!(first.key(), second.key());
        assert!(is_valid_key(first.key()));
    }

    #[tokio::test]
    async fn clip_ingest_enforces_loopback_origin_and_key_then_claims_once() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path(), Some("admin-secret"));
        let key = state.clips.key().to_owned();
        let app = test_app(state.clone());
        let body = r#"{"url":"https://gemini.google.com/app/123","title":"Gemini","html":"<html><body>Hello</body></html>"}"#;

        // 1. Missing key -> 401
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                "/api/clips",
                [127, 0, 0, 1],
                &[("origin", "http://127.0.0.1:23600")],
                body,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // 2. Cross-origin POST -> 403 origin_not_allowed (CSRF blocked)
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                "/api/clips",
                [127, 0, 0, 1],
                &[
                    ("origin", "https://evil.example"),
                    ("x-markitai-clip-key", &key),
                ],
                body,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 3. Non-loopback -> 403 client_not_trusted
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                "/api/clips",
                [192, 168, 1, 50],
                &[
                    ("origin", "http://127.0.0.1:23600"),
                    ("x-markitai-clip-key", &key),
                ],
                body,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // 4. Valid same-origin loopback ingest without admin bearer token -> 200 pending
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                "/api/clips",
                [127, 0, 0, 1],
                &[
                    ("origin", "http://127.0.0.1:23600"),
                    ("x-markitai-clip-key", &key),
                ],
                body,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let parsed: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(parsed["delivered"], "pending");
        let clip_id = parsed["id"].as_str().unwrap().to_owned();

        // 5. Claim without admin token -> 401
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                &format!("/api/clips/{clip_id}/claim"),
                [127, 0, 0, 1],
                &[],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // 6. Claim with admin token -> 200 with payload, then 404 on replay
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                &format!("/api/clips/{clip_id}/claim"),
                [127, 0, 0, 1],
                &[("authorization", "Bearer admin-secret")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let claimed: ClipPayload =
            serde_json::from_slice(&to_bytes(resp.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(claimed.url, "https://gemini.google.com/app/123");
        assert_eq!(claimed.title, "Gemini");

        let resp = app
            .oneshot(req_with_peer(
                "POST",
                &format!("/api/clips/{clip_id}/claim"),
                [127, 0, 0, 1],
                &[("authorization", "Bearer admin-secret")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn clip_ingest_delivers_live_over_sse_when_workbench_connected() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path(), Some("admin-secret"));
        let key = state.clips.key().to_owned();
        let app = test_app(state.clone());

        // Connect an authenticated admin workbench to `/api/clips/events`.
        let sse = app
            .clone()
            .oneshot(req_with_peer(
                "GET",
                "/api/clips/events",
                [127, 0, 0, 1],
                &[("authorization", "Bearer admin-secret")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(sse.status(), StatusCode::OK);
        let mut body_stream = sse.into_body().into_data_stream();

        // Ingest from bookmarklet relay without admin token -> stored once and notified live!
        let resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                "/api/clips",
                [127, 0, 0, 1],
                &[
                    ("origin", "http://127.0.0.1:23600"),
                    ("x-markitai-clip-key", &key),
                ],
                r#"{"url":"https://x.com/user/status/1","title":"Post","html":"<html><body>Hi</body></html>"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let parsed: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(parsed["delivered"], "live");
        let clip_id = parsed["id"].as_str().unwrap().to_owned();

        // The SSE stream yields ONLY the lightweight clip identifier (never raw HTML).
        let chunk = tokio::time::timeout(Duration::from_secs(2), body_stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let text = String::from_utf8(chunk.to_vec()).unwrap();
        assert!(text.contains("event: clip"), "{text}");
        assert!(text.contains(&clip_id), "{text}");
        assert!(!text.contains("<html><body>Hi</body></html>"), "{text}");

        // First workbench claims the single stored copy; a second tab gets 404.
        let claimed_resp = app
            .clone()
            .oneshot(req_with_peer(
                "POST",
                &format!("/api/clips/{clip_id}/claim"),
                [127, 0, 0, 1],
                &[("authorization", "Bearer admin-secret")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(claimed_resp.status(), StatusCode::OK);
        let claimed: ClipPayload =
            serde_json::from_slice(&to_bytes(claimed_resp.into_body(), 64 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(claimed.url, "https://x.com/user/status/1");
        assert_eq!(claimed.html, "<html><body>Hi</body></html>");

        let second_claim = app
            .oneshot(req_with_peer(
                "POST",
                &format!("/api/clips/{clip_id}/claim"),
                [127, 0, 0, 1],
                &[("authorization", "Bearer admin-secret")],
                "",
            ))
            .await
            .unwrap();
        assert_eq!(second_claim.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn clip_queue_enforces_aggregate_byte_budget() {
        let mut queue = PendingQueue::default();
        let now = Instant::now();
        let make = |id: &str, size: usize| ClipPayload {
            id: id.into(),
            url: "https://example.test/".into(),
            title: "T".into(),
            html: "a".repeat(size),
        };
        // 3 * 45 MiB = 135 MiB > MAX_PENDING_BYTES (128 MiB): oldest must be evicted.
        queue.push(make("c1", 45 * 1024 * 1024), now);
        queue.push(make("c2", 45 * 1024 * 1024), now);
        queue.push(make("c3", 45 * 1024 * 1024), now);
        assert!(queue.total_bytes <= MAX_PENDING_BYTES);
        assert!(queue.take("c1", now).is_none());
        assert!(queue.take("c2", now).is_some());
        assert!(queue.take("c3", now).is_some());
        assert_eq!(queue.total_bytes, 0);
    }
}
