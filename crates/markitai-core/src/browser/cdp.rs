#[path = "public_proxy.rs"]
mod public_proxy;

use super::options::Options;
use crate::{Error, Result};
use base64::Engine;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tungstenite::{Message, WebSocket};
use url::Url;

const MAX_MESSAGE: usize = 140 * 1024 * 1024;
const MAX_X_VIDEO_RESPONSES: usize = 12;
const MAX_X_VIDEO_BODY_BYTES: usize = 4 * 1024 * 1024;

fn is_x_video_api_url(raw: &str) -> bool {
    let Ok(parsed) = Url::parse(raw) else {
        return false;
    };
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.port().is_some()
    {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    if !matches!(
        host,
        "x.com"
            | "www.x.com"
            | "api.x.com"
            | "twitter.com"
            | "www.twitter.com"
            | "mobile.twitter.com"
            | "api.twitter.com"
    ) {
        return false;
    }
    let path = parsed.path();
    path.contains("/graphql/")
        || path.contains("/statuses/")
        || path.contains("/timeline/conversation/")
}
const ACCEPT_LANGUAGE: &str = "en-US,en;q=0.9";

/// The failure of a Chromium that did not name its debugging port in time.
pub(super) const STARTUP_TIMED_OUT: &str = "Chromium startup timed out";

fn failure(message: &str) -> Error {
    Error::Fetch(message.into())
}

/// A protocol message. Chromium writes a JavaScript string as UTF-16 escapes,
/// so a string a page cut in the middle of an emoji (a truncated preview, a
/// title shortened by a script) arrives with an unpaired surrogate (`"\ud83d"`),
/// which is not valid JSON text; such an escape is read as U+FFFD, as a
/// browser shows it.
fn decode(text: &str) -> Result<Value> {
    serde_json::from_str(text)
        .or_else(|_| serde_json::from_str(&paired_surrogates(text)))
        .map_err(|_| failure("Invalid Chromium protocol response"))
}

/// The message with every `\uD800`–`\uDFFF` escape that is not half of a
/// pair replaced by `\uFFFD`.
fn paired_surrogates(text: &str) -> String {
    fn escape_at(bytes: &[u8], at: usize) -> Option<u16> {
        if bytes.get(at) != Some(&b'\\') || bytes.get(at + 1) != Some(&b'u') {
            return None;
        }
        let hex = std::str::from_utf8(bytes.get(at + 2..at + 6)?).ok()?;
        u16::from_str_radix(hex, 16).ok()
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] != b'\\' {
            at += 1;
            continue;
        }
        let Some(unit) = escape_at(bytes, at) else {
            // Another escape, such as `\\` before a literal `u`.
            at += 2;
            continue;
        };
        let pair = match unit {
            0xD800..=0xDBFF => {
                matches!(escape_at(bytes, at + 6), Some(0xDC00..=0xDFFF)).then_some(12)
            }
            0xDC00..=0xDFFF => None,
            _ => Some(6),
        };
        match pair {
            Some(length) => at += length,
            None => {
                out.push_str(&text[copied..at]);
                out.push_str("\\ufffd");
                at += 6;
                copied = at;
            }
        }
    }
    out.push_str(&text[copied..]);
    out
}

/// Why Chromium exited before its debugging endpoint was ready. On Linux,
/// Chromium refuses to start as root with its sandbox on (`Running as root
/// without --no-sandbox is not supported`), which markitai keeps on, so the
/// usual cause in a container is named.
pub(crate) fn early_exit(as_root: bool) -> &'static str {
    if as_root {
        super::ROOT_SANDBOX_REFUSED
    } else {
        "Chromium exited before its debugging endpoint became ready"
    }
}

/// Whether this process runs as root on Linux, where Chromium's sandbox
/// does not start.
fn running_as_root() -> bool {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: geteuid has no preconditions and cannot fail.
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn private_profile() -> Result<TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("markitai-browser-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    Ok(builder.tempdir()?)
}

struct Process {
    child: Child,
    group: crate::process_groups::Slot,
    _profile: TempDir,
    // Kept alive for the Chromium process lifetime; dropped only after
    // `Process::drop` kills and reaps Chromium.
    _public_proxy: Option<public_proxy::PublicProxy>,
}
impl Drop for Process {
    fn drop(&mut self) {
        // The child leads its own tree; Chromium renderers belong to it. Ask
        // it to stop (SIGTERM on Unix; on Windows the protocol's Browser.close
        // was just sent), then kill what is left. Polling does not reap the
        // leader, so its group id stays valid for the final kill and for a
        // concurrent fatal-signal cleanup.
        self.group.request_stop(&self.child);
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline && !self.group.exited(&self.child) {
            std::thread::sleep(Duration::from_millis(20));
        }
        self.group.kill_tree(&self.child);
        self.group.retire();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Process {
    fn launch(
        executable: &Path,
        options: &Options,
    ) -> Result<(Self, u16, String, Option<Arc<AtomicBool>>)> {
        let profile = private_profile()?;
        let public_proxy = if options.restrict_public == crate::public_net::Level::PublicOnly {
            Some(public_proxy::PublicProxy::start()?)
        } else {
            None
        };
        let proxy_refused = public_proxy.as_ref().map(|proxy| proxy.refused_flag());
        let mut command = Command::new(executable);
        command
            .env_clear()
            .current_dir(profile.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for name in [
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "TMPDIR",
            "TEMP",
            "TMP",
            "LANG",
            "LC_ALL",
            "TZ",
        ] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command.args([
            "--headless=new",
            "--remote-debugging-port=0",
            "--remote-debugging-address=127.0.0.1",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-extensions",
            // Recent Chrome builds still start component extension workers
            // in a persistent profile. Keep them out of the owned context
            // so any surviving page worker still prevents session reuse.
            "--disable-component-extensions-with-background-pages",
            "--disable-sync",
            "--disable-client-side-phishing-detection",
            "--metrics-recording-only",
            "--disable-features=MediaRouter,OptimizationHints,AutofillServerCommunication",
            "--password-store=basic",
            "--use-mock-keychain",
        ]);
        command.arg(format!("--user-data-dir={}", profile.path().display()));
        command.arg(format!(
            "--disk-cache-dir={}",
            profile.path().join("cache").display()
        ));
        if let Some(proxy) = &public_proxy {
            // Route every HTTP(S) connection (including loopback) through the
            // in-process public-only pinning proxy, and prevent Chromium from
            // bypassing it via direct DNS/QUIC connections.
            command.arg(format!("--proxy-server=http://{}", proxy.addr()));
            command.arg("--proxy-bypass-list=<-loopback>");
            command.arg("--disable-quic");
            command.arg("--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1");
        } else if let Some(proxy) = &options.proxy {
            command.arg(format!("--proxy-server={proxy}"));
            command.arg(format!("--proxy-bypass-list={}", options.bypass));
        } else {
            command.arg("--no-proxy-server");
        }
        command.arg("about:blank");
        let group = crate::process_groups::Slot::reserve()
            .ok_or_else(|| failure("Too many external runtime process groups are active"))?;
        let child = group.spawn(&mut command).map_err(|_| failure("Cannot launch Chromium; check MARKITAI_BROWSER_EXECUTABLE or install Chrome/Chromium"))?;
        let mut process = Self {
            child,
            group,
            _profile: profile,
            _public_proxy: public_proxy,
        };
        let deadline = Instant::now() + options.startup;
        loop {
            if process.group.try_reap(&mut process.child)?.is_some() {
                return Err(failure(early_exit(running_as_root())));
            }
            let path = process._profile.path().join("DevToolsActivePort");
            if let Ok(bytes) = std::fs::read(&path)
                && bytes.len() < 4096
                && let Ok(text) = std::str::from_utf8(&bytes)
            {
                let mut lines = text.lines();
                if let (Some(port), Some(path)) = (lines.next(), lines.next())
                    && let Ok(port) = port.parse::<u16>()
                    && port > 0
                    && path.starts_with("/devtools/browser/")
                    && !path.contains(['\r', '\n', '?', '#'])
                {
                    return Ok((process, port, path.to_owned(), proxy_refused));
                }
            }
            if Instant::now() >= deadline {
                return Err(failure(STARTUP_TIMED_OUT));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

pub(super) enum Navigation {
    Page(Value),
    Pdf(super::BrowserPdf),
}

pub(super) struct Browser {
    context: Option<String>,
    target: Option<String>,
    attached: bool,
    reused_tab: bool,
    healthy: bool,
    socket: WebSocket<TcpStream>,
    _process: Option<Process>,
    session: String,
    next_id: u64,
    pub deadline: Instant,
    blocked: Vec<regex::Regex>,
    auth: super::auth::State,
    // The caller's extra headers and the one origin they are sent to.
    origin_headers: serde_json::Map<String, Value>,
    origin: String,
    // Public addresses only: every request host must resolve entirely public.
    restrict_public: crate::public_net::Level,
    // Hosts already judged, so a page's many requests resolve each name once.
    host_public: std::collections::HashMap<String, bool>,
    in_flight: HashSet<String>,
    pub last_network_change: Instant,
    // Requests whose answer can still change the DOM (documents, scripts,
    // XHR and fetch; not pictures, fonts, media or streams), and since when
    // none has been in flight.
    dom_requests: HashSet<String>,
    dom_quiet_since: Instant,
    pub main_frame: Option<String>,
    pub status: Option<u64>,
    pub navigation_failed: bool,
    /// The page's own document (or a redirect of it) was refused as a private
    /// or local address; Chromium reports only `net::ERR_BLOCKED_BY_CLIENT`.
    pub navigation_refused: bool,
    /// An attached temporary tab aborted a response that would initiate a file
    /// download in the user's real browser profile.
    pub navigation_download_refused: bool,
    proxy_refused: Option<Arc<AtomicBool>>,
    navigation_id: Option<u64>,
    navigation_reply: Option<Value>,
    document_response_seen: bool,
    paused_document: Option<super::download::Response>,
    // Same-origin X GraphQL/status JSON request IDs observed during this page load,
    // used to extract video MP4 variants without making an extra network request.
    x_video_pending: HashSet<String>,
    x_video_finished: Vec<String>,
}
impl Drop for Browser {
    fn drop(&mut self) {
        let _ = self
            .socket
            .get_mut()
            .set_write_timeout(Some(Duration::from_millis(100)));
        // Chromium's crdtp dispatcher requires request IDs to fit in signed 32-bit INT32.
        let id = self.next_id.clamp(1, i32::MAX as u64);
        self.next_id = self.next_id.saturating_add(1);
        if self.attached {
            if self.reused_tab {
                let session = std::mem::take(&mut self.session);
                self.target = None;
                if !session.is_empty() {
                    let _ = self.socket.send(Message::Text(
                        json!({"id": id, "method": "Target.detachFromTarget", "params": {"sessionId": session}})
                            .to_string()
                            .into(),
                    ));
                }
            } else if let Some(target_id) = self.target.take() {
                self.session.clear();
                let _ = self.socket.send(Message::Text(
                    json!({"id": id, "method": "Target.closeTarget", "params": {"targetId": target_id}})
                        .to_string()
                        .into(),
                ));
            }
            return;
        }
        let _ = self.socket.send(Message::Text(
            json!({"id": id, "method": "Browser.close"})
                .to_string()
                .into(),
        ));
    }
}
impl Browser {
    pub fn launch(executable: &Path, options: &Options) -> Result<Self> {
        let mut browser = Self::connect(executable, options)?;
        browser.begin_page(options)?;
        Ok(browser)
    }

    pub fn connect(executable: &Path, options: &Options) -> Result<Self> {
        let (process, port, path, proxy_refused) = Process::launch(executable, options)?;
        let stream = TcpStream::connect_timeout(
            &SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
            Duration::from_secs(3),
        )
        .map_err(|_| failure("Cannot connect to Chromium debugging endpoint"))?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        let config = tungstenite::protocol::WebSocketConfig::default()
            .max_message_size(Some(MAX_MESSAGE))
            .max_frame_size(Some(MAX_MESSAGE));
        let (socket, _) = tungstenite::client::client_with_config(
            format!("ws://127.0.0.1:{port}{path}"),
            stream,
            Some(config),
        )
        .map_err(|_| failure("Cannot establish Chromium protocol connection"))?;
        let browser = Self {
            context: None,
            target: None,
            attached: false,
            reused_tab: false,
            healthy: true,
            socket,
            _process: Some(process),
            session: String::new(),
            next_id: 1,
            deadline: Instant::now() + Duration::from_millis(options.timeout),
            blocked: options.blocked.clone(),
            auth: super::auth::State::new(options.credentials.clone()),
            origin_headers: options.headers.clone(),
            origin: options.origin.clone(),
            restrict_public: options.restrict_public,
            host_public: std::collections::HashMap::new(),
            in_flight: HashSet::new(),
            last_network_change: Instant::now(),
            dom_requests: HashSet::new(),
            dom_quiet_since: Instant::now(),
            main_frame: None,
            status: None,
            navigation_failed: false,
            navigation_refused: false,
            navigation_download_refused: false,
            proxy_refused,
            navigation_id: None,
            navigation_reply: None,
            document_response_seen: false,
            paused_document: None,
            x_video_pending: HashSet::new(),
            x_video_finished: Vec::new(),
        };
        Ok(browser)
    }

    /// Connect to an already-running local Chromium browser via loopback CDP.
    /// Gives Chrome 144+'s native remote-debugging consent prompt up to 30 s.
    pub fn attach(port: u16, ws_path: &str, options: &Options) -> Result<Self> {
        let stream = TcpStream::connect_timeout(
            &SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
            Duration::from_secs(3),
        )
        .map_err(|_| {
            failure(
                "Cannot connect to local browser debugging port; verify chrome://inspect/#remote-debugging is enabled",
            )
        })?;
        let consent_window = Duration::from_secs(30);
        stream.set_read_timeout(Some(consent_window))?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        let config = tungstenite::protocol::WebSocketConfig::default()
            .max_message_size(Some(MAX_MESSAGE))
            .max_frame_size(Some(MAX_MESSAGE));
        let (socket, _) = tungstenite::client::client_with_config(
            format!("ws://127.0.0.1:{port}{ws_path}"),
            stream,
            Some(config),
        )
        .map_err(|_| {
            failure(
                "Live browser connection was rejected or timed out; click Allow in the browser's remote debugging prompt and verify chrome://inspect/#remote-debugging is enabled",
            )
        })?;
        Ok(Self {
            context: None,
            target: None,
            attached: true,
            reused_tab: false,
            healthy: true,
            socket,
            _process: None,
            session: String::new(),
            next_id: 1,
            deadline: Instant::now() + consent_window.max(Duration::from_millis(options.timeout)),
            blocked: options.blocked.clone(),
            auth: super::auth::State::new(None),
            origin_headers: serde_json::Map::new(),
            origin: String::new(),
            restrict_public: options.restrict_public,
            host_public: std::collections::HashMap::new(),
            in_flight: HashSet::new(),
            last_network_change: Instant::now(),
            dom_requests: HashSet::new(),
            dom_quiet_since: Instant::now(),
            main_frame: None,
            status: None,
            navigation_failed: false,
            navigation_refused: false,
            navigation_download_refused: false,
            proxy_refused: None,
            navigation_id: None,
            navigation_reply: None,
            document_response_seen: false,
            paused_document: None,
            x_video_pending: HashSet::new(),
            x_video_finished: Vec::new(),
        })
    }

    /// Check whether `url` satisfies this browser's `restrict_public` network boundary.
    pub fn check_url_allowed(&mut self, url: &Url) -> Result<()> {
        if self.restrict_public != crate::public_net::Level::Open && !self.host_is_public(url) {
            return Err(failure(crate::public_net::PAGE_REFUSED));
        }
        Ok(())
    }

    /// Attach to an already-open tab matching `target_url` (returning `Ok(true)`),
    /// or open a background temporary tab in the user's default logged-in profile
    /// (returning `Ok(false)`).
    pub fn begin_attached_page(
        &mut self,
        target_url: &Url,
        needs_page_domain: bool,
    ) -> Result<bool> {
        self.check_url_allowed(target_url)?;
        let targets = self.call("Target.getTargets", json!({}))?;
        let matching_tab = targets["targetInfos"].as_array().and_then(|infos| {
            infos.iter().find_map(|info| {
                if info["type"].as_str() != Some("page") {
                    return None;
                }
                let url = info["url"].as_str()?;
                let id = info["targetId"]
                    .as_str()
                    .filter(|id| !id.is_empty() && id.len() <= 4096)?;
                super::attach::urls_match_for_reuse(url, target_url).then(|| id.to_owned())
            })
        });

        if let Some(target_id) = matching_tab {
            self.target = Some(target_id.clone());
            self.reused_tab = true;
            let attached = self.call(
                "Target.attachToTarget",
                json!({"targetId": target_id, "flatten": true}),
            )?;
            self.session = attached["sessionId"]
                .as_str()
                .filter(|id| !id.is_empty() && id.len() <= 4096)
                .ok_or_else(|| failure("Chromium did not attach to the open tab"))?
                .to_owned();
            self.call("Runtime.enable", json!({}))?;
            if needs_page_domain {
                self.call("Page.enable", json!({}))?;
            }
            return Ok(true);
        }

        let target = self.call(
            "Target.createTarget",
            json!({"url": "about:blank", "background": true}),
        )?;
        let target_id = target["targetId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 4096)
            .ok_or_else(|| failure("Chromium did not create a background tab"))?
            .to_owned();
        self.target = Some(target_id.clone());
        self.reused_tab = false;
        let attached = self.call(
            "Target.attachToTarget",
            json!({"targetId": target_id, "flatten": true}),
        )?;
        self.session = attached["sessionId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 4096)
            .ok_or_else(|| failure("Chromium did not attach to the background tab"))?
            .to_owned();
        for method in ["Page.enable", "Runtime.enable", "Network.enable"] {
            self.call(method, json!({}))?;
        }
        // Enable Document Response interception for PDF/download protection on the
        // temporary tab (without altering shared browser-context download settings),
        // and Request interception whenever public-only SSRF or resource blocking is active.
        let mut patterns = vec![
            json!({"urlPattern": "*", "resourceType": "Document", "requestStage": "Response"}),
        ];
        if self.restrict_public != crate::public_net::Level::Open || !self.blocked.is_empty() {
            patterns.insert(0, json!({"urlPattern": "*", "requestStage": "Request"}));
        }
        self.call(
            "Fetch.enable",
            json!({"patterns": patterns, "handleAuthRequests": false}),
        )?;
        Ok(false)
    }

    /// Take ownership of any unclosed temporary background tab ID so a caller
    /// recovering from a dropped CDP socket can close it on a reconnected socket.
    pub fn take_orphan_temp_target(&mut self) -> Option<String> {
        if self.attached && !self.reused_tab {
            self.session.clear();
            self.target.take()
        } else {
            None
        }
    }

    /// Close a specific temporary target ID synchronously over this browser
    /// connection, waiting for Chromium's acknowledgement.
    pub fn close_target_id(&mut self, target_id: &str) -> Result<()> {
        self.deadline = Instant::now() + Duration::from_secs(2);
        let response = self.call("Target.closeTarget", json!({"targetId": target_id}))?;
        if response["success"].as_bool() == Some(false) {
            return Err(failure(
                "Browser could not close the temporary attached tab",
            ));
        }
        Ok(())
    }

    /// Clean up an attached session synchronously with a valid INT32 CDP request ID,
    /// waiting for Chrome's acknowledgement without ever closing the user's browser:
    /// detach if reusing an existing tab, or close only the temporary tab we created.
    pub fn finish_attached(&mut self) -> Result<()> {
        if !self.attached {
            return Ok(());
        }
        self.deadline = Instant::now() + Duration::from_secs(2);
        if self.reused_tab {
            let session = self.session.clone();
            if session.is_empty() {
                self.target = None;
                return Ok(());
            }
            self.call("Target.detachFromTarget", json!({"sessionId": session}))?;
            self.session.clear();
            self.target = None;
            return Ok(());
        }
        if let Some(target_id) = self.target.clone() {
            self.close_target_id(&target_id)?;
            self.target = None;
            self.session.clear();
        }
        Ok(())
    }

    /// Reset per-page state so an already-authorized attached browser WebSocket
    /// can be reused across tasks without triggering Chrome's consent prompt again.
    pub fn reset_attached(&mut self, options: &Options) {
        self.target = None;
        self.reused_tab = false;
        self.session.clear();
        if self.next_id == 0 || self.next_id >= (i32::MAX as u64).saturating_sub(10_000) {
            self.next_id = 1;
        }
        self.deadline = Instant::now() + Duration::from_millis(options.timeout);
        self.blocked = options.blocked.clone();
        self.auth = super::auth::State::new(None);
        self.origin_headers.clear();
        self.origin.clear();
        self.restrict_public = options.restrict_public;
        self.host_public.clear();
        self.in_flight.clear();
        self.last_network_change = Instant::now();
        self.dom_requests.clear();
        self.dom_quiet_since = Instant::now();
        self.main_frame = None;
        self.status = None;
        self.navigation_failed = false;
        self.navigation_refused = false;
        self.navigation_download_refused = false;
        self.navigation_id = None;
        self.navigation_reply = None;
        self.document_response_seen = false;
        self.paused_document = None;
        self.x_video_pending.clear();
        self.x_video_finished.clear();
    }

    /// Whether this attached browser-level WebSocket is clean and ready to reuse.
    pub fn is_attach_reusable(&self) -> bool {
        self.attached && self.healthy && self.target.is_none() && self.session.is_empty()
    }

    pub fn begin_page(&mut self, options: &Options) -> Result<()> {
        if self.target.is_some() || !self.session.is_empty() || !self.healthy {
            return Err(failure("Browser session is not ready for a new page"));
        }
        self.deadline = Instant::now() + Duration::from_millis(options.timeout);
        self.blocked = options.blocked.clone();
        self.auth = super::auth::State::new(options.credentials.clone());
        self.origin_headers = options.headers.clone();
        self.origin = options.origin.clone();
        self.restrict_public = options.restrict_public;
        self.host_public.clear();
        self.in_flight.clear();
        self.last_network_change = Instant::now();
        self.dom_requests.clear();
        self.dom_quiet_since = Instant::now();
        self.main_frame = None;
        self.status = None;
        self.navigation_failed = false;
        self.navigation_refused = false;
        self.navigation_download_refused = false;
        self.navigation_id = None;
        self.navigation_reply = None;
        self.document_response_seen = false;
        self.paused_document = None;
        self.x_video_pending.clear();
        self.x_video_finished.clear();
        if self.context.is_none() {
            let context = self.call(
                "Target.createBrowserContext",
                json!({"disposeOnDetach":true}),
            )?;
            self.context = Some(
                context["browserContextId"]
                    .as_str()
                    .filter(|id| !id.is_empty() && id.len() <= 4096)
                    .ok_or_else(|| failure("Chromium did not create a private context"))?
                    .to_owned(),
            );
        }
        let target = self.call(
            "Target.createTarget",
            json!({"url":"about:blank", "browserContextId":self.context}),
        )?;
        let target_id = target["targetId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 4096)
            .ok_or_else(|| failure("Chromium did not create a page"))?
            .to_owned();
        self.target = Some(target_id.clone());
        let attached = self.call(
            "Target.attachToTarget",
            json!({"targetId":target_id,"flatten":true}),
        )?;
        self.session = attached["sessionId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 4096)
            .ok_or_else(|| failure("Chromium did not attach a page"))?
            .to_owned();
        for method in ["Page.enable", "Runtime.enable", "Network.enable"] {
            self.call(method, json!({}))?;
        }
        self.call("Network.setCacheDisabled", json!({"cacheDisabled":true}))?;
        self.call("Network.setBypassServiceWorker", json!({"bypass":true}))?;
        self.call(
            "Browser.setDownloadBehavior",
            json!({"behavior":"deny","browserContextId":self.context}),
        )?;
        self.call("Fetch.enable", json!({"patterns":[{"urlPattern":"*","requestStage":"Request"},{"urlPattern":"*","resourceType":"Document","requestStage":"Response"}],"handleAuthRequests":self.auth.enabled()}))?;
        self.call("Emulation.setDeviceMetricsOverride", json!({"width":options.width,"height":options.height,"deviceScaleFactor":1,"mobile":false}))?;
        // A site whose reader parses English dates and counters renders in
        // English whatever the system's language is; a header the caller
        // sends itself decides the language instead.
        let english = options.english
            && !options
                .headers
                .keys()
                .any(|name| name.eq_ignore_ascii_case("accept-language"));
        if english {
            // The rendering language is not a secret and applies to every
            // request; the caller's own headers bind to the initial origin
            // (added per request in `event`), so a secret among them never
            // reaches a subresource host or a redirect target.
            self.call("Emulation.setLocaleOverride", json!({"locale":"en-US"}))?;
            self.call(
                "Network.setExtraHTTPHeaders",
                json!({"headers":{"Accept-Language":ACCEPT_LANGUAGE}}),
            )?;
        }
        let agent = match &options.user_agent {
            Some(agent) => Some(agent.clone()),
            None if options.regular_user_agent => {
                // The browser's own string, without the word that sites block.
                let version = self.call("Browser.getVersion", json!({}))?;
                version["userAgent"]
                    .as_str()
                    .filter(|agent| agent.len() <= 512)
                    .map(|agent| agent.replace("HeadlessChrome/", "Chrome/"))
            }
            None => None,
        };
        if let Some(agent) = agent {
            let mut parameters = json!({"userAgent":agent});
            if english {
                // A bare list: Chromium writes the weights itself.
                parameters["acceptLanguage"] = json!("en-US,en");
            }
            self.call("Network.setUserAgentOverride", parameters)?;
        }
        if !options.cookies.is_empty() {
            self.call("Network.setCookies", json!({"cookies":options.cookies}))?;
        }
        Ok(())
    }

    // Only a fully extracted page can be returned to the pool. A failed close
    // leaves ownership with the lease, whose Drop terminates the whole process.
    pub fn finish_page(&mut self, persistent: bool) -> Result<()> {
        if !self.healthy || self.navigation_failed {
            return Err(failure(
                "Browser page cannot be reused after an operation failure",
            ));
        }
        self.deadline = Instant::now() + Duration::from_secs(2);
        self.navigation_id = None;
        self.paused_document = None;
        self.target
            .take()
            .ok_or_else(|| failure("Browser has no active page"))?;
        let context = self
            .context
            .clone()
            .ok_or_else(|| failure("Browser has no active context"))?;
        if persistent {
            // A document may open other pages in its context. Closing just the
            // requested target would leave those scripts alive across leases.
            let targets = self.context_targets(&context)?;
            for (id, page) in targets {
                if page {
                    let response = self.call("Target.closeTarget", json!({"targetId":id}))?;
                    if response["success"].as_bool() != Some(true) {
                        return Err(failure("Browser could not close an owned page"));
                    }
                }
            }
            // Child frames disappear with their pages. Any surviving worker or
            // newly opened page prevents reuse; the lease drops the process.
            while !self.context_targets(&context)?.is_empty() {
                if Instant::now() >= self.deadline {
                    return Err(failure("Browser context retained active targets"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        } else {
            // Disposing the whole isolated context closes popups as well and
            // does not run beforeunload handlers.
            self.call(
                "Target.disposeBrowserContext",
                json!({"browserContextId":context}),
            )?;
            self.context = None;
        }
        self.session.clear();
        self.auth = super::auth::State::new(None);
        self.origin_headers.clear();
        self.origin.clear();
        self.restrict_public = crate::public_net::Level::Open;
        self.host_public.clear();
        self.blocked.clear();
        self.in_flight.clear();
        self.x_video_pending.clear();
        self.x_video_finished.clear();
        self.main_frame = None;
        self.navigation_reply = None;
        Ok(())
    }

    fn context_targets(&mut self, context: &str) -> Result<Vec<(String, bool)>> {
        let response = self.call("Target.getTargets", json!({}))?;
        let targets = response["targetInfos"]
            .as_array()
            .filter(|targets| targets.len() <= 256)
            .ok_or_else(|| failure("Browser context target inventory is invalid or too large"))?;
        let mut owned = Vec::new();
        for target in targets {
            if target["browserContextId"].as_str() != Some(context) {
                continue;
            }
            if owned.len() >= 128 {
                return Err(failure("Browser context target limit exceeded"));
            }
            let id = target["targetId"]
                .as_str()
                .filter(|id| !id.is_empty() && id.len() <= 4096)
                .ok_or_else(|| failure("Browser context target identity is invalid"))?;
            owned.push((id.to_owned(), target["type"].as_str() == Some("page")));
        }
        Ok(owned)
    }

    fn send(&mut self, method: &str, params: Value) -> Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        let mut message = json!({"id":id,"method":method,"params":params});
        if !self.session.is_empty()
            && !method.starts_with("Browser.")
            && !method.starts_with("Target.")
        {
            message["sessionId"] = json!(self.session);
        }
        self.socket
            .send(Message::Text(message.to_string().into()))
            .map_err(|_| failure("Chromium protocol write failed"))?;
        Ok(id)
    }
    /// Whether a host connects only to public addresses, each name resolved
    /// once and remembered for the page's other requests to it.
    fn host_is_public(&mut self, url: &Url) -> bool {
        let key = url.host_str().unwrap_or_default().to_ascii_lowercase();
        if let Some(&known) = self.host_public.get(&key) {
            return known;
        }
        let public = crate::public_net::host_all_public(
            url,
            self.restrict_public == crate::public_net::Level::PublicHost,
        );
        self.host_public.insert(key, public);
        public
    }

    /// The header list for a paused request when the caller's own headers
    /// apply to it: the request's own headers, with the caller's added (same
    /// name overwritten), as `Fetch.continueRequest` replaces the whole set.
    /// `None` leaves the request untouched. The caller's headers are sent only
    /// at the Request stage and only to the initial origin, so a secret among
    /// them never reaches a subresource host or a redirect target. An opaque
    /// origin (`data:`, `blob:`, `about:`) serializes to "null" and matches
    /// nothing.
    fn request_headers(&self, url: &str, params: &Value) -> Option<Vec<Value>> {
        if self.origin_headers.is_empty() || params.get("responseStatusCode").is_some() {
            return None;
        }
        let origin = Url::parse(url).ok()?.origin().ascii_serialization();
        if origin != self.origin {
            return None;
        }
        let mut merged: Vec<(String, String)> = Vec::new();
        if let Some(existing) = params
            .pointer("/request/headers")
            .and_then(Value::as_object)
        {
            for (name, value) in existing {
                if let Some(value) = value.as_str() {
                    merged.push((name.clone(), value.to_owned()));
                }
            }
        }
        for (name, value) in &self.origin_headers {
            let Some(value) = value.as_str() else {
                continue;
            };
            merged.retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
            merged.push((name.clone(), value.to_owned()));
        }
        Some(
            merged
                .into_iter()
                .map(|(name, value)| json!({"name":name,"value":value}))
                .collect(),
        )
    }

    fn event(&mut self, message: &Value) -> Result<()> {
        if self.navigation_id.is_some() && message["id"].as_u64() == self.navigation_id {
            self.navigation_reply = Some(message.clone());
            return Ok(());
        }
        if message.get("sessionId").and_then(Value::as_str) != Some(self.session.as_str()) {
            return Ok(());
        }
        let params = &message["params"];
        match message.get("method").and_then(Value::as_str).unwrap_or("") {
            "Fetch.authRequired" => {
                let response = self.auth.respond(params)?;
                self.send("Fetch.continueWithAuth", response)?;
            }
            "Fetch.requestPaused" => {
                let id = params["requestId"]
                    .as_str()
                    .ok_or_else(|| failure("Malformed Chromium request event"))?;
                let url = params
                    .pointer("/request/url")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let parsed = Url::parse(url).ok();
                let safe = parsed.as_ref().is_some_and(|url| {
                    ["http", "https", "data", "blob", "about"].contains(&url.scheme())
                });
                // A restricted fetch reaches public addresses only: a navigation,
                // redirect or subresource to a host that resolves to any
                // non-public address (this machine, its network, cloud metadata)
                // is refused, each host judged once.
                let private = self.restrict_public != crate::public_net::Level::Open
                    && parsed.as_ref().is_some_and(|url| {
                        matches!(url.scheme(), "http" | "https") && !self.host_is_public(url)
                    });
                let main_document = self.navigation_id.is_some()
                    && params["resourceType"].as_str() == Some("Document")
                    && self.main_frame.as_deref() == params["frameId"].as_str();
                self.navigation_refused |= private && main_document;
                if !safe || private || self.blocked.iter().any(|pattern| pattern.is_match(url)) {
                    self.send(
                        "Fetch.failRequest",
                        json!({"requestId":id,"errorReason":"BlockedByClient"}),
                    )?;
                } else {
                    if main_document && params.get("responseStatusCode").is_some() {
                        let status = params["responseStatusCode"].as_u64().unwrap_or(0);
                        if !matches!(status, 301 | 302 | 303 | 307 | 308) {
                            self.document_response_seen = true;
                            self.status = Some(status);
                            if let Some(response) = super::download::Response::candidate(params)? {
                                if self.paused_document.replace(response).is_some() {
                                    return Err(failure(
                                        "Chromium paused overlapping document downloads",
                                    ));
                                }
                                return Ok(());
                            }
                            if self.attached
                                && !self.reused_tab
                                && super::download::Response::would_trigger_download(params)
                            {
                                self.navigation_download_refused = true;
                                self.send(
                                    "Fetch.failRequest",
                                    json!({"requestId":id,"errorReason":"Aborted"}),
                                )?;
                                return Ok(());
                            }
                        }
                    } else if self.attached
                        && !self.reused_tab
                        && params.get("responseStatusCode").is_some()
                    {
                        // Block subframe (`<iframe>`) and post-navigation JS/meta-refresh
                        // downloads so attached tabs never drop files into the user's profile.
                        let status = params["responseStatusCode"].as_u64().unwrap_or(0);
                        if !matches!(status, 301 | 302 | 303 | 307 | 308)
                            && (super::download::Response::would_trigger_download(params)
                                || super::download::Response::candidate(params)?.is_some())
                        {
                            self.send(
                                "Fetch.failRequest",
                                json!({"requestId":id,"errorReason":"Aborted"}),
                            )?;
                            return Ok(());
                        }
                    }
                    match self.request_headers(url, params) {
                        Some(headers) => self.send(
                            "Fetch.continueRequest",
                            json!({"requestId":id,"headers":headers}),
                        )?,
                        None => self.send("Fetch.continueRequest", json!({"requestId":id}))?,
                    };
                }
            }
            "Network.requestWillBeSent" => {
                if let Some(id) = params["requestId"].as_str() {
                    self.in_flight.insert(id.to_owned());
                    self.last_network_change = Instant::now();
                    if matches!(
                        params["type"].as_str(),
                        Some("Document" | "Script" | "XHR" | "Fetch")
                    ) {
                        self.dom_requests.insert(id.to_owned());
                    }
                }
            }
            "Network.loadingFinished" => {
                if let Some(id) = params["requestId"].as_str() {
                    self.in_flight.remove(id);
                    if self.dom_requests.remove(id) && self.dom_requests.is_empty() {
                        self.dom_quiet_since = Instant::now();
                    }
                    if self.x_video_pending.remove(id) {
                        self.x_video_finished.push(id.to_owned());
                    }
                }
                self.last_network_change = Instant::now();
            }
            "Network.loadingFailed" => {
                if let Some(id) = params["requestId"].as_str() {
                    self.in_flight.remove(id);
                    if self.dom_requests.remove(id) && self.dom_requests.is_empty() {
                        self.dom_quiet_since = Instant::now();
                    }
                    self.x_video_pending.remove(id);
                }
                self.last_network_change = Instant::now();
            }
            "Network.responseReceived" => {
                let kind = params["type"].as_str();
                if kind == Some("Document") {
                    if self
                        .main_frame
                        .as_deref()
                        .is_none_or(|frame| params["frameId"].as_str() == Some(frame))
                    {
                        self.status = params.pointer("/response/status").and_then(Value::as_u64);
                        if self.attached {
                            self.document_response_seen = true;
                        }
                    }
                } else if matches!(kind, Some("XHR" | "Fetch")) {
                    let status = params
                        .pointer("/response/status")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let mime = params
                        .pointer("/response/mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let url = params
                        .pointer("/response/url")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if status == 200
                        && mime.to_ascii_lowercase().contains("json")
                        && is_x_video_api_url(url)
                        && self.x_video_pending.len() + self.x_video_finished.len()
                            < MAX_X_VIDEO_RESPONSES
                        && let Some(id) = params["requestId"].as_str()
                    {
                        self.x_video_pending.insert(id.to_owned());
                    }
                }
            }
            "Page.javascriptDialogOpening" => {
                // Never auto-dismiss dialogs on an already-open user tab we are reading.
                if !self.reused_tab {
                    self.send("Page.handleJavaScriptDialog", json!({"accept":false}))?;
                }
            }
            "Inspector.targetCrashed" => self.navigation_failed = true,
            _ => {}
        }
        Ok(())
    }
    /// Response interception precedes Page.navigate completion. Pump both here
    /// so taking a body stream cannot deadlock behind the paused navigation.
    pub fn navigate(&mut self, source: &str) -> Result<Navigation> {
        let tree = self.call("Page.getFrameTree", json!({}))?;
        self.main_frame = Some(
            tree.pointer("/frameTree/frame/id")
                .and_then(Value::as_str)
                .ok_or_else(|| failure("Chromium returned no main frame"))?
                .to_owned(),
        );
        self.document_response_seen = false;
        self.navigation_refused = false;
        self.navigation_download_refused = false;
        if let Some(flag) = &self.proxy_refused {
            flag.store(false, Ordering::Release);
        }
        self.navigation_reply = None;
        self.navigation_id = Some(self.send("Page.navigate", json!({"url":source}))?);
        loop {
            if let Some(response) = self.paused_document.take() {
                let body = self.read_document(&response)?;
                response.validate_length(&body)?;
                if response.is_pdf(&body) {
                    self.call(
                        "Fetch.failRequest",
                        json!({"requestId":response.id,"errorReason":"Aborted"}),
                    )?;
                    self.navigation_id = None;
                    self.navigation_reply = None;
                    return Ok(Navigation::Pdf(response.pdf(body)));
                }
                if self.attached && !self.reused_tab && response.is_binary_download() {
                    self.navigation_download_refused = true;
                    self.call(
                        "Fetch.failRequest",
                        json!({"requestId":response.id,"errorReason":"Aborted"}),
                    )?;
                    self.navigation_id = None;
                    self.navigation_reply = None;
                    return Err(failure("Browser navigation returned a download"));
                }
                self.call("Fetch.fulfillRequest", response.fulfilled(&body))?;
            }
            if let Some(reply) = self.navigation_reply.as_ref() {
                if reply.get("error").is_some() {
                    return Err(failure("Chromium protocol rejected Page.navigate"));
                }
                let result = reply.get("result").cloned().unwrap_or_else(|| json!({}));
                if self.document_response_seen
                    || result.get("errorText").is_some()
                    || result["isDownload"].as_bool() == Some(true)
                {
                    if result.get("errorText").is_some()
                        && self
                            .proxy_refused
                            .as_ref()
                            .is_some_and(|flag| flag.load(Ordering::Acquire))
                    {
                        self.navigation_refused = true;
                    }
                    self.navigation_id = None;
                    self.navigation_reply = None;
                    return Ok(Navigation::Page(result));
                }
            }
            if let Some(message) = self.receive()? {
                self.event(&message)?;
            }
        }
    }

    fn read_document(&mut self, response: &super::download::Response) -> Result<Vec<u8>> {
        let result = self.call(
            "Fetch.takeResponseBodyAsStream",
            json!({"requestId":response.id}),
        )?;
        let handle = result["stream"]
            .as_str()
            .filter(|handle| !handle.is_empty() && handle.len() <= 4096)
            .ok_or_else(|| failure("Chromium returned no download stream"))?;
        let read = |browser: &mut Self| -> Result<Vec<u8>> {
            let mut bytes = Vec::new();
            loop {
                let chunk = browser.call(
                    "IO.read",
                    json!({"handle":handle,"size":super::download::CHUNK}),
                )?;
                if super::download::append_chunk(&mut bytes, &chunk)? {
                    return Ok(bytes);
                }
            }
        };
        let bytes = read(self);
        let closed = self.call("IO.close", json!({"handle":handle}));
        match bytes {
            Ok(bytes) => {
                closed?;
                Ok(bytes)
            }
            Err(error) => Err(error),
        }
    }

    fn receive(&mut self) -> Result<Option<Value>> {
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| failure("Browser operation timed out"))?;
        self.socket.get_mut().set_read_timeout(Some(remaining))?;
        match self
            .socket
            .read()
            .map_err(|_| failure("Browser operation timed out or connection closed"))?
        {
            Message::Text(text) => decode(&text).map(Some),
            Message::Ping(_) | Message::Pong(_) => Ok(None),
            Message::Close(_) => Err(failure("Chromium closed its page")),
            _ => Err(failure("Unexpected Chromium protocol frame")),
        }
    }

    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        // A document can replace itself between navigation and this read.
        // Never replay a caller's script, a download, or a navigation.
        let ready = method == "Runtime.evaluate"
            && params.get("expression").and_then(Value::as_str) == Some("document.readyState");
        let result = self.call_inner(method, params, ready);
        if result.is_err() {
            self.healthy = false;
        }
        result
    }

    fn call_inner(&mut self, method: &str, params: Value, ready: bool) -> Result<Value> {
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| failure("Browser operation timed out"))?;
        self.socket.get_mut().set_write_timeout(Some(remaining))?;
        let retry = ready.then(|| params.clone());
        let id = self.send(method, params)?;
        loop {
            let remaining = self
                .deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| failure("Browser operation timed out"))?;
            self.socket.get_mut().set_read_timeout(Some(remaining))?;
            let message = self
                .socket
                .read()
                .map_err(|_| failure("Browser operation timed out or connection closed"))?;
            match message {
                Message::Text(text) => {
                    let value = decode(&text)?;
                    if value["id"].as_u64() == Some(id) {
                        if let Some(error) = value.get("error") {
                            if let Some(params) = retry
                                && !self.navigation_failed
                                && error["code"].as_i64() == Some(-32000)
                                && matches!(
                                    error["message"].as_str(),
                                    Some(
                                        "Inspected target navigated or closed"
                                            | "Execution context was destroyed."
                                    )
                                )
                            {
                                // Pump pending response and crash events. The same
                                // operation deadline bounds the single extra read.
                                self.pause(Duration::from_millis(25))?;
                                if !self.navigation_failed {
                                    return self.call_inner(method, params, false);
                                }
                            }
                            return Err(failure(&format!("Chromium protocol rejected {method}")));
                        }
                        return Ok(value.get("result").cloned().unwrap_or_else(|| json!({})));
                    }
                    self.event(&value)?;
                }
                Message::Ping(_) | Message::Pong(_) => {}
                Message::Close(_) => return Err(failure("Chromium closed its page")),
                _ => return Err(failure("Unexpected Chromium protocol frame")),
            }
        }
    }
    /// Fetch a single CDP response body without marking the browser unhealthy on
    /// benign protocol errors (e.g. a body already evicted from Chromium's buffer).
    fn try_response_body(&mut self, request_id: &str) -> Result<Option<String>> {
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| failure("Browser operation timed out"))?;
        self.socket.get_mut().set_write_timeout(Some(remaining))?;
        let id = self.send("Network.getResponseBody", json!({"requestId": request_id}))?;
        loop {
            let remaining = self
                .deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| failure("Browser operation timed out"))?;
            self.socket.get_mut().set_read_timeout(Some(remaining))?;
            let message = self
                .socket
                .read()
                .map_err(|_| failure("Browser operation timed out or connection closed"))?;
            match message {
                Message::Text(text) => {
                    let value = decode(&text)?;
                    if value["id"].as_u64() == Some(id) {
                        if value.get("error").is_some() {
                            return Ok(None);
                        }
                        let Some(body) = value.pointer("/result/body").and_then(Value::as_str)
                        else {
                            return Ok(None);
                        };
                        if value
                            .pointer("/result/base64Encoded")
                            .and_then(Value::as_bool)
                            == Some(true)
                        {
                            if body.len() > MAX_X_VIDEO_BODY_BYTES * 4 / 3 + 4 {
                                return Ok(None);
                            }
                            let Ok(decoded) =
                                base64::engine::general_purpose::STANDARD.decode(body)
                            else {
                                return Ok(None);
                            };
                            if decoded.len() > MAX_X_VIDEO_BODY_BYTES {
                                return Ok(None);
                            }
                            return Ok(String::from_utf8(decoded).ok());
                        }
                        if body.len() > MAX_X_VIDEO_BODY_BYTES {
                            return Ok(None);
                        }
                        return Ok(Some(body.to_owned()));
                    }
                    self.event(&value)?;
                }
                Message::Ping(_) | Message::Pong(_) => {}
                Message::Close(_) => return Err(failure("Chromium closed its page")),
                _ => return Err(failure("Unexpected Chromium protocol frame")),
            }
        }
    }

    /// Extract verified X video `(poster, mp4)` pairs from same-origin X GraphQL
    /// responses already received during this page load.
    pub fn take_x_video_script(&mut self) -> Option<String> {
        let mut ids: Vec<String> = std::mem::take(&mut self.x_video_finished);
        ids.extend(self.x_video_pending.drain());
        if ids.is_empty() {
            return None;
        }
        let saved_deadline = self.deadline;
        self.deadline = saved_deadline.min(Instant::now() + Duration::from_secs(3));
        let mut pairs = Vec::new();
        for request_id in ids {
            match self.try_response_body(&request_id) {
                Ok(Some(body)) => {
                    if body.contains("video/mp4") && body.contains("media_url_https") {
                        pairs.extend(crate::formats::extract_x_videos_from_json(&body));
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    self.healthy = false;
                    break;
                }
            }
        }
        self.deadline = saved_deadline;
        crate::formats::encode_x_video_script(&pairs)
    }

    pub fn evaluate(&mut self, expression: &str) -> Result<Value> {
        let timeout = self
            .deadline
            .saturating_duration_since(Instant::now())
            .as_millis()
            .max(1);
        let result = self.call("Runtime.evaluate", json!({"expression":expression,"returnByValue":true,"awaitPromise":true,"timeout":timeout.min(u64::MAX as u128) as u64}))?;
        if result.get("exceptionDetails").is_some() {
            self.healthy = false;
            return Err(failure("Browser page evaluation failed"));
        }
        Ok(result
            .pointer("/result/value")
            .cloned()
            .unwrap_or(Value::Null))
    }
    #[cfg(test)]
    pub(super) fn test_context(&self) -> Option<&str> {
        self.context.as_deref()
    }

    #[cfg(test)]
    pub(super) fn test_process(&self) -> Option<(u32, std::path::PathBuf)> {
        self._process
            .as_ref()
            .map(|process| (process.child.id(), process._profile.path().to_owned()))
    }

    /// How long no request that can still change the DOM has been in flight
    /// (zero while one is).
    pub fn dom_requests_quiet_for(&self) -> Duration {
        if self.dom_requests.is_empty() {
            self.dom_quiet_since.elapsed()
        } else {
            Duration::ZERO
        }
    }

    pub fn idle(&self) -> bool {
        self.in_flight.is_empty()
            && self.last_network_change.elapsed() >= Duration::from_millis(500)
    }
    /// Waits here while handling protocol events. A promise awaited in the
    /// page would fail when the page navigates during the wait, which is what
    /// an interstitial's own reload does.
    pub fn pause(&mut self, duration: Duration) -> Result<()> {
        let result = self.pause_inner(Instant::now() + duration);
        if result.is_err() {
            self.healthy = false;
        }
        result
    }
    fn pause_inner(&mut self, until: Instant) -> Result<()> {
        loop {
            let now = Instant::now();
            if now >= until {
                return Ok(());
            }
            if now >= self.deadline {
                return Err(failure("Browser operation timed out"));
            }
            self.socket
                .get_mut()
                .set_read_timeout(Some(until.min(self.deadline) - now))?;
            match self.socket.read() {
                Ok(Message::Text(text)) => {
                    let value = decode(&text)?;
                    self.event(&value)?;
                }
                Ok(Message::Ping(_) | Message::Pong(_)) => {}
                Ok(Message::Close(_)) => return Err(failure("Chromium closed its page")),
                Ok(_) => return Err(failure("Unexpected Chromium protocol frame")),
                Err(tungstenite::Error::Io(error))
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(_) => {
                    return Err(failure("Browser operation timed out or connection closed"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn an_early_exit_as_root_names_the_sandbox() {
        assert_eq!(early_exit(true), super::super::ROOT_SANDBOX_REFUSED);
        assert!(early_exit(true).contains("as root"));
        assert_eq!(
            early_exit(false),
            "Chromium exited before its debugging endpoint became ready"
        );
    }

    fn mock(
        limit: usize,
        handler: impl FnOnce(WebSocket<TcpStream>) + Send + 'static,
    ) -> (Browser, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            handler(tungstenite::accept(stream).unwrap());
        });
        let stream = TcpStream::connect(address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let config = tungstenite::protocol::WebSocketConfig::default()
            .max_message_size(Some(limit))
            .max_frame_size(Some(limit));
        let (socket, _) = tungstenite::client::client_with_config(
            format!("ws://{address}/mock"),
            stream,
            Some(config),
        )
        .unwrap();
        (
            Browser {
                context: None,
                target: None,
                attached: false,
                reused_tab: false,
                healthy: true,
                socket,
                _process: None,
                session: "test-session".into(),
                next_id: 1,
                deadline: Instant::now() + Duration::from_secs(3),
                auth: super::super::auth::State::new(None),
                origin_headers: serde_json::Map::new(),
                origin: String::new(),
                restrict_public: crate::public_net::Level::Open,
                host_public: std::collections::HashMap::new(),
                blocked: vec![regex::Regex::new(r"^https://example\.test/ads/").unwrap()],
                in_flight: HashSet::new(),
                last_network_change: Instant::now(),
                dom_requests: HashSet::new(),
                dom_quiet_since: Instant::now(),
                main_frame: Some("main".into()),
                status: None,
                navigation_failed: false,
                navigation_refused: false,
                navigation_download_refused: false,
                proxy_refused: None,
                navigation_id: None,
                navigation_reply: None,
                document_response_seen: false,
                paused_document: None,
                x_video_pending: HashSet::new(),
                x_video_finished: Vec::new(),
            },
            worker,
        )
    }
    fn receive(socket: &mut WebSocket<TcpStream>) -> Value {
        let message = socket.read().unwrap().into_text().unwrap();
        serde_json::from_str(&message).unwrap()
    }
    fn send(socket: &mut WebSocket<TcpStream>, value: Value) {
        socket
            .send(Message::Text(value.to_string().into()))
            .unwrap();
    }

    #[test]
    fn unpaired_surrogate_escapes_are_read_as_replacement_characters() {
        assert!(serde_json::from_str::<Value>(r#""\ud83d""#).is_err());
        for (message, text) in [
            (r#"{"v":"a\ud83db"}"#, "a\u{fffd}b"),
            (r#"{"v":"a\ude00"}"#, "a\u{fffd}"),
            (r#"{"v":"\ud83d😀"}"#, "\u{fffd}\u{1f600}"),
            (r#"{"v":"\ud83dA"}"#, "\u{fffd}A"),
            (r#"{"v":"\\ud83d é"}"#, "\\ud83d \u{e9}"),
            (r#"{"v":"\"\ud83d"}"#, "\"\u{fffd}"),
        ] {
            assert_eq!(decode(message).unwrap()["v"], text, "{message}");
        }
        assert!(decode(r#"{"v":"\ud83d"#).is_err());
    }

    #[test]
    fn a_reply_with_an_unpaired_surrogate_is_read() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            let command = receive(&mut socket);
            let id = command["id"].as_u64().unwrap();
            socket
                .send(Message::Text(
                    r#"{"method":"Runtime.consoleAPICalled","params":{"args":[{"value":"\udc00"}]}}"#.into(),
                ))
                .unwrap();
            socket
                .send(Message::Text(
                    format!(
                        r#"{{"id":{id},"result":{{"result":{{"value":"<p>preview \ud83d</p>"}}}}}}"#
                    )
                    .into(),
                ))
                .unwrap();
        });
        assert_eq!(
            browser
                .evaluate("document.documentElement.outerHTML")
                .unwrap(),
            json!("<p>preview \u{fffd}</p>")
        );
        worker.join().unwrap();
    }

    #[test]
    fn paused_requests_are_filtered_while_waiting_for_the_matching_reply() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            for (url, expected) in [
                ("https://example.test/content", "Fetch.continueRequest"),
                ("https://example.test/ads/banner", "Fetch.failRequest"),
                ("file:///private/secret", "Fetch.failRequest"),
            ] {
                let command = receive(&mut socket);
                send(
                    &mut socket,
                    json!({"sessionId":"test-session","method":"Fetch.requestPaused","params":{"requestId":"request-1","request":{"url":url}}}),
                );
                let action = receive(&mut socket);
                assert_eq!(action["method"], expected);
                assert_eq!(action["params"]["requestId"], "request-1");
                send(&mut socket, json!({"id":action["id"],"result":{}}));
                send(
                    &mut socket,
                    json!({"id":command["id"],"result":{"complete":true}}),
                );
            }
        });
        for _ in 0..3 {
            assert_eq!(
                browser.call("Runtime.evaluate", json!({})).unwrap(),
                json!({"complete":true})
            );
        }
        worker.join().unwrap();
    }

    #[test]
    fn authentication_events_preserve_matching_replies_and_ignore_other_sessions() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            let command = receive(&mut socket);
            let event = |session: &str| json!({"sessionId":session,"method":"Fetch.authRequired","params":{"requestId":"auth-1","request":{"url":"https://example.test/page"},"authChallenge":{"source":"Server","origin":"https://example.test","scheme":"basic","realm":"fixture"}}});
            send(&mut socket, event("other-session"));
            send(&mut socket, event("test-session"));
            let action = receive(&mut socket);
            assert_eq!(action["method"], "Fetch.continueWithAuth");
            assert_eq!(
                action["params"]["authChallengeResponse"],
                json!({"response":"ProvideCredentials","username":"u","password":"p"})
            );
            send(&mut socket, json!({"id":action["id"],"result":{}}));
            send(&mut socket, event("test-session"));
            let cancel = receive(&mut socket);
            assert_eq!(
                cancel["params"]["authChallengeResponse"],
                json!({"response":"CancelAuth"})
            );
            send(&mut socket, json!({"id":cancel["id"],"result":{}}));
            send(
                &mut socket,
                json!({"id":command["id"],"result":{"complete":true}}),
            );
        });
        browser.auth = super::super::auth::State::new(
            super::super::auth::parse(
                Some(&json!({"username":"u","password":"p"})),
                &Url::parse("https://example.test/").unwrap(),
            )
            .unwrap(),
        );
        assert_eq!(
            browser.call("Page.navigate", json!({})).unwrap(),
            json!({"complete":true})
        );
        worker.join().unwrap();
    }

    #[test]
    fn unrelated_sessions_and_iframe_status_do_not_change_main_navigation() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            let command = receive(&mut socket);
            for (session, frame, status) in [
                ("other", "main", 503),
                ("test-session", "iframe", 404),
                ("test-session", "main", 201),
            ] {
                send(
                    &mut socket,
                    json!({"sessionId":session,"method":"Network.responseReceived","params":{"type":"Document","frameId":frame,"response":{"status":status}}}),
                );
            }
            send(
                &mut socket,
                json!({"sessionId":"test-session","method":"Network.requestWillBeSent","params":{"requestId":"pending"}}),
            );
            send(&mut socket, json!({"id":command["id"],"result":{}}));
        });
        browser.call("Page.getFrameTree", json!({})).unwrap();
        assert_eq!(browser.status, Some(201));
        assert!(!browser.idle());
        worker.join().unwrap();
    }

    #[test]
    fn a_pause_survives_the_page_navigating_and_records_its_new_status() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            // The interstitial's reload lands during the wait.
            send(
                &mut socket,
                json!({"sessionId":"test-session","method":"Network.responseReceived","params":{"type":"Document","frameId":"main","response":{"status":200}}}),
            );
            loop {
                let command = receive(&mut socket);
                if command["method"] == "Browser.close" {
                    break;
                }
                // What Chromium answers a promise the navigation interrupted.
                send(
                    &mut socket,
                    json!({"id":command["id"],"error":{"code":-32000,"message":"Execution context was destroyed."}}),
                );
            }
        });
        browser.status = Some(503);
        browser.pause(Duration::from_millis(150)).unwrap();
        assert_eq!(browser.status, Some(200));
        assert!(browser.healthy);
        // Past the operation deadline a pause still fails.
        browser.deadline = Instant::now() + Duration::from_millis(20);
        assert!(browser.pause(Duration::from_millis(200)).is_err());
        drop(browser);
        worker.join().unwrap();
    }

    #[test]
    fn ready_state_can_be_read_once_more_after_a_reload() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            let read = receive(&mut socket);
            assert_eq!(read["params"]["expression"], "document.readyState");
            send(
                &mut socket,
                json!({"id":read["id"],"error":{"code":-32000,"message":"Inspected target navigated or closed"}}),
            );
            send(
                &mut socket,
                json!({"sessionId":"test-session","method":"Network.responseReceived","params":{"type":"Document","frameId":"main","response":{"status":200}}}),
            );
            let again = receive(&mut socket);
            assert_ne!(again["id"], read["id"]);
            assert_eq!(again["params"], read["params"]);
            send(
                &mut socket,
                json!({"id":again["id"],"result":{"result":{"value":"complete"}}}),
            );
        });
        browser.status = Some(503);
        let deadline = browser.deadline;
        assert_eq!(browser.evaluate("document.readyState").unwrap(), "complete");
        assert_eq!(browser.deadline, deadline);
        assert_eq!(browser.status, Some(200));
        assert!(browser.healthy);
        worker.join().unwrap();
    }

    #[test]
    fn readiness_retry_is_bounded_and_does_not_replay_scripts() {
        for (expression, message, count) in [
            ("document.readyState", "Execution context was destroyed.", 2),
            ("document.readyState", "Other failure", 1),
            (
                "document.title = 'changed'",
                "Inspected target navigated or closed",
                1,
            ),
        ] {
            let (mut browser, worker) = mock(4096, move |mut socket| {
                for _ in 0..count {
                    let read = receive(&mut socket);
                    assert_eq!(read["params"]["expression"], expression);
                    send(
                        &mut socket,
                        json!({"id":read["id"],"error":{"code":-32000,"message":message}}),
                    );
                }
                assert_eq!(receive(&mut socket)["method"], "Browser.close");
            });
            let error = browser.evaluate(expression).unwrap_err();
            assert_eq!(
                error.to_string(),
                "Chromium protocol rejected Runtime.evaluate"
            );
            assert!(!browser.healthy);
            drop(browser);
            worker.join().unwrap();
        }
    }

    #[test]
    fn protocol_errors_do_not_echo_page_or_credential_payloads() {
        let (mut browser, worker) = mock(4096, |mut socket| {
            let command = receive(&mut socket);
            send(
                &mut socket,
                json!({"id":command["id"],"error":{"message":"private-token and cookie-secret","code":-1}}),
            );
        });
        let error = browser
            .call("Network.setCookies", json!({}))
            .unwrap_err()
            .to_string();
        assert_eq!(error, "Chromium protocol rejected Network.setCookies");
        worker.join().unwrap();
    }

    #[test]
    fn oversized_protocol_messages_fail_instead_of_returning_partial_content() {
        let (mut browser, worker) = mock(256, |mut socket| {
            let command = receive(&mut socket);
            send(
                &mut socket,
                json!({"id":command["id"],"result":{"html":"x".repeat(1024)}}),
            );
        });
        assert!(browser.call("Runtime.evaluate", json!({})).is_err());
        worker.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn browser_profile_is_private_and_removed_when_ownership_ends() {
        use std::os::unix::fs::PermissionsExt;
        let profile = private_profile().unwrap();
        let path = profile.path().to_owned();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o700
        );
        std::fs::write(path.join("cookie-state"), b"isolated test state").unwrap();
        drop(profile);
        assert!(!path.exists());
    }

    #[test]
    fn x_graphql_video_responses_are_captured_and_evicted_bodies_keep_browser_healthy() {
        use base64::Engine;
        let graphql_payload = json!({
            "data": {"tweetResult": {"result": {"legacy": {"extended_entities": {"media": [{
                "media_url_https": "https://pbs.twimg.com/amplify_video_thumb/99/img/clip.jpg",
                "video_info": {"variants": [
                    {"bitrate": 256000, "content_type": "video/mp4", "url": "https://video.twimg.com/amplify_video/99/vid/lo.mp4?tag=29"},
                    {"bitrate": 2176000, "content_type": "video/mp4", "url": "https://video.twimg.com/amplify_video/99/vid/hi.mp4?tag=29"}
                ]}
            }]}}}}}
        })
        .to_string();
        let encoded_payload = base64::engine::general_purpose::STANDARD.encode(&graphql_payload);
        let (mut browser, worker) = mock(65536, move |mut socket| {
            // 1. Trigger a dummy call that emits X GraphQL + non-X network events.
            let ping = receive(&mut socket);
            // Non-X host should be ignored.
            send(
                &mut socket,
                json!({
                    "sessionId": "test-session",
                    "method": "Network.responseReceived",
                    "params": {
                        "requestId": "req-other",
                        "type": "XHR",
                        "response": {"url": "https://evil.example/graphql/TweetDetail", "status": 200, "mimeType": "application/json"}
                    }
                }),
            );
            // Evicted X GraphQL request (will answer with protocol error).
            send(
                &mut socket,
                json!({
                    "sessionId": "test-session",
                    "method": "Network.responseReceived",
                    "params": {
                        "requestId": "req-evicted",
                        "type": "Fetch",
                        "response": {"url": "https://x.com/i/api/graphql/abc/TweetDetail", "status": 200, "mimeType": "application/json; charset=utf-8"}
                    }
                }),
            );
            send(
                &mut socket,
                json!({"sessionId": "test-session", "method": "Network.loadingFinished", "params": {"requestId": "req-evicted"}}),
            );
            // Valid X GraphQL request returning base64-encoded JSON body.
            send(
                &mut socket,
                json!({
                    "sessionId": "test-session",
                    "method": "Network.responseReceived",
                    "params": {
                        "requestId": "req-good",
                        "type": "XHR",
                        "response": {"url": "https://api.x.com/graphql/xyz/TweetResultByRestId", "status": 200, "mimeType": "application/json"}
                    }
                }),
            );
            send(
                &mut socket,
                json!({"sessionId": "test-session", "method": "Network.loadingFinished", "params": {"requestId": "req-good"}}),
            );
            send(&mut socket, json!({"id": ping["id"], "result": {}}));

            // 2. Answer Network.getResponseBody for req-evicted (benign error) and req-good.
            let body1 = receive(&mut socket);
            assert_eq!(body1["method"], "Network.getResponseBody");
            assert_eq!(body1["params"]["requestId"], "req-evicted");
            send(
                &mut socket,
                json!({"id": body1["id"], "error": {"code": -32000, "message": "No resource with given identifier found"}}),
            );

            let body2 = receive(&mut socket);
            assert_eq!(body2["method"], "Network.getResponseBody");
            assert_eq!(body2["params"]["requestId"], "req-good");
            send(
                &mut socket,
                json!({"id": body2["id"], "result": {"body": encoded_payload, "base64Encoded": true}}),
            );
            assert_eq!(receive(&mut socket)["method"], "Browser.close");
        });

        browser.call("Runtime.evaluate", json!({})).unwrap();
        let script = browser
            .take_x_video_script()
            .expect("expected video script from X GraphQL response");
        assert!(
            browser.healthy,
            "evicted response body must not poison pooled browser"
        );
        assert!(
            script.contains("https://video.twimg.com/amplify_video/99/vid/hi.mp4?tag=29"),
            "{script}"
        );
        assert!(
            !script.contains("lo.mp4"),
            "should retain highest bitrate only: {script}"
        );
        drop(browser);
        worker.join().unwrap();
    }
}
