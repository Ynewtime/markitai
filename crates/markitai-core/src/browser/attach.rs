//! Attach to a running Chromium-family browser via its native `DevToolsActivePort`
//! file (Chrome 144+ `chrome://inspect/#remote-debugging`, or any Chromium launched
//! with remote debugging on loopback).
//!
//! Security & privacy invariants:
//! - Loopback only (`127.0.0.1`).
//! - Never reads, exports, logs, or persists browser cookies or credentials.
//! - On Unix, only trusts `DevToolsActivePort` files that are regular files owned
//!   by the current effective UID.
//! - Never sends `Browser.close`; reused user tabs are only detached (never closed
//!   or mutated), and newly opened background tabs are closed individually.

use super::{
    BrowserPage, BrowserResponse, MAX_HTML, ShotView, Shots, VIEW_TIMEOUT, capture, cdp,
    final_http_url, interstitial, navigation_failure, options, shown_text, wait_until_settled,
};
use crate::{Error, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashSet;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};
use url::Url;

const MAX_ACTIVE_PORT_BYTES: usize = 4096;
const PROBE_TIMEOUT: Duration = Duration::from_millis(150);

struct CachedAttach {
    port: u16,
    ws_path: String,
    browser: cdp::Browser,
}

/// Serialize live-browser attach operations and hold the authorized browser-level
/// CDP WebSocket across tasks so Chrome 144+'s "Allow remote debugging?" dialog
/// only prompts once per process instead of on every new conversion task.
static ATTACH_STATE: LazyLock<Mutex<Option<CachedAttach>>> = LazyLock::new(|| Mutex::new(None));

/// Configured live-browser attach policy (`fetch.playwright.attach`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttachMode {
    Off,
    Fallback,
    Always,
}

impl AttachMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fallback => "fallback",
            Self::Always => "always",
        }
    }
}

pub(crate) fn attach_mode(cfg: &Value) -> AttachMode {
    match cfg
        .pointer("/fetch/playwright/attach")
        .and_then(Value::as_str)
    {
        Some("fallback") => AttachMode::Fallback,
        Some("always") => AttachMode::Always,
        _ => AttachMode::Off,
    }
}

/// Publicly safe summary of a running local Chromium browser that has remote
/// debugging enabled (intentionally omits the WebSocket path token).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DetectedLiveBrowser {
    pub name: String,
    pub port: u16,
    pub user_data_dir: PathBuf,
}

/// Internal endpoint for connecting to a running local Chromium browser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LiveBrowserEndpoint {
    pub name: String,
    pub port: u16,
    pub ws_path: String,
    pub user_data_dir: PathBuf,
}

/// Result of reading a browser's `DevToolsActivePort` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ActivePortRead {
    Ready(u16, String),
    AbsentOrInvalid,
    PermissionDenied,
}

/// Live browser attach discovery result, distinguishing OS permission blocks
/// (such as macOS App Data / Full Disk Access TCC denial) from absent files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LiveBrowserInventory {
    pub live_browsers: Vec<LiveBrowserEndpoint>,
    pub permission_blocked: Vec<String>,
    pub debugging_port_open: bool,
}

/// Read and validate a `DevToolsActivePort` file, preserving `ErrorKind::PermissionDenied`
/// so callers can distinguish OS/filesystem permission blocks from missing files.
///
/// On Unix, opens with `O_NOFOLLOW | O_NONBLOCK` and validates regular-file type and UID
/// on the opened file descriptor. On Windows, rejects symlinks/non-files via
/// `symlink_metadata` before opening and re-checks regular-file metadata on the opened handle.
pub(crate) fn read_active_port_file(path: &Path) -> ActivePortRead {
    let mut open = std::fs::OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        match std::fs::symlink_metadata(path) {
            Ok(pre) if pre.file_type().is_file() => {}
            Ok(_) => return ActivePortRead::AbsentOrInvalid,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                return ActivePortRead::PermissionDenied;
            }
            Err(_) => return ActivePortRead::AbsentOrInvalid,
        }
    }
    let file = match open.open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
            return ActivePortRead::PermissionDenied;
        }
        Err(_) => return ActivePortRead::AbsentOrInvalid,
    };
    let meta = match file.metadata() {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
            return ActivePortRead::PermissionDenied;
        }
        Err(_) => return ActivePortRead::AbsentOrInvalid,
    };
    if !meta.file_type().is_file() || meta.len() as usize >= MAX_ACTIVE_PORT_BYTES {
        return ActivePortRead::AbsentOrInvalid;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions and cannot fail.
        let current_uid = unsafe { libc::geteuid() };
        if meta.uid() != current_uid {
            return ActivePortRead::AbsentOrInvalid;
        }
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_ACTIVE_PORT_BYTES));
    if let Err(err) = file
        .take(MAX_ACTIVE_PORT_BYTES as u64)
        .read_to_end(&mut bytes)
    {
        return if err.kind() == std::io::ErrorKind::PermissionDenied {
            ActivePortRead::PermissionDenied
        } else {
            ActivePortRead::AbsentOrInvalid
        };
    }
    if bytes.len() >= MAX_ACTIVE_PORT_BYTES {
        return ActivePortRead::AbsentOrInvalid;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return ActivePortRead::AbsentOrInvalid;
    };
    let mut lines = text.lines();
    let Some(port) = lines
        .next()
        .and_then(|line| line.trim().parse::<u16>().ok())
    else {
        return ActivePortRead::AbsentOrInvalid;
    };
    if port == 0 {
        return ActivePortRead::AbsentOrInvalid;
    }
    let Some(ws_path) = lines.next().map(str::trim) else {
        return ActivePortRead::AbsentOrInvalid;
    };
    if !ws_path.starts_with("/devtools/browser/")
        || ws_path.len() > 256
        || ws_path
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control() || matches!(ch, '?' | '#'))
    {
        return ActivePortRead::AbsentOrInvalid;
    }
    ActivePortRead::Ready(port, ws_path.to_owned())
}

/// Parse and validate a `DevToolsActivePort` file without TOCTOU symlink races.
#[cfg(test)]
pub(crate) fn parse_active_port_file(path: &Path) -> Option<(u16, String)> {
    match read_active_port_file(path) {
        ActivePortRead::Ready(port, ws_path) => Some((port, ws_path)),
        ActivePortRead::AbsentOrInvalid | ActivePortRead::PermissionDenied => None,
    }
}

fn port_reachable(port: u16) -> bool {
    TcpStream::connect_timeout(
        &SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
        PROBE_TIMEOUT,
    )
    .is_ok()
}

fn candidate_user_data_dirs() -> Vec<(String, PathBuf)> {
    if let Some(custom) = std::env::var_os("MARKITAI_BROWSER_USER_DATA_DIR") {
        let path = PathBuf::from(custom);
        if !path.as_os_str().is_empty() {
            return vec![("Custom Browser".into(), path)];
        }
    }
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            let base = home.join("Library/Application Support");
            for (name, rel) in [
                ("Google Chrome", "Google/Chrome"),
                ("Google Chrome Beta", "Google/Chrome Beta"),
                ("Google Chrome Canary", "Google/Chrome Canary"),
                ("Microsoft Edge", "Microsoft Edge"),
                ("Brave Browser", "BraveSoftware/Brave-Browser"),
                ("Arc", "Arc/User Data"),
                ("Chromium", "Chromium"),
            ] {
                dirs.push((name.into(), base.join(rel)));
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            for (name, rel) in [
                ("Google Chrome", r"Google\Chrome\User Data"),
                ("Google Chrome Beta", r"Google\Chrome Beta\User Data"),
                ("Microsoft Edge", r"Microsoft\Edge\User Data"),
                ("Brave Browser", r"BraveSoftware\Brave-Browser\User Data"),
                ("Chromium", r"Chromium\User Data"),
            ] {
                dirs.push((name.into(), local_app_data.join(rel)));
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
        if let Some(base) = base {
            for (name, rel) in [
                ("Google Chrome", "google-chrome"),
                ("Google Chrome Beta", "google-chrome-beta"),
                ("Microsoft Edge", "microsoft-edge"),
                ("Brave Browser", "BraveSoftware/Brave-Browser"),
                ("Chromium", "chromium"),
            ] {
                dirs.push((name.into(), base.join(rel)));
            }
        }
    }
    dirs
}

/// Discover reachable local Chromium browsers and record any browser profile
/// directories that the OS denied permission to inspect (e.g. macOS TCC or
/// filesystem ACL/mode restrictions).
pub(crate) fn inspect_live_browsers() -> LiveBrowserInventory {
    inspect_live_browsers_in(&candidate_user_data_dirs(), port_reachable)
}

fn inspect_live_browsers_in<F>(
    candidates: &[(String, PathBuf)],
    probe_port: F,
) -> LiveBrowserInventory
where
    F: Fn(u16) -> bool,
{
    let mut live_browsers = Vec::new();
    let mut permission_blocked = Vec::new();
    let mut seen = HashSet::new();
    let mut seen_blocked = HashSet::new();
    for (name, dir) in candidates {
        let port_file = dir.join("DevToolsActivePort");
        match read_active_port_file(&port_file) {
            ActivePortRead::Ready(port, ws_path) => {
                if !seen.insert((port, ws_path.clone())) {
                    continue;
                }
                if !probe_port(port) {
                    continue;
                }
                live_browsers.push(LiveBrowserEndpoint {
                    name: name.clone(),
                    port,
                    ws_path,
                    user_data_dir: dir.clone(),
                });
            }
            ActivePortRead::PermissionDenied => {
                if seen_blocked.insert(name.clone()) {
                    permission_blocked.push(name.clone());
                }
            }
            ActivePortRead::AbsentOrInvalid => {}
        }
    }
    let debugging_port_open =
        live_browsers.is_empty() && !permission_blocked.is_empty() && probe_port(9222);
    LiveBrowserInventory {
        live_browsers,
        permission_blocked,
        debugging_port_open,
    }
}

/// Whether an already-open tab's URL matches `target` closely enough to read
/// its DOM directly without issuing a new navigation.
/// Preserves SPA hash routes (`#/...`, `#!...`) and non-root trailing slashes
/// so two distinct views are never confused.
pub(crate) fn urls_match_for_reuse(tab_url: &str, target: &Url) -> bool {
    let Ok(parsed) = Url::parse(tab_url) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") || parsed.scheme() != target.scheme() {
        return false;
    }
    let Some(tab_host) = parsed.host_str() else {
        return false;
    };
    let Some(target_host) = target.host_str() else {
        return false;
    };
    if !tab_host.eq_ignore_ascii_case(target_host) {
        return false;
    }
    if parsed.port_or_known_default() != target.port_or_known_default() {
        return false;
    }
    let tab_path = if parsed.path().is_empty() {
        "/"
    } else {
        parsed.path()
    };
    let target_path = if target.path().is_empty() {
        "/"
    } else {
        target.path()
    };
    if tab_path != target_path || parsed.query() != target.query() {
        return false;
    }
    // Require exact fragment equality so hash-routed apps (`#document=42` vs
    // `#document=43`, `#/a` vs `#/b`) never reuse a tab displaying a different
    // signed-in document.
    parsed.fragment() == target.fragment()
}

/// Non-mutating DOM serializer used when reading an already-open user tab.
/// Maps original->clone elements BEFORE inserting adopted stylesheets or
/// flattening open shadow roots so lockstep indices never drift, then returns
/// `{ html, title, url }` atomically so callers can verify the tab did not navigate.
const READONLY_DOM_JS: &str = r#"(() => {
  const css = (sheet) => {
    try { return Array.from(sheet.cssRules, (r) => r.cssText).join('\n'); }
    catch { return null; }
  };
  const root = document.documentElement;
  if (!root) return { html: '', title: document.title || '', url: location.href };
  const clone = root.cloneNode(true);
  let seen = 0;
  const collectPairs = (origRoot, cloneRoot) => {
    const ow = document.createTreeWalker(origRoot, NodeFilter.SHOW_ELEMENT);
    const cw = document.createTreeWalker(cloneRoot, NodeFilter.SHOW_ELEMENT);
    const shadows = [];
    const styles = [];
    let on = origRoot;
    let cn = cloneRoot;
    while (on && cn) {
      if (++seen > 200000) throw new Error('DOM limit');
      if (on.shadowRoot) shadows.push([on.shadowRoot, cn]);
      if (on.tagName === 'STYLE' && on.sheet) styles.push([on.sheet, cn]);
      on = ow.nextNode();
      cn = cw.nextNode();
    }
    return { shadows, styles };
  };
  const copyShadow = (shadow, target, depth) => {
    if (depth > 8) return;
    const frag = document.createDocumentFragment();
    const nested = [];
    for (const child of Array.from(shadow.childNodes)) {
      const cloned = child.cloneNode(true);
      if (child.nodeType === Node.ELEMENT_NODE) {
        const sub = collectPairs(child, cloned);
        for (const [sh, st] of sub.styles) {
          const text = css(sh);
          if (text !== null && text.length > (st.textContent || '').length) st.textContent = text;
        }
        nested.push(...sub.shadows);
      }
      frag.appendChild(cloned);
    }
    for (const [subShadow, subTarget] of nested) {
      copyShadow(subShadow, subTarget, depth + 1);
    }
    target.appendChild(frag);
  };
  const top = collectPairs(root, clone);
  for (const [sh, st] of top.styles) {
    const text = css(sh);
    if (text !== null && text.length > (st.textContent || '').length) st.textContent = text;
  }
  const cloneHead = clone.querySelector('head') || clone;
  for (const sheet of document.adoptedStyleSheets || []) {
    const text = css(sheet);
    if (text) {
      const style = document.createElement('style');
      style.textContent = text;
      cloneHead.appendChild(style);
    }
  }
  for (const [shadow, target] of top.shadows) {
    copyShadow(shadow, target, 0);
  }
  const html = (document.doctype ? new XMLSerializer().serializeToString(document.doctype) : '') + clone.outerHTML;
  if (html.length > 52428800) throw new Error('DOM size limit');
  return { html, title: document.title || '', url: location.href };
})()"#;

/// Standard DOM serializer (for throwaway background tabs we created).
/// Returns `{ html, title, url }` atomically so callers can verify navigation
/// consistency with captured screenshots and final URL metadata.
const DESTRUCTIVE_DOM_JS: &str = "(() => { const css=(sheet)=>{ try { return Array.from(sheet.cssRules,(rule)=>rule.cssText).join('\\n'); } catch (error) { return null; } }; for (const style of document.querySelectorAll('style')) { if (!style.sheet) continue; const text=css(style.sheet); if (text!==null && text.length>(style.textContent||'').length) style.textContent=text; } for (const sheet of document.adoptedStyleSheets||[]) { const text=css(sheet); if (text) { const style=document.createElement('style'); style.textContent=text; (document.head||document.documentElement).appendChild(style); } } const roots=[document], flattened=new WeakSet(); let seen=0; while(roots.length) { const root=roots.pop(); const walker=document.createTreeWalker(root,NodeFilter.SHOW_ELEMENT); const hosts=[]; let node; while((node=walker.nextNode())) { if(++seen>200000) throw new Error('DOM limit'); if(node.shadowRoot && !flattened.has(node)) { flattened.add(node); hosts.push(node); } } for(const host of hosts) { while(host.shadowRoot.firstChild) host.appendChild(host.shadowRoot.firstChild); roots.push(host); } } const html=(document.doctype?new XMLSerializer().serializeToString(document.doctype):'')+document.documentElement.outerHTML; if(html.length>52428800) throw new Error('DOM size limit'); return {html,title:document.title||'',url:location.href}; })()";

pub(crate) fn no_live_browser_error() -> Error {
    Error::Fetch(
        "No running local browser with remote debugging enabled was found; open chrome://inspect/#remote-debugging in Chrome (or Edge) and enable remote debugging, then retry"
            .into(),
    )
}

fn format_live_browser_permission_message(
    browsers: &[String],
    port_open: bool,
    is_macos: bool,
) -> String {
    let names = browsers.join(", ");
    match (is_macos, port_open) {
        (true, true) => format!(
            "Local browser remote-debugging permission denied: port 9222 is listening locally, but the OS denied reading DevToolsActivePort for {names}; if macOS privacy controls blocked access, grant Full Disk Access to Markitai in System Settings → Privacy & Security (toggle off and back on after updates), then retry"
        ),
        (true, false) => format!(
            "Local browser remote-debugging permission denied: the OS denied inspecting {names} for DevToolsActivePort; enable chrome://inspect/#remote-debugging and, if macOS privacy controls blocked access, grant Full Disk Access to Markitai in System Settings → Privacy & Security, then retry"
        ),
        (false, true) => format!(
            "Local browser remote-debugging permission denied: port 9222 is listening locally, but Markitai lacked filesystem permission to read DevToolsActivePort for {names}; check profile directory permissions and run Markitai under the same user account as the browser, then retry"
        ),
        (false, false) => format!(
            "Local browser remote-debugging permission denied: Markitai lacked filesystem permission to inspect {names} for DevToolsActivePort; enable chrome://inspect/#remote-debugging and check profile directory permissions under the same user account, then retry"
        ),
    }
}

pub(crate) fn live_browser_permission_error(browsers: &[String], port_open: bool) -> Error {
    Error::Fetch(format_live_browser_permission_message(
        browsers,
        port_open,
        cfg!(target_os = "macos"),
    ))
}

pub(crate) fn attach_fallback_permission_note(browsers: &[String], port_open: bool) -> String {
    let names = browsers.join(", ");
    if cfg!(target_os = "macos") {
        if port_open {
            format!(
                "live browser attach fallback is enabled and port 9222 is listening locally, but access to DevToolsActivePort for {names} was denied (if macOS privacy controls blocked access, grant Markitai Full Disk Access in System Settings → Privacy & Security)"
            )
        } else {
            format!(
                "live browser attach fallback is enabled, but access to {names}'s DevToolsActivePort was denied (enable chrome://inspect/#remote-debugging and grant Markitai Full Disk Access in macOS System Settings → Privacy & Security if blocked)"
            )
        }
    } else if port_open {
        format!(
            "live browser attach fallback is enabled and port 9222 is listening locally, but filesystem permission to read DevToolsActivePort for {names} was denied (check profile permissions and user account)"
        )
    } else {
        format!(
            "live browser attach fallback is enabled, but filesystem permission to inspect {names} for DevToolsActivePort was denied (enable chrome://inspect/#remote-debugging and check profile permissions)"
        )
    }
}

/// Fetch `source` through a specific discovered local browser endpoint using the shared attach pool.
pub(crate) fn fetch_attached_with_endpoint(
    endpoint: &LiveBrowserEndpoint,
    source: &str,
    cfg: &Value,
    screenshot: bool,
    compare_screenshots: bool,
) -> Result<BrowserResponse> {
    let shots = if screenshot {
        Shots::Output
    } else if compare_screenshots {
        Shots::Compare
    } else {
        Shots::None
    };
    fetch_attached_endpoint_with_pool(endpoint, source, cfg, shots, true)
}

/// Fetch `source` through an already-running local browser discovered via `DevToolsActivePort`.
pub(crate) fn fetch_attached(
    source: &str,
    cfg: &Value,
    screenshot: bool,
    compare_screenshots: bool,
) -> Result<BrowserResponse> {
    let inventory = inspect_live_browsers();
    let endpoint = inventory.live_browsers.into_iter().next().ok_or_else(|| {
        if !inventory.permission_blocked.is_empty() {
            live_browser_permission_error(
                &inventory.permission_blocked,
                inventory.debugging_port_open,
            )
        } else {
            no_live_browser_error()
        }
    })?;
    fetch_attached_with_endpoint(&endpoint, source, cfg, screenshot, compare_screenshots)
}

#[cfg(test)]
pub(crate) fn fetch_attached_endpoint(
    endpoint: &LiveBrowserEndpoint,
    source: &str,
    cfg: &Value,
    shots: Shots,
) -> Result<BrowserResponse> {
    fetch_attached_endpoint_with_pool(endpoint, source, cfg, shots, false)
}

fn fetch_attached_endpoint_with_pool(
    endpoint: &LiveBrowserEndpoint,
    source: &str,
    cfg: &Value,
    shots: Shots,
    reuse_socket: bool,
) -> Result<BrowserResponse> {
    let url = Url::parse(source).map_err(|_| Error::InvalidInput("Invalid browser URL".into()))?;
    let options = options::Options::from_config(cfg, &url, shots == Shots::Output)?;
    let mut pool = ATTACH_STATE.lock().unwrap_or_else(|e| e.into_inner());

    // Reuse an already-authorized browser-level WebSocket if it still points at
    // the same DevToolsActivePort endpoint; reconnect cleanly if the socket died.
    let cached = if reuse_socket {
        pool.take().filter(|entry| {
            entry.port == endpoint.port
                && entry.ws_path == endpoint.ws_path
                && entry.browser.is_attach_reusable()
        })
    } else {
        None
    };

    let close_orphan = |target_id: &str, opts: &options::Options| -> Result<()> {
        let mut cleanup = cdp::Browser::attach(endpoint.port, &endpoint.ws_path, opts)?;
        cleanup.close_target_id(target_id)
    };

    let begin_fresh = |orphan_target: Option<String>| -> Result<(cdp::Browser, bool)> {
        let mut fresh = cdp::Browser::attach(endpoint.port, &endpoint.ws_path, &options)?;
        if let Some(target_id) = orphan_target {
            fresh.close_target_id(&target_id)?;
        }
        match fresh.begin_attached_page(&url, shots != Shots::None) {
            Ok(reused) => Ok((fresh, reused)),
            Err(error) => {
                if fresh.finish_attached().is_err()
                    && let Some(orphan) = fresh.take_orphan_temp_target()
                {
                    let _ = close_orphan(&orphan, &options);
                }
                Err(error)
            }
        }
    };

    let (mut browser, reused) = if let Some(mut entry) = cached {
        entry.browser.reset_attached(&options);
        match entry
            .browser
            .begin_attached_page(&url, shots != Shots::None)
        {
            Ok(reused) => (entry.browser, reused),
            Err(error)
                if matches!(error, Error::InvalidInput(_))
                    || error.to_string().contains(crate::public_net::PAGE_REFUSED) =>
            {
                // Deterministic URL refusal: keep the healthy authorized CDP
                // session pooled instead of dropping it and re-prompting Chrome.
                *pool = Some(entry);
                return Err(error);
            }
            Err(_) => {
                let orphan_target = if entry.browser.finish_attached().is_ok() {
                    None
                } else {
                    entry.browser.take_orphan_temp_target()
                };
                drop(entry);
                begin_fresh(orphan_target)?
            }
        }
    } else {
        begin_fresh(None)?
    };

    let outcome = (|| -> Result<BrowserResponse> {
        let mut warnings = Vec::new();
        if reused {
            // Wait briefly only if the already-open tab is still loading.
            browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
            loop {
                let state = browser.evaluate("document.readyState")?;
                if browser.navigation_failed {
                    return Err(Error::Fetch("Chromium page crashed".into()));
                }
                if state.as_str().is_some_and(|s| s != "loading") {
                    break;
                }
                browser.pause(Duration::from_millis(25))?;
            }
        } else {
            browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
            let navigation = match browser.navigate(source)? {
                cdp::Navigation::Page(value) => value,
                cdp::Navigation::Pdf(pdf) => return Ok(BrowserResponse::Pdf(pdf)),
            };
            if navigation.get("isDownload").and_then(Value::as_bool) == Some(true) {
                return Err(Error::Fetch(
                    "Browser navigation returned a download".into(),
                ));
            }
            if let Some(reason) = navigation.get("errorText") {
                if browser.navigation_download_refused {
                    return Err(Error::Fetch(
                        "Browser navigation returned a download".into(),
                    ));
                }
                if browser.navigation_refused {
                    return Err(Error::Fetch(crate::public_net::PAGE_REFUSED.into()));
                }
                return Err(Error::Fetch(navigation_failure(reason)));
            }
            browser.main_frame = navigation
                .get("frameId")
                .and_then(Value::as_str)
                .map(str::to_owned);
            loop {
                let state = browser.evaluate("document.readyState")?;
                let ready = match options.wait_for.as_str() {
                    "load" => state.as_str() == Some("complete"),
                    "networkidle" => {
                        state.as_str().is_some_and(|s| s != "loading") && browser.idle()
                    }
                    _ => state.as_str().is_some_and(|s| s != "loading"),
                };
                if browser.navigation_failed {
                    return Err(Error::Fetch("Chromium page crashed".into()));
                }
                if ready {
                    break;
                }
                browser.pause(Duration::from_millis(25))?;
            }
            let mut challenge_interstitial = false;
            if browser
                .status
                .is_some_and(|status| matches!(status, 403 | 429 | 503))
                && interstitial(&mut browser)?
            {
                challenge_interstitial = true;
                let deadline = Instant::now() + Duration::from_millis(options.timeout.min(15_000));
                while Instant::now() < deadline {
                    browser.pause(Duration::from_millis(100))?;
                    if browser.navigation_failed {
                        return Err(Error::Fetch("Chromium page crashed".into()));
                    }
                    if browser.status.is_some_and(|status| status < 400)
                        && browser
                            .evaluate("document.readyState")?
                            .as_str()
                            .is_some_and(|s| s != "loading")
                    {
                        break;
                    }
                }
            }
            if let Some(status) = browser.status.filter(|status| *status >= 400) {
                if challenge_interstitial {
                    return Err(Error::Fetch(format!(
                        "Browser navigation returned HTTP {status} (bot challenge)"
                    )));
                }
                return Err(Error::Fetch(format!(
                    "Browser navigation returned HTTP {status}"
                )));
            }
            browser.deadline =
                Instant::now() + Duration::from_millis(options.timeout + options.extra_wait + 5600);
            let mut selector_found = true;
            if let Some(selector) = &options.selector {
                let deadline = Instant::now() + Duration::from_millis(options.timeout.min(10_000));
                let selector = serde_json::to_string(selector)?;
                let expression = format!(
                    "(() => {{ const e = document.querySelector({selector}); return !!e && !!(e.getClientRects().length) && getComputedStyle(e).visibility !== 'hidden'; }})()"
                );
                loop {
                    if browser.evaluate(&expression)?.as_bool() == Some(true) {
                        break;
                    }
                    if Instant::now() >= deadline {
                        selector_found = false;
                        warnings.push(
                        "Browser wait_for_selector timed out; extracted the available rendered page."
                            .into(),
                    );
                        break;
                    }
                    browser.pause(Duration::from_millis(50))?;
                }
            }
            if selector_found && options.extra_wait > 0 {
                wait_until_settled(&mut browser, Duration::from_millis(options.extra_wait))?;
            }
            if !options.skip_scroll {
                let paint = if shots == Shots::None { 0 } else { 800 };
                browser.evaluate(&format!("(async () => {{ let height = document.body?.scrollHeight || 0; if (height <= window.innerHeight) return true; for (let i=0;i<8;i++) {{ window.scrollTo(0,height); await new Promise(r=>setTimeout(r,600)); const next=document.body?.scrollHeight || 0; if(next===height) break; height=next; }} window.scrollTo(0,0); await new Promise(r=>setTimeout(r,{paint})); return true; }})()"))?;
            }
        }

        let mut final_url = browser
            .evaluate("location.href")?
            .as_str()
            .ok_or_else(|| Error::Fetch("Chromium returned no final URL".into()))?
            .to_owned();
        let parsed_final = final_http_url(&final_url)?;
        browser.check_url_allowed(&parsed_final)?;
        if reused && !urls_match_for_reuse(&final_url, &url) {
            return Err(Error::Fetch(
            "The open browser tab navigated away before extraction completed; retry to load in a background tab"
                .into(),
        ));
        }

        let mut screenshots = Vec::new();
        let mut compare = Vec::new();
        let mut shown = None;
        if shots != Shots::None {
            browser.deadline =
                Instant::now() + VIEW_TIMEOUT.min(Duration::from_millis(options.timeout));
            let text = shown_text(&mut browser).ok();
            let blocks = browser.evaluate(super::PAGE_BLOCKS).ok();
            browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
            match capture(&mut browser, &options, &url, shots == Shots::Compare) {
                Ok(captured) => {
                    let blocks = blocks.and_then(|blocks| {
                        crate::page_capture::sized_blocks(blocks, captured.width, captured.height)
                    });
                    shown = Some((text.unwrap_or_default(), blocks));
                    if shots == Shots::Compare {
                        compare = captured
                            .assets
                            .into_iter()
                            .map(|asset| asset.bytes)
                            .collect();
                    } else {
                        screenshots = captured.assets;
                    }
                }
                Err(_) if shots == Shots::Compare => {}
                Err(error)
                    if crate::config::enabled(cfg, "/screenshot/screenshot_only")
                        && !(crate::config::enabled(cfg, "/llm/enabled")
                            && crate::config::enabled(cfg, "/llm/pure")) =>
                {
                    return Err(error);
                }
                Err(_) => warnings
                    .push("Browser screenshot failed; rendered text remains available.".into()),
            }
        }

        browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
        let page = browser.evaluate(if reused {
            READONLY_DOM_JS
        } else {
            DESTRUCTIVE_DOM_JS
        })?;
        let extracted_url = page
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Fetch("Chromium returned no document URL".into()))?;
        let parsed_extracted = final_http_url(extracted_url)?;
        browser.check_url_allowed(&parsed_extracted)?;
        if reused {
            if !urls_match_for_reuse(extracted_url, &url) {
                return Err(Error::Fetch(
                "The open browser tab navigated away during extraction; retry to load in a background tab"
                    .into(),
            ));
            }
        } else if extracted_url != final_url {
            final_url = extracted_url.to_owned();
            if shots != Shots::None
                && (!screenshots.is_empty() || !compare.is_empty() || shown.is_some())
            {
                screenshots.clear();
                compare.clear();
                shown = None;
                if crate::config::enabled(cfg, "/screenshot/screenshot_only")
                    && !(crate::config::enabled(cfg, "/llm/enabled")
                        && crate::config::enabled(cfg, "/llm/pure"))
                {
                    return Err(Error::Fetch(
                        "Browser page navigated during screenshot capture; retry to capture the destination page"
                            .into(),
                    ));
                }
                warnings.push(
                    "The page navigated during extraction; discarded mismatched screenshot and kept the destination DOM."
                        .into(),
                );
            }
        }
        let html = page
            .get("html")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Fetch("Browser returned no rendered DOM".into()))?
            .to_owned();
        if html.len() > MAX_HTML {
            return Err(Error::Fetch("Browser HTML exceeds 100 MiB".into()));
        }
        let title = page
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let x_video_script = if !reused
            && !html.contains("video/mp4")
            && Url::parse(&final_url)
                .ok()
                .and_then(|parsed| crate::formats::status_address(&parsed))
                .is_some()
        {
            browser.take_x_video_script()
        } else {
            None
        };
        let view = shown.map(|((length, shown_title), blocks)| ShotView {
            quality: crate::page_capture::classify(
                Url::parse(&final_url).ok().as_ref(),
                &html,
                length,
                &shown_title,
            ),
            blocks,
            compare,
        });
        Ok(BrowserResponse::Page(BrowserPage {
            html,
            final_url,
            title,
            screenshots,
            view,
            x_video_script,
            warnings,
        }))
    })();

    // Explicitly close temp tab or detach reused tab with a valid INT32 CDP id
    // and wait for acknowledgement (never Browser.close), then return the
    // already-authorized WebSocket to the pool so Chrome never re-prompts.
    let mut cleanup_ok = browser.finish_attached().is_ok();
    if !cleanup_ok
        && let Some(orphan) = browser.take_orphan_temp_target()
        && close_orphan(&orphan, &options).is_ok()
    {
        cleanup_ok = true;
    }
    if reuse_socket && cleanup_ok && browser.is_attach_reusable() {
        *pool = Some(CachedAttach {
            port: endpoint.port,
            ws_path: endpoint.ws_path.clone(),
            browser,
        });
    }

    match outcome {
        Ok(BrowserResponse::Page(mut page)) => {
            if !cleanup_ok {
                page.warnings.push(
                    "Browser tab cleanup did not confirm completion; the extracted page was kept."
                        .into(),
                );
            }
            Ok(BrowserResponse::Page(page))
        }
        Ok(BrowserResponse::Pdf(mut pdf)) => {
            if !cleanup_ok {
                pdf.warnings.push(
                    "Browser tab cleanup did not confirm completion; the extracted PDF was kept."
                        .into(),
                );
            }
            Ok(BrowserResponse::Pdf(pdf))
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tungstenite::Message;

    #[test]
    fn active_port_file_parser_validates_format_and_rejects_bad_paths() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("DevToolsActivePort");
        std::fs::write(&file, "9222\n/devtools/browser/abc-123\n").unwrap();
        assert_eq!(
            parse_active_port_file(&file),
            Some((9222, "/devtools/browser/abc-123".into()))
        );

        std::fs::write(&file, "0\n/devtools/browser/abc\n").unwrap();
        assert_eq!(parse_active_port_file(&file), None);

        std::fs::write(&file, "9222\n/not-devtools/abc\n").unwrap();
        assert_eq!(parse_active_port_file(&file), None);

        std::fs::write(&file, "9222\n/devtools/browser/abc?x=1\n").unwrap();
        assert_eq!(parse_active_port_file(&file), None);

        #[cfg(unix)]
        {
            let target = dir.path().join("real");
            std::fs::write(&target, "9222\n/devtools/browser/abc\n").unwrap();
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert_eq!(parse_active_port_file(&link), None);
        }
    }

    #[test]
    fn url_matching_reuses_same_page_preserving_spa_routes_and_exact_paths() {
        let target = Url::parse("https://www.bilibili.com/opus/1278577056406306839").unwrap();
        assert!(!urls_match_for_reuse(
            "https://www.bilibili.com/opus/1278577056406306839#reply",
            &target
        ));
        assert!(urls_match_for_reuse(
            "https://WWW.BILIBILI.COM:443/opus/1278577056406306839",
            &target
        ));
        assert!(!urls_match_for_reuse(
            "https://www.bilibili.com/opus/1278577056406306839/",
            &target
        ));
        assert!(!urls_match_for_reuse(
            "https://www.bilibili.com/opus/1278577056406306839?tab=2",
            &target
        ));
        assert!(!urls_match_for_reuse(
            "chrome-error://chromewebdata/",
            &target
        ));

        // Any hash route or key/value fragment must match exactly so signed-in
        // apps never return a different document from an already-open tab.
        let spa_pub = Url::parse("https://app.example/#/public").unwrap();
        assert!(urls_match_for_reuse(
            "https://app.example/#/public",
            &spa_pub
        ));
        assert!(!urls_match_for_reuse(
            "https://app.example/#/private",
            &spa_pub
        ));
        assert!(!urls_match_for_reuse("https://app.example/", &spa_pub));
        let doc_42 = Url::parse("https://example.test/app#document=42").unwrap();
        assert!(urls_match_for_reuse(
            "https://example.test/app#document=42",
            &doc_42
        ));
        assert!(!urls_match_for_reuse(
            "https://example.test/app#document=43",
            &doc_42
        ));
    }

    #[test]
    fn attached_browser_reuses_matching_open_tab_and_never_closes_browser_or_tab() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let closed_browser = Arc::new(AtomicBool::new(false));
        let closed_target = Arc::new(AtomicBool::new(false));
        let created_target = Arc::new(AtomicBool::new(false));
        let detached = Arc::new(AtomicBool::new(false));

        let cb = Arc::clone(&closed_browser);
        let ct = Arc::clone(&closed_target);
        let cr = Arc::clone(&created_target);
        let dt = Arc::clone(&detached);

        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            while let Ok(msg) = ws.read() {
                let Message::Text(text) = msg else { continue };
                let req: Value = serde_json::from_str(&text).unwrap();
                let id = req["id"].as_u64().unwrap();
                assert!(
                    id >= 1 && id <= i32::MAX as u64,
                    "CDP id must fit INT32, got {id}"
                );
                let method = req["method"].as_str().unwrap_or("");
                let result = match method {
                    "Target.getTargets" => serde_json::json!({
                        "targetInfos": [
                            {"targetId": "tab-other", "type": "page", "url": "https://example.com/"},
                            {"targetId": "tab-match", "type": "page", "url": "https://medium.com/@a/story"}
                        ]
                    }),
                    "Target.attachToTarget" => serde_json::json!({"sessionId": "sess-1"}),
                    "Target.createTarget" => {
                        cr.store(true, Ordering::SeqCst);
                        serde_json::json!({"targetId": "tab-new"})
                    }
                    "Target.closeTarget" => {
                        ct.store(true, Ordering::SeqCst);
                        serde_json::json!({"success": true})
                    }
                    "Target.detachFromTarget" => {
                        dt.store(true, Ordering::SeqCst);
                        serde_json::json!({})
                    }
                    "Browser.close" => {
                        cb.store(true, Ordering::SeqCst);
                        serde_json::json!({})
                    }
                    "Runtime.enable" => serde_json::json!({}),
                    "Runtime.evaluate" => {
                        let expr = req["params"]["expression"].as_str().unwrap_or("");
                        if expr == "document.readyState" {
                            serde_json::json!({"result": {"value": "complete"}})
                        } else if expr == "location.href" {
                            serde_json::json!({"result": {"value": "https://medium.com/@a/story"}})
                        } else {
                            serde_json::json!({"result": {"value": {
                                "html": "<!DOCTYPE html><html><body><article><h1>Story</h1><p>Logged in content.</p></article></body></html>",
                                "title": "Story",
                                "url": "https://medium.com/@a/story"
                            }}})
                        }
                    }
                    _ => serde_json::json!({}),
                };
                let _ = ws.send(Message::Text(
                    serde_json::json!({"id": id, "result": result})
                        .to_string()
                        .into(),
                ));
            }
        });

        let endpoint = LiveBrowserEndpoint {
            name: "Mock Chrome".into(),
            port,
            ws_path: "/devtools/browser/test-id".into(),
            user_data_dir: PathBuf::from("/tmp/mock"),
        };
        let cfg = crate::config::defaults();
        let response =
            fetch_attached_endpoint(&endpoint, "https://medium.com/@a/story", &cfg, Shots::None)
                .unwrap();
        let page = response.page();
        assert_eq!(page.title, "Story");
        assert!(page.html.contains("Logged in content."));
        drop(page);
        let _ = handle.join();

        assert!(
            !closed_browser.load(Ordering::SeqCst),
            "must never send Browser.close"
        );
        assert!(
            !created_target.load(Ordering::SeqCst),
            "should reuse matching open tab"
        );
        assert!(
            !closed_target.load(Ordering::SeqCst),
            "must never close user's own tab"
        );
        assert!(
            detached.load(Ordering::SeqCst),
            "should detach from reused tab"
        );
    }

    #[test]
    fn attached_browser_opens_background_tab_and_closes_only_that_tab() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let closed_browser = Arc::new(AtomicBool::new(false));
        let closed_target = Arc::new(AtomicBool::new(false));
        let background_flag = Arc::new(AtomicBool::new(false));

        let cb = Arc::clone(&closed_browser);
        let ct = Arc::clone(&closed_target);
        let bg = Arc::clone(&background_flag);

        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            while let Ok(msg) = ws.read() {
                let Message::Text(text) = msg else { continue };
                let req: Value = serde_json::from_str(&text).unwrap();
                let id = req["id"].as_u64().unwrap();
                assert!(
                    id >= 1 && id <= i32::MAX as u64,
                    "CDP id must fit INT32, got {id}"
                );
                let method = req["method"].as_str().unwrap_or("");
                let result = match method {
                    "Target.getTargets" => serde_json::json!({
                        "targetInfos": [
                            {"targetId": "tab-other", "type": "page", "url": "https://example.com/"}
                        ]
                    }),
                    "Target.createTarget" => {
                        if req["params"]["background"].as_bool() == Some(true)
                            && req["params"].get("browserContextId").is_none()
                        {
                            bg.store(true, Ordering::SeqCst);
                        }
                        serde_json::json!({"targetId": "tab-bg-1"})
                    }
                    "Target.attachToTarget" => serde_json::json!({"sessionId": "sess-bg"}),
                    "Page.getFrameTree" => {
                        serde_json::json!({"frameTree": {"frame": {"id": "frame-1"}}})
                    }
                    "Page.navigate" => {
                        // Send a Document Network.responseReceived before returning reply
                        let _ = ws.send(Message::Text(
                            serde_json::json!({
                                "sessionId": "sess-bg",
                                "method": "Network.responseReceived",
                                "params": {
                                    "type": "Document",
                                    "frameId": "frame-1",
                                    "response": {"status": 200}
                                }
                            })
                            .to_string()
                            .into(),
                        ));
                        serde_json::json!({"frameId": "frame-1"})
                    }
                    "Target.closeTarget" => {
                        if req["params"]["targetId"].as_str() == Some("tab-bg-1") {
                            ct.store(true, Ordering::SeqCst);
                        }
                        serde_json::json!({"success": true})
                    }
                    "Browser.close" => {
                        cb.store(true, Ordering::SeqCst);
                        serde_json::json!({})
                    }
                    "Runtime.evaluate" => {
                        let expr = req["params"]["expression"].as_str().unwrap_or("");
                        if expr == "document.readyState" {
                            serde_json::json!({"result": {"value": "complete"}})
                        } else if expr == "location.href" {
                            serde_json::json!({"result": {"value": "https://www.bilibili.com/opus/123"}})
                        } else if expr.contains("markitai.domQuiet") {
                            serde_json::json!({"result": {"value": 1000.0}})
                        } else if expr.contains("scrollTo") {
                            serde_json::json!({"result": {"value": true}})
                        } else {
                            serde_json::json!({"result": {"value": {
                                "html": "<!DOCTYPE html><html><body><div class=\"opus-module-content\"><p>Opus body</p></div></body></html>",
                                "title": "Opus",
                                "url": "https://www.bilibili.com/opus/123"
                            }}})
                        }
                    }
                    _ => serde_json::json!({}),
                };
                let _ = ws.send(Message::Text(
                    serde_json::json!({"id": id, "result": result})
                        .to_string()
                        .into(),
                ));
            }
        });

        let endpoint = LiveBrowserEndpoint {
            name: "Mock Chrome".into(),
            port,
            ws_path: "/devtools/browser/test-bg".into(),
            user_data_dir: PathBuf::from("/tmp/mock"),
        };
        let mut cfg = crate::config::defaults();
        cfg["fetch"]["playwright"]["extra_wait_ms"] = serde_json::json!(0);
        let response = fetch_attached_endpoint(
            &endpoint,
            "https://www.bilibili.com/opus/123",
            &cfg,
            Shots::None,
        )
        .unwrap();
        let page = response.page();
        assert_eq!(page.title, "Opus");
        assert!(page.html.contains("Opus body"));
        drop(page);
        let _ = handle.join();

        assert!(
            !closed_browser.load(Ordering::SeqCst),
            "must never send Browser.close"
        );
        assert!(
            background_flag.load(Ordering::SeqCst),
            "should open background tab in default context"
        );
        assert!(
            closed_target.load(Ordering::SeqCst),
            "should close the temporary tab"
        );
    }

    #[test]
    fn attached_browser_reuses_websocket_across_requests_without_reconnecting() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let accepts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let detaches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ac = Arc::clone(&accepts);
        let dt = Arc::clone(&detaches);

        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            ac.fetch_add(1, Ordering::SeqCst);
            let mut ws = tungstenite::accept(stream).unwrap();
            while let Ok(msg) = ws.read() {
                let Message::Text(text) = msg else { continue };
                let req: Value = serde_json::from_str(&text).unwrap();
                let id = req["id"].as_u64().unwrap();
                let method = req["method"].as_str().unwrap_or("");
                let result = match method {
                    "Target.getTargets" => serde_json::json!({
                        "targetInfos": [
                            {"targetId": "tab-match", "type": "page", "url": "https://medium.com/@a/story"}
                        ]
                    }),
                    "Target.attachToTarget" => serde_json::json!({"sessionId": "sess-reuse"}),
                    "Target.detachFromTarget" => {
                        dt.fetch_add(1, Ordering::SeqCst);
                        serde_json::json!({})
                    }
                    "Runtime.enable" => serde_json::json!({}),
                    "Runtime.evaluate" => {
                        let expr = req["params"]["expression"].as_str().unwrap_or("");
                        if expr == "document.readyState" {
                            serde_json::json!({"result": {"value": "complete"}})
                        } else if expr == "location.href" {
                            serde_json::json!({"result": {"value": "https://medium.com/@a/story"}})
                        } else {
                            serde_json::json!({"result": {"value": {
                                "html": "<!DOCTYPE html><html><body><article><h1>Story</h1><p>Body.</p></article></body></html>",
                                "title": "Story",
                                "url": "https://medium.com/@a/story"
                            }}})
                        }
                    }
                    _ => serde_json::json!({}),
                };
                let _ = ws.send(Message::Text(
                    serde_json::json!({"id": id, "result": result})
                        .to_string()
                        .into(),
                ));
            }
        });

        let endpoint = LiveBrowserEndpoint {
            name: "Mock Chrome".into(),
            port,
            ws_path: "/devtools/browser/test-pool".into(),
            user_data_dir: PathBuf::from("/tmp/mock"),
        };
        let cfg = crate::config::defaults();
        for _ in 0..2 {
            let response = fetch_attached_endpoint_with_pool(
                &endpoint,
                "https://medium.com/@a/story",
                &cfg,
                Shots::None,
                true,
            )
            .unwrap();
            assert_eq!(response.page().title, "Story");
        }
        // Release the pooled socket so the mock thread exits cleanly.
        *ATTACH_STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = handle.join();

        assert_eq!(
            accepts.load(Ordering::SeqCst),
            1,
            "two consecutive attached fetches must reuse a single authorized WebSocket"
        );
        assert_eq!(detaches.load(Ordering::SeqCst), 2);
    }

    #[cfg(unix)]
    #[test]
    fn active_port_file_parser_rejects_fifo_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("DevToolsActivePort");
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: valid NUL-terminated path and mode bits.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert_eq!(parse_active_port_file(&fifo), None);
    }

    #[test]
    fn temp_tab_updates_final_url_when_page_navigates_before_dom_extraction() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            while let Ok(msg) = ws.read() {
                let Message::Text(text) = msg else { continue };
                let req: Value = serde_json::from_str(&text).unwrap();
                let id = req["id"].as_u64().unwrap();
                let method = req["method"].as_str().unwrap_or("");
                let result = match method {
                    "Target.getTargets" => serde_json::json!({"targetInfos": []}),
                    "Target.createTarget" => serde_json::json!({"targetId": "tab-nav-1"}),
                    "Target.attachToTarget" => serde_json::json!({"sessionId": "sess-nav"}),
                    "Page.getFrameTree" => {
                        serde_json::json!({"frameTree": {"frame": {"id": "frame-1"}}})
                    }
                    "Page.navigate" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({
                                "sessionId": "sess-nav",
                                "method": "Network.responseReceived",
                                "params": {"type": "Document", "frameId": "frame-1", "response": {"status": 200}}
                            })
                            .to_string()
                            .into(),
                        ));
                        serde_json::json!({"frameId": "frame-1"})
                    }
                    "Target.closeTarget" => serde_json::json!({"success": true}),
                    "Runtime.evaluate" => {
                        let expr = req["params"]["expression"].as_str().unwrap_or("");
                        if expr == "document.readyState" {
                            serde_json::json!({"result": {"value": "complete"}})
                        } else if expr == "location.href" {
                            serde_json::json!({"result": {"value": "https://example.com/start"}})
                        } else if expr.contains("scrollTo") {
                            serde_json::json!({"result": {"value": true}})
                        } else {
                            serde_json::json!({"result": {"value": {
                                "html": "<!DOCTYPE html><html><body><article><p>Destination</p></article></body></html>",
                                "title": "Destination",
                                "url": "https://example.com/destination"
                            }}})
                        }
                    }
                    _ => serde_json::json!({}),
                };
                let _ = ws.send(Message::Text(
                    serde_json::json!({"id": id, "result": result})
                        .to_string()
                        .into(),
                ));
            }
        });
        let endpoint = LiveBrowserEndpoint {
            name: "Mock Chrome".into(),
            port,
            ws_path: "/devtools/browser/test-nav".into(),
            user_data_dir: PathBuf::from("/tmp/mock"),
        };
        let mut cfg = crate::config::defaults();
        cfg["fetch"]["playwright"]["extra_wait_ms"] = serde_json::json!(0);
        let response =
            fetch_attached_endpoint(&endpoint, "https://example.com/start", &cfg, Shots::None)
                .unwrap();
        let page = response.page();
        assert_eq!(page.final_url, "https://example.com/destination");
        assert_eq!(page.title, "Destination");
        drop(page);
        let _ = handle.join();
    }

    #[test]
    fn attached_temp_tab_blocks_attachment_download_before_continue() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let continued = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let c_flag = Arc::clone(&continued);
        let f_flag = Arc::clone(&failed);

        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            while let Ok(msg) = ws.read() {
                let Message::Text(text) = msg else { continue };
                let req: Value = serde_json::from_str(&text).unwrap();
                let id = req["id"].as_u64().unwrap();
                let method = req["method"].as_str().unwrap_or("");
                match method {
                    "Target.getTargets" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"targetInfos": []}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Target.createTarget" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"targetId": "tab-dl-1"}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Target.attachToTarget" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"sessionId": "sess-dl"}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Page.getFrameTree" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"frameTree": {"frame": {"id": "frame-1"}}}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Page.navigate" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({
                                "sessionId": "sess-dl",
                                "method": "Fetch.requestPaused",
                                "params": {
                                    "requestId": "req-att-1",
                                    "resourceType": "Document",
                                    "frameId": "frame-1",
                                    "request": {"url": "https://example.com/archive.zip"},
                                    "responseStatusCode": 200,
                                    "responseHeaders": [
                                        {"name": "Content-Type", "value": "application/zip"},
                                        {"name": "Content-Disposition", "value": "attachment; filename=\"archive.zip\""}
                                    ]
                                }
                            })
                            .to_string()
                            .into(),
                        ));
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"errorText": "net::ERR_ABORTED"}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Fetch.continueRequest" => {
                        c_flag.store(true, Ordering::SeqCst);
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Fetch.failRequest" => {
                        f_flag.store(true, Ordering::SeqCst);
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {}})
                                .to_string()
                                .into(),
                        ));
                    }
                    "Target.closeTarget" => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {"success": true}})
                                .to_string()
                                .into(),
                        ));
                    }
                    _ => {
                        let _ = ws.send(Message::Text(
                            serde_json::json!({"id": id, "result": {}})
                                .to_string()
                                .into(),
                        ));
                    }
                }
            }
        });
        let endpoint = LiveBrowserEndpoint {
            name: "Mock Chrome".into(),
            port,
            ws_path: "/devtools/browser/test-dl".into(),
            user_data_dir: PathBuf::from("/tmp/mock"),
        };
        let cfg = crate::config::defaults();
        let err = match fetch_attached_endpoint(
            &endpoint,
            "https://example.com/archive.zip",
            &cfg,
            Shots::None,
        ) {
            Err(err) => err,
            Ok(_) => panic!("expected download navigation to fail"),
        };
        let _ = handle.join();
        assert!(err.to_string().contains("download"), "{err}");
        assert!(
            !continued.load(Ordering::SeqCst),
            "must never continue a download response in the user's profile"
        );
        assert!(
            failed.load(Ordering::SeqCst),
            "must fail the paused attachment request before Chromium downloads it"
        );
    }

    #[test]
    fn read_active_port_distinguishes_permission_denied_and_formats_platform_errors() {
        let mac_open =
            format_live_browser_permission_message(&["Google Chrome".into()], true, true);
        assert!(mac_open.starts_with("Local browser remote-debugging permission denied:"));
        assert!(
            mac_open.contains("port 9222 is listening locally"),
            "{mac_open}"
        );
        assert!(mac_open.contains("Google Chrome"), "{mac_open}");
        assert!(mac_open.contains("Full Disk Access"), "{mac_open}");

        let linux_open =
            format_live_browser_permission_message(&["Google Chrome".into()], true, false);
        assert!(linux_open.starts_with("Local browser remote-debugging permission denied:"));
        assert!(linux_open.contains("filesystem permission"), "{linux_open}");
        assert!(
            !linux_open.contains("Full Disk Access") && !linux_open.contains("macOS"),
            "non-macOS error must not prescribe macOS Full Disk Access: {linux_open}"
        );

        let linux_closed = format_live_browser_permission_message(
            &["Google Chrome".into(), "Microsoft Edge".into()],
            false,
            false,
        );
        assert!(linux_closed.contains("Google Chrome"), "{linux_closed}");
        assert!(linux_closed.contains("Microsoft Edge"), "{linux_closed}");
        assert!(
            linux_closed.contains("chrome://inspect/#remote-debugging"),
            "{linux_closed}"
        );
        assert!(!linux_closed.contains("Full Disk Access"), "{linux_closed}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Root ignores DAC permission bits, so skip the chmod-000 assertion as root.
            if unsafe { libc::geteuid() } != 0 {
                let dir = tempfile::tempdir().unwrap();
                let locked = dir.path().join("locked");
                let ready = dir.path().join("ready");
                let absent = dir.path().join("absent");
                std::fs::create_dir_all(&locked).unwrap();
                std::fs::create_dir_all(&ready).unwrap();
                std::fs::create_dir_all(&absent).unwrap();

                let locked_file = locked.join("DevToolsActivePort");
                std::fs::write(&locked_file, "9222\n/devtools/browser/abc\n").unwrap();
                std::fs::set_permissions(&locked_file, std::fs::Permissions::from_mode(0o000))
                    .unwrap();

                let ready_file = ready.join("DevToolsActivePort");
                std::fs::write(&ready_file, "9333\n/devtools/browser/ready-1\n").unwrap();

                let blocked_only = inspect_live_browsers_in(
                    &[
                        ("Google Chrome".into(), locked.clone()),
                        ("Microsoft Edge".into(), absent.clone()),
                    ],
                    |port| port == 9222,
                );
                assert!(blocked_only.live_browsers.is_empty());
                assert_eq!(blocked_only.permission_blocked, vec!["Google Chrome"]);
                assert!(blocked_only.debugging_port_open);

                // When another browser is reachable, debugging_port_open stays false.
                let mixed = inspect_live_browsers_in(
                    &[
                        ("Google Chrome".into(), locked.clone()),
                        ("Brave Browser".into(), ready.clone()),
                    ],
                    |port| port == 9333,
                );
                assert_eq!(mixed.live_browsers.len(), 1);
                assert_eq!(mixed.live_browsers[0].name, "Brave Browser");
                assert_eq!(mixed.permission_blocked, vec!["Google Chrome"]);
                assert!(!mixed.debugging_port_open);

                let _ =
                    std::fs::set_permissions(&locked_file, std::fs::Permissions::from_mode(0o600));
            }
        }
    }
}
