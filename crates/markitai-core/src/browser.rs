//! Optional Chromium rendering through native CDP with caller-owned session reuse.
pub(crate) mod attach;
mod auth;
#[cfg(test)]
mod auth_tests;
mod cdp;
#[cfg(test)]
mod digest_tests;
mod download;
#[cfg(test)]
mod download_tests;
mod launch_record;
mod options;
pub(crate) mod pool;
#[cfg(test)]
mod runtime_tests;

use crate::{Asset, Error, Result};
use base64::Engine;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use url::Url;

/// The startup failure of Chromium run as root on Linux, which it refuses
/// with its sandbox on (see `cdp::early_exit`).
pub(crate) const ROOT_SANDBOX_REFUSED: &str = "Chromium does not start as root with its sandbox on; run markitai as a regular user (in a container, a non-root USER)";
const MAX_HTML: usize = 100 * 1024 * 1024;
const MAX_SCREENSHOT_BYTES: usize = 100 * 1024 * 1024;
const MAX_SCREENSHOT_PIXELS: u64 = 50_000_000;

pub(crate) enum BrowserResponse {
    Page(BrowserPage),
    Pdf(BrowserPdf),
}

pub(crate) struct BrowserPdf {
    pub bytes: Vec<u8>,
    pub final_url: String,
    pub warnings: Vec<String>,
}

#[cfg(test)]
impl BrowserResponse {
    fn page(self) -> BrowserPage {
        match self {
            Self::Page(page) => page,
            Self::Pdf(_) => panic!("expected rendered HTML"),
        }
    }
}

pub(crate) struct BrowserPage {
    pub html: String,
    pub final_url: String,
    pub title: String,
    pub screenshots: Vec<Asset>,
    /// What the page showed when the browser took its screenshots (or its
    /// compare screenshots); `None` when it took none.
    pub view: Option<ShotView>,
    /// Minimal `<script>` carrying verified `(poster, mp4)` pairs captured from
    /// same-origin X GraphQL responses during this browser load (transient,
    /// never saved into the Compare HTML snapshot).
    pub x_video_script: Option<String>,
    pub warnings: Vec<String>,
}

/// What a page showed in the browser when its screenshots were taken.
pub(crate) struct ShotView {
    pub quality: crate::page_capture::CaptureQuality,
    /// Where the page's blocks were drawn ([`PAGE_BLOCKS`]), sized to the
    /// area the screenshots cover; `None` when they could not be read.
    pub blocks: Option<Vec<u8>>,
    /// Compare screenshots, when the runtime keeps them and no screenshots
    /// were asked for: JPEG tiles from the page's top.
    pub compare: Vec<Vec<u8>>,
}

/// Which screenshots a page load takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Shots {
    None,
    /// The conversion's own screenshots, as `screenshot` configures them.
    Output,
    /// Compare screenshots: tiles as [`capture`] makes them, at JPEG quality
    /// [`COMPARE_QUALITY`] and at most [`COMPARE_TILES`] of them.
    Compare,
}

/// The blocks of a page and where they are drawn (workbench contract v1.14),
/// evaluated as written in the page when its screenshots are taken.
const PAGE_BLOCKS: &str = include_str!("browser/page_blocks.js");
const COMPARE_QUALITY: u64 = 70;
const COMPARE_TILES: u64 = 20;
/// The longest the page's text and blocks are read for.
const VIEW_TIMEOUT: Duration = Duration::from_secs(10);

/// An installed macOS browser `.app` bundle offered for explicit user opt-in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DetectedBrowserApp {
    pub name: String,
    pub app_path: PathBuf,
    pub executable_path: PathBuf,
}

pub use attach::DetectedLiveBrowser;

/// Resolved local browser status for diagnostics, settings UI and conversion routing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BrowserStatus {
    pub available: bool,
    pub source: &'static str,
    pub executable: Option<PathBuf>,
    pub configured_path: Option<String>,
    pub configured_source: Option<&'static str>,
    pub managed_installed: bool,
    pub managed_path: Option<PathBuf>,
    pub is_app_bundle: bool,
    pub app_management_required: bool,
    pub app_management_status: &'static str,
    pub app_management_host: Option<String>,
    pub can_install_managed: bool,
    pub detected_apps: Vec<DetectedBrowserApp>,
    pub live_browsers: Vec<DetectedLiveBrowser>,
    pub attach_permission_blocked: Vec<String>,
    pub attach_port_open: bool,
    pub attach_mode: &'static str,
    pub problem: Option<String>,
}

/// Executable by someone on Unix; a program or command script on Windows.
fn executable(path: &Path) -> bool {
    crate::process_groups::launchable(path)
}

/// Why no browser can be used: the configured executable that is not one,
/// or none installed.
fn missing_browser(configured: Option<(&Path, &str)>) -> String {
    match configured {
        Some((path, "config")) => format!(
            "fetch.playwright.executable_path is {}, which is not an executable file; point it at Chrome, Chromium, or a macOS browser .app bundle, or set it to null to use automatic discovery",
            path.display()
        ),
        Some((path, _)) => format!(
            "MARKITAI_BROWSER_EXECUTABLE is {}, which is not an executable file; point it at Chrome or Chromium, or unset it to use an installed browser",
            path.display()
        ),
        None if cfg!(target_os = "macos") && !detected_macos_app_browsers().is_empty() => {
            "Chromium is not installed; run 'markitai doctor --fix' to install Chrome Headless Shell, or explicitly set fetch.playwright.executable_path (or MARKITAI_BROWSER_EXECUTABLE) to a local browser app such as /Applications/Google Chrome.app and grant App Management permission in macOS System Settings".into()
        }
        None => "Chromium is not installed; install Chrome/Chromium, run 'markitai doctor --fix' to install Chrome Headless Shell, or set MARKITAI_BROWSER_EXECUTABLE to its executable".into(),
    }
}

/// Extract `<key>CFBundleExecutable</key><string>…</string>` from an XML macOS `Info.plist`.
#[cfg(any(target_os = "macos", test))]
fn plist_bundle_executable(xml: &str) -> Option<String> {
    let key = "<key>CFBundleExecutable</key>";
    let after_key = xml.split_once(key)?.1;
    let start = after_key.find("<string>")? + "<string>".len();
    let rest = &after_key[start..];
    let end = rest.find("</string>")?;
    let raw = rest[..end].trim();
    if raw.is_empty() {
        return None;
    }
    let decoded = raw
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    if decoded.is_empty()
        || decoded == "."
        || decoded == ".."
        || decoded.contains(['/', '\\', '\0'])
    {
        return None;
    }
    Some(decoded)
}

/// Resolve a macOS `.app` bundle directory to its inner `Contents/MacOS/<exe>` binary.
#[cfg(any(target_os = "macos", all(test, unix)))]
fn resolve_macos_app_bundle(bundle: &Path) -> Option<PathBuf> {
    let is_app = bundle
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("app"));
    if !is_app || !bundle.is_dir() {
        return None;
    }
    let plist = bundle.join("Contents/Info.plist");
    if let Ok(metadata) = std::fs::metadata(&plist)
        && metadata.len() <= 512 * 1024
        && let Ok(text) = std::fs::read_to_string(&plist)
        && let Some(name) = plist_bundle_executable(&text)
    {
        let candidate = bundle.join("Contents/MacOS").join(name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    let stem = bundle.file_stem()?;
    Some(bundle.join("Contents/MacOS").join(stem))
}

fn resolve_configured_executable(raw: &Path, pathext: Option<&OsStr>) -> PathBuf {
    let expanded = crate::config::expand_home(raw);
    #[cfg(target_os = "macos")]
    if let Some(resolved) = resolve_macos_app_bundle(&expanded) {
        return resolved;
    }
    crate::process_groups::configured_program(&expanded, pathext)
}

/// Explicitly configured browser executable: `MARKITAI_BROWSER_EXECUTABLE` wins
/// over `fetch.playwright.executable_path`.
fn configured_executable(cfg: &Value) -> Option<(PathBuf, &'static str, String)> {
    let pathext = std::env::var_os("PATHEXT");
    if let Some(raw) = std::env::var_os("MARKITAI_BROWSER_EXECUTABLE")
        && !raw.is_empty()
    {
        let display = Path::new(&raw).display().to_string();
        let resolved = resolve_configured_executable(Path::new(&raw), pathext.as_deref());
        return Some((resolved, "env", display));
    }
    if let Some(raw) = cfg
        .pointer("/fetch/playwright/executable_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let resolved = resolve_configured_executable(Path::new(raw), pathext.as_deref());
        return Some((resolved, "config", raw.to_owned()));
    }
    None
}

fn path_inside_app_bundle(path: &Path) -> bool {
    inside_app_bundle(path)
        || std::fs::canonicalize(path)
            .ok()
            .is_some_and(|canonical| inside_app_bundle(&canonical))
}

/// Detect installed Chromium-based macOS `.app` bundles without launching them.
/// These are never auto-launched implicitly (to avoid macOS App Management
/// warnings), but are surfaced so users can explicitly opt in and authorize.
pub(crate) fn detected_macos_app_browsers() -> Vec<DetectedBrowserApp> {
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
    #[cfg(target_os = "macos")]
    {
        let mut roots = vec![PathBuf::from("/Applications")];
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            roots.push(PathBuf::from(home).join("Applications"));
        }
        detected_app_browsers_in(&roots)
    }
}

#[cfg(any(target_os = "macos", all(test, unix)))]
fn detected_app_browsers_in(roots: &[PathBuf]) -> Vec<DetectedBrowserApp> {
    const KNOWN_APPS: [(&str, &str); 4] = [
        ("Google Chrome", "Google Chrome.app"),
        ("Chromium", "Chromium.app"),
        ("Microsoft Edge", "Microsoft Edge.app"),
        ("Brave Browser", "Brave Browser.app"),
    ];
    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for root in roots {
        for (name, bundle_name) in KNOWN_APPS {
            let app_path = root.join(bundle_name);
            let Some(executable_path) = resolve_macos_app_bundle(&app_path) else {
                continue;
            };
            if executable(&executable_path) && seen.insert(executable_path.clone()) {
                found.push(DetectedBrowserApp {
                    name: name.to_owned(),
                    app_path,
                    executable_path,
                });
            }
        }
    }
    found
}

fn discover_system(pathext: Option<&OsStr>) -> Option<PathBuf> {
    // PATH as a shell searches it (PATHEXT on Windows), skipping empty and
    // relative entries. On macOS, skip executables inside `.app` bundles so
    // implicit discovery never triggers macOS App Management warnings.
    if let Some(path) = crate::process_groups::find_program_matching(
        &[
            "chromium",
            "chromium-browser",
            "google-chrome",
            "google-chrome-stable",
            "chrome",
            "chrome-headless-shell",
        ],
        std::env::var_os("PATH").as_deref(),
        pathext,
        |candidate| !cfg!(target_os = "macos") || !path_inside_app_bundle(candidate),
    ) {
        return Some(path);
    }
    // Windows has well-known standalone installation paths. On macOS, `.app`
    // bundles require explicit user opt-in (see `detected_macos_app_browsers`).
    #[cfg(target_os = "windows")]
    {
        let mut paths: Vec<PathBuf> = Vec::new();
        for base in ["PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"] {
            if let Some(base) = std::env::var_os(base) {
                paths.push(PathBuf::from(&base).join("Google/Chrome/Application/chrome.exe"));
                paths.push(PathBuf::from(base).join("Microsoft/Edge/Application/msedge.exe"));
            }
        }
        if let Some(path) = paths.into_iter().find(|path| executable(path)) {
            return Some(path);
        }
    }
    let mut caches = Vec::new();
    if let Some(path) = std::env::var_os("PLAYWRIGHT_BROWSERS_PATH").filter(|path| path != "0") {
        caches.push(PathBuf::from(path));
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        #[cfg(target_os = "macos")]
        caches.push(PathBuf::from(home).join("Library/Caches/ms-playwright"));
        #[cfg(target_os = "windows")]
        caches.push(PathBuf::from(home).join("AppData/Local/ms-playwright"));
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        caches.push(PathBuf::from(home).join(".cache/ms-playwright"));
    }
    caches
        .iter()
        .find_map(|cache| playwright_chromium_filtered(cache, cfg!(target_os = "macos")))
}

pub(crate) fn discover_for(cfg: &Value) -> Option<PathBuf> {
    if let Some((path, _, _)) = configured_executable(cfg) {
        return executable(&path).then_some(path);
    }
    if let Some(path) = crate::browser_install::installed() {
        return Some(path);
    }
    let pathext = std::env::var_os("PATHEXT");
    discover_system(pathext.as_deref())
}

#[cfg(test)]
pub(crate) fn discover() -> Option<PathBuf> {
    discover_for(&Value::Null)
}

/// Query macOS TCC `kTCCServiceSystemPolicyAppBundles` (App Management)
/// silently via `TCCAccessPreflight` without showing a system dialog.
///
/// The function pointer is loaded once via `dlopen`/`dlsym`, while the status
/// itself is queried live on every call so granting permission in System
/// Settings is detected immediately without restarting.
#[cfg(target_os = "macos")]
fn macos_app_management_status() -> &'static str {
    use objc2_core_foundation::CFString;
    use std::ffi::{CStr, c_int, c_void};
    use std::sync::OnceLock;

    type PreflightFn = unsafe extern "C" fn(*const c_void, *const c_void) -> c_int;

    static PREFLIGHT: OnceLock<Option<PreflightFn>> = OnceLock::new();
    let Some(func) = *PREFLIGHT.get_or_init(|| unsafe {
        const TCC_PATH: &CStr = c"/System/Library/PrivateFrameworks/TCC.framework/Versions/A/TCC";
        const SYM: &CStr = c"TCCAccessPreflight";
        let handle = libc::dlopen(TCC_PATH.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if handle.is_null() {
            return None;
        }
        let ptr = libc::dlsym(handle, SYM.as_ptr());
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute::<*mut c_void, PreflightFn>(ptr))
    }) else {
        return "unknown";
    };

    let service = CFString::from_static_str("kTCCServiceSystemPolicyAppBundles");
    let raw_ptr = (&*service as *const CFString).cast::<c_void>();
    // SAFETY: `TCCAccessPreflight(CFStringRef, CFDictionaryRef)` is a read-only
    // status check and accepts NULL for the options dictionary.
    match unsafe { func(raw_ptr, std::ptr::null()) } {
        0 => "granted",
        1 | 2 => "denied",
        _ => "unknown",
    }
}

#[cfg(not(target_os = "macos"))]
fn macos_app_management_status() -> &'static str {
    "not_applicable"
}

/// Resolve the macOS responsible host app name evaluated by TCC (for example
/// `"Markitai"` under `Markitai.app`, or `"Terminal"` / `"Antigravity"` when
/// running `markitai serve` from a terminal or IDE).
#[cfg(target_os = "macos")]
fn macos_app_management_host() -> Option<String> {
    use std::ffi::{CStr, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    type ResponsibleFn = unsafe extern "C" fn(c_int) -> c_int;
    type ProcPidPathFn = unsafe extern "C" fn(c_int, *mut c_void, c_uint) -> c_int;

    static FNS: OnceLock<(Option<ResponsibleFn>, Option<ProcPidPathFn>)> = OnceLock::new();
    let (resp_fn, path_fn) = *FNS.get_or_init(|| unsafe {
        let q = libc::dlopen(
            c"/usr/lib/system/libquarantine.dylib".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        let resp = if q.is_null() {
            None
        } else {
            let sym = libc::dlsym(q, c"responsibility_get_pid_responsible_for_pid".as_ptr());
            (!sym.is_null()).then(|| std::mem::transmute::<*mut c_void, ResponsibleFn>(sym))
        };
        let p = libc::dlopen(
            c"/usr/lib/libproc.dylib".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        let pidpath = if p.is_null() {
            None
        } else {
            let sym = libc::dlsym(p, c"proc_pidpath".as_ptr());
            (!sym.is_null()).then(|| std::mem::transmute::<*mut c_void, ProcPidPathFn>(sym))
        };
        (resp, pidpath)
    });

    let (resp_fn, pidpath) = (resp_fn?, path_fn?);
    let self_pid = std::process::id() as c_int;
    // Return None if responsibility cannot be determined instead of guessing self_pid.
    let target_pid = unsafe { resp_fn(self_pid) };
    if target_pid <= 0 {
        return None;
    }
    let mut buf = [0u8; 4096];
    let len = unsafe {
        pidpath(
            target_pid,
            buf.as_mut_ptr().cast::<c_void>(),
            buf.len() as c_uint,
        )
    };
    if len <= 0 {
        return None;
    }
    let raw = CStr::from_bytes_until_nul(&buf[..=(len as usize).min(buf.len() - 1)])
        .ok()?
        .to_str()
        .ok()?;
    let path = Path::new(raw);
    // Take the outermost `.app` bundle so nested Helper `.app` executables report
    // their enclosing host application name (e.g. "Antigravity", not "Helper").
    if let Some(outer_app) = path
        .ancestors()
        .filter(|ancestor| {
            ancestor
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
        })
        .last()
        && let Some(stem) = outer_app.file_stem().and_then(|s| s.to_str())
        && !stem.is_empty()
    {
        return Some(stem.to_owned());
    }
    path.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[cfg(not(target_os = "macos"))]
fn macos_app_management_host() -> Option<String> {
    None
}

/// Inspect active browser resolution, managed headless-shell status, and
/// macOS `.app` bundle opt-in candidates without launching any browser.
pub(crate) fn status(cfg: &Value) -> BrowserStatus {
    status_with(cfg, attach::inspect_live_browsers)
}

fn status_with(
    cfg: &Value,
    inspect_live: impl FnOnce() -> attach::LiveBrowserInventory,
) -> BrowserStatus {
    let managed_path = crate::browser_install::installed();
    let managed_installed = managed_path.is_some();
    let can_install_managed = crate::browser_install::supported_platform();
    let detected_apps = detected_macos_app_browsers();
    let attach_mode_enum = attach::attach_mode(cfg);
    let attach_mode = attach_mode_enum.as_str();
    let attach_inventory = if attach_mode_enum == attach::AttachMode::Off {
        attach::LiveBrowserInventory::default()
    } else {
        inspect_live()
    };
    let live_browsers: Vec<DetectedLiveBrowser> = attach_inventory
        .live_browsers
        .into_iter()
        .map(|ep| DetectedLiveBrowser {
            name: ep.name,
            port: ep.port,
            user_data_dir: ep.user_data_dir,
        })
        .collect();
    let attach_permission_blocked = attach_inventory.permission_blocked;
    let attach_port_open = attach_inventory.debugging_port_open;
    let app_management_status = macos_app_management_status();
    let app_management_host = macos_app_management_host();

    if let Some((resolved, source, raw)) = configured_executable(cfg) {
        if executable(&resolved) {
            let is_app_bundle = cfg!(target_os = "macos") && path_inside_app_bundle(&resolved);
            return BrowserStatus {
                available: true,
                source,
                executable: Some(resolved),
                configured_path: Some(raw),
                configured_source: Some(source),
                managed_installed,
                managed_path,
                is_app_bundle,
                app_management_required: is_app_bundle && app_management_status != "granted",
                app_management_status,
                app_management_host,
                can_install_managed,
                detected_apps,
                live_browsers,
                attach_permission_blocked,
                attach_port_open,
                attach_mode,
                problem: None,
            };
        }
        return BrowserStatus {
            available: false,
            source,
            executable: None,
            configured_path: Some(raw),
            configured_source: Some(source),
            managed_installed,
            managed_path,
            is_app_bundle: false,
            app_management_required: false,
            app_management_status,
            app_management_host,
            can_install_managed,
            detected_apps,
            live_browsers,
            attach_permission_blocked,
            attach_port_open,
            attach_mode,
            problem: Some(missing_browser(Some((&resolved, source)))),
        };
    }

    if let Some(path) = managed_path.clone() {
        return BrowserStatus {
            available: true,
            source: "managed",
            executable: Some(path),
            configured_path: None,
            configured_source: None,
            managed_installed,
            managed_path,
            is_app_bundle: false,
            app_management_required: false,
            app_management_status,
            app_management_host,
            can_install_managed,
            detected_apps,
            live_browsers,
            attach_permission_blocked,
            attach_port_open,
            attach_mode,
            problem: None,
        };
    }

    let pathext = std::env::var_os("PATHEXT");
    if let Some(path) = discover_system(pathext.as_deref()) {
        let is_app_bundle = cfg!(target_os = "macos") && path_inside_app_bundle(&path);
        return BrowserStatus {
            available: true,
            source: "system",
            executable: Some(path),
            configured_path: None,
            configured_source: None,
            managed_installed,
            managed_path,
            is_app_bundle,
            app_management_required: is_app_bundle && app_management_status != "granted",
            app_management_status,
            app_management_host,
            can_install_managed,
            detected_apps,
            live_browsers,
            attach_permission_blocked,
            attach_port_open,
            attach_mode,
            problem: None,
        };
    }

    BrowserStatus {
        available: false,
        source: "none",
        executable: None,
        configured_path: None,
        configured_source: None,
        managed_installed,
        managed_path,
        is_app_bundle: false,
        app_management_required: false,
        app_management_status,
        app_management_host,
        can_install_managed,
        detected_apps,
        live_browsers,
        attach_permission_blocked,
        attach_port_open,
        attach_mode,
        problem: None,
    }
}

/// Where Playwright puts each platform's Chromium inside a revision directory
/// (its registry's executable paths: Chrome for Testing builds, older Chromium
/// builds, then the headless shell).
const PLAYWRIGHT_EXECUTABLES: [&str; 15] = [
    "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "chrome-mac/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "chrome-mac-arm64/Chromium.app/Contents/MacOS/Chromium",
    "chrome-mac/Chromium.app/Contents/MacOS/Chromium",
    "chrome-linux64/chrome",
    "chrome-linux-arm64/chrome",
    "chrome-linux/chrome",
    "chrome-win64/chrome.exe",
    "chrome-win/chrome.exe",
    "chrome-headless-shell-mac-arm64/chrome-headless-shell",
    "chrome-headless-shell-mac-x64/chrome-headless-shell",
    "chrome-headless-shell-linux64/chrome-headless-shell",
    "chrome-headless-shell-linux-arm64/chrome-headless-shell",
    "chrome-headless-shell-win64/chrome-headless-shell.exe",
];

/// The newest Chromium in one Playwright browser cache, optionally skipping
/// macOS `.app` bundles so implicit discovery prefers standalone headless shells.
fn playwright_chromium_filtered(cache: &Path, skip_app_bundles: bool) -> Option<PathBuf> {
    let entries = std::fs::read_dir(cache).ok()?;
    let mut directories = entries
        .filter_map(std::result::Result::ok)
        .filter(|entry| {
            entry.file_name().to_str().is_some_and(|name| {
                name.starts_with("chromium-") || name.starts_with("chromium_headless_shell-")
            })
        })
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    crate::sort::by(&mut directories, |a, b| b.cmp(a));
    directories.iter().find_map(|directory| {
        PLAYWRIGHT_EXECUTABLES
            .iter()
            .map(|suffix| directory.join(suffix))
            .find(|path| executable(path) && (!skip_app_bundles || !path_inside_app_bundle(path)))
    })
}

/// The newest Chromium in one Playwright browser cache.
#[cfg(test)]
fn playwright_chromium(cache: &Path) -> Option<PathBuf> {
    playwright_chromium_filtered(cache, false)
}

/// Check installed executables without launching a browser or opening a profile.
pub fn available() -> bool {
    available_for(&Value::Null)
}

/// Check installed executables for `cfg` without launching a browser or opening a profile.
pub fn available_for(cfg: &Value) -> bool {
    discover_for(cfg).is_some()
}

/// Launch a private blank page and verify its protocol connection without user settings.
/// Startup is bounded as [`DIAGNOSTIC_STARTS`] says, followed by a five-second
/// protocol deadline.
/// A browser inside a macOS application bundle is not launched: running it from
/// a terminal can make macOS report that the terminal tried to modify an app, so
/// it is only asked for its version (see [`diagnostic_leaves_app_untouched`]).
pub fn diagnostic() -> Result<Option<PathBuf>> {
    diagnostic_for(&Value::Null)
}

/// Configuration-aware browser diagnostic (honors `fetch.playwright.executable_path`).
pub fn diagnostic_for(cfg: &Value) -> Result<Option<PathBuf>> {
    let Some(executable) = discover_for(cfg) else {
        return Ok(None);
    };
    if diagnostic_leaves_app_untouched(&executable) {
        version_probe(&executable)?;
    } else {
        // A launch of this browser in the last seven days stands for one now.
        let record = launch_record::path();
        let now = std::time::SystemTime::now();
        if !launch_record::remembered(&record, &executable, now) {
            diagnostic_with(&executable)?;
            launch_record::remember(&record, &executable, now);
        }
    }
    Ok(Some(executable))
}

/// Whether [`diagnostic`] only asks this browser for its version: it is an
/// application bundle on macOS, which a launch would run from the user's apps.
pub fn diagnostic_leaves_app_untouched(executable: &Path) -> bool {
    cfg!(target_os = "macos") && path_inside_app_bundle(executable)
}

fn inside_app_bundle(path: &Path) -> bool {
    path.components().any(|part| {
        Path::new(part.as_os_str())
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("app"))
    })
}

/// Run `executable --version` in an empty private directory, with no profile
/// and a bounded wait; the program prints its version and exits without
/// starting a browser.
fn version_probe(executable: &Path) -> Result<()> {
    let failed = || Error::Fetch("Chromium diagnostic could not read the browser version".into());
    let directory = tempfile::tempdir().map_err(|_| failed())?;
    let mut command = std::process::Command::new(executable);
    command
        .arg("--version")
        .env_clear()
        .current_dir(directory.path())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Some(path) = std::env::var_os("PATH") {
        command.env("PATH", path);
    }
    let group = crate::process_groups::Slot::reserve().ok_or_else(failed)?;
    let mut child = group.spawn(&mut command).map_err(|_| failed())?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match group.try_reap(&mut child) {
            Ok(Some(status)) => return status.success().then_some(()).ok_or_else(failed),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                group.kill_tree(&child);
                let _ = child.wait();
                return Err(failed());
            }
        }
    }
}

/// How long the diagnostic lets Chromium start: a first launch after an
/// install can take tens of seconds while antivirus scans the new executable
/// (Windows Defender), so it is given a minute, then once more half a minute.
const DIAGNOSTIC_STARTS: [Duration; 2] = [Duration::from_secs(60), Duration::from_secs(30)];

/// The diagnostic's failure when Chromium started in neither try.
pub(crate) const SLOW_TO_START: &str = "Chromium is installed but slow to start (no headless launch within 90 s, in two tries); a first launch after installing can be that slow while antivirus scans it, so run markitai doctor again";

pub(crate) fn diagnostic_with(executable: &Path) -> Result<()> {
    diagnostic_within(executable, &DIAGNOSTIC_STARTS)
}

fn diagnostic_within(executable: &Path, starts: &[Duration]) -> Result<()> {
    diagnostic_tries(starts, |startup| {
        let mut options = options::Options::diagnostic();
        options.startup = startup;
        let mut browser = cdp::Browser::launch(executable, &options)?;
        if browser.evaluate("location.href")?.as_str() != Some("about:blank") {
            return Err(Error::Fetch(
                "Browser diagnostic did not open a blank page".into(),
            ));
        }
        Ok(())
    })
}

/// One `launch` per startup window until one succeeds: a launch that timed
/// out is tried again in the next window, any other failure ends the
/// diagnostic.
fn diagnostic_tries(
    starts: &[Duration],
    mut launch: impl FnMut(Duration) -> Result<()>,
) -> Result<()> {
    for startup in starts {
        match launch(*startup) {
            Ok(()) => return Ok(()),
            // Slow, not broken: try once more.
            Err(Error::Fetch(message)) if message == cdp::STARTUP_TIMED_OUT => {}
            // Fixed texts that name no path or output.
            Err(Error::Fetch(message)) if message == ROOT_SANDBOX_REFUSED => {
                return Err(Error::Fetch(message));
            }
            Err(_) => {
                return Err(Error::Fetch(
                    "Chromium diagnostic could not initialize a private blank page".into(),
                ));
            }
        }
    }
    Err(Error::Fetch(SLOW_TO_START.into()))
}

/// Presence determines routing; full validation runs before browser discovery/launch.
pub(crate) fn http_credentials_configured(cfg: &Value) -> bool {
    cfg.pointer("/fetch/playwright/http_credentials")
        .is_some_and(|value| !value.is_null())
}

/// A browser identity cannot share an anonymous HTTP probe or cached document.
pub(crate) fn identity_configured(cfg: &Value) -> bool {
    http_credentials_configured(cfg)
        || attach::attach_mode(cfg) == attach::AttachMode::Always
        || cfg
            .pointer("/fetch/playwright/session_mode")
            .and_then(Value::as_str)
            == Some("domain_persistent")
        || cfg
            .pointer("/fetch/playwright/cookies")
            .and_then(Value::as_array)
            .is_some_and(|cookies| !cookies.is_empty())
        || cfg
            .pointer("/fetch/playwright/extra_http_headers")
            .and_then(Value::as_object)
            .is_some_and(|headers| !headers.is_empty())
}

fn filename(url: &Url) -> String {
    let mut parts = vec![match url.port() {
        Some(port) => format!("{}:{port}", url.host_str().unwrap_or("page")),
        None => url.host_str().unwrap_or("page").to_owned(),
    }];
    parts.extend(
        url.path()
            .trim_matches('/')
            .split('/')
            .filter(|part| !part.is_empty())
            .map(str::to_owned),
    );
    let route = url
        .fragment()
        .filter(|fragment| fragment.starts_with(['/', '!']));
    let variant = format!(
        "{}{}",
        url.query().unwrap_or(""),
        route.map(|route| format!("#{route}")).unwrap_or_default()
    );
    let suffix = if variant.is_empty() {
        String::new()
    } else {
        format!("_q{}", &crate::hex(Sha256::digest(variant.as_bytes()))[..8])
    };
    let mut name = String::new();
    for ch in parts.join("_").chars() {
        let ch = if ch.is_control() || "<>:\"/\\|?*".contains(ch) {
            '_'
        } else {
            ch
        };
        if ch != '_' || !name.ends_with('_') {
            name.push(ch);
        }
    }
    let name = name
        .trim_matches('_')
        .chars()
        .take(200usize.saturating_sub(suffix.len()))
        .collect::<String>();
    format!("{name}{suffix}.full.jpg")
}

/// Screenshots, and the CSS size of the area they cover from the page's top.
struct Captured {
    assets: Vec<Asset>,
    width: u64,
    height: u64,
}

fn capture(
    browser: &mut cdp::Browser,
    options: &options::Options,
    url: &Url,
    compare: bool,
) -> Result<Captured> {
    let layout = browser.call("Page.getLayoutMetrics", json!({}))?;
    let size = layout
        .get("cssContentSize")
        .or_else(|| layout.get("contentSize"))
        .ok_or_else(|| Error::Fetch("Chromium returned no page dimensions".into()))?;
    let dimension = |key: &str| {
        size.get(key)
            .and_then(Value::as_f64)
            .filter(|number| number.is_finite() && *number > 0.0)
            .map(|number| number.ceil() as u64)
    };
    let width = dimension("width")
        .ok_or_else(|| Error::Fetch("Invalid browser screenshot width".into()))?;
    let mut height = dimension("height")
        .ok_or_else(|| Error::Fetch("Invalid browser screenshot height".into()))?;
    let quality = if compare {
        COMPARE_QUALITY
    } else {
        options.quality
    };
    // Compare screenshots stop after their last tile, or where the page
    // reaches the pixel limit.
    if compare && options.tile_height > 0 {
        height = height
            .min(options.tile_height * COMPARE_TILES)
            .min(MAX_SCREENSHOT_PIXELS / width.max(1));
    }
    if width > 8192
        || height > 100_000
        || width
            .checked_mul(height)
            .is_none_or(|pixels| pixels > MAX_SCREENSHOT_PIXELS)
    {
        return Err(Error::Fetch(
            "Browser screenshot exceeds the 50-million-pixel capture limit".into(),
        ));
    }
    let primary = filename(url);
    let tile_height = if options.tile_height == 0 {
        height
    } else {
        options.tile_height
    };
    let count = height.div_ceil(tile_height);
    if count > 128 {
        return Err(Error::Fetch("Browser screenshot exceeds 128 tiles".into()));
    }
    let mut result = Vec::new();
    let mut total = 0usize;
    for index in 0..count {
        let top = index * tile_height;
        let tile = (height - top).min(tile_height);
        let value = browser.call("Page.captureScreenshot", json!({"format":"jpeg","quality":quality,"captureBeyondViewport":true,"fromSurface":true,"clip":{"x":0,"y":top,"width":width,"height":tile,"scale":1}}))?;
        let encoded = value
            .get("data")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Fetch("Chromium returned no screenshot payload".into()))?;
        if encoded.len() > MAX_SCREENSHOT_BYTES * 4 / 3 + 4 {
            return Err(Error::Fetch("Browser screenshot exceeds 100 MiB".into()));
        }
        let mut bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|_| Error::Fetch("Invalid Chromium screenshot payload".into()))?;
        if options.tile_height == 0 && height > options.max_height {
            let image = image::ImageReader::with_format(
                crate::images::ImageBytes::new(&bytes),
                image::ImageFormat::Jpeg,
            )
            .decode()
            .map_err(|_| Error::Fetch("Cannot decode browser screenshot".into()))?;
            let image = image.resize(
                width as u32,
                options.max_height as u32,
                image::imageops::FilterType::Lanczos3,
            );
            let mut resized = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut resized, quality as u8)
                .encode_image(&image)
                .map_err(|_| Error::Fetch("Cannot resize browser screenshot".into()))?;
            bytes = resized;
        }
        total = total
            .checked_add(bytes.len())
            .ok_or_else(|| Error::Fetch("Browser screenshot size overflow".into()))?;
        if total > MAX_SCREENSHOT_BYTES {
            return Err(Error::Fetch("Browser screenshots exceed 100 MiB".into()));
        }
        let name = if index == 0 {
            primary.clone()
        } else {
            format!("{}--{index}.jpg", primary.trim_end_matches(".jpg"))
        };
        result.push(Asset { name, bytes });
    }
    Ok(Captured {
        assets: result,
        width,
        height,
    })
}

/// What a reader sees of the page now: its visible text's length in
/// characters (white space runs as one, at most a million) and its title.
fn shown_text(browser: &mut cdp::Browser) -> Result<(u64, String)> {
    let value = browser.evaluate("(() => { const text = ((document.body && document.body.innerText) || '').replace(/\\s+/g, ' ').trim(); let length = 0; for (const _ of text) { if (++length >= 1000000) break; } return { length, title: document.title || '' }; })()")?;
    Ok((
        value.get("length").and_then(Value::as_u64).unwrap_or(0),
        value
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
    ))
}

fn final_http_url(value: &str) -> Result<Url> {
    let url = Url::parse(value)
        .map_err(|_| Error::Fetch("Chromium returned an invalid final URL".into()))?;
    if !["http", "https"].contains(&url.scheme())
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(Error::Fetch(
            "Browser final document must be HTTP(S) without embedded credentials".into(),
        ));
    }
    Ok(url)
}

pub(crate) fn fetch(source: &str, cfg: &Value, screenshot: bool) -> Result<BrowserResponse> {
    let runtime = crate::BrowserRuntime::new(1)?;
    fetch_with_runtime(source, cfg, screenshot, Some(&runtime))
}

pub(crate) fn fetch_with_runtime(
    source: &str,
    cfg: &Value,
    screenshot: bool,
    runtime: Option<&crate::BrowserRuntime>,
) -> Result<BrowserResponse> {
    let Some(runtime) = runtime else {
        return fetch(source, cfg, screenshot);
    };
    let url = Url::parse(source).map_err(|_| Error::InvalidInput("Invalid browser URL".into()))?;
    let options = options::Options::from_config(cfg, &url, screenshot)?;
    let executable = discover_for(cfg).ok_or_else(|| {
        let configured = configured_executable(cfg);
        Error::Unsupported(missing_browser(
            configured
                .as_ref()
                .map(|(path, source, _)| (path.as_path(), *source)),
        ))
    })?;
    let shots = if screenshot {
        Shots::Output
    } else if runtime.compare_screenshots {
        Shots::Compare
    } else {
        Shots::None
    };
    let mut lease = runtime.pool.acquire(&executable, &url, cfg, &options)?;
    lease.browser().begin_page(&options)?;
    let result = fetch_page(source, cfg, shots, &url, &options, lease.browser());
    match result {
        Ok(mut response) => {
            if lease.finish().is_err() {
                let warnings = match &mut response {
                    BrowserResponse::Page(page) => &mut page.warnings,
                    BrowserResponse::Pdf(pdf) => &mut pdf.warnings,
                };
                warnings.push("Browser session cleanup failed; the completed response was retained and the process discarded.".into());
            }
            Ok(response)
        }
        Err(error) => Err(error),
    }
}

/// Why the browser could not navigate: Chromium's `net::ERR_*` name, which
/// says whether the name did not resolve, the connection was refused or reset,
/// the certificate failed or the site turned the browser away. Nothing but
/// that name is kept, so no address, header or credential can reach the
/// message.
/// A page with almost no text that runs a script: a challenge interstitial
/// rather than an error page with content of its own.
/// How long a page must stay quiet to count as settled: no request that can
/// change its DOM in flight and no DOM change (Playwright's `networkidle`
/// window).
const SETTLE_QUIET: Duration = Duration::from_millis(500);
/// Milliseconds since the page's DOM last changed. The first call in a
/// document starts watching it and answers 0.
const DOM_QUIET: &str = "(() => { try { const key = Symbol.for('markitai.domQuiet'); let state = window[key]; if (!state) { state = window[key] = { last: performance.now() }; new MutationObserver(() => { state.last = performance.now(); }).observe(document, { subtree: true, childList: true, characterData: true }); } return performance.now() - state.last; } catch (error) { return 0; } })()";

/// Wait for the page's scripts to finish rendering, at most `limit`
/// (`extra_wait_ms`): the wait ends once no document, script, XHR or fetch
/// request has been in flight and the DOM has not changed for
/// [`SETTLE_QUIET`]. Pictures, fonts, media and streams are not waited for,
/// so an open event stream cannot hold the page. A page complete at load
/// settles about half a second in; one still loading data keeps the bound.
/// Answers whether the page settled.
fn wait_until_settled(browser: &mut cdp::Browser, limit: Duration) -> Result<bool> {
    let deadline = Instant::now() + limit;
    loop {
        // No answer to go by: the network decides.
        let dom_quiet = browser
            .evaluate(DOM_QUIET)?
            .as_f64()
            .map_or(SETTLE_QUIET, |ms| {
                Duration::from_secs_f64(ms.max(0.0) / 1000.0)
            });
        if dom_quiet >= SETTLE_QUIET && browser.dom_requests_quiet_for() >= SETTLE_QUIET {
            return Ok(true);
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(false);
        }
        browser.pause((deadline - now).min(Duration::from_millis(50)))?;
    }
}

fn interstitial(browser: &mut cdp::Browser) -> Result<bool> {
    Ok(browser
        .evaluate("(() => { const t = (document.body && document.body.innerText || '').trim(); return t.length < 300 && document.scripts.length > 0; })()")?
        .as_bool()
        == Some(true))
}

fn navigation_failure(reason: &Value) -> String {
    match reason.as_str().map(str::trim).filter(|reason| {
        reason.len() <= 64
            && reason.strip_prefix("net::ERR_").is_some_and(|name| {
                !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            })
    }) {
        Some(reason) => format!("Browser navigation failed: {reason}"),
        None => "Browser navigation failed".into(),
    }
}

fn fetch_page(
    source: &str,
    cfg: &Value,
    shots: Shots,
    url: &Url,
    options: &options::Options,
    browser: &mut cdp::Browser,
) -> Result<BrowserResponse> {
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
        // Worded as the static route words it.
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
                state.as_str().is_some_and(|state| state != "loading") && browser.idle()
            }
            _ => state.as_str().is_some_and(|state| state != "loading"),
        };
        if browser.navigation_failed {
            return Err(Error::Fetch("Chromium page crashed".into()));
        }
        if ready {
            break;
        }
        browser.pause(Duration::from_millis(25))?;
    }
    // An interstitial answers 403, 429 or 503 with a nearly empty page whose
    // own script sets a cookie and loads the page again, as it expects of a
    // browser (Zhihu, Cloudflare's "Just a moment"). That reload is awaited
    // like any navigation the page makes; nothing is solved or forged.
    let mut challenge_interstitial = false;
    if browser
        .status
        .is_some_and(|status| matches!(status, 403 | 429 | 503))
        && interstitial(browser)?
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
                    .is_some_and(|state| state != "loading")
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
    let mut warnings = Vec::new();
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
        wait_until_settled(browser, Duration::from_millis(options.extra_wait))?;
    }
    // A page that fits the window has nothing below the fold to load. The
    // pause after scrolling back lets pictures scrolled into view paint, which
    // only a screenshot needs.
    if !options.skip_scroll {
        let paint = if shots == Shots::None { 0 } else { 800 };
        browser.evaluate(&format!("(async () => {{ let height = document.body?.scrollHeight || 0; if (height <= window.innerHeight) return true; for (let i=0;i<8;i++) {{ window.scrollTo(0,height); await new Promise(r=>setTimeout(r,600)); const next=document.body?.scrollHeight || 0; if(next===height) break; height=next; }} window.scrollTo(0,0); await new Promise(r=>setTimeout(r,{paint})); return true; }})()"))?;
    }
    let final_url = browser
        .evaluate("location.href")?
        .as_str()
        .ok_or_else(|| Error::Fetch("Chromium returned no final URL".into()))?
        .to_owned();
    final_http_url(&final_url)?;
    let mut screenshots = Vec::new();
    let mut compare = Vec::new();
    // What the page shows as its screenshots are taken: its text, title and
    // blocks, read in the same state just before.
    let mut shown = None;
    if shots != Shots::None {
        browser.deadline =
            Instant::now() + VIEW_TIMEOUT.min(Duration::from_millis(options.timeout));
        let text = shown_text(browser).ok();
        let blocks = browser.evaluate(PAGE_BLOCKS).ok();
        browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
        match capture(browser, options, url, shots == Shots::Compare) {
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
            // A compare screenshot that fails is only missing.
            Err(_) if shots == Shots::Compare => {}
            Err(error)
                if crate::config::enabled(cfg, "/screenshot/screenshot_only")
                    && !(crate::config::enabled(cfg, "/llm/enabled")
                        && crate::config::enabled(cfg, "/llm/pure")) =>
            {
                return Err(error);
            }
            Err(_) => {
                warnings.push("Browser screenshot failed; rendered text remains available.".into())
            }
        }
    }
    browser.deadline = Instant::now() + Duration::from_millis(options.timeout);
    // Flatten open shadow roots only after capture, so the screenshot retains
    // its original styling. Closed roots and browser-internal content stay opaque.
    // The kept page is the page as drawn: style rules a script inserted
    // through the CSSOM (CSS-in-JS, as on X) are written into their `<style>`
    // elements first, and constructed style sheets are added as elements.
    let page = browser.evaluate("(() => { const css=(sheet)=>{ try { return Array.from(sheet.cssRules,(rule)=>rule.cssText).join('\\n'); } catch (error) { return null; } }; const appendAdopted=(doc,sheets)=>{ for (const sheet of sheets||[]) { const text=css(sheet); if (text) { const style=doc.createElement('style'); style.textContent=text; (doc.head||doc.documentElement).appendChild(style); } } }; for (const style of document.querySelectorAll('style')) { if (!style.sheet) continue; const text=css(style.sheet); if (text!==null) style.textContent=text; } appendAdopted(document,document.adoptedStyleSheets); const roots=[document], flattened=new WeakSet(); let seen=0; while(roots.length) { const root=roots.pop(); const walker=document.createTreeWalker(root,NodeFilter.SHOW_ELEMENT); const hosts=[]; let node; while((node=walker.nextNode())) { if(++seen>200000) throw new Error('DOM limit'); if(node.shadowRoot && !flattened.has(node)) { flattened.add(node); hosts.push(node); } } for(const host of hosts) { appendAdopted(document,host.shadowRoot.adoptedStyleSheets); while(host.shadowRoot.firstChild) host.appendChild(host.shadowRoot.firstChild); roots.push(host); } } const html=(document.doctype?new XMLSerializer().serializeToString(document.doctype):'')+document.documentElement.outerHTML; if(html.length>52428800) throw new Error('DOM size limit'); return {html,title:document.title,url:location.href}; })()")?;
    let dom_url = page
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Fetch("Chromium returned no final URL".into()))?
        .to_owned();
    final_http_url(&dom_url)?;
    let final_url = if dom_url != final_url {
        // The page navigated between screenshot capture and DOM serialization:
        // keep the URL paired atomically with the serialized DOM and drop
        // mismatched screenshots/blocks.
        screenshots.clear();
        compare.clear();
        shown = None;
        dom_url
    } else {
        final_url
    };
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
    let x_video_script = if !html.contains("video/mp4")
        && Url::parse(&final_url)
            .ok()
            .and_then(|parsed| crate::formats::status_address(&parsed))
            .is_some()
    {
        browser.take_x_video_script()
    } else {
        None
    };
    // The page as the screenshots show it, judged with the markup it had
    // then (its widgets and site markers).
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
}

#[cfg(test)]
mod tests {
    use super::*;
    fn program(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    #[test]
    fn every_playwright_layout_is_found_in_its_cache() {
        // Linux arm64 and Intel macOS builds were missed before; on Windows
        // only the `.exe` layouts can be launched.
        for suffix in PLAYWRIGHT_EXECUTABLES {
            let cache = tempfile::tempdir().unwrap();
            let path = cache.path().join("chromium-1243").join(suffix);
            program(&path);
            let launchable = cfg!(not(windows)) || suffix.ends_with(".exe");
            assert_eq!(
                playwright_chromium(cache.path()),
                launchable.then_some(path),
                "{suffix}"
            );
        }
        let cache = tempfile::tempdir().unwrap();
        let suffix = if cfg!(windows) {
            "chrome-win64/chrome.exe"
        } else {
            "chrome-linux-arm64/chrome"
        };
        program(&cache.path().join("firefox-1543").join(suffix));
        assert_eq!(playwright_chromium(cache.path()), None);
        let newest = cache.path().join("chromium-1243").join(suffix);
        program(&cache.path().join("chromium-1200").join(suffix));
        program(&newest);
        assert_eq!(playwright_chromium(cache.path()), Some(newest));
    }
    #[test]
    fn a_missing_browser_names_the_configured_executable_that_is_not_one() {
        let configured = missing_browser(Some((Path::new("/opt/none/chrome"), "env")));
        assert!(
            configured.contains("MARKITAI_BROWSER_EXECUTABLE is /opt/none/chrome"),
            "{configured}"
        );
        let from_config = missing_browser(Some((Path::new("/opt/none/chrome"), "config")));
        assert!(
            from_config.contains("fetch.playwright.executable_path is /opt/none/chrome"),
            "{from_config}"
        );
        assert!(missing_browser(None).starts_with("Chromium is not installed"));
    }

    #[test]
    fn macos_app_bundle_resolution_and_detection_work_without_launching() {
        // Path traversal in Info.plist is rejected and falls back to stem on all platforms.
        assert_eq!(
            plist_bundle_executable("<key>CFBundleExecutable</key><string>../evil</string>"),
            None
        );
        // macOS `.app` bundle executables carry no Windows `.exe` extension, so
        // `launchable()` only recognizes them on Unix targets.
        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().unwrap();
            let app = dir.path().join("Google Chrome.app");
            let exe = app.join("Contents/MacOS/Google Chrome");
            program(&exe);
            std::fs::create_dir_all(app.join("Contents")).unwrap();
            std::fs::write(
                app.join("Contents/Info.plist"),
                r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key>
  <string>Google Chrome</string>
</dict></plist>"#,
            )
            .unwrap();
            assert_eq!(resolve_macos_app_bundle(&app), Some(exe.clone()));
            let detected = detected_app_browsers_in(&[dir.path().to_path_buf()]);
            assert_eq!(
                detected,
                vec![DetectedBrowserApp {
                    name: "Google Chrome".into(),
                    app_path: app,
                    executable_path: exe,
                }]
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn playwright_cache_can_skip_macos_app_bundles() {
        let cache = tempfile::tempdir().unwrap();
        let app_exe = cache.path().join("chromium-1243/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
        let shell_exe = cache
            .path()
            .join("chromium-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell");
        program(&app_exe);
        program(&shell_exe);
        assert_eq!(
            playwright_chromium_filtered(cache.path(), false),
            Some(app_exe)
        );
        assert_eq!(
            playwright_chromium_filtered(cache.path(), true),
            Some(shell_exe)
        );
    }
    #[test]
    fn a_navigation_failure_keeps_chromiums_reason_and_nothing_else() {
        assert_eq!(
            navigation_failure(&json!("net::ERR_NAME_NOT_RESOLVED")),
            "Browser navigation failed: net::ERR_NAME_NOT_RESOLVED"
        );
        for other in [
            json!("net::ERR_FAILED at https://user:secret@example.test/?token=x"),
            json!("see https://example.test/"),
            json!("net::ERR_\u{0}"),
            json!(format!("net::ERR_{}", "A".repeat(80))),
            json!(7),
            json!(null),
        ] {
            assert_eq!(navigation_failure(&other), "Browser navigation failed");
        }
    }

    #[test]
    fn screenshot_names_distinguish_queries_and_hash_routes_not_plain_anchors() {
        let base = filename(&Url::parse("https://example.com/a/b").unwrap());
        assert_eq!(base, "example.com_a_b.full.jpg");
        assert_eq!(
            base,
            filename(&Url::parse("https://example.com/a/b#heading").unwrap())
        );
        assert_ne!(
            base,
            filename(&Url::parse("https://example.com/a/b#/route").unwrap())
        );
        assert_ne!(
            filename(&Url::parse("https://example.com/a?x=1").unwrap()),
            filename(&Url::parse("https://example.com/a?x=2").unwrap())
        );
    }
    #[test]
    fn invalid_session_and_malformed_credentials_fail_before_browser_discovery() {
        let cfg = json!({"fetch":{"playwright":{"session_mode":"invalid"}}});
        assert!(
            fetch("http://127.0.0.1/", &cfg, false)
                .err()
                .unwrap()
                .to_string()
                .contains("session_mode")
        );
        let cfg = json!({"fetch":{"playwright":{"http_credentials":{"username":"private","password":123}}}});
        let error = fetch("http://127.0.0.1/", &cfg, false)
            .err()
            .unwrap()
            .to_string();
        assert!(!error.contains("private") && !error.contains("123"));
        assert!(http_credentials_configured(&cfg));
        assert!(!http_credentials_configured(&json!({})));
        assert!(!http_credentials_configured(
            &json!({"fetch":{"playwright":{"http_credentials":null}}})
        ));
    }

    #[test]
    fn redirected_documents_reject_embedded_credentials_and_non_http_schemes() {
        for target in [
            "https://user:private-value@example.test/",
            "https://user@example.test/",
            "file:///private/data",
        ] {
            let error = final_http_url(target).unwrap_err().to_string();
            assert!(!error.contains("private-value"));
        }
        assert!(final_http_url("https://example.test/page?token=private-value").is_ok());
    }

    #[test]
    fn status_skips_live_browser_inspection_when_attach_mode_is_off() {
        use std::cell::Cell;

        let sample_inventory = || attach::LiveBrowserInventory {
            live_browsers: vec![attach::LiveBrowserEndpoint {
                name: "Google Chrome".into(),
                port: 9222,
                ws_path: "/devtools/browser/test".into(),
                user_data_dir: PathBuf::from("/tmp/chrome-test"),
            }],
            permission_blocked: vec!["Brave Browser".into()],
            debugging_port_open: true,
        };

        for off_cfg in [
            json!({}),
            json!({"fetch": {"playwright": {"attach": "off"}}}),
        ] {
            let called = Cell::new(false);
            let st = status_with(&off_cfg, || {
                called.set(true);
                sample_inventory()
            });
            assert!(
                !called.get(),
                "attach=off must never inspect live browsers or sockets"
            );
            assert_eq!(st.attach_mode, "off");
            assert!(st.live_browsers.is_empty());
            assert!(st.attach_permission_blocked.is_empty());
            assert!(!st.attach_port_open);
        }

        for mode in ["fallback", "always"] {
            let called = Cell::new(false);
            let cfg = json!({"fetch": {"playwright": {"attach": mode}}});
            let st = status_with(&cfg, || {
                called.set(true);
                sample_inventory()
            });
            assert!(called.get(), "attach={mode} must inspect live browsers");
            assert_eq!(st.attach_mode, mode);
            assert_eq!(st.live_browsers.len(), 1);
            assert_eq!(st.live_browsers[0].name, "Google Chrome");
            assert_eq!(st.live_browsers[0].port, 9222);
            assert_eq!(st.attach_permission_blocked, ["Brave Browser"]);
            assert!(st.attach_port_open);
        }
    }
}
