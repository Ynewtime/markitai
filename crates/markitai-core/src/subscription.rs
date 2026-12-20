//! Optional subscription providers communicate with an installed official runtime.
mod copilot;
#[cfg(test)]
pub(crate) mod fake_runtime;
mod line;
#[cfg(test)]
mod no_runtimes;
mod process;
mod supervisor;
#[cfg(test)]
mod tests;

pub use copilot::{complete, models, status};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const COPILOT_PROTOCOL: u64 = 3;
pub const COPILOT_CLI_VERSION: &str = "1.0.90-2";

/// How an installed runtime's release compares with the one its adapter was
/// verified with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release {
    /// The verified release, or one its maker keeps compatible with it.
    Verified,
    /// Newer than the verified one: used, with a one-time warning. Each
    /// adapter still validates every message, so an incompatible change
    /// fails as a protocol error rather than passing unnoticed.
    Newer,
    /// Older than the verified one, or not a release number: refused.
    Older,
}

/// Compares dotted releases with an optional `-N` revision (`1.0.90-2`
/// comes after `1.0.90`), number by number. `same_line` names how many
/// leading numbers a newer release may share with the verified one and still
/// count as verified (Claude Code keeps its protocol within a minor line).
pub(crate) fn compare_release(installed: &str, verified: &str, same_line: usize) -> Release {
    let numbers = |text: &str| -> Option<Vec<u64>> {
        let (base, revision) = match text.split_once('-') {
            Some((base, revision)) => (base, Some(revision)),
            None => (text, None),
        };
        let mut numbers = base
            .split('.')
            .map(|part| {
                (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| part.parse::<u64>().ok())
                    .flatten()
            })
            .collect::<Option<Vec<u64>>>()?;
        if !(2..=3).contains(&numbers.len()) {
            return None;
        }
        numbers.resize(3, 0);
        numbers.push(match revision {
            Some(revision) => revision.parse::<u64>().ok()?,
            None => 0,
        });
        Some(numbers)
    };
    match (numbers(installed), numbers(verified)) {
        (Some(installed), Some(verified)) if installed >= verified => {
            if installed == verified
                || same_line > 0 && installed[..same_line] == verified[..same_line]
            {
                Release::Verified
            } else {
                Release::Newer
            }
        }
        _ => Release::Older,
    }
}

/// The one-time notice that a newer runtime release than the verified one
/// is in use, in the warnings of the first document that uses it.
pub(crate) fn note_newer_release(runtime: &'static str, installed: &str, verified: &str) {
    static NOTED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    if !crate::llm::document_scoped() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if noted.contains(&runtime) {
        return;
    }
    noted.push(runtime);
    crate::llm::note_document_warning(newer_release_message(runtime, installed, verified));
}

/// What `doctor` and the one-time warning say about a newer release.
pub fn newer_release_message(runtime: &str, installed: &str, verified: &str) -> String {
    format!(
        "{runtime} {installed} is newer than {verified}, the release this adapter was verified with; it is used, and every message it sends is still checked"
    )
}

/// Credentials are deliberately excluded from Debug and serialization.
#[derive(Clone)]
pub struct CopilotConfig {
    executable: PathBuf,
    environment: HashMap<String, String>,
    token: Option<String>,
}
impl CopilotConfig {
    pub fn from_env(env: &HashMap<String, String>) -> crate::Result<Self> {
        let executable = locate(
            env,
            "COPILOT_CLI_PATH",
            "copilot",
            "Copilot",
            "Copilot CLI is unavailable; install the supported official runtime",
        )?;
        let token = ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"]
            .iter()
            .find_map(|key| variable(env, key).filter(|value| !value.is_empty()))
            .map(str::to_owned);
        if token
            .as_ref()
            .is_some_and(|value| value.len() > 16 * 1024 || value.contains(['\r', '\n', '\0']))
        {
            return Err(crate::Error::InvalidInput(
                "Copilot credential is invalid or oversized".into(),
            ));
        }
        // Retain OS process prerequisites and the explicitly selected official auth
        // home. Other model-provider variables must not silently turn this into BYOK.
        let environment = retain(env, &["COPILOT_HOME", "COPILOT_CACHE_HOME"]);
        Ok(Self {
            executable,
            environment,
            token,
        })
    }
    pub fn executable(&self) -> &std::path::Path {
        &self.executable
    }
    pub(crate) fn into_executable(self) -> PathBuf {
        self.executable
    }
}

/// The value of `name` in `env`, matched as the platform matches variable
/// names: Windows ignores case, so `Path` answers for `PATH`.
pub(crate) fn variable<'a>(env: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name)
        .or_else(|| {
            cfg!(windows)
                .then(|| {
                    env.iter()
                        .find(|(key, _)| key.eq_ignore_ascii_case(name))
                        .map(|(_, value)| value)
                })
                .flatten()
        })
        .map(String::as_str)
}

/// Variables every official runtime needs to start and to find its own
/// configuration: the search path, home and temporary directories, locale.
const PROCESS_PREREQUISITES: &[&str] = &[
    "HOME",
    "PATH",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SystemRoot",
    "SYSTEMROOT",
    "WINDIR",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
];

/// Proxy variables forwarded to official runtimes so they can reach their
/// endpoints behind a local or corporate proxy. Never includes provider API
/// keys or base URLs. Node-based runtimes (`claude`, `copilot`, `cursor-agent`)
/// receive only `http(s)` proxy URLs (plus `NO_PROXY`/`no_proxy`) because
/// Node's HTTP stack does not support `socks*://` proxy endpoints.
const PROXY_PREREQUISITES: &[&str] = &[
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "https_proxy",
    "http_proxy",
    "all_proxy",
    "no_proxy",
];

fn is_proxy_url_var(name: &str) -> bool {
    matches!(
        name,
        "HTTPS_PROXY" | "HTTP_PROXY" | "ALL_PROXY" | "https_proxy" | "http_proxy" | "all_proxy"
    )
}

fn is_node_runtime(names: &[&str]) -> bool {
    names.iter().any(|&name| {
        matches!(
            name,
            "CLAUDE_CONFIG_DIR" | "COPILOT_HOME" | "CURSOR_CONFIG_DIR"
        )
    })
}

fn is_http_proxy_value(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return false;
    }
    match trimmed.split_once("://") {
        Some((scheme, _)) => {
            scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
        }
        None => true,
    }
}

/// What Windows command shims and Node.js runtimes also read: the command
/// processor, the extensions it searches, and the standard system folders.
/// None of these holds a credential.
const WINDOWS_PREREQUISITES: &[&str] = &[
    "PATHEXT",
    "ComSpec",
    "SystemDrive",
    "ProgramData",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramW6432",
    "CommonProgramFiles",
    "HOMEDRIVE",
    "HOMEPATH",
    "USERNAME",
    "COMPUTERNAME",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
];

/// The runtime environment: the process prerequisites and the runtime's own
/// `names`, each taken from `env` or else from this process.
pub(crate) fn retain(env: &HashMap<String, String>, names: &[&str]) -> HashMap<String, String> {
    let windows: &[&str] = if cfg!(windows) {
        WINDOWS_PREREQUISITES
    } else {
        &[]
    };
    let node_runtime = is_node_runtime(names);
    let mut environment = HashMap::new();
    for &name in PROCESS_PREREQUISITES
        .iter()
        .chain(PROXY_PREREQUISITES)
        .chain(windows)
        .chain(names)
    {
        if let Some(value) = variable(env, name)
            .map(str::to_owned)
            .or_else(|| std::env::var(name).ok())
        {
            if node_runtime && is_proxy_url_var(name) && !is_http_proxy_value(&value) {
                continue;
            }
            environment.insert(name.into(), value);
        }
    }
    environment
}

/// An official runtime: the path in `explicit`, else `program` on PATH. On
/// Windows both honour PATHEXT, so an npm `.cmd` shim is found and started
/// through the command processor. `label` names the runtime in errors and
/// `missing` says how to install it.
pub(crate) fn locate(
    env: &HashMap<String, String>,
    explicit: &str,
    program: &str,
    label: &str,
    missing: &'static str,
) -> crate::Result<PathBuf> {
    locate_any(env, explicit, &[program], label, missing)
}

/// An official runtime: the path in `explicit`, else the first of `programs` on PATH.
pub(crate) fn locate_any(
    env: &HashMap<String, String>,
    explicit: &str,
    programs: &[&str],
    label: &str,
    missing: &'static str,
) -> crate::Result<PathBuf> {
    use std::ffi::OsStr;
    let pathext = variable(env, "PATHEXT").map(OsStr::new);
    let path = match variable(env, explicit) {
        Some(path) => crate::process_groups::configured_program(Path::new(path), pathext),
        None => crate::process_groups::find_program(
            programs,
            variable(env, "PATH").map(OsStr::new),
            pathext,
        )
        .ok_or_else(|| crate::Error::Unsupported(missing.into()))?,
    };
    let executable = path
        .canonicalize()
        .map_err(|_| crate::Error::InvalidInput(format!("{label} executable is unavailable")))?;
    if !executable.is_file() {
        return Err(crate::Error::InvalidInput(format!(
            "{label} executable must be a regular file"
        )));
    }
    if cfg!(windows) && !crate::process_groups::launchable(&executable) {
        return Err(crate::Error::InvalidInput(format!(
            "{label} executable must be a .exe, .com, .bat or .cmd file"
        )));
    }
    Ok(crate::process_groups::plain(executable))
}

/// An official-runtime command found on PATH or at its configured location.
/// Presence is not verification of its version, protocol or login state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledRuntime {
    pub provider: &'static str,
    pub label: &'static str,
}

/// Look only for executable files. No command is started and no authentication
/// configuration, token or runtime state is read.
pub fn installed_runtimes(env: &HashMap<String, String>) -> Vec<InstalledRuntime> {
    [
        (
            "copilot",
            "Copilot CLI",
            "COPILOT_CLI_PATH",
            &["copilot"][..],
        ),
        ("claude", "Claude Code", "CLAUDE_CLI_PATH", &["claude"][..]),
        ("chatgpt", "Codex CLI", "CODEX_CLI_PATH", &["codex"][..]),
        (
            "cursor-agent",
            "Cursor CLI",
            "CURSOR_AGENT_CLI_PATH",
            &["cursor-agent", "agent"][..],
        ),
        ("agy", "Antigravity CLI", "AGY_CLI_PATH", &["agy"][..]),
    ]
    .into_iter()
    .filter_map(|(provider, label, explicit, programs)| {
        let path = if provider == "cursor-agent" {
            cursor_agent::locate(env).ok()?
        } else {
            locate_any(env, explicit, programs, label, "Runtime is not installed").ok()?
        };
        crate::process_groups::launchable(&path).then_some(InstalledRuntime { provider, label })
    })
    .collect()
}

/// A subscription runtime signed in on this machine, with the model automatic
/// detection and `markitai init` use for it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SignedIn {
    pub provider: &'static str,
    pub label: &'static str,
    pub model: String,
}

/// The subscription runtimes signed in on this machine, in order: Claude Code,
/// Copilot, then ChatGPT through Codex. Each runtime's default model is
/// resolved two-tier: local CLI config (`settings.json` / `config.json` /
/// `config.toml`, read-only `model` only) first, else the runtime's own
/// official flagship default. Each official runtime is asked for its own
/// sign-in status, at the same time; nothing reads a token or credential file.
/// A runtime that is missing, not signed in, signed in with an API key, too old
/// or failing counts as not signed in. The answer is kept for the process, per
/// environment.
pub fn signed_in(env: &HashMap<String, String>) -> Vec<SignedIn> {
    use sha2::{Digest, Sha256};
    static KNOWN: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Vec<SignedIn>>>> =
        std::sync::OnceLock::new();
    // The variables that choose a runtime, its home or its credential.
    let mut digest = Sha256::new();
    for name in [
        "PATH",
        "PATHEXT",
        "HOME",
        "USERPROFILE",
        "CLAUDE_CLI_PATH",
        "CLAUDE_CONFIG_DIR",
        "COPILOT_CLI_PATH",
        "COPILOT_HOME",
        "COPILOT_GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "CODEX_CLI_PATH",
        "CODEX_HOME",
        "CURSOR_AGENT_CLI_PATH",
        "CURSOR_CONFIG_DIR",
        "XDG_CONFIG_HOME",
        "AGY_CLI_PATH",
    ] {
        let value = env.get(name).map_or("", String::as_str);
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value.as_bytes());
    }
    let key = crate::hex(digest.finalize());
    let known = KNOWN.get_or_init(Default::default);
    if let Some(found) = known.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return found.clone();
    }
    let disk_fingerprint = (!cfg!(test)).then(|| signed_in_disk_fingerprint(env, &key));
    if let Some(fp) = disk_fingerprint.as_deref()
        && let Some(found) = read_signed_in_cache(fp)
    {
        known
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, found.clone());
        return found;
    }
    let timeout = Duration::from_secs(15);
    let (claude, copilot, chatgpt, cursor_agent, agy) = std::thread::scope(|scope| {
        let claude = scope.spawn(|| {
            let config = claude::Config::from_env(env).ok()?;
            claude::status(&config, timeout)
                .ok()
                .filter(|status| status.authenticated)
                .map(|_| SignedIn {
                    provider: "claude-agent",
                    label: "Claude Code",
                    model: claude::default_model(&config, timeout),
                })
        });
        let copilot = scope.spawn(|| {
            let config = CopilotConfig::from_env(env).ok()?;
            status(&config, timeout)
                .ok()
                .filter(|status| status.authenticated && status.details["auth_type"] != "api-key")
                .map(|_| SignedIn {
                    provider: "copilot",
                    label: "GitHub Copilot",
                    model: copilot::default_model(&config, timeout),
                })
        });
        let chatgpt = scope.spawn(|| {
            let config = chatgpt::Config::from_env(env).ok()?;
            chatgpt::status(&config, timeout)
                .ok()
                .filter(|status| status.authenticated)?;
            let model = chatgpt::default_model(&config, timeout).unwrap_or_else(|| {
                if crate::llm::document_scoped() {
                    crate::llm::note_document_warning(format!(
                        "Codex CLI is signed in but could not list models; falling back to chatgpt/{}",
                        chatgpt::FALLBACK_MODEL
                    ));
                }
                chatgpt::FALLBACK_MODEL.to_owned()
            });
            Some(SignedIn {
                provider: "chatgpt",
                label: "ChatGPT (Codex)",
                model: format!("chatgpt/{model}"),
            })
        });
        let cursor_agent = scope.spawn(|| {
            let config = cursor_agent::Config::from_env(env).ok()?;
            cursor_agent::status(&config, timeout)
                .ok()
                .filter(|status| status.authenticated)?;
            let model = cursor_agent::default_model(&config, timeout).unwrap_or_else(|| {
                if crate::llm::document_scoped() {
                    crate::llm::note_document_warning(
                        "Cursor CLI is signed in but could not list models; falling back to cursor-agent/auto".into(),
                    );
                }
                "cursor-agent/auto".to_owned()
            });
            Some(SignedIn {
                provider: "cursor-agent",
                label: "Cursor CLI",
                model,
            })
        });
        let agy = scope.spawn(|| {
            let config = agy::Config::from_env(env).ok()?;
            agy::status(&config, timeout)
                .ok()
                .filter(|status| status.authenticated)?;
            let Some(model) = agy::default_model(&config, timeout) else {
                if crate::llm::document_scoped() {
                    crate::llm::note_document_warning(
                        "Antigravity CLI is signed in but could not list models; skipping agy in automatic pool".into(),
                    );
                }
                return None;
            };
            Some(SignedIn {
                provider: "agy",
                label: "Antigravity CLI",
                model,
            })
        });
        (
            claude.join().ok().flatten(),
            copilot.join().ok().flatten(),
            chatgpt.join().ok().flatten(),
            cursor_agent.join().ok().flatten(),
            agy.join().ok().flatten(),
        )
    });
    let found: Vec<SignedIn> = [claude, copilot, chatgpt, cursor_agent, agy]
        .into_iter()
        .flatten()
        .collect();
    if let Some(fp) = disk_fingerprint.as_deref() {
        write_signed_in_cache(fp, &found);
    }
    known
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, found.clone());
    found
}

const SIGNED_IN_CACHE_TTL_SECS: u64 = 600;

#[derive(Serialize, Deserialize)]
struct SignedInCache {
    version: u32,
    fingerprint: String,
    recorded_at: u64,
    entries: Vec<CachedSignedIn>,
}

#[derive(Serialize, Deserialize)]
struct CachedSignedIn {
    provider: String,
    model: String,
}

fn signed_in_cache_path() -> PathBuf {
    crate::config::home().join("subscription-cache.json")
}

fn stat_token(path: &Path) -> String {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("{}:{}:{mtime}", path.display(), meta.len())
        }
        Err(_) => format!("{}:missing", path.display()),
    }
}

/// Stat-fingerprints the resolved subscription CLI binaries and their auth
/// directories so warm launches reuse `signed_in()` in <1 ms without spawning
/// `claude`/`copilot`/`codex`, while any install, upgrade or login invalidates
/// the entry immediately.
fn signed_in_disk_fingerprint(env: &HashMap<String, String>, env_key: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(env_key.as_bytes());
    for (explicit, programs, label) in [
        ("CLAUDE_CLI_PATH", &["claude"][..], "Claude"),
        ("COPILOT_CLI_PATH", &["copilot"][..], "Copilot"),
        ("CODEX_CLI_PATH", &["codex"][..], "Codex"),
        (
            "CURSOR_AGENT_CLI_PATH",
            &["cursor-agent", "agent"][..],
            "Cursor CLI",
        ),
        ("AGY_CLI_PATH", &["agy"][..], "Antigravity CLI"),
    ] {
        digest.update(b"\0");
        let located = if explicit == "CURSOR_AGENT_CLI_PATH" {
            cursor_agent::locate(env)
        } else {
            locate_any(env, explicit, programs, label, "")
        };
        if let Ok(path) = located {
            digest.update(stat_token(&path).as_bytes());
        } else {
            digest.update(b"none");
        }
    }
    let home = variable(env, "HOME")
        .or_else(|| variable(env, "USERPROFILE"))
        .map(PathBuf::from);
    let mut watch: Vec<PathBuf> = Vec::new();
    if let Some(dir) = variable(env, "CLAUDE_CONFIG_DIR").map(PathBuf::from) {
        watch.push(dir.join("settings.json"));
        watch.push(dir);
    } else if let Some(home) = &home {
        watch.push(home.join(".claude").join("settings.json"));
        watch.push(home.join(".claude"));
        watch.push(home.join(".claude.json"));
    }
    if let Some(dir) = variable(env, "CODEX_HOME").map(PathBuf::from) {
        watch.push(dir.join("auth.json"));
        watch.push(dir.join("config.toml"));
        watch.push(dir);
    } else if let Some(home) = &home {
        watch.push(home.join(".codex").join("auth.json"));
        watch.push(home.join(".codex").join("config.toml"));
        watch.push(home.join(".codex"));
    }
    if let Some(dir) = variable(env, "COPILOT_HOME").map(PathBuf::from) {
        watch.push(dir.join("config.json"));
        watch.push(dir);
    } else if let Some(home) = &home {
        watch.push(home.join(".config").join("gh").join("hosts.yml"));
        watch.push(home.join(".copilot").join("config.json"));
        watch.push(home.join(".copilot"));
    }
    if let Some(dir) = variable(env, "CURSOR_CONFIG_DIR").map(PathBuf::from) {
        watch.push(dir.join("cli-config.json"));
        watch.push(dir);
    } else {
        if let Some(home) = &home {
            watch.push(home.join(".cursor").join("cli-config.json"));
            watch.push(home.join(".cursor"));
        }
        if let Some(xdg) = variable(env, "XDG_CONFIG_HOME").map(PathBuf::from) {
            watch.push(xdg.join("cursor").join("cli-config.json"));
        }
    }
    if let Some(home) = &home {
        let agy_dir = home.join(".gemini").join("antigravity-cli");
        watch.push(agy_dir.join("settings.json"));
        watch.push(agy_dir);
    }
    for path in &watch {
        digest.update(b"\0");
        digest.update(stat_token(path).as_bytes());
    }
    crate::hex(digest.finalize())
}

fn read_signed_in_cache(fingerprint: &str) -> Option<Vec<SignedIn>> {
    let bytes = std::fs::read(signed_in_cache_path()).ok()?;
    let cached: SignedInCache = serde_json::from_slice(&bytes).ok()?;
    if cached.version != 1 || cached.fingerprint != fingerprint {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
    if now.saturating_sub(cached.recorded_at) > SIGNED_IN_CACHE_TTL_SECS {
        return None;
    }
    let mut out = Vec::with_capacity(cached.entries.len());
    for entry in cached.entries {
        let (provider, label) = match entry.provider.as_str() {
            "claude-agent" => ("claude-agent", "Claude Code"),
            "copilot" => ("copilot", "GitHub Copilot"),
            "chatgpt" => ("chatgpt", "ChatGPT (Codex)"),
            "cursor-agent" => ("cursor-agent", "Cursor CLI"),
            "agy" => ("agy", "Antigravity CLI"),
            _ => return None,
        };
        out.push(SignedIn {
            provider,
            label,
            model: entry.model,
        });
    }
    Some(out)
}

fn write_signed_in_cache(fingerprint: &str, found: &[SignedIn]) {
    write_signed_in_cache_at(&signed_in_cache_path(), fingerprint, found);
}

fn write_signed_in_cache_at(path: &Path, fingerprint: &str, found: &[SignedIn]) {
    let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) else {
        return;
    };
    let Some(dir) = path.parent() else {
        return;
    };
    if !dir.is_dir() {
        return;
    }
    let cache = SignedInCache {
        version: 1,
        fingerprint: fingerprint.to_owned(),
        recorded_at: now.as_secs(),
        entries: found
            .iter()
            .map(|entry| CachedSignedIn {
                provider: entry.provider.to_owned(),
                model: entry.model.clone(),
            })
            .collect(),
    };
    let Ok(bytes) = serde_json::to_vec(&cache) else {
        return;
    };
    let Ok(mut tmp) = tempfile::NamedTempFile::new_in(dir) else {
        return;
    };
    if crate::platform::restrict_to_owner(tmp.path()).is_err() {
        return;
    }
    if std::io::Write::write_all(&mut tmp, &bytes).is_err() {
        return;
    }
    let _ = crate::platform::persist(tmp, path);
}

#[derive(Clone, Debug, Serialize)]
pub struct AuthStatus {
    pub provider: &'static str,
    pub authenticated: bool,
    pub user: Option<String>,
    pub expires_at: Option<String>,
    pub error: Option<String>,
    pub details: serde_json::Value,
}
#[derive(Clone, Debug, Serialize)]
pub struct Model {
    pub model: String,
    pub label: String,
    pub supports_vision: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_efforts: Option<Vec<String>>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct UsageEvidence {
    /// One entry for each distinct runtime-reported API call, not an estimate.
    pub calls: Vec<ObservedCall>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ObservedCall {
    pub model: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    Authentication,
    Unsupported,
    Transport,
    Timeout,
    Cancelled,
    Protocol,
    Permission,
    ResourceLimit,
    Refusal,
    Truncated,
    RateLimit,
    InvalidRequest,
}
#[derive(Debug)]
pub struct Failure {
    pub kind: FailureKind,
    pub error: crate::Error,
    pub usage: UsageEvidence,
}
impl Failure {
    fn new(kind: FailureKind, message: &'static str) -> Self {
        Self {
            kind,
            error: crate::Error::Conversion(message.into()),
            usage: UsageEvidence::default(),
        }
    }
}
#[derive(Debug)]
pub struct Completion {
    pub text: String,
    pub usage: UsageEvidence,
}
/// Valid `reasoning_effort` values across Markitai deployments and official CLI adapters.
pub const REASONING_EFFORTS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

/// Validate a `reasoning_effort` value strictly against [`REASONING_EFFORTS`].
pub fn valid_reasoning_effort(value: &str) -> Option<&'static str> {
    let trimmed = value.trim();
    REASONING_EFFORTS
        .into_iter()
        .find(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

/// Sort and deduplicate reasoning effort strings in canonical [`REASONING_EFFORTS`] order.
pub(crate) fn sort_reasoning_efforts(efforts: &mut Vec<String>) {
    efforts.sort_by_key(|level| {
        REASONING_EFFORTS
            .iter()
            .position(|allowed| level.eq_ignore_ascii_case(allowed))
            .unwrap_or(usize::MAX)
    });
    efforts.dedup();
}

/// Where a subscription provider's default model / effort came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DefaultSource {
    LocalConfig,
    RuntimeDefault,
}

/// Two-tier resolved default model and reasoning effort for a subscription provider.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ProviderDefault {
    pub model: Option<String>,
    pub effort: Option<String>,
    pub source: Option<DefaultSource>,
}

const MAX_LOCAL_CONFIG_BYTES: u64 = 256 * 1024;

/// Read a small UTF-8 local CLI configuration file (at most 256 KiB). Callers
/// must extract only read-only `model` and `effort` fields and never inspect
/// credentials, hooks, MCP servers or tool permissions.
pub(crate) fn read_small_file(path: &Path) -> Option<String> {
    if !std::fs::metadata(path).ok()?.is_file() {
        return None;
    }
    let file = crate::platform::open_read(path, true).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_LOCAL_CONFIG_BYTES {
        return None;
    }
    let bytes = crate::platform::read_limited(file, MAX_LOCAL_CONFIG_BYTES).ok()??;
    String::from_utf8(bytes).ok()
}

pub struct Request<'a> {
    pub model: &'a str,
    pub system: &'a str,
    pub user: &'a str,
    pub images: &'a [(&'a str, &'a [u8])],
    pub reasoning_effort: Option<&'a str>,
    pub timeout: Duration,
    pub cancel: Option<&'a AtomicBool>,
}

pub use copilot::{
    REASONING_EFFORTS as COPILOT_REASONING_EFFORTS, models_with_default,
    valid_reasoning_effort as valid_copilot_reasoning_effort,
};

pub mod claude;

pub mod chatgpt;

pub mod cursor_agent;

pub mod agy;

#[cfg(test)]
mod tests_proxy_and_file {
    use super::*;

    #[test]
    fn retain_filters_socks_proxies_for_node_runtimes_only() {
        let env = HashMap::from([
            ("HTTPS_PROXY".into(), "socks5h://127.0.0.1:1080".into()),
            ("HTTP_PROXY".into(), "http://127.0.0.1:7890".into()),
            ("ALL_PROXY".into(), "socks5://127.0.0.1:1081".into()),
            ("NO_PROXY".into(), "localhost,127.0.0.1".into()),
            ("https_proxy".into(), "https://proxy.corp:8443".into()),
            ("http_proxy".into(), "socks://127.0.0.1:1082".into()),
            ("all_proxy".into(), "socks4://127.0.0.1:1083".into()),
            ("no_proxy".into(), ".internal.test".into()),
        ]);

        for node_names in [
            &["CLAUDE_CONFIG_DIR"][..],
            &["COPILOT_HOME", "COPILOT_CACHE_HOME"][..],
            &["CURSOR_CONFIG_DIR", "CURSOR_DATA_DIR", "XDG_CONFIG_HOME"][..],
        ] {
            let kept = retain(&env, node_names);
            assert!(
                !kept.contains_key("HTTPS_PROXY"),
                "node runtime must drop socks5h HTTPS_PROXY: {node_names:?}"
            );
            assert!(
                !kept.contains_key("ALL_PROXY"),
                "node runtime must drop socks5 ALL_PROXY: {node_names:?}"
            );
            assert!(
                !kept.contains_key("http_proxy"),
                "node runtime must drop socks http_proxy: {node_names:?}"
            );
            assert!(
                !kept.contains_key("all_proxy"),
                "node runtime must drop socks4 all_proxy: {node_names:?}"
            );
            assert_eq!(
                kept.get("HTTP_PROXY").map(String::as_str),
                Some("http://127.0.0.1:7890")
            );
            assert_eq!(
                kept.get("https_proxy").map(String::as_str),
                Some("https://proxy.corp:8443")
            );
            assert_eq!(
                kept.get("NO_PROXY").map(String::as_str),
                Some("localhost,127.0.0.1")
            );
            assert_eq!(
                kept.get("no_proxy").map(String::as_str),
                Some(".internal.test")
            );
        }

        for native_names in [&["CODEX_HOME"][..], &["XDG_CONFIG_HOME"][..]] {
            let kept = retain(&env, native_names);
            assert_eq!(
                kept.get("HTTPS_PROXY").map(String::as_str),
                Some("socks5h://127.0.0.1:1080")
            );
            assert_eq!(
                kept.get("ALL_PROXY").map(String::as_str),
                Some("socks5://127.0.0.1:1081")
            );
            assert_eq!(
                kept.get("HTTP_PROXY").map(String::as_str),
                Some("http://127.0.0.1:7890")
            );
            assert_eq!(
                kept.get("NO_PROXY").map(String::as_str),
                Some("localhost,127.0.0.1")
            );
        }
    }

    #[test]
    fn read_small_file_reads_regular_files_and_skips_directories_oversized_and_fifos() {
        let dir = tempfile::tempdir().unwrap();
        let ok_file = dir.path().join("settings.json");
        std::fs::write(&ok_file, "{\"model\":\"x\"}").unwrap();
        assert_eq!(
            read_small_file(&ok_file).as_deref(),
            Some("{\"model\":\"x\"}")
        );

        assert!(read_small_file(dir.path()).is_none());

        let big_file = dir.path().join("big.json");
        std::fs::write(&big_file, vec![b'a'; (MAX_LOCAL_CONFIG_BYTES as usize) + 1]).unwrap();
        assert!(read_small_file(&big_file).is_none());

        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            let fifo = dir.path().join("config.fifo");
            let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
            assert!(read_small_file(&fifo).is_none());

            let link = dir.path().join("fifo-link");
            std::os::unix::fs::symlink(&fifo, &link).unwrap();
            assert!(read_small_file(&link).is_none());
        }
    }
}
