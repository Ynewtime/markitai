//! Bounded document requests through an installed official Antigravity CLI (`agy`).

use super::supervisor::{Admission, Messages, ProcessFailure, Runtime};
use super::{
    AuthStatus, DefaultSource, FailureKind, Model, ProviderDefault, Release, Request,
    compare_release, note_newer_release,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Accepted `--effort` values for Antigravity CLI (`>= 1.5.25`, verified via `agy --help`).
pub const REASONING_EFFORTS: &[&str] = &["none", "low", "medium", "high", "xhigh", "max"];

/// Validate a `reasoning_effort` value against Antigravity CLI's accepted `--effort` levels.
pub fn valid_reasoning_effort(value: &str) -> Option<&'static str> {
    let trimmed = value.trim();
    REASONING_EFFORTS
        .iter()
        .copied()
        .find(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

/// The oldest verified SemVer release.
pub const CLI_VERSION: &str = "1.5.25";
const CATALOG_LIMIT: usize = 2 * 1024 * 1024;
const INPUT_LIMIT: usize = 10 * 1024 * 1024;
const TEXT_LIMIT: usize = 8 * 1024 * 1024;

const LOCKDOWN_SETTINGS: &[u8] = br#"{"agentMode":"","toolPermission":"strict","allowNonWorkspaceAccess":false,"disableSlashCommands":true,"modelProvider":"","permissions":{"allow":[],"ask":[],"deny":["command(*)","read_file(*)","write_file(*)","read_url(*)","execute_url(*)","mcp(*)","unsandboxed(*)"]}}"#;

/// Configuration contains paths only, never extracted subscription tokens or API keys.
#[derive(Clone)]
pub struct Config {
    executable: PathBuf,
    environment: HashMap<String, String>,
}
impl Config {
    pub fn from_env(env: &HashMap<String, String>) -> crate::Result<Self> {
        let executable = super::locate(
            env,
            "AGY_CLI_PATH",
            "agy",
            "Antigravity CLI",
            "The supported official Antigravity CLI is not installed",
        )?;
        // Retain only OS process/proxy prerequisites and XDG config home.
        // API-key and cloud-project overrides (`GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`,
        // `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`) are excluded.
        let environment = super::retain(env, &["XDG_CONFIG_HOME"]);
        Ok(Self {
            executable,
            environment,
        })
    }
    pub fn executable(&self) -> &Path {
        &self.executable
    }
    #[cfg(test)]
    pub(crate) fn environment(&self) -> &HashMap<String, String> {
        &self.environment
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TokenTotals {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub thinking_tokens: u64,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct UsageEvidence {
    pub aggregate: Option<TokenTotals>,
}
#[derive(Debug)]
pub struct Completion {
    pub text: String,
    pub usage: UsageEvidence,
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
impl From<ProcessFailure> for Failure {
    fn from(failure: ProcessFailure) -> Self {
        Self::new(failure.kind, failure.message)
    }
}

static RUNTIME: Runtime = Runtime {
    name: "agy",
    environment: &[],
    stderr_kept: 0,
    max_lines: 65_536,
    messages: Messages {
        unsupported: "Bounded Antigravity CLI process-tree cleanup is unavailable on this platform",
        cancelled: "Antigravity CLI request was cancelled",
        timeout: "Antigravity CLI runtime deadline exceeded; completion is unknown",
        malformed: "Antigravity CLI output is malformed or exceeds its limits",
        limit: "Antigravity CLI runtime resource limit exceeded",
        transport: "Antigravity CLI runtime process communication failed",
    },
    admission: Admission::new(),
};

fn protocol() -> Failure {
    Failure::new(
        FailureKind::Protocol,
        "Antigravity CLI returned an invalid or conflicting protocol response",
    )
}
fn limit() -> Failure {
    Failure::new(
        FailureKind::ResourceLimit,
        "Antigravity CLI request or response exceeds its resource limits",
    )
}

fn bounded_command(
    config: &Config,
    args: &[OsString],
    deadline: Instant,
    cancel: Option<&AtomicBool>,
    bound: usize,
) -> Result<(Vec<u8>, std::process::ExitStatus), Failure> {
    let mut child = RUNTIME.spawn(
        &config.executable,
        &config.environment,
        args,
        RUNTIME.workspace()?,
        deadline,
        cancel,
    )?;
    child.send(None, cancel)?;
    let mut output = Vec::new();
    while let Some(line) = child.next(cancel)? {
        if output.len().saturating_add(line.len()) > bound {
            return Err(limit());
        }
        output.extend_from_slice(&line);
    }
    let exit = child.finish(cancel)?;
    Ok((output, exit))
}

fn small_command(
    config: &Config,
    args: &[&str],
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<u8>, std::process::ExitStatus), Failure> {
    let args: Vec<OsString> = args.iter().map(OsString::from).collect();
    bounded_command(config, &args, deadline, cancel, 64 * 1024)
}

fn supported_version(version: &str) -> Option<Release> {
    let version = version.trim();
    (version.split('.').count() == 3)
        .then(|| compare_release(version, CLI_VERSION, 0))
        .filter(|release| *release != Release::Older)
}

fn version(
    config: &Config,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<(String, Release), Failure> {
    let (bytes, exit) = small_command(config, &["--version"], deadline, cancel)?;
    let installed = std::str::from_utf8(&bytes).map_err(|_| protocol())?.trim();
    let release = exit
        .success()
        .then(|| supported_version(installed))
        .flatten();
    let Some(release) = release else {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Installed Antigravity CLI is older than the supported release 1.5.25",
        ));
    };
    if release == Release::Newer {
        note_newer_release("Antigravity CLI", installed, CLI_VERSION);
    }
    Ok((installed.to_owned(), release))
}

/// The release the installed runtime reports, for diagnostics; nothing when unavailable.
pub fn reported_version(config: &Config, timeout: Duration) -> Option<String> {
    let deadline = RUNTIME.deadline(timeout).ok()?;
    let (bytes, _) = small_command(config, &["--version"], deadline, None).ok()?;
    let version = std::str::from_utf8(&bytes).ok()?.trim();
    (!version.is_empty()
        && version.len() <= 40
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')))
    .then(|| version.to_owned())
}

/// Subscription-only auth preflight via `agy usage --json`. Exits 0 only when signed in
/// with a Google subscription; MUST run before headless completion to prevent a 60s OAuth hang.
fn signed_in(
    config: &Config,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<bool, Failure> {
    let (bytes, exit) = small_command(config, &["usage", "--json"], deadline, cancel)?;
    if exit.success() {
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| protocol())?;
        if value.is_object() {
            return Ok(true);
        }
        return Err(protocol());
    }
    if exit.code() == Some(1) {
        return Ok(false);
    }
    Err(Failure::new(
        FailureKind::Authentication,
        "Official Antigravity CLI login status could not be verified",
    ))
}

pub fn status(config: &Config, timeout: Duration) -> Result<AuthStatus, Failure> {
    let deadline = RUNTIME.deadline(timeout)?;
    let (installed, release) = version(config, deadline, None)?;
    let authenticated = signed_in(config, deadline, None)?;
    Ok(AuthStatus {
        provider: "agy",
        authenticated,
        user: None,
        expires_at: None,
        error: (!authenticated)
            .then(|| "Antigravity CLI is not signed in with a Google subscription".into()),
        details: json!({
            "source": "official_cli",
            "cli_version": installed,
            "supported_from": CLI_VERSION,
            "newer_than_verified": release == Release::Newer,
            "native_adapter": true,
            "account_identity_available": false,
        }),
    })
}

/// Whether `name` is a safe Antigravity model slug (`gemini-3-1-pro`, `claude-sonnet-4-6`, ...).
/// Requires an ASCII alphanumeric start and rejects trailing `:` (e.g. `Warning:`).
pub fn valid_model(name: &str) -> bool {
    (1..=128).contains(&name.len())
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && !name.ends_with(':')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'))
}

/// Split a trailing `-<effort>` suffix from an Antigravity model slug
/// (e.g. `gemini-4-neon-high` -> `("gemini-4-neon", "high")`).
pub(crate) fn strip_slug_effort(slug: &str) -> Option<(&str, &'static str)> {
    const SUFFIXES: [(&str, &str); 6] = [
        ("-medium", "medium"),
        ("-xhigh", "xhigh"),
        ("-none", "none"),
        ("-high", "high"),
        ("-low", "low"),
        ("-max", "max"),
    ];
    for (suffix, effort) in SUFFIXES {
        if let Some(base) = slug.strip_suffix(suffix)
            && !base.is_empty()
            && valid_model(base)
        {
            return Some((base, effort));
        }
    }
    None
}

/// Parse two-column `<slug>  <display-name>` output from `agy models` into `Vec<Model>`,
/// collapsing effort-suffixed variants (`<base>-{low,medium,high,xhigh,...}`) into a
/// single base model with its exact `reasoning_efforts` list.
pub(crate) fn parse_models(text: &str) -> Vec<Model> {
    struct RawEntry {
        slug: String,
        label: String,
        effort: Option<&'static str>,
    }
    struct Group {
        base: String,
        entries: Vec<RawEntry>,
    }

    let mut seen = HashSet::new();
    let mut groups: Vec<Group> = Vec::new();
    let mut group_index: HashMap<String, usize> = HashMap::new();

    for raw in text.lines() {
        let segment = raw
            .rsplit('\r')
            .find(|part| !part.trim().is_empty())
            .unwrap_or(raw);
        let line = segment.trim();
        if line.is_empty()
            || line.starts_with("---")
            || line.starts_with("===")
            || line.starts_with("Available ")
            || line.ends_with(':')
        {
            continue;
        }
        let (slug, label) = if let Some((left, right)) = line.split_once('\t') {
            (left.trim(), right.trim())
        } else if let Some((left, right)) = line.split_once("  ") {
            (left.trim(), right.trim())
        } else if !line.contains(char::is_whitespace) {
            (line, line)
        } else {
            continue;
        };
        if slug.eq_ignore_ascii_case("model")
            || slug.eq_ignore_ascii_case("models")
            || slug.eq_ignore_ascii_case("slug")
            || slug.eq_ignore_ascii_case("id")
            || !valid_model(slug)
        {
            continue;
        }
        if !seen.insert(slug.to_owned()) {
            continue;
        }
        let clean_label = if label.is_empty() {
            slug.to_owned()
        } else {
            label.to_owned()
        };
        let (base, effort) = match strip_slug_effort(slug) {
            Some((b, e)) => (b.to_owned(), Some(e)),
            None => (slug.to_owned(), None),
        };
        let idx = *group_index.entry(base.clone()).or_insert_with(|| {
            let i = groups.len();
            groups.push(Group {
                base,
                entries: Vec::new(),
            });
            i
        });
        groups[idx].entries.push(RawEntry {
            slug: slug.to_owned(),
            label: clean_label,
            effort,
        });
    }

    let catalog_has_effort_variants = groups
        .iter()
        .any(|g| g.entries.len() >= 2 && g.entries.iter().any(|e| e.effort.is_some()));

    let mut models = Vec::with_capacity(groups.len());
    for group in groups {
        if group.entries.len() >= 2 && group.entries.iter().any(|e| e.effort.is_some()) {
            let mut efforts: Vec<String> = group
                .entries
                .iter()
                .filter_map(|e| e.effort.map(str::to_owned))
                .collect();
            super::sort_reasoning_efforts(&mut efforts);
            let label = group
                .entries
                .iter()
                .find(|e| e.effort.is_none())
                .map(|e| e.label.clone())
                .unwrap_or_else(|| {
                    let candidate = split_trailing_effort(&group.entries[0].label).0;
                    if candidate.is_empty() {
                        group.base.clone()
                    } else {
                        candidate.to_owned()
                    }
                });
            models.push(Model {
                model: format!("agy/{}", group.base),
                label,
                supports_vision: false,
                reasoning_efforts: Some(efforts),
            });
        } else if let Some(entry) = group.entries.into_iter().next() {
            models.push(Model {
                model: format!("agy/{}", entry.slug),
                label: entry.label,
                supports_vision: false,
                reasoning_efforts: catalog_has_effort_variants.then(Vec::new),
            });
        }
    }
    models
}

/// Tier 1 local CLI config: read-only bounded (256 KiB) `~/.gemini/antigravity-cli/settings.json`,
/// extracting ONLY the `model` display label. Never reads credentials, hooks, or MCP servers.
pub(crate) fn local_config(config: &Config) -> Option<String> {
    let home = super::variable(&config.environment, "HOME")
        .or_else(|| super::variable(&config.environment, "USERPROFILE"))
        .filter(|v| !v.is_empty())?;
    let path = PathBuf::from(home)
        .join(".gemini")
        .join("antigravity-cli")
        .join("settings.json");
    let text = super::read_small_file(&path)?;
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) else {
        return None;
    };
    let label = map.get("model")?.as_str()?.trim();
    (!label.is_empty() && label.len() <= 256 && !label.chars().any(char::is_control))
        .then(|| label.to_owned())
}

/// Match a `settings.json` `model` display label (e.g. `"Gemini 4 Hydrogen (Medium)"`)
/// back to a slug in `agy models`, extracting a trailing parenthesized effort level
/// ONLY when stripping that suffix is what matches a base catalog entry.
pub(crate) fn match_local_model(
    raw_label: &str,
    models: &[Model],
) -> (Option<String>, Option<String>) {
    let trimmed = raw_label.trim();

    // 1. Direct match on full label or slug (including `agy/<slug>`):
    // do not infer an effort when the catalog entry's own label/slug already matches verbatim.
    let stripped = trimmed.strip_prefix("agy/").unwrap_or(trimmed);
    if let Some(found) = models.iter().find(|m| {
        m.label.eq_ignore_ascii_case(trimmed)
            || m.model.eq_ignore_ascii_case(trimmed)
            || m.model
                .strip_prefix("agy/")
                .is_some_and(|slug| slug.eq_ignore_ascii_case(stripped))
    }) {
        return (Some(found.model.clone()), None);
    }
    // 2. Match base label after stripping trailing parenthesized effort (e.g. "(High)").
    let (base, effort) = split_trailing_effort(trimmed);
    if let Some(eff) = effort
        && let Some(found) = models.iter().find(|m| {
            m.label.eq_ignore_ascii_case(base)
                || m.model
                    .strip_prefix("agy/")
                    .is_some_and(|slug| slug.eq_ignore_ascii_case(base))
        })
    {
        let accepted = found
            .reasoning_efforts
            .as_ref()
            .is_none_or(|allowed| allowed.iter().any(|level| level == &eff));
        return (Some(found.model.clone()), accepted.then_some(eff));
    }
    // 3. Match a concrete effort-suffixed slug (e.g. "gemini-4-neon-high" or "agy/gemini-4-neon-high")
    // back to its collapsed base model + extracted effort.
    if let Some((base_slug, eff)) = strip_slug_effort(stripped)
        && let Some(found) = models.iter().find(|m| {
            m.model
                .strip_prefix("agy/")
                .is_some_and(|slug| slug.eq_ignore_ascii_case(base_slug))
        })
    {
        let accepted = found
            .reasoning_efforts
            .as_ref()
            .is_none_or(|allowed| allowed.iter().any(|level| level == eff));
        return (Some(found.model.clone()), accepted.then(|| eff.to_owned()));
    }
    (None, None)
}

fn split_trailing_effort(label: &str) -> (&str, Option<String>) {
    if let Some(without_close) = label.strip_suffix(')')
        && let Some(open) = without_close.rfind('(')
    {
        let inside = without_close[open + 1..].trim();
        if let Some(valid) = valid_reasoning_effort(inside) {
            return (label[..open].trim(), Some(valid.to_owned()));
        }
    }
    (label, None)
}

pub fn models_with_default(
    config: &Config,
    timeout: Duration,
) -> Result<(Vec<Model>, ProviderDefault), Failure> {
    let deadline = RUNTIME.deadline(timeout)?;
    version(config, deadline, None)?;
    if !signed_in(config, deadline, None)? {
        return Err(Failure::new(
            FailureKind::Authentication,
            "Antigravity CLI is not signed in with a Google subscription",
        ));
    }
    let args = [OsString::from("models")];
    let (bytes, exit) = bounded_command(config, &args, deadline, None, CATALOG_LIMIT)?;
    if !exit.success() {
        return Err(Failure::new(
            FailureKind::Transport,
            "Antigravity CLI could not list models",
        ));
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| protocol())?;
    let models = parse_models(text);
    let defaults = if let Some(raw_label) = local_config(config)
        && let (Some(matched), effort) = match_local_model(&raw_label, &models)
    {
        ProviderDefault {
            model: Some(matched),
            effort,
            source: Some(DefaultSource::LocalConfig),
        }
    } else if let Some(first) = models.first() {
        ProviderDefault {
            model: Some(first.model.clone()),
            effort: None,
            source: Some(DefaultSource::RuntimeDefault),
        }
    } else {
        ProviderDefault::default()
    };
    Ok((models, defaults))
}

pub fn models(config: &Config, timeout: Duration) -> Result<Vec<Model>, Failure> {
    models_with_default(config, timeout).map(|(models, _)| models)
}

/// Resolve the default model (with `agy/` prefix): Tier 1 local `settings.json` matched
/// against `agy models`, else Tier 2 first listed model from `agy models`. If model
/// listing fails transiently while `settings.json` already names a valid slug, use it.
pub fn default_model(config: &Config, timeout: Duration) -> Option<String> {
    if let Ok((_, defaults)) = models_with_default(config, timeout)
        && defaults.model.is_some()
    {
        return defaults.model;
    }
    let raw = local_config(config)?;
    let slug = raw.strip_prefix("agy/").unwrap_or(&raw);
    valid_model(slug).then(|| format!("agy/{slug}"))
}

fn parse_usage(value: &Value) -> Result<Option<TokenTotals>, Failure> {
    let Some(usage) = value.get("usage").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(map) = usage.as_object() else {
        return Err(protocol());
    };
    let count = |key: &str| -> Result<u64, Failure> {
        match map.get(key).filter(|v| !v.is_null()) {
            Some(v) => v
                .as_u64()
                .filter(|n| *n <= 9_007_199_254_740_991)
                .ok_or_else(protocol),
            None => Ok(0),
        }
    };
    Ok(Some(TokenTotals {
        input_tokens: count("input_tokens")?,
        output_tokens: count("output_tokens")?,
        cached_input_tokens: count("cache_read_tokens")?,
        thinking_tokens: count("thinking_tokens")?,
    }))
}

fn json_line(value: &Value) -> Result<Vec<u8>, Failure> {
    let mut bytes = serde_json::to_vec(value).map_err(|_| protocol())?;
    bytes.push(b'\n');
    if bytes.len() > INPUT_LIMIT {
        return Err(limit());
    }
    Ok(bytes)
}

fn combine_prompt(system: &str, user: &str) -> String {
    if system.is_empty() {
        user.to_owned()
    } else {
        format!("{system}\n\n{user}")
    }
}

pub fn complete(config: &Config, request: Request<'_>) -> Result<Completion, Failure> {
    if !request.images.is_empty() {
        return Err(Failure {
            kind: FailureKind::Unsupported,
            error: crate::Error::Unsupported(
                "Antigravity CLI headless mode does not support image attachments; use a vision-capable model"
                    .into(),
            ),
            usage: UsageEvidence::default(),
        });
    }
    if request.system.len() > TEXT_LIMIT || request.user.len() > TEXT_LIMIT {
        return Err(limit());
    }
    let model = request.model.strip_prefix("agy/").unwrap_or(request.model);
    if !valid_model(model) {
        return Err(Failure::new(
            FailureKind::InvalidRequest,
            "Antigravity CLI model identifier is invalid",
        ));
    }
    let effort = match request.reasoning_effort {
        None => None,
        Some(value) => Some(valid_reasoning_effort(value).ok_or_else(|| {
            Failure::new(
                FailureKind::InvalidRequest,
                "Antigravity CLI reasoning_effort must be one of: none, low, medium, high, xhigh, max",
            )
        })?),
    };
    let content = combine_prompt(request.system, request.user);
    let payload = json_line(&json!({
        "event": "user",
        "message": { "content": content }
    }))?;

    let deadline = RUNTIME.deadline(request.timeout)?;
    version(config, deadline, request.cancel)?;
    // Mandatory preflight: `agy --print`/stream-json hangs for 60s on OAuth when signed out.
    if !signed_in(config, deadline, request.cancel)? {
        return Err(Failure::new(
            FailureKind::Authentication,
            "Antigravity CLI is not signed in with a Google subscription",
        ));
    }

    let workspace = RUNTIME.workspace()?;
    let lockdown = workspace
        .file("lockdown.json", LOCKDOWN_SETTINGS)
        .map_err(|_| protocol())?;
    // Antigravity CLI accepts `--model <base> --effort <level>` as well as legacy
    // concrete variant slugs (`--model gemini-4-neon-high`). When an explicit
    // `reasoning_effort` is given alongside a legacy suffixed slug, strip the
    // suffix so the explicit `--effort` cleanly overrides it without conflict.
    let cli_model = if effort.is_some()
        && let Some((base, _)) = strip_slug_effort(model)
    {
        base
    } else {
        model
    };
    let mut args: Vec<OsString> = vec![
        "--input-format".into(),
        "stream-json".into(),
        "--output-format".into(),
        "stream-json".into(),
        "--disable-slash-commands".into(),
        "--sandbox".into(),
        "--settings".into(),
        lockdown.into_os_string(),
        "--model".into(),
        cli_model.into(),
    ];
    if let Some(level) = effort {
        args.push("--effort".into());
        args.push(level.into());
    }
    let mut process = RUNTIME.spawn(
        &config.executable,
        &config.environment,
        &args,
        workspace,
        deadline,
        request.cancel,
    )?;
    process.send(Some(payload), request.cancel)?;
    process.send(None, request.cancel)?;

    let mut usage = UsageEvidence::default();
    let result = (|| {
        let mut terminal: Option<String> = None;
        while let Some(bytes) = process.next(request.cancel)? {
            let value: Value = serde_json::from_slice(&bytes).map_err(|_| protocol())?;
            if terminal.is_some() {
                return Err(protocol());
            }
            let event = value
                .get("event")
                .or_else(|| value.get("type"))
                .and_then(Value::as_str);
            match event {
                Some("init") => {}
                Some("step_update") => {
                    let step_type = value.get("step_type").and_then(Value::as_str);
                    let has_subagent = value.get("subagent_info").is_some_and(|v| !v.is_null());
                    let has_tool_name = value
                        .get("tool_name")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty());
                    if step_type == Some("tool") || has_subagent || has_tool_name {
                        // Fail-closed: returning Err drops `process` and kills the process tree.
                        return Err(Failure::new(
                            FailureKind::Permission,
                            "Antigravity CLI attempted an unrequested tool or subagent",
                        ));
                    }
                    if !matches!(
                        step_type,
                        Some("user_input" | "agent_response" | "checkpoint")
                    ) {
                        return Err(protocol());
                    }
                }
                Some("result") => {
                    if let Some(totals) = parse_usage(&value)? {
                        usage.aggregate = Some(totals);
                    }
                    let status = value.get("status").and_then(Value::as_str);
                    let error_text = value
                        .get("error")
                        .filter(|v| !v.is_null())
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let status_ok = status.is_none_or(|s| {
                        matches!(
                            s.to_ascii_uppercase().as_str(),
                            "OK" | "SUCCESS" | "COMPLETED"
                        )
                    });
                    if error_text.is_some() || !status_ok {
                        let detail = error_text.unwrap_or("").to_ascii_lowercase();
                        let kind = if detail.contains("auth")
                            || detail.contains("sign in")
                            || detail.contains("login")
                        {
                            FailureKind::Authentication
                        } else if detail.contains("rate limit")
                            || detail.contains("quota")
                            || detail.contains("429")
                        {
                            FailureKind::RateLimit
                        } else if detail.contains("unknown model") || detail.contains("not found") {
                            FailureKind::Unsupported
                        } else {
                            FailureKind::Transport
                        };
                        return Err(Failure::new(
                            kind,
                            "Antigravity CLI reported an unsuccessful completion",
                        ));
                    }
                    let text = value
                        .get("response")
                        .and_then(Value::as_str)
                        .ok_or_else(protocol)?;
                    if text.len() > TEXT_LIMIT || text.contains('\0') {
                        return Err(limit());
                    }
                    terminal = Some(text.to_owned());
                }
                _ => return Err(protocol()),
            }
        }
        let exit = process.finish(request.cancel)?;
        if !exit.success() {
            return Err(Failure::new(
                FailureKind::Transport,
                "Antigravity CLI exited with an error",
            ));
        }
        terminal.ok_or_else(protocol)
    })();
    match result {
        Ok(text) => Ok(Completion { text, usage }),
        Err(mut failure) => {
            failure.usage = usage;
            Err(failure)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_list_parser_reads_two_column_output() {
        let output = "\
MODEL                  DISPLAY NAME
Warning:               update available
Note:                  ignoring banner
gemini-4-hydrogen      Gemini 4 Hydrogen
claude-opus-4-6        Claude Opus 4.6 (Thinking)
gpt-oss-120b\tGPT OSS 120B
";
        let parsed = parse_models(output);
        let pairs: Vec<_> = parsed
            .iter()
            .map(|m| (m.model.as_str(), m.label.as_str(), m.supports_vision))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("agy/gemini-4-hydrogen", "Gemini 4 Hydrogen", false),
                ("agy/claude-opus-4-6", "Claude Opus 4.6 (Thinking)", false),
                ("agy/gpt-oss-120b", "GPT OSS 120B", false),
            ]
        );
        assert!(!valid_model("Warning:"));
        assert!(!valid_model(".hidden"));
        assert!(!valid_model("-flag"));
    }

    #[test]
    fn local_settings_display_label_maps_back_to_slug_and_effort() {
        let models = parse_models(
            "gemini-4-hydrogen  Gemini 4 Hydrogen\nclaude-opus-4-6  Claude Opus 4.6 (Thinking)\ngemini-x-high  Gemini X (High)\n",
        );
        assert_eq!(
            match_local_model("Gemini 4 Hydrogen (Medium)", &models),
            (Some("agy/gemini-4-hydrogen".into()), Some("medium".into()))
        );
        assert_eq!(
            match_local_model("Claude Opus 4.6 (Thinking) (High)", &models),
            (Some("agy/claude-opus-4-6".into()), Some("high".into()))
        );
        // Step-1 exact catalog label match does NOT infer an extra effort when the
        // catalog label itself already encodes `(High)`.
        assert_eq!(
            match_local_model("Gemini X (High)", &models),
            (Some("agy/gemini-x-high".into()), None)
        );
        assert_eq!(
            match_local_model("Gemini 4 Hydrogen", &models),
            (Some("agy/gemini-4-hydrogen".into()), None)
        );
        // `minimal` is not accepted by `agy --effort`, so step-2 must not infer it.
        assert_eq!(
            match_local_model("Gemini 4 Hydrogen (Minimal)", &models),
            (None, None)
        );
        assert_eq!(
            match_local_model("Unknown Model (Low)", &models),
            (None, None)
        );
    }

    fn fake_env(root: &Path, scenario: &Value) -> HashMap<String, String> {
        super::super::fake_runtime::install_agy(root, scenario);
        HashMap::from([
            (
                "AGY_CLI_PATH".into(),
                super::super::fake_runtime::program()
                    .to_string_lossy()
                    .into_owned(),
            ),
            ("HOME".into(), root.to_string_lossy().into_owned()),
            ("USERPROFILE".into(), root.to_string_lossy().into_owned()),
            ("PATH".into(), std::env::var("PATH").unwrap_or_default()),
            ("GEMINI_API_KEY".into(), "gemini-must-strip".into()),
            ("GOOGLE_CLOUD_PROJECT".into(), "proj-must-strip".into()),
            ("GOOGLE_CLOUD_LOCATION".into(), "us-central1".into()),
            (
                "GOOGLE_APPLICATION_CREDENTIALS".into(),
                "/tmp/creds.json".into(),
            ),
            ("HTTPS_PROXY".into(), "http://127.0.0.1:9999".into()),
        ])
    }

    #[test]
    fn config_strips_google_api_env_and_retains_proxy_variables() {
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(root.path(), &json!({"name":"ok"}));
        let cfg = Config::from_env(&env).unwrap();
        for forbidden in [
            "GEMINI_API_KEY",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION",
            "GOOGLE_APPLICATION_CREDENTIALS",
        ] {
            assert!(!cfg.environment().contains_key(forbidden), "{forbidden}");
        }
        assert_eq!(
            cfg.environment().get("HTTPS_PROXY").map(String::as_str),
            Some("http://127.0.0.1:9999")
        );
    }

    #[test]
    fn status_models_completion_preflight_and_fail_closed_guards_work_end_to_end() {
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(root.path(), &json!({"name":"ok"}));
        let cfg = Config::from_env(&env).unwrap();

        let auth = status(&cfg, Duration::from_secs(10)).unwrap();
        assert!(auth.authenticated);
        assert_eq!(auth.user, None);

        // Tier 2 default, then Tier 1 settings.json override.
        let (list, defaults) = models_with_default(&cfg, Duration::from_secs(10)).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(defaults.model.as_deref(), Some("agy/gemini-4-hydrogen"));
        assert_eq!(defaults.source, Some(DefaultSource::RuntimeDefault));

        // Completion with --effort and lockdown settings verification.
        let done = complete(
            &cfg,
            Request {
                model: "agy/gemini-4-hydrogen",
                system: "Clean Markdown.",
                user: "Hello agy",
                images: &[],
                reasoning_effort: Some("medium"),
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap();
        assert_eq!(done.text, "Complete Antigravity authored document.");
        assert_eq!(done.usage.aggregate.as_ref().unwrap().input_tokens, 16);
        assert_eq!(done.usage.aggregate.as_ref().unwrap().output_tokens, 9);
        assert_eq!(done.usage.aggregate.as_ref().unwrap().thinking_tokens, 3);
        let observed: Value = serde_json::from_slice(
            &std::fs::read(
                root.path()
                    .join(".gemini")
                    .join("antigravity-cli")
                    .join("observed.json"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(observed["model"], "gemini-4-hydrogen");
        assert_eq!(observed["effort"], "medium");
        assert_eq!(observed["https_proxy"], "http://127.0.0.1:9999");

        // Image rejection.
        let img_err = complete(
            &cfg,
            Request {
                model: "agy/gemini-4-hydrogen",
                system: "",
                user: "Describe",
                images: &[("image/png", &[1, 2, 3])],
                reasoning_effort: None,
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap_err();
        assert_eq!(img_err.kind, FailureKind::Unsupported);
        assert!(matches!(
            img_err.error,
            crate::Error::Unsupported(ref msg)
                if msg == "Antigravity CLI headless mode does not support image attachments; use a vision-capable model"
        ));

        // Fail-closed on tool step_update.
        super::super::fake_runtime::install_agy(root.path(), &json!({"name":"tool_step"}));
        let tool_err = complete(
            &cfg,
            Request {
                model: "agy/gemini-4-hydrogen",
                system: "",
                user: "hi",
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(5),
                cancel: None,
            },
        )
        .unwrap_err();
        assert_eq!(tool_err.kind, FailureKind::Permission);

        // Fail-closed on subagent_info step_update.
        super::super::fake_runtime::install_agy(root.path(), &json!({"name":"subagent_step"}));
        let sub_err = complete(
            &cfg,
            Request {
                model: "agy/gemini-4-hydrogen",
                system: "",
                user: "hi",
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(5),
                cancel: None,
            },
        )
        .unwrap_err();
        assert_eq!(sub_err.kind, FailureKind::Permission);

        // Signed-out preflight fails fast with Authentication (never hits 60s OAuth hang!).
        super::super::fake_runtime::install_agy(root.path(), &json!({"name":"signed_out"}));
        let preflight_err = complete(
            &cfg,
            Request {
                model: "agy/gemini-4-hydrogen",
                system: "",
                user: "hi",
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(5),
                cancel: None,
            },
        )
        .unwrap_err();
        assert_eq!(preflight_err.kind, FailureKind::Authentication);

        // Unsupported per-provider reasoning_effort fails before spawning agy.
        for rejected in ["minimal", "extreme"] {
            let err = complete(
                &cfg,
                Request {
                    model: "agy/gemini-4-hydrogen",
                    system: "",
                    user: "hi",
                    images: &[],
                    reasoning_effort: Some(rejected),
                    timeout: Duration::from_secs(5),
                    cancel: None,
                },
            )
            .unwrap_err();
            assert_eq!(err.kind, FailureKind::InvalidRequest, "{rejected}");
        }

        // Older SemVer rejected.
        super::super::fake_runtime::install_agy(
            root.path(),
            &json!({"name":"ok","version":"1.5.24"}),
        );
        let old_err = status(&cfg, Duration::from_secs(5)).unwrap_err();
        assert_eq!(old_err.kind, FailureKind::Unsupported);
    }

    #[test]
    fn collapses_effort_variants_resolves_local_config_and_keeps_legacy_slugs_working() {
        let real_output = "\
gemini-4-neon-high             Gemini 4 Neon (High)
gemini-4-neon-xhigh            Gemini 4 Neon (XHigh)
gemini-4-neon-medium           Gemini 4 Neon (Medium)
gemini-4-neon-low              Gemini 4 Neon (Low)
gemini-4-carbon-medium         Gemini 4 Carbon (Medium)
gemini-4-carbon-high           Gemini 4 Carbon (High)
gemini-4-carbon-low            Gemini 4 Carbon (Low)
gemini-4-hydrogen-high         Gemini 4 Hydrogen (High)
gemini-4-hydrogen-xhigh        Gemini 4 Hydrogen (XHigh)
gemini-4-hydrogen-medium       Gemini 4 Hydrogen (Medium)
gemini-4-hydrogen-low          Gemini 4 Hydrogen (Low)
gemini-pro-orchestrator-neon   Orchestrator (Neon)
gemini-pro-orchestrator        Orchestrator (Carbon)
gemini-pro-orchestrator-argon  Orchestrator (Argon)
claude-opus-5-5-low            Claude Opus 5.5 (Low)
claude-opus-5-5-medium         Claude Opus 5.5 (Medium)
claude-opus-5-5-high           Claude Opus 5.5 (High)
claude-sonnet-5-5-low          Claude Sonnet 5.5 (Low)
claude-sonnet-5-5-medium       Claude Sonnet 5.5 (Medium)
claude-sonnet-5-5-high         Claude Sonnet 5.5 (High)
";
        let parsed = parse_models(real_output);
        let summary: Vec<_> = parsed
            .iter()
            .map(|m| {
                (
                    m.model.as_str(),
                    m.label.as_str(),
                    m.reasoning_efforts.clone(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                (
                    "agy/gemini-4-neon",
                    "Gemini 4 Neon",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "agy/gemini-4-carbon",
                    "Gemini 4 Carbon",
                    Some(vec!["low".into(), "medium".into(), "high".into()])
                ),
                (
                    "agy/gemini-4-hydrogen",
                    "Gemini 4 Hydrogen",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "agy/gemini-pro-orchestrator-neon",
                    "Orchestrator (Neon)",
                    Some(vec![])
                ),
                (
                    "agy/gemini-pro-orchestrator",
                    "Orchestrator (Carbon)",
                    Some(vec![])
                ),
                (
                    "agy/gemini-pro-orchestrator-argon",
                    "Orchestrator (Argon)",
                    Some(vec![])
                ),
                (
                    "agy/claude-opus-5-5",
                    "Claude Opus 5.5",
                    Some(vec!["low".into(), "medium".into(), "high".into()])
                ),
                (
                    "agy/claude-sonnet-5-5",
                    "Claude Sonnet 5.5",
                    Some(vec!["low".into(), "medium".into(), "high".into()])
                ),
            ]
        );
        // Local display label & legacy suffixed slug both resolve cleanly to base + effort.
        assert_eq!(
            match_local_model("Gemini 4 Neon (High)", &parsed),
            (Some("agy/gemini-4-neon".into()), Some("high".into()))
        );
        assert_eq!(
            match_local_model("gemini-4-neon-xhigh", &parsed),
            (Some("agy/gemini-4-neon".into()), Some("xhigh".into()))
        );
        assert_eq!(
            match_local_model("agy/claude-opus-5-5-medium", &parsed),
            (Some("agy/claude-opus-5-5".into()), Some("medium".into()))
        );
        assert_eq!(
            match_local_model("Orchestrator (Neon)", &parsed),
            (Some("agy/gemini-pro-orchestrator-neon".into()), None)
        );
        // Unsupported effort for a model (e.g. xhigh on claude-opus-5-5) is dropped.
        assert_eq!(
            match_local_model("Claude Opus 5.5 (XHigh)", &parsed),
            (Some("agy/claude-opus-5-5".into()), None)
        );

        // Execution compatibility: legacy slug with no effort stays intact, while legacy slug +
        // explicit effort strips the old suffix so `--effort` wins cleanly.
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(
            root.path(),
            &json!({"name": "ok", "models_text": real_output}),
        );
        let cfg = Config::from_env(&env).unwrap();

        complete(
            &cfg,
            Request {
                model: "agy/gemini-4-neon-high",
                system: "",
                user: "legacy",
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap();
        let obs_path = root
            .path()
            .join(".gemini")
            .join("antigravity-cli")
            .join("observed.json");
        let observed: Value = serde_json::from_slice(&std::fs::read(&obs_path).unwrap()).unwrap();
        assert_eq!(observed["model"], "gemini-4-neon-high");
        assert!(observed["effort"].is_null());

        complete(
            &cfg,
            Request {
                model: "agy/gemini-4-neon-high",
                system: "",
                user: "override",
                images: &[],
                reasoning_effort: Some("low"),
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap();
        let observed: Value = serde_json::from_slice(&std::fs::read(&obs_path).unwrap()).unwrap();
        assert_eq!(observed["model"], "gemini-4-neon");
        assert_eq!(observed["effort"], "low");
    }
}
