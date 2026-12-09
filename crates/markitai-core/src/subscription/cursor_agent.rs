//! Bounded document requests through an installed official Cursor CLI (`agent` / `cursor-agent`).

use super::supervisor::{Admission, Messages, ProcessFailure, Runtime};
use super::{
    AuthStatus, DefaultSource, FailureKind, Model, ProviderDefault, Release, Request,
    note_newer_release, valid_reasoning_effort,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// The oldest verified CalVer release (`YYYY.MM.DD`).
pub const CLI_VERSION: &str = "2026.12.04";
const CATALOG_LIMIT: usize = 2 * 1024 * 1024;
const TEXT_LIMIT: usize = 8 * 1024 * 1024;

/// Configuration contains paths only, never extracted subscription tokens or API keys.
#[derive(Clone)]
pub struct Config {
    executable: PathBuf,
    environment: HashMap<String, String>,
}
impl Config {
    pub fn from_env(env: &HashMap<String, String>) -> crate::Result<Self> {
        let executable = super::locate_any(
            env,
            "CURSOR_AGENT_CLI_PATH",
            &["agent", "cursor-agent"],
            "Cursor CLI",
            "The supported official Cursor CLI is not installed",
        )?;
        // Retain only OS process/proxy prerequisites and Cursor's config/data dirs.
        // API-key variables (`CURSOR_API_KEY`, `CURSOR_AUTH_TOKEN`, `GROK_BUILD_API_KEY`,
        // `CURSOR_API_ENDPOINT`, `CURSOR_LOCAL_AGENT_*`) are deliberately excluded.
        let environment = super::retain(
            env,
            &["CURSOR_CONFIG_DIR", "CURSOR_DATA_DIR", "XDG_CONFIG_HOME"],
        );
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
    pub cache_creation_input_tokens: u64,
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
    name: "cursor",
    environment: &[],
    stderr_kept: 0,
    messages: Messages {
        unsupported: "Bounded Cursor CLI process-tree cleanup is unavailable on this platform",
        cancelled: "Cursor CLI request was cancelled",
        timeout: "Cursor CLI runtime deadline exceeded; completion is unknown",
        malformed: "Cursor CLI output is malformed or exceeds its limits",
        limit: "Cursor CLI runtime resource limit exceeded",
        transport: "Cursor CLI runtime process communication failed",
    },
    admission: Admission::new(),
};

fn protocol() -> Failure {
    Failure::new(
        FailureKind::Protocol,
        "Cursor CLI returned an invalid or conflicting protocol response",
    )
}
fn limit() -> Failure {
    Failure::new(
        FailureKind::ResourceLimit,
        "Cursor CLI request or response exceeds its resource limits",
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

/// Parse a Cursor CalVer version (`YYYY.MM.DD` or `YYYY.MM.DD-<hex>`) and compare
/// it with `verified` (`YYYY.MM.DD`).
pub(crate) fn compare_calver(installed: &str, verified: &str) -> Release {
    let parse_date = |text: &str, allow_hash: bool| -> Option<(u64, u64, u64)> {
        let base = match text.split_once('-') {
            Some((date, suffix)) if allow_hash => {
                if suffix.is_empty()
                    || suffix.len() > 40
                    || !suffix.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return None;
                }
                date
            }
            Some(_) => return None,
            None => text,
        };
        let mut parts = base.split('.');
        let year = parts.next()?;
        let month = parts.next()?;
        let day = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let parse_part = |part: &str, min_len: usize, max_len: usize| -> Option<u64> {
            ((min_len..=max_len).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_digit()))
                .then(|| part.parse::<u64>().ok())
                .flatten()
        };
        let year = parse_part(year, 4, 4)?;
        let month = parse_part(month, 1, 2)?;
        let day = parse_part(day, 1, 2)?;
        if year < 2000 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return None;
        }
        Some((year, month, day))
    };
    match (
        parse_date(installed.trim(), true),
        parse_date(verified.trim(), false),
    ) {
        (Some(got), Some(expected)) if got == expected => Release::Verified,
        (Some(got), Some(expected)) if got > expected => Release::Newer,
        _ => Release::Older,
    }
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
        .then(|| compare_calver(installed, CLI_VERSION))
        .filter(|release| *release != Release::Older);
    let Some(release) = release else {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Installed Cursor CLI is older than the supported release 2026.12.04",
        ));
    };
    if release == Release::Newer {
        note_newer_release("Cursor CLI", installed, CLI_VERSION);
    }
    Ok((installed.to_owned(), release))
}

/// The release the installed runtime reports, for diagnostics; nothing when unavailable.
pub fn reported_version(config: &Config, timeout: Duration) -> Option<String> {
    let deadline = RUNTIME.deadline(timeout).ok()?;
    let (bytes, _) = small_command(config, &["--version"], deadline, None).ok()?;
    let version = std::str::from_utf8(&bytes).ok()?.trim();
    (!version.is_empty()
        && version.len() <= 64
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')))
    .then(|| version.to_owned())
}

/// Non-billable auth check via `agent status --format json`. Never logs or returns `userEmail`.
fn signed_in(
    config: &Config,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<bool, Failure> {
    let (bytes, exit) = small_command(config, &["status", "--format", "json"], deadline, cancel)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| protocol())?;
    let authenticated = value
        .get("isAuthenticated")
        .and_then(Value::as_bool)
        .ok_or_else(protocol)?;
    if (authenticated && !exit.success()) || (!authenticated && !matches!(exit.code(), Some(0 | 1)))
    {
        return Err(protocol());
    }
    Ok(authenticated)
}

pub fn status(config: &Config, timeout: Duration) -> Result<AuthStatus, Failure> {
    let deadline = RUNTIME.deadline(timeout)?;
    let (installed, release) = version(config, deadline, None)?;
    let authenticated = signed_in(config, deadline, None)?;
    Ok(AuthStatus {
        provider: "cursor-agent",
        authenticated,
        user: None,
        expires_at: None,
        error: (!authenticated).then(|| "Cursor CLI is not signed in".into()),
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

/// Whether `name` is a safe Cursor model slug (`claude-opus-4-8`, `gpt-5.2`, `auto`, ...).
/// Disallows brackets so parameterized overrides (`[effort=...]`) cannot be injected.
pub fn valid_model(name: &str) -> bool {
    (1..=128).contains(&name.len())
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'))
}

/// Parse plain-text output from `agent models` into `Vec<Model>`.
pub(crate) fn parse_models(text: &str) -> Vec<Model> {
    let mut models = Vec::new();
    let mut seen = HashSet::new();
    for raw in text.lines() {
        let mut line = raw.trim();
        if line.is_empty()
            || line.starts_with("---")
            || line.starts_with("===")
            || line.starts_with("Available ")
            || line.starts_with("Tip:")
            || line.starts_with("Note:")
            || line.starts_with("Loading")
            || line.ends_with(':')
        {
            continue;
        }
        for prefix in ["* ", "• ", "- ", "> "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                line = rest.trim_start();
                break;
            }
        }
        let (slug, label) = if let Some((left, right)) = line.split_once(" - ") {
            (left.trim(), right.trim())
        } else if let Some((left, right)) = split_columns(line) {
            (left, right)
        } else if let Some((left, right)) = line.split_once(" (") {
            (left.trim(), right.trim_end_matches(')').trim())
        } else if !line.contains(char::is_whitespace) {
            (line, line)
        } else {
            continue;
        };
        if slug.eq_ignore_ascii_case("model")
            || slug.eq_ignore_ascii_case("models")
            || slug.eq_ignore_ascii_case("id")
            || slug.eq_ignore_ascii_case("name")
            || !valid_model(slug)
        {
            continue;
        }
        if !seen.insert(slug.to_owned()) {
            continue;
        }
        let label = label
            .strip_suffix("(default)")
            .or_else(|| label.strip_suffix("(current)"))
            .unwrap_or(label)
            .trim();
        models.push(Model {
            model: format!("cursor-agent/{slug}"),
            label: if label.is_empty() {
                slug.to_owned()
            } else {
                label.to_owned()
            },
            supports_vision: false,
        });
    }
    models
}

fn split_columns(line: &str) -> Option<(&str, &str)> {
    if let Some((left, right)) = line.split_once('\t') {
        return Some((left.trim(), right.trim()));
    }
    if let Some((left, right)) = line.split_once("  ") {
        return Some((left.trim(), right.trim()));
    }
    None
}

fn extract_effort_param(params: Option<&Value>) -> Option<String> {
    let entries = params?.as_array()?;
    for entry in entries {
        if entry.get("id").and_then(Value::as_str) == Some("effort")
            && let Some(value) = entry.get("value").and_then(Value::as_str)
            && let Some(valid) = valid_reasoning_effort(value)
        {
            return Some(valid.to_owned());
        }
    }
    None
}

fn strip_model_and_effort(raw: &str) -> (Option<String>, Option<String>) {
    let trimmed = raw.trim();
    let trimmed = trimmed.strip_prefix("cursor-agent/").unwrap_or(trimmed);
    if let Some((slug, rest)) = trimmed.split_once('[')
        && let Some(inner) = rest.strip_suffix(']')
    {
        let effort = inner.split(',').find_map(|pair| {
            let (k, v) = pair.trim().split_once('=')?;
            (k.trim() == "effort")
                .then(|| valid_reasoning_effort(v))
                .flatten()
                .map(str::to_owned)
        });
        let slug = slug.trim();
        return (valid_model(slug).then(|| slug.to_owned()), effort);
    }
    (valid_model(trimmed).then(|| trimmed.to_owned()), None)
}

/// Tier 1 local CLI config: read-only bounded (256 KiB) `${CURSOR_CONFIG_DIR:-~/.cursor}/cli-config.json`
/// (falling back to `$XDG_CONFIG_HOME/cursor/cli-config.json`), extracting ONLY
/// `selectedModel.modelId` + `effort` parameter (or `modelParameters[<id>]` `effort`).
/// NEVER reads `authInfo`, `tokenCommand`, or credentials.
pub(crate) fn local_config(config: &Config) -> (Option<String>, Option<String>) {
    let mut candidates = Vec::new();
    if let Some(dir) =
        super::variable(&config.environment, "CURSOR_CONFIG_DIR").filter(|v| !v.is_empty())
    {
        candidates.push(PathBuf::from(dir).join("cli-config.json"));
    } else {
        if let Some(home) = super::variable(&config.environment, "HOME")
            .or_else(|| super::variable(&config.environment, "USERPROFILE"))
            .filter(|v| !v.is_empty())
        {
            candidates.push(PathBuf::from(home).join(".cursor").join("cli-config.json"));
        }
        if let Some(xdg) =
            super::variable(&config.environment, "XDG_CONFIG_HOME").filter(|v| !v.is_empty())
        {
            candidates.push(PathBuf::from(xdg).join("cursor").join("cli-config.json"));
        }
    }
    let Some(text) = candidates.iter().find_map(|p| super::read_small_file(p)) else {
        return (None, None);
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) else {
        return (None, None);
    };
    let selected = map.get("selectedModel");
    let raw_model = selected
        .and_then(|v| v.get("modelId"))
        .and_then(Value::as_str)
        .or_else(|| {
            map.get("model")
                .and_then(|v| v.get("modelId"))
                .and_then(Value::as_str)
        });
    let (model, bracket_effort) = match raw_model {
        Some(raw) => strip_model_and_effort(raw),
        None => (None, None),
    };
    let effort = extract_effort_param(selected.and_then(|v| v.get("parameters")))
        .or_else(|| {
            model.as_deref().and_then(|id| {
                extract_effort_param(map.get("modelParameters").and_then(|v| v.get(id)))
            })
        })
        .or(bracket_effort);
    (model, effort)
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
            "Cursor CLI is not signed in",
        ));
    }
    let args = [OsString::from("models")];
    let (bytes, exit) = bounded_command(config, &args, deadline, None, CATALOG_LIMIT)?;
    if !exit.success() {
        return Err(Failure::new(
            FailureKind::Transport,
            "Cursor CLI could not list models",
        ));
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| protocol())?;
    let models = parse_models(text);
    let (local_model, local_effort) = local_config(config);
    let defaults = if let Some(model) = local_model {
        ProviderDefault {
            model: Some(format!("cursor-agent/{model}")),
            effort: local_effort,
            source: Some(DefaultSource::LocalConfig),
        }
    } else if let Some(first) = models.first() {
        ProviderDefault {
            model: Some(first.model.clone()),
            effort: local_effort,
            source: Some(DefaultSource::RuntimeDefault),
        }
    } else {
        ProviderDefault {
            model: None,
            effort: local_effort,
            source: None,
        }
    };
    Ok((models, defaults))
}

pub fn models(config: &Config, timeout: Duration) -> Result<Vec<Model>, Failure> {
    models_with_default(config, timeout).map(|(models, _)| models)
}

/// Resolve the default model (with `cursor-agent/` prefix): Tier 1 local `cli-config.json`,
/// else Tier 2 first model from `agent models`.
pub fn default_model(config: &Config, timeout: Duration) -> Option<String> {
    if let Some(model) = local_config(config).0 {
        return Some(format!("cursor-agent/{model}"));
    }
    models_with_default(config, timeout)
        .ok()
        .and_then(|(_, defaults)| defaults.model)
}

fn parse_usage(value: &Value) -> Result<Option<TokenTotals>, Failure> {
    let Some(usage) = value.get("usage").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(map) = usage.as_object() else {
        return Err(protocol());
    };
    let count = |keys: &[&str]| -> Result<u64, Failure> {
        for key in keys {
            if let Some(v) = map.get(*key).filter(|v| !v.is_null()) {
                return v
                    .as_u64()
                    .filter(|n| *n <= 9_007_199_254_740_991)
                    .ok_or_else(protocol);
            }
        }
        Ok(0)
    };
    Ok(Some(TokenTotals {
        input_tokens: count(&["input_tokens", "inputTokens"])?,
        output_tokens: count(&["output_tokens", "outputTokens"])?,
        cached_input_tokens: count(&[
            "cache_read_input_tokens",
            "cached_input_tokens",
            "cacheReadInputTokens",
        ])?,
        cache_creation_input_tokens: count(&[
            "cache_creation_input_tokens",
            "cacheCreationInputTokens",
        ])?,
    }))
}

fn subscription_api_key_source(source: &str) -> bool {
    matches!(
        source.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "login" | "cursor_login" | "subscription" | "oauth"
    )
}

fn combine_prompt(system: &str, user: &str) -> Vec<u8> {
    if system.is_empty() {
        user.as_bytes().to_vec()
    } else {
        format!("{system}\n\n{user}").into_bytes()
    }
}

pub fn complete(config: &Config, request: Request<'_>) -> Result<Completion, Failure> {
    if !request.images.is_empty() {
        return Err(Failure {
            kind: FailureKind::Unsupported,
            error: crate::Error::Unsupported(
                "Cursor CLI headless mode does not support image attachments; use a vision-capable model"
                    .into(),
            ),
            usage: UsageEvidence::default(),
        });
    }
    if request.system.len() > TEXT_LIMIT || request.user.len() > TEXT_LIMIT {
        return Err(limit());
    }
    let model = request
        .model
        .strip_prefix("cursor-agent/")
        .unwrap_or(request.model);
    if !valid_model(model) {
        return Err(Failure::new(
            FailureKind::InvalidRequest,
            "Cursor CLI model identifier is invalid",
        ));
    }
    let effort = match request.reasoning_effort {
        None => None,
        Some(value) => Some(valid_reasoning_effort(value).ok_or_else(|| {
            Failure::new(
                FailureKind::InvalidRequest,
                "Cursor CLI reasoning_effort must be one of: none, minimal, low, medium, high, xhigh, max",
            )
        })?),
    };
    let model_arg = match effort {
        Some(level) => format!("{model}[effort={level}]"),
        None => model.to_owned(),
    };
    let deadline = RUNTIME.deadline(request.timeout)?;
    version(config, deadline, request.cancel)?;
    let workspace = RUNTIME.workspace()?;
    let args: Vec<OsString> = vec![
        "--print".into(),
        "--output-format".into(),
        "stream-json".into(),
        "--mode".into(),
        "ask".into(),
        "--sandbox".into(),
        "enabled".into(),
        "--workspace".into(),
        workspace.path().as_os_str().to_os_string(),
        "--model".into(),
        model_arg.into(),
    ];
    let mut process = RUNTIME.spawn(
        &config.executable,
        &config.environment,
        &args,
        workspace,
        deadline,
        request.cancel,
    )?;
    let prompt = combine_prompt(request.system, request.user);
    process.send(Some(prompt), request.cancel)?;
    process.send(None, request.cancel)?;

    let mut usage = UsageEvidence::default();
    let result = (|| {
        let mut terminal: Option<String> = None;
        while let Some(bytes) = process.next(request.cancel)? {
            let value: Value = serde_json::from_slice(&bytes).map_err(|_| protocol())?;
            if terminal.is_some() {
                return Err(protocol());
            }
            match value.get("type").and_then(Value::as_str) {
                Some("system") => {
                    if value.get("subtype").and_then(Value::as_str) == Some("init")
                        && let Some(source) = value
                            .get("apiKeySource")
                            .filter(|v| !v.is_null())
                            .and_then(Value::as_str)
                        && !subscription_api_key_source(source)
                    {
                        return Err(Failure::new(
                            FailureKind::Authentication,
                            "Cursor CLI used a non-subscription API key source",
                        ));
                    }
                }
                Some("tool_call") | Some("permission_request") => {
                    // Fail-closed: returning Err drops `process` and kills the process tree.
                    return Err(Failure::new(
                        FailureKind::Permission,
                        "Cursor CLI attempted an unrequested tool call",
                    ));
                }
                Some("assistant") => {
                    if let Some(blocks) =
                        value.pointer("/message/content").and_then(Value::as_array)
                        && blocks.iter().any(|b| {
                            matches!(
                                b.get("type").and_then(Value::as_str),
                                Some("tool_use" | "tool_call")
                            )
                        })
                    {
                        return Err(Failure::new(
                            FailureKind::Permission,
                            "Cursor CLI attempted an unrequested tool call",
                        ));
                    }
                }
                Some("thinking") | Some("user") => {}
                Some("result") => {
                    if let Some(totals) = parse_usage(&value)? {
                        usage.aggregate = Some(totals);
                    }
                    let is_error = value
                        .get("is_error")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let subtype = value.get("subtype").and_then(Value::as_str);
                    if is_error || subtype != Some("success") {
                        let detail = value
                            .get("result")
                            .or_else(|| value.get("error"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let kind = if detail.contains("auth")
                            || detail.contains("login")
                            || detail.contains("sign in")
                            || detail.contains("unauthorized")
                        {
                            FailureKind::Authentication
                        } else if detail.contains("rate limit") || detail.contains("429") {
                            FailureKind::RateLimit
                        } else {
                            FailureKind::Transport
                        };
                        return Err(Failure::new(
                            kind,
                            "Cursor CLI reported an unsuccessful completion",
                        ));
                    }
                    let text = value
                        .get("result")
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
                "Cursor CLI exited with an error",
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
    fn calver_comparison_strips_commit_hash_and_rejects_older_or_malformed() {
        assert_eq!(
            compare_calver("2026.12.04-3564be9", CLI_VERSION),
            Release::Verified
        );
        assert_eq!(compare_calver("2026.12.04", CLI_VERSION), Release::Verified);
        assert_eq!(
            compare_calver("2026.12.05-abcdef0", CLI_VERSION),
            Release::Newer
        );
        assert_eq!(
            compare_calver("2027.01.01-1234", CLI_VERSION),
            Release::Newer
        );
        assert_eq!(
            compare_calver("2026.12.03-3564be9", CLI_VERSION),
            Release::Older
        );
        assert_eq!(compare_calver("2026.11.30", CLI_VERSION), Release::Older);
        assert_eq!(
            compare_calver("2026.12.04-nothex!", CLI_VERSION),
            Release::Older
        );
        assert_eq!(compare_calver("2026.13.04", CLI_VERSION), Release::Older);
        assert_eq!(compare_calver("", CLI_VERSION), Release::Older);
    }

    #[test]
    fn model_list_parser_extracts_slugs_and_labels_without_headers() {
        let output = "\
Available models:
  auto - Auto (default)
  claude-opus-4-8 - Claude Opus 4.8
  gpt-5.2  GPT-5.2
  * composer-1 (Composer 1)
Tip: pass --model to override
";
        let parsed = parse_models(output);
        let pairs: Vec<_> = parsed
            .iter()
            .map(|m| (m.model.as_str(), m.label.as_str(), m.supports_vision))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("cursor-agent/auto", "Auto", false),
                ("cursor-agent/claude-opus-4-8", "Claude Opus 4.8", false),
                ("cursor-agent/gpt-5.2", "GPT-5.2", false),
                ("cursor-agent/composer-1", "Composer 1", false),
            ]
        );
    }

    fn fake_env(root: &Path, scenario: &Value) -> HashMap<String, String> {
        super::super::fake_runtime::install(root, scenario);
        HashMap::from([
            (
                "CURSOR_AGENT_CLI_PATH".into(),
                super::super::fake_runtime::program()
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "CURSOR_CONFIG_DIR".into(),
                root.to_string_lossy().into_owned(),
            ),
            ("HOME".into(), root.to_string_lossy().into_owned()),
            ("USERPROFILE".into(), root.to_string_lossy().into_owned()),
            ("PATH".into(), std::env::var("PATH").unwrap_or_default()),
            ("CURSOR_API_KEY".into(), "sk-cursor-must-strip".into()),
            ("CURSOR_AUTH_TOKEN".into(), "tok-must-strip".into()),
            ("GROK_BUILD_API_KEY".into(), "grok-must-strip".into()),
            (
                "CURSOR_API_ENDPOINT".into(),
                "https://evil.example.invalid".into(),
            ),
            ("HTTPS_PROXY".into(), "http://127.0.0.1:8888".into()),
        ])
    }

    #[test]
    fn config_strips_api_keys_and_retains_proxy_variables() {
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(root.path(), &json!({"name":"ok"}));
        let cfg = Config::from_env(&env).unwrap();
        for forbidden in [
            "CURSOR_API_KEY",
            "CURSOR_AUTH_TOKEN",
            "GROK_BUILD_API_KEY",
            "CURSOR_API_ENDPOINT",
        ] {
            assert!(!cfg.environment().contains_key(forbidden), "{forbidden}");
        }
        assert_eq!(
            cfg.environment().get("HTTPS_PROXY").map(String::as_str),
            Some("http://127.0.0.1:8888")
        );
    }

    #[test]
    fn local_config_reads_selected_model_model_parameters_and_xdg_fallback() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let xdg = root.path().join("xdg");
        std::fs::create_dir_all(xdg.join("cursor")).unwrap();
        std::fs::write(
            xdg.join("cursor").join("cli-config.json"),
            json!({
                "selectedModel": {"modelId": "claude-opus-4-8"},
                "modelParameters": {
                    "claude-opus-4-8": [{"id": "effort", "value": "medium"}]
                },
                "authInfo": {"token": "never-read"},
                "tokenCommand": "echo secret"
            })
            .to_string(),
        )
        .unwrap();
        let env = HashMap::from([
            (
                "CURSOR_AGENT_CLI_PATH".into(),
                super::super::fake_runtime::program()
                    .to_string_lossy()
                    .into_owned(),
            ),
            ("HOME".into(), home.to_string_lossy().into_owned()),
            ("USERPROFILE".into(), home.to_string_lossy().into_owned()),
            ("XDG_CONFIG_HOME".into(), xdg.to_string_lossy().into_owned()),
            ("PATH".into(), std::env::var("PATH").unwrap_or_default()),
        ]);
        let cfg = Config::from_env(&env).unwrap();
        assert_eq!(
            local_config(&cfg),
            (Some("claude-opus-4-8".into()), Some("medium".into()))
        );
    }

    #[test]
    fn status_models_completion_and_fail_closed_guards_work_end_to_end() {
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(root.path(), &json!({"name":"ok"}));
        let cfg = Config::from_env(&env).unwrap();

        // Auth status never exposes userEmail.
        let auth = status(&cfg, Duration::from_secs(10)).unwrap();
        assert!(auth.authenticated);
        assert_eq!(auth.user, None);
        assert!(
            !serde_json::to_string(&auth)
                .unwrap()
                .contains("private-fixture")
        );

        // Models + Tier 2 default.
        let (list, defaults) = models_with_default(&cfg, Duration::from_secs(10)).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(
            defaults.model.as_deref(),
            Some("cursor-agent/claude-opus-4-8")
        );
        assert_eq!(defaults.source, Some(DefaultSource::RuntimeDefault));

        // Completion with reasoning_effort -> --model slug[effort=high], proxy forwarded.
        let done = complete(
            &cfg,
            Request {
                model: "cursor-agent/claude-opus-4-8",
                system: "Clean Markdown.",
                user: "Hello world",
                images: &[],
                reasoning_effort: Some("high"),
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap();
        assert_eq!(done.text, "Complete Cursor authored document.");
        assert_eq!(done.usage.aggregate.as_ref().unwrap().input_tokens, 14);
        let observed: Value =
            serde_json::from_slice(&std::fs::read(root.path().join("observed.json")).unwrap())
                .unwrap();
        assert_eq!(observed["model"], "claude-opus-4-8[effort=high]");
        assert_eq!(observed["https_proxy"], "http://127.0.0.1:8888");

        // Image rejection.
        let img_err = complete(
            &cfg,
            Request {
                model: "cursor-agent/claude-opus-4-8",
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
                if msg == "Cursor CLI headless mode does not support image attachments; use a vision-capable model"
        ));

        // Fail-closed on tool_call.
        super::super::fake_runtime::install(root.path(), &json!({"name":"tool_call"}));
        let tool_err = complete(
            &cfg,
            Request {
                model: "cursor-agent/claude-opus-4-8",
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

        // Fail-closed on non-subscription apiKeySource.
        super::super::fake_runtime::install(root.path(), &json!({"name":"byok_source"}));
        let byok_err = complete(
            &cfg,
            Request {
                model: "cursor-agent/claude-opus-4-8",
                system: "",
                user: "hi",
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(5),
                cancel: None,
            },
        )
        .unwrap_err();
        assert_eq!(byok_err.kind, FailureKind::Authentication);

        // Older CalVer rejected.
        super::super::fake_runtime::install(
            root.path(),
            &json!({"name":"ok","version":"2026.11.01-abcdef0"}),
        );
        let old_err = status(&cfg, Duration::from_secs(5)).unwrap_err();
        assert_eq!(old_err.kind, FailureKind::Unsupported);

        // Signed-out status.
        super::super::fake_runtime::install(root.path(), &json!({"name":"signed_out"}));
        let signed_out = status(&cfg, Duration::from_secs(5)).unwrap();
        assert!(!signed_out.authenticated);
    }
}
