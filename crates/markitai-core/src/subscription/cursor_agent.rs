//! Bounded document requests through an installed official Cursor CLI (`agent` / `cursor-agent`).

use super::supervisor::{Admission, Messages, ProcessFailure, Runtime};
use super::{
    AuthStatus, DefaultSource, FailureKind, Model, ProviderDefault, Release, Request,
    note_newer_release,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Accepted reasoning effort values for Cursor CLI (`>= 2026.12.04`).
pub const REASONING_EFFORTS: &[&str] =
    &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Validate a `reasoning_effort` value against Cursor CLI's accepted effort levels.
pub fn valid_reasoning_effort(value: &str) -> Option<&'static str> {
    let trimmed = value.trim();
    REASONING_EFFORTS
        .iter()
        .copied()
        .find(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

/// The oldest verified CalVer release (`YYYY.MM.DD`).
pub const CLI_VERSION: &str = "2026.12.04";
const CATALOG_LIMIT: usize = 2 * 1024 * 1024;
const TEXT_LIMIT: usize = 8 * 1024 * 1024;

/// Whether a canonicalized executable path clearly belongs to a Cursor CLI
/// installation (so a generic unrelated `agent` binary on PATH is never run).
fn is_cursor_install_path(canonical: &Path) -> bool {
    canonical.components().any(|component| {
        let Some(name) = component.as_os_str().to_str() else {
            return false;
        };
        let lower = name.to_ascii_lowercase();
        lower == "cursor"
            || lower == "cursor-agent"
            || lower.starts_with("cursor-agent.")
            || lower.starts_with("cursor-")
            || lower.ends_with("-cursor")
            || lower.contains("cursor-agent")
    })
}

/// Locate the Cursor CLI executable: honor explicit `CURSOR_AGENT_CLI_PATH`
/// directly; on PATH prefer `cursor-agent` first and accept bare `agent` ONLY
/// when its canonicalized path clearly belongs to a Cursor install.
pub(crate) fn locate(env: &HashMap<String, String>) -> crate::Result<PathBuf> {
    const MISSING: &str = "The supported official Cursor CLI is not installed";
    if super::variable(env, "CURSOR_AGENT_CLI_PATH").is_some() {
        return super::locate_any(env, "CURSOR_AGENT_CLI_PATH", &[], "Cursor CLI", MISSING);
    }
    if let Ok(path) = super::locate_any(
        env,
        "CURSOR_AGENT_CLI_PATH",
        &["cursor-agent"],
        "Cursor CLI",
        MISSING,
    ) {
        return Ok(path);
    }
    let path = super::locate_any(
        env,
        "CURSOR_AGENT_CLI_PATH",
        &["agent"],
        "Cursor CLI",
        MISSING,
    )?;
    if is_cursor_install_path(&path) {
        Ok(path)
    } else {
        Err(crate::Error::Unsupported(MISSING.into()))
    }
}

/// Configuration contains paths only, never extracted subscription tokens or API keys.
#[derive(Clone)]
pub struct Config {
    executable: PathBuf,
    environment: HashMap<String, String>,
}
impl Config {
    pub fn from_env(env: &HashMap<String, String>) -> crate::Result<Self> {
        let executable = locate(env)?;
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
    max_lines: 65_536,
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
/// Disallows brackets so parameterized overrides (`[effort=...]`) cannot be injected,
/// requires an ASCII alphanumeric start, and rejects trailing `:` (e.g. `Warning:`).
pub fn valid_model(name: &str) -> bool {
    (1..=128).contains(&name.len())
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && !name.ends_with(':')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'))
}

#[derive(Clone, Debug)]
struct VariantGroup {
    by_effort: HashMap<String, String>,
    default_slug: String,
}

#[derive(Clone, Debug)]
struct ParsedModels {
    models: Vec<Model>,
    current: Option<(String, Option<String>)>,
    default: Option<(String, Option<String>)>,
    variants: HashMap<String, VariantGroup>,
    raw_to_base: HashMap<String, (String, Option<String>)>,
    raw_slugs: HashSet<String>,
}

/// Split a Cursor model slug into `(base_slug, effort)` preserving `-fast` and `-thinking`
/// modifiers cleanly (e.g. `grok-4.7-low-fast` -> `("grok-4.7-fast", Some("low"))`,
/// `gpt-5.5-extra-high` -> `("gpt-5.5", Some("xhigh"))`,
/// `claude-4.6-opus-high-thinking` -> `("claude-4.6-opus-thinking", Some("high"))`).
pub(crate) fn split_slug_effort(slug: &str) -> (String, Option<&'static str>) {
    const EFFORT_SUFFIXES: [(&str, &str); 8] = [
        ("-extra-high", "xhigh"),
        ("-minimal", "minimal"),
        ("-medium", "medium"),
        ("-xhigh", "xhigh"),
        ("-none", "none"),
        ("-high", "high"),
        ("-low", "low"),
        ("-max", "max"),
    ];
    let (core, tail) = if let Some(rest) = slug.strip_suffix("-fast") {
        (rest, "-fast")
    } else if let Some(rest) = slug.strip_suffix("-thinking") {
        (rest, "-thinking")
    } else {
        (slug, "")
    };
    for (suffix, effort) in EFFORT_SUFFIXES {
        if let Some(prefix) = core.strip_suffix(suffix)
            && !prefix.is_empty()
        {
            let base = format!("{prefix}{tail}");
            if valid_model(&base) {
                return (base, Some(effort));
            }
        }
    }
    (slug.to_owned(), None)
}

fn effort_display_phrases(effort: &str) -> &'static [&'static str] {
    match effort {
        "xhigh" => &["extra high", "xhigh"],
        "minimal" => &["minimal"],
        "medium" => &["medium"],
        "high" => &["high"],
        "low" => &["low"],
        "none" => &["none"],
        "max" => &["max"],
        _ => &[],
    }
}

fn is_word_boundary(bytes: &[u8], index: usize) -> bool {
    if index == 0 || index >= bytes.len() {
        return true;
    }
    !bytes[index].is_ascii_alphanumeric()
}

fn find_phrase_word(label: &str, phrase: &str) -> Option<(usize, usize)> {
    let lower = label.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let mut start = 0;
    while let Some(offset) = lower[start..].find(phrase) {
        let pos = start + offset;
        let end = pos + phrase.len();
        let before_ok = pos == 0 || is_word_boundary(lower_bytes, pos - 1);
        let after_ok = is_word_boundary(lower_bytes, end);
        if before_ok && after_ok {
            return Some((pos, end));
        }
        start = pos + 1;
    }
    None
}

fn label_mentions_effort(label: &str, effort: &str) -> bool {
    effort_display_phrases(effort)
        .iter()
        .any(|phrase| find_phrase_word(label, phrase).is_some())
}

fn strip_effort_from_label(label: &str, effort: &str) -> String {
    for phrase in effort_display_phrases(effort) {
        let paren = format!("({phrase})");
        if let Some((pos, end)) = find_phrase_word(label, &paren) {
            let mut out = String::with_capacity(label.len());
            out.push_str(&label[..pos]);
            out.push(' ');
            out.push_str(&label[end..]);
            return out.split_whitespace().collect::<Vec<_>>().join(" ");
        }
        if let Some((pos, end)) = find_phrase_word(label, phrase) {
            let mut out = String::with_capacity(label.len());
            out.push_str(&label[..pos]);
            out.push(' ');
            out.push_str(&label[end..]);
            return out.split_whitespace().collect::<Vec<_>>().join(" ");
        }
    }
    label.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_display_label(label: &str) -> String {
    label
        .chars()
        .filter(|ch| !matches!(*ch, '\u{200B}' | '\u{FEFF}'))
        .collect::<String>()
        .trim()
        .to_owned()
}

fn strip_marker_tags(mut label: &str) -> (&str, bool, bool) {
    let mut is_current = false;
    let mut is_default = false;
    loop {
        let trimmed = label.trim_end();
        if let Some(open) = trimmed.rfind('(')
            && trimmed.ends_with(')')
        {
            let inside = trimmed[open + 1..trimmed.len() - 1].trim();
            let parts: Vec<&str> = inside
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .collect();
            if !parts.is_empty()
                && parts.iter().all(|part| {
                    part.eq_ignore_ascii_case("current") || part.eq_ignore_ascii_case("default")
                })
            {
                for part in parts {
                    if part.eq_ignore_ascii_case("current") {
                        is_current = true;
                    }
                    if part.eq_ignore_ascii_case("default") {
                        is_default = true;
                    }
                }
                label = trimmed[..open].trim_end();
                continue;
            }
        }
        return (trimmed.trim(), is_current, is_default);
    }
}

fn parse_models_with_markers(text: &str) -> ParsedModels {
    struct RawEntry {
        slug: String,
        label: String,
        effort: Option<&'static str>,
        is_current: bool,
        is_default: bool,
    }
    struct Group {
        base: String,
        entries: Vec<RawEntry>,
    }

    let mut raw_slugs = HashSet::new();
    let mut groups: Vec<Group> = Vec::new();
    let mut group_index: HashMap<String, usize> = HashMap::new();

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
        let mut is_current = false;
        for prefix in ["* ", "• ", "- ", "> "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                if prefix == "* " {
                    is_current = true;
                }
                line = rest.trim_start();
                break;
            }
        }
        let (slug, raw_label) = if let Some((left, right)) = line.split_once(" - ") {
            (left.trim(), right.trim())
        } else if let Some((left, right)) = split_columns(line) {
            (left, right)
        } else if let Some((left, right)) = line.split_once(" (") {
            let trimmed_right = right.trim();
            // If the parenthesized text is purely a marker like `auto (default)`,
            // keep it wrapped so `strip_marker_tags` recognizes it.
            let candidate = format!("({trimmed_right}");
            let (cleaned, tag_current, tag_default) = strip_marker_tags(&candidate);
            if cleaned.is_empty() && (tag_current || tag_default) {
                (left.trim(), raw_label_marker(tag_current, tag_default))
            } else {
                (left.trim(), trimmed_right.trim_end_matches(')').trim())
            }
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
        if !raw_slugs.insert(slug.to_owned()) {
            continue;
        }
        let (stripped_label, tag_current, tag_default) = strip_marker_tags(raw_label);
        let label = clean_display_label(stripped_label);
        let label = if label.is_empty() {
            slug.to_owned()
        } else {
            label
        };
        let (base, effort) = split_slug_effort(slug);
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
            label,
            effort,
            is_current: is_current || tag_current,
            is_default: tag_default,
        });
    }

    let catalog_has_effort_variants = groups
        .iter()
        .any(|g| g.entries.len() >= 2 && g.entries.iter().any(|e| e.effort.is_some()));

    let mut models = Vec::with_capacity(groups.len());
    let mut current: Option<(String, Option<String>)> = None;
    let mut default: Option<(String, Option<String>)> = None;
    let mut variants: HashMap<String, VariantGroup> = HashMap::new();
    let mut raw_to_base: HashMap<String, (String, Option<String>)> = HashMap::new();

    for group in groups {
        if group.entries.len() >= 2 && group.entries.iter().any(|e| e.effort.is_some()) {
            let has_explicit_medium = group.entries.iter().any(|e| e.effort == Some("medium"));
            let mut by_effort: HashMap<String, String> = HashMap::new();
            let mut efforts: Vec<String> = Vec::new();
            let mut bare_entry: Option<&RawEntry> = None;
            let mut unmarked_default: Option<&RawEntry> = None;

            for entry in &group.entries {
                let effective_effort = match entry.effort {
                    Some(eff) => Some(eff),
                    None => {
                        bare_entry = Some(entry);
                        (!has_explicit_medium).then_some("medium")
                    }
                };
                if let Some(eff) = effective_effort {
                    by_effort
                        .entry(eff.to_owned())
                        .or_insert_with(|| entry.slug.clone());
                    efforts.push(eff.to_owned());
                }
                if unmarked_default.is_none()
                    && let Some(eff) = entry.effort
                    && !label_mentions_effort(&entry.label, eff)
                {
                    unmarked_default = Some(entry);
                }
                raw_to_base.insert(
                    entry.slug.clone(),
                    (group.base.clone(), effective_effort.map(str::to_owned)),
                );
                let full_id = format!("cursor-agent/{}", group.base);
                if entry.is_current && current.is_none() {
                    current = Some((full_id.clone(), effective_effort.map(str::to_owned)));
                }
                if entry.is_default && default.is_none() {
                    default = Some((full_id, effective_effort.map(str::to_owned)));
                }
            }
            super::sort_reasoning_efforts(&mut efforts);

            let default_slug = bare_entry
                .or(unmarked_default)
                .map(|e| e.slug.clone())
                .or_else(|| by_effort.get("medium").cloned())
                .or_else(|| by_effort.get("high").cloned())
                .unwrap_or_else(|| group.entries[0].slug.clone());

            let label = bare_entry
                .or(unmarked_default)
                .map(|e| e.label.clone())
                .unwrap_or_else(|| {
                    let first = &group.entries[0];
                    let cleaned = match first.effort {
                        Some(eff) => strip_effort_from_label(&first.label, eff),
                        None => first.label.clone(),
                    };
                    if cleaned.is_empty() {
                        group.base.clone()
                    } else {
                        cleaned
                    }
                });

            variants.insert(
                group.base.clone(),
                VariantGroup {
                    by_effort,
                    default_slug,
                },
            );
            models.push(Model {
                model: format!("cursor-agent/{}", group.base),
                label,
                supports_vision: false,
                reasoning_efforts: Some(efforts),
            });
        } else if let Some(entry) = group.entries.into_iter().next() {
            let full_id = format!("cursor-agent/{}", entry.slug);
            if entry.is_current && current.is_none() {
                current = Some((full_id.clone(), None));
            }
            if entry.is_default && default.is_none() {
                default = Some((full_id.clone(), None));
            }
            models.push(Model {
                model: full_id,
                label: entry.label,
                supports_vision: false,
                reasoning_efforts: catalog_has_effort_variants.then(Vec::new),
            });
        }
    }

    ParsedModels {
        models,
        current,
        default,
        variants,
        raw_to_base,
        raw_slugs,
    }
}

fn raw_label_marker(current: bool, default: bool) -> &'static str {
    match (current, default) {
        (true, true) => "(current, default)",
        (true, false) => "(current)",
        (false, true) => "(default)",
        (false, false) => "",
    }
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
    // If the local model was missing or rejected, never attach its effort to an
    // unrelated fallback catalog model.
    let Some(model) = model else {
        return (None, None);
    };
    let effort = extract_effort_param(selected.and_then(|v| v.get("parameters")))
        .or_else(|| {
            extract_effort_param(
                map.get("modelParameters")
                    .and_then(|v| v.get(model.as_str())),
            )
        })
        .or(bracket_effort);
    (Some(model), effort)
}

fn cached_catalog(
    config: &Config,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<Option<ParsedModels>, Failure> {
    type CacheKey = (PathBuf, Option<String>, Option<String>, Option<String>);
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<CacheKey, (Instant, ParsedModels)>>,
    > = std::sync::OnceLock::new();
    const TTL: Duration = Duration::from_secs(300);

    let key = (
        config.executable.clone(),
        super::variable(&config.environment, "CURSOR_CONFIG_DIR").map(str::to_owned),
        super::variable(&config.environment, "XDG_CONFIG_HOME").map(str::to_owned),
        super::variable(&config.environment, "HOME")
            .or_else(|| super::variable(&config.environment, "USERPROFILE"))
            .map(str::to_owned),
    );
    if !cfg!(test) {
        let map = CACHE.get_or_init(Default::default);
        if let Some((recorded, parsed)) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key)
            && recorded.elapsed() < TTL
        {
            return Ok(Some(parsed.clone()));
        }
    }
    let args = [OsString::from("models")];
    let (bytes, exit) = bounded_command(config, &args, deadline, cancel, CATALOG_LIMIT)?;
    if !exit.success() {
        return Ok(None);
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok(None);
    };
    let parsed = parse_models_with_markers(text);
    if !cfg!(test) {
        let map = CACHE.get_or_init(Default::default);
        map.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, (Instant::now(), parsed.clone()));
    }
    Ok(Some(parsed))
}

/// Resolve a configured `(model, effort)` pair to the exact `--model` CLI argument
/// accepted by Cursor CLI: maps collapsed base slugs + effort back to concrete
/// catalog slugs (e.g. `("grok-4.7-fast", Some("low"))` -> `"grok-4.7-low-fast"`,
/// `("gpt-5.5", Some("xhigh"))` -> `"gpt-5.5-extra-high"`), keeps legacy concrete
/// variant slugs working verbatim, and preserves `[effort=<level>]` overrides for
/// parameterized bare models without suffixed catalog variants.
fn resolve_cli_model(
    parsed: &ParsedModels,
    model: &str,
    effort: Option<&str>,
) -> Result<String, Failure> {
    let base = if parsed.variants.contains_key(model) {
        model
    } else if let Some((b, _)) = parsed.raw_to_base.get(model) {
        b.as_str()
    } else {
        model
    };
    if let Some(group) = parsed.variants.get(base) {
        return match effort {
            Some(level) => group.by_effort.get(level).cloned().ok_or_else(|| {
                Failure::new(
                    FailureKind::InvalidRequest,
                    "Cursor CLI does not offer the requested reasoning_effort for this model",
                )
            }),
            None => {
                if parsed.raw_slugs.contains(model) {
                    Ok(model.to_owned())
                } else {
                    Ok(group.default_slug.clone())
                }
            }
        };
    }
    Ok(match effort {
        Some(level) => format!("{model}[effort={level}]"),
        None => model.to_owned(),
    })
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
    let parsed = parse_models_with_markers(text);
    let (local_model, local_effort) = local_config(config);
    let runtime_default = parsed
        .current
        .or(parsed.default)
        .or_else(|| parsed.models.first().map(|m| (m.model.clone(), None)));
    let defaults = if let Some(model) = local_model {
        let (resolved_model, resolved_effort) =
            if let Some((base, variant_effort)) = parsed.raw_to_base.get(&model) {
                (
                    base.clone(),
                    local_effort.or_else(|| variant_effort.clone()),
                )
            } else {
                (model, local_effort)
            };
        ProviderDefault {
            model: Some(format!("cursor-agent/{resolved_model}")),
            effort: resolved_effort,
            source: Some(DefaultSource::LocalConfig),
        }
    } else if let Some((model, effort)) = runtime_default {
        ProviderDefault {
            model: Some(model),
            effort,
            source: Some(DefaultSource::RuntimeDefault),
        }
    } else {
        ProviderDefault::default()
    };
    Ok((parsed.models, defaults))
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
    let deadline = RUNTIME.deadline(request.timeout)?;
    version(config, deadline, request.cancel)?;
    if !signed_in(config, deadline, request.cancel)? {
        return Err(Failure::new(
            FailureKind::Authentication,
            "Cursor CLI is not signed in",
        ));
    }
    let model_arg = match cached_catalog(config, deadline, request.cancel)? {
        Some(parsed) => resolve_cli_model(&parsed, model, effort)?,
        None => match effort {
            Some(level) => format!("{model}[effort={level}]"),
            None => model.to_owned(),
        },
    };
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
    fn model_list_parser_extracts_slugs_labels_and_markers_without_headers() {
        let output = "\
Available models:
  Warning:  update available
  auto - Auto (default)
  claude-opus-4-8 - Claude Opus 4.8
  gpt-5.2  GPT-5.2
  * composer-1 (Composer 1)
Tip: pass --model to override
";
        let parsed = parse_models_with_markers(output);
        let pairs: Vec<_> = parsed
            .models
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
        assert_eq!(parsed.default, Some(("cursor-agent/auto".to_owned(), None)));
        assert_eq!(
            parsed.current,
            Some(("cursor-agent/composer-1".to_owned(), None))
        );

        // Prefer (current) -> (default) -> first.
        let only_default = parse_models_with_markers(
            "gpt-5.2 - GPT-5.2\nclaude-opus-4-8 - Claude Opus 4.8 (default)\n",
        );
        assert_eq!(only_default.current, None);
        assert_eq!(
            only_default.default,
            Some(("cursor-agent/claude-opus-4-8".to_owned(), None))
        );
        let current_tag =
            parse_models_with_markers("auto - Auto (default)\ngpt-5.2 - GPT-5.2 (current)\n");
        assert_eq!(
            current_tag.current,
            Some(("cursor-agent/gpt-5.2".to_owned(), None))
        );
        assert_eq!(
            current_tag.default,
            Some(("cursor-agent/auto".to_owned(), None))
        );
    }

    #[test]
    fn rejected_local_model_does_not_leak_effort_to_fallback_catalog_model() {
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(
            root.path(),
            &json!({
                "name": "ok",
                "models_text": "Available models:\n  gpt-5.2 - GPT-5.2\n  claude-opus-4-8 - Claude Opus 4.8 (current)\n"
            }),
        );
        // Invalid local model slug with valid effort parameter must be ignored as a pair.
        std::fs::write(
            root.path().join("cli-config.json"),
            json!({
                "selectedModel": {
                    "modelId": "bad;injection",
                    "parameters": [{"id": "effort", "value": "high"}]
                }
            })
            .to_string(),
        )
        .unwrap();
        let cfg = Config::from_env(&env).unwrap();
        assert_eq!(local_config(&cfg), (None, None));
        let (_, defaults) = models_with_default(&cfg, Duration::from_secs(10)).unwrap();
        assert_eq!(
            defaults.model.as_deref(),
            Some("cursor-agent/claude-opus-4-8")
        );
        assert_eq!(defaults.effort, None);
        assert_eq!(defaults.source, Some(DefaultSource::RuntimeDefault));
    }

    #[cfg(unix)]
    #[test]
    fn locate_accepts_symlinked_cursor_agent_and_rejects_unrelated_agent() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let root = tempfile::tempdir().unwrap();
        let bin_dir = root.path().join("bin");
        let cursor_dir = root
            .path()
            .join("share")
            .join("cursor-agent")
            .join("versions");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&cursor_dir).unwrap();

        let real_cursor = cursor_dir.join("cursor-agent");
        std::fs::write(&real_cursor, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&real_cursor, std::fs::Permissions::from_mode(0o700)).unwrap();

        let unrelated = bin_dir.join("agent");
        std::fs::write(&unrelated, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&unrelated, std::fs::Permissions::from_mode(0o700)).unwrap();
        let env = HashMap::from([("PATH".into(), bin_dir.to_string_lossy().into_owned())]);
        assert!(locate(&env).is_err());

        std::fs::remove_file(&unrelated).unwrap();
        symlink(&real_cursor, &unrelated).unwrap();
        assert_eq!(
            locate(&env).unwrap(),
            crate::process_groups::plain(real_cursor.canonicalize().unwrap())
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
            ("CURSOR_CONFIG_DIR".into(), String::new()),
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

        // Signed-out status and signed-out complete() preflight.
        super::super::fake_runtime::install(root.path(), &json!({"name":"signed_out"}));
        let signed_out = status(&cfg, Duration::from_secs(5)).unwrap();
        assert!(!signed_out.authenticated);
        let auth_err = complete(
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
        assert_eq!(auth_err.kind, FailureKind::Authentication);

        // Unsupported per-provider reasoning_effort fails before spawning Cursor CLI.
        for rejected in ["ultra", "extreme"] {
            let err = complete(
                &cfg,
                Request {
                    model: "cursor-agent/claude-opus-4-8",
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
    }

    #[test]
    fn collapses_effort_variants_preserves_modifiers_and_resolves_concrete_cli_slugs() {
        let real_output = "\
Available models

auto - Auto (default)
gpt-5.3-codex-low - Codex 5.3 Low
gpt-5.3-codex-low-fast - Codex 5.3 Low Fast
gpt-5.3-codex - Codex 5.3
gpt-5.3-codex-fast - Codex 5.3 Fast
gpt-5.3-codex-high - Codex 5.3 High
gpt-5.3-codex-high-fast - Codex 5.3 High Fast
gpt-5.3-codex-xhigh - Codex 5.3 Extra High
gpt-5.3-codex-xhigh-fast - Codex 5.3 Extra High Fast
composer-2.5 - Composer 2.5
grok-4.7-low - Grok 4.7 Low
grok-4.7-low-fast - Grok 4.7 Low Fast\u{200b}\u{200b}
grok-4.7-medium - Grok 4.7 Medium
grok-4.7-medium-fast - Grok 4.7 Medium Fast\u{200b}\u{200b}
grok-4.7-high - Grok 4.7 High
grok-4.7-high-fast - Grok 4.7 High Fast\u{200b}\u{200b}
grok-4.7-xhigh - Grok 4.7 Extra High
grok-4.7-xhigh-fast - Grok 4.7 Extra High Fast\u{200b}\u{200b}
gpt-5.5-none - GPT-5.5 1M None
gpt-5.5-low - GPT-5.5 1M Low
gpt-5.5-medium - GPT-5.5 1M
gpt-5.5-high - GPT-5.5 1M High
gpt-5.5-extra-high - GPT-5.5 1M Extra High
claude-4.6-opus-high-thinking - Claude Opus 4.6 1M Thinking
claude-4.6-opus-max-thinking - Claude Opus 4.6 1M Max Thinking
claude-fable-5-thinking-high - Claude Fable 5 1M Thinking (NO ZDR)
claude-fable-5-thinking-xhigh - Claude Fable 5 1M Extra High Thinking (NO ZDR)
muse-ember-1.1-minimal - Muse Ember 1.1 Minimal
muse-ember-1.1-low - Muse Ember 1.1 Low
muse-ember-1.1-max - Muse Ember 1.1 Max
";
        let parsed = parse_models_with_markers(real_output);
        let summary: Vec<_> = parsed
            .models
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
                ("cursor-agent/auto", "Auto", Some(vec![])),
                (
                    "cursor-agent/gpt-5.3-codex",
                    "Codex 5.3",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "cursor-agent/gpt-5.3-codex-fast",
                    "Codex 5.3 Fast",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                ("cursor-agent/composer-2.5", "Composer 2.5", Some(vec![])),
                (
                    "cursor-agent/grok-4.7",
                    "Grok 4.7",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "cursor-agent/grok-4.7-fast",
                    "Grok 4.7 Fast",
                    Some(vec![
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "cursor-agent/gpt-5.5",
                    "GPT-5.5 1M",
                    Some(vec![
                        "none".into(),
                        "low".into(),
                        "medium".into(),
                        "high".into(),
                        "xhigh".into()
                    ])
                ),
                (
                    "cursor-agent/claude-4.6-opus-thinking",
                    "Claude Opus 4.6 1M Thinking",
                    Some(vec!["high".into(), "max".into()])
                ),
                (
                    "cursor-agent/claude-fable-5-thinking",
                    "Claude Fable 5 1M Thinking (NO ZDR)",
                    Some(vec!["high".into(), "xhigh".into()])
                ),
                (
                    "cursor-agent/muse-ember-1.1",
                    "Muse Ember 1.1",
                    Some(vec!["minimal".into(), "low".into(), "max".into()])
                ),
            ]
        );

        // Concrete CLI slug resolution for collapsed bases, `-fast`, `extra-high`, bare=`medium`,
        // and legacy suffixed configs.
        assert_eq!(
            resolve_cli_model(&parsed, "grok-4.7", Some("low")).unwrap(),
            "grok-4.7-low"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "grok-4.7-fast", Some("low")).unwrap(),
            "grok-4.7-low-fast"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "grok-4.7-fast", None).unwrap(),
            "grok-4.7-medium-fast"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "gpt-5.5", Some("xhigh")).unwrap(),
            "gpt-5.5-extra-high"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "gpt-5.3-codex", Some("medium")).unwrap(),
            "gpt-5.3-codex"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "gpt-5.3-codex", None).unwrap(),
            "gpt-5.3-codex"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "gpt-5.3-codex-high", None).unwrap(),
            "gpt-5.3-codex-high"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "gpt-5.3-codex-high", Some("low")).unwrap(),
            "gpt-5.3-codex-low"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "claude-4.6-opus-thinking", Some("max")).unwrap(),
            "claude-4.6-opus-max-thinking"
        );
        assert_eq!(
            resolve_cli_model(&parsed, "grok-4.7", Some("max"))
                .unwrap_err()
                .kind,
            FailureKind::InvalidRequest
        );

        // End-to-end local config normalization + concrete slug execution via fake runtime.
        let root = tempfile::tempdir().unwrap();
        let env = fake_env(
            root.path(),
            &json!({"name": "ok", "models_text": real_output}),
        );
        std::fs::write(
            root.path().join("cli-config.json"),
            json!({"selectedModel": {"modelId": "gpt-5.3-codex-high"}}).to_string(),
        )
        .unwrap();
        let cfg = Config::from_env(&env).unwrap();
        let (_, defaults) = models_with_default(&cfg, Duration::from_secs(10)).unwrap();
        assert_eq!(
            defaults.model.as_deref(),
            Some("cursor-agent/gpt-5.3-codex")
        );
        assert_eq!(defaults.effort.as_deref(), Some("high"));
        assert_eq!(defaults.source, Some(DefaultSource::LocalConfig));

        complete(
            &cfg,
            Request {
                model: "cursor-agent/grok-4.7-fast",
                system: "",
                user: "hi",
                images: &[],
                reasoning_effort: Some("low"),
                timeout: Duration::from_secs(10),
                cancel: None,
            },
        )
        .unwrap();
        let observed: Value =
            serde_json::from_slice(&std::fs::read(root.path().join("observed.json")).unwrap())
                .unwrap();
        assert_eq!(observed["model"], "grok-4.7-low-fast");
    }
}
