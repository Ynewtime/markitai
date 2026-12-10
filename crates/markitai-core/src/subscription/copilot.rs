use super::process::{Process, limit, protocol};
use super::*;
use base64::Engine;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

const MAX_TEXT: usize = 8 * 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CALLS: usize = 64;

fn no_events(message: &Value) -> Result<(), Failure> {
    if message.get("method").and_then(Value::as_str) == Some("session.event") {
        return Err(protocol());
    }
    Ok(())
}
/// The runtime, started and checked: protocol 3 is required (another one is
/// known to be incompatible); the verified CLI release 1.0.90-2 or a newer
/// one, which is used with a one-time warning. Returns the release it reports.
fn start(
    config: &CopilotConfig,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<(Process, String), Failure> {
    let mut process = Process::spawn(config, timeout, cancel)?;
    let connected = process.call("connect", json!({"clientInfo":{"editorName":"markitai","editorVersion":env!("CARGO_PKG_VERSION")},"supportedTaskKinds":[]}), cancel, &mut no_events)?;
    if connected.get("protocolVersion").and_then(Value::as_u64) != Some(COPILOT_PROTOCOL) {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Copilot protocol version is unsupported; the adapter requires protocol 3",
        ));
    }
    let version = process.call("status.get", json!({}), cancel, &mut no_events)?;
    if version.get("protocolVersion").and_then(Value::as_u64) != Some(COPILOT_PROTOCOL) {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Copilot protocol version is unsupported; the adapter requires protocol 3",
        ));
    }
    let installed = version
        .get("version")
        .and_then(Value::as_str)
        .filter(|installed| installed.len() <= 64)
        .filter(|installed| compare_release(installed, COPILOT_CLI_VERSION, 0) != Release::Older);
    let Some(installed) = installed else {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Installed Copilot CLI is older than the supported release 1.0.90-2",
        ));
    };
    Ok((process, installed.to_owned()))
}
fn authenticated(
    process: &mut Process,
    installed: &str,
    cancel: Option<&AtomicBool>,
) -> Result<AuthStatus, Failure> {
    let value = process.call("auth.getStatus", json!({}), cancel, &mut no_events)?;
    let authenticated = value
        .get("isAuthenticated")
        .and_then(Value::as_bool)
        .ok_or_else(protocol)?;
    let user = optional_string(&value, "login", 256)?;
    let source = optional_string(&value, "authType", 32)?;
    let host = optional_string(&value, "host", 1024)?;
    Ok(AuthStatus {
        provider: "copilot",
        authenticated,
        user,
        expires_at: None,
        error: (!authenticated)
            .then(|| "Copilot is not authenticated; run markitai auth copilot login".into()),
        details: json!({"source":"official_cli","verification":"runtime-auth-status","auth_type":source,"host":host,"cli_version":installed,"supported_from":COPILOT_CLI_VERSION,
            "newer_than_verified":compare_release(installed, COPILOT_CLI_VERSION, 0) == Release::Newer,
            "protocol_version":COPILOT_PROTOCOL}),
    })
}
pub fn status(config: &CopilotConfig, timeout: Duration) -> Result<AuthStatus, Failure> {
    let (mut process, installed) = start(config, timeout, None)?;
    authenticated(&mut process, &installed, None)
}
fn require_auth(
    process: &mut Process,
    installed: &str,
    cancel: Option<&AtomicBool>,
) -> Result<(), Failure> {
    let auth = authenticated(process, installed, cancel)?;
    if auth.details.get("auth_type").and_then(Value::as_str) == Some("api-key") {
        return Err(Failure::new(
            FailureKind::Unsupported,
            "Copilot is configured for BYOK instead of subscription authentication",
        ));
    }
    if !auth.authenticated {
        return Err(Failure::new(
            FailureKind::Authentication,
            "Copilot is not authenticated; run markitai auth copilot login",
        ));
    }
    Ok(())
}
pub(crate) fn valid_model(name: &str) -> bool {
    (1..=128).contains(&name.len())
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':' | b'/'))
}

/// Tier 1 local CLI config: read ONLY top-level `model` and `reasoning_effort`
/// from `$COPILOT_HOME/config.json` (default `~/.copilot/config.json`).
/// Never reads tokens, credentials, hooks, MCP servers or tool permissions.
pub(crate) fn local_config(config: &CopilotConfig) -> (Option<String>, Option<String>) {
    let dir = variable(&config.environment, "COPILOT_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            variable(&config.environment, "HOME")
                .or_else(|| variable(&config.environment, "USERPROFILE"))
                .filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".copilot"))
        });
    let Some(path) = dir.map(|d| d.join("config.json")) else {
        return (None, None);
    };
    let Some(text) = read_small_file(&path) else {
        return (None, None);
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) else {
        return (None, None);
    };
    let model = map
        .get("model")
        .and_then(Value::as_str)
        .map(|s| s.trim().strip_prefix("copilot/").unwrap_or(s.trim()))
        .filter(|s| valid_model(s))
        .map(str::to_owned);
    let effort = map
        .get("reasoning_effort")
        .or_else(|| map.get("reasoningEffort"))
        .and_then(Value::as_str)
        .and_then(valid_reasoning_effort)
        .map(str::to_owned);
    (model, effort)
}

/// Accepted `reasoningEffort` values for GitHub Copilot CLI (`>= 1.0.90-2`, protocol 3).
pub const REASONING_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh"];

/// Validate a `reasoning_effort` value against Copilot CLI's accepted levels.
pub fn valid_reasoning_effort(value: &str) -> Option<&'static str> {
    let trimmed = value.trim();
    REASONING_EFFORTS
        .iter()
        .copied()
        .find(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

/// The model `copilot/` defaults to (with `copilot/` prefix):
/// Tier 1 local `$COPILOT_HOME/config.json` (`model`), else Tier 2 resolved via
/// the same runtime catalog resolver as discovery, falling back to `copilot/auto`
/// if model listing fails transiently.
pub(crate) fn default_model(config: &CopilotConfig, timeout: Duration) -> String {
    if let Some(model) = local_config(config).0 {
        return format!("copilot/{model}");
    }
    models_with_default(config, timeout)
        .ok()
        .and_then(|(_, defaults)| defaults.model)
        .unwrap_or_else(|| "copilot/auto".into())
}

fn row_default_effort(row: &Value) -> Option<String> {
    [
        "defaultReasoningEffort",
        "default_reasoning_effort",
        "defaultEffort",
        "default_effort",
    ]
    .iter()
    .find_map(|key| row.get(*key).and_then(Value::as_str))
    .and_then(valid_reasoning_effort)
    .map(str::to_owned)
}

fn top_default_effort(value: &Value) -> Option<String> {
    ["defaultReasoningEffort", "default_reasoning_effort"]
        .iter()
        .find_map(|key| value.get(*key).and_then(Value::as_str))
        .and_then(valid_reasoning_effort)
        .map(str::to_owned)
}

fn resolve_default_from(
    local_model: Option<String>,
    local_effort: Option<String>,
    value: &Value,
    rows: &[Value],
) -> ProviderDefault {
    let enabled = |row: &&Value| {
        !matches!(
            row.pointer("/policy/state").and_then(Value::as_str),
            Some("disabled")
        )
    };
    if let Some(id) = local_model {
        let effort = local_effort
            .or_else(|| {
                rows.iter()
                    .filter(enabled)
                    .find(|row| row.get("id").and_then(Value::as_str) == Some(id.as_str()))
                    .and_then(row_default_effort)
            })
            .or_else(|| top_default_effort(value));
        return ProviderDefault {
            model: Some(format!("copilot/{id}")),
            effort,
            source: Some(DefaultSource::LocalConfig),
        };
    }
    let recommended = rows.iter().filter(enabled).find(|row| {
        row.get("isDefault").and_then(Value::as_bool) == Some(true)
            || row.get("is_default").and_then(Value::as_bool) == Some(true)
            || row.get("default").and_then(Value::as_bool) == Some(true)
    });
    let (tier2_id, tier2_effort) = if let Some(row) = recommended
        && let Some(id) = row
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| valid_model(id))
    {
        (id.to_owned(), row_default_effort(row))
    } else if let Some(id) = value
        .get("defaultModel")
        .or_else(|| value.get("default_model"))
        .and_then(Value::as_str)
        .map(|s| s.trim().strip_prefix("copilot/").unwrap_or(s.trim()))
        .filter(|id| valid_model(id))
    {
        let effort = rows
            .iter()
            .filter(enabled)
            .find(|row| row.get("id").and_then(Value::as_str) == Some(id))
            .and_then(row_default_effort);
        (id.to_owned(), effort)
    } else {
        let effort = rows
            .iter()
            .filter(enabled)
            .find(|row| row.get("id").and_then(Value::as_str) == Some("auto"))
            .and_then(row_default_effort);
        ("auto".to_owned(), effort)
    };
    let effort = local_effort
        .or(tier2_effort)
        .or_else(|| top_default_effort(value));
    ProviderDefault {
        model: Some(format!("copilot/{tier2_id}")),
        effort,
        source: Some(DefaultSource::RuntimeDefault),
    }
}

pub fn models_with_default(
    config: &CopilotConfig,
    timeout: Duration,
) -> Result<(Vec<Model>, ProviderDefault), Failure> {
    let (mut process, installed) = start(config, timeout, None)?;
    require_auth(&mut process, &installed, None)?;
    let value = process.call("models.list", json!({}), None, &mut no_events)?;
    let rows = value
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(protocol)?;
    if rows.len() > 4096 {
        return Err(limit());
    }
    let mut models = BTreeMap::new();
    for row in rows {
        if matches!(
            row.pointer("/policy/state").and_then(Value::as_str),
            Some("disabled")
        ) {
            continue;
        }
        let id = required_string(row, "id", 512)?;
        if id.contains(['\r', '\n', '\0']) {
            return Err(protocol());
        }
        let label = optional_string(row, "name", 512)?.unwrap_or_else(|| id.clone());
        let supports_vision = row
            .pointer("/capabilities/supports/vision")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let reasoning_efforts = if let Some(levels) = row
            .get("supportedReasoningEfforts")
            .or_else(|| row.get("supported_reasoning_efforts"))
            .or_else(|| row.pointer("/capabilities/supports/reasoningEfforts"))
            .and_then(Value::as_array)
        {
            let mut parsed: Vec<String> = levels
                .iter()
                .filter_map(Value::as_str)
                .filter_map(valid_reasoning_effort)
                .map(str::to_owned)
                .collect();
            super::sort_reasoning_efforts(&mut parsed);
            Some(parsed)
        } else if row
            .pointer("/capabilities/supports/reasoningEffort")
            .and_then(Value::as_bool)
            == Some(false)
        {
            Some(Vec::new())
        } else {
            None
        };
        models.insert(
            id.clone(),
            Model {
                model: format!("copilot/{id}"),
                label,
                supports_vision,
                reasoning_efforts,
            },
        );
    }
    let (local_model, local_effort) = local_config(config);
    let defaults = resolve_default_from(local_model, local_effort, &value, rows);
    Ok((models.into_values().collect(), defaults))
}

pub fn models(config: &CopilotConfig, timeout: Duration) -> Result<Vec<Model>, Failure> {
    models_with_default(config, timeout).map(|(models, _)| models)
}
fn session_config(
    model: &str,
    reasoning_effort: Option<&str>,
    system: &str,
    cwd: &std::path::Path,
) -> Value {
    let mut config = json!({"model":model,"clientName":"markitai","systemMessage":{"mode":"replace","content":system},
        "availableTools":[],"excludedTools":[],"toolFilterPrecedence":"excluded","tools":[],
        "requestPermission":true,"requestUserInput":false,"requestElicitation":false,"hooks":false,
        "workingDirectory":cwd,"configDir":cwd,"enableConfigDiscovery":false,
        "mcpServers":{},"customAgents":[],"customAgentsLocalOnly":true,"isExperimentalMode":false,
        "enableSessionTelemetry":false,"enableGitHubTelemetryForwarding":false,
        "enableOnDemandInstructionDiscovery":false,"enableFileHooks":false,"enableHostGitOperations":false,
        "enableSessionStore":false,"enableSkills":false,"skillDirectories":[],"pluginDirectories":[],
        "instructionDirectories":[],"organizationCustomInstructions":"","memory":{"enabled":false},
        "skipEmbeddingRetrieval":true,"embeddingCacheStorage":"in-memory","mcpOAuthTokenStorage":"in-memory",
        "streaming":false,"includeSubAgentStreamingEvents":false,"infiniteSessions":{"enabled":false}});
    if let Some(effort) = reasoning_effort {
        config["reasoningEffort"] = json!(effort);
    }
    config
}

pub fn complete(config: &CopilotConfig, request: Request<'_>) -> Result<Completion, Failure> {
    let model = request
        .model
        .strip_prefix("copilot/")
        .unwrap_or(request.model);
    if model.is_empty()
        || model.len() > 512
        || model.contains(['\r', '\n', '\0'])
        || request.user.is_empty()
        || request.user.len() > MAX_TEXT
        || request.system.len() > MAX_TEXT
        || request.images.len() > 100
    {
        return Err(limit());
    }
    let effort = match request.reasoning_effort {
        None => None,
        Some(value) => Some(valid_reasoning_effort(value).ok_or_else(|| {
            Failure::new(
                FailureKind::InvalidRequest,
                "Copilot reasoning_effort must be one of: low, medium, high, xhigh",
            )
        })?),
    };
    let mut images_size = 0usize;
    for (mime, bytes) in request.images {
        images_size = images_size.checked_add(bytes.len()).ok_or_else(limit)?;
        if images_size > MAX_IMAGE_BYTES
            || bytes.is_empty()
            || !matches!(
                *mime,
                "image/png" | "image/jpeg" | "image/webp" | "image/gif"
            )
        {
            return Err(limit());
        }
    }
    let mut state = Events {
        expected_model: model.to_owned(),
        ..Events::default()
    };
    let result = (|| {
        let (mut process, installed) = start(config, request.timeout, request.cancel)?;
        if compare_release(&installed, COPILOT_CLI_VERSION, 0) == Release::Newer {
            note_newer_release("Copilot CLI", &installed, COPILOT_CLI_VERSION);
        }
        require_auth(&mut process, &installed, request.cancel)?;
        let settings = session_config(model, effort, request.system, process.workspace.path());
        let created =
            process.call(
                "session.create",
                settings,
                request.cancel,
                &mut |message| match message
                    .pointer("/params/event/type")
                    .and_then(Value::as_str)
                {
                    Some("session.error") => Err(Failure::new(
                        FailureKind::Transport,
                        "Copilot could not create the requested session",
                    )),
                    Some(
                        "permission.requested" | "external_tool.requested" | "tool.execution_start",
                    ) => Err(Failure::new(
                        FailureKind::Permission,
                        "Copilot requested a tool during session creation",
                    )),
                    _ => Ok(()),
                },
            )?;
        state.session = required_string(&created, "sessionId", 512)?;
        let attachments: Vec<Value> = request.images.iter().enumerate().map(|(index,(mime,bytes))| {
            json!({"type":"blob","data":base64::engine::general_purpose::STANDARD.encode(bytes),"mimeType":mime,"displayName":format!("image-{}",index+1)})
        }).collect();
        let reply = process.call("session.send", json!({"sessionId":state.session,"prompt":request.user,"attachments":attachments,"mode":"enqueue"}), request.cancel, &mut |event| state.accept(event))?;
        let message_id = required_string(&reply, "messageId", 512)?;
        if state
            .origin
            .as_deref()
            .is_some_and(|origin| origin != message_id)
        {
            return Err(protocol());
        }
        state.expected_origin = Some(message_id);
        while !state.idle {
            let event = process.next(request.cancel)?;
            if event.get("method").is_none() {
                return Err(protocol());
            }
            state.accept(&event)?;
        }
        state.text()
    })();
    match result {
        Ok(text) => Ok(Completion {
            text,
            usage: state.usage,
        }),
        Err(mut error) => {
            error.usage = state.usage;
            Err(error)
        }
    }
}
#[derive(Default)]
struct Events {
    session: String,
    expected_model: String,
    expected_origin: Option<String>,
    origin: Option<String>,
    idle: bool,
    usage: UsageEvidence,
    calls: HashMap<String, ObservedCall>,
    event_ids: HashMap<String, ObservedCall>,
    message_key: Option<String>,
    chunks: BTreeMap<usize, String>,
    chunk_count: usize,
}
impl Events {
    fn accept(&mut self, message: &Value) -> Result<(), Failure> {
        if message.get("method").and_then(Value::as_str) != Some("session.event") {
            return Ok(());
        }
        let params = message.get("params").ok_or_else(protocol)?;
        if params.get("sessionId").and_then(Value::as_str) != Some(self.session.as_str()) {
            return Ok(());
        }
        let event = params.get("event").ok_or_else(protocol)?;
        let kind = required_string(event, "type", 128)?;
        let data = event
            .get("data")
            .filter(|value| value.is_object())
            .ok_or_else(protocol)?;
        // Subagents are not enabled. Their content cannot stand in for the requested
        // result; their usage, if nevertheless observed, must not be silently lost.
        let subagent = event.get("agentId").is_some_and(|value| !value.is_null())
            || data
                .get("parentToolCallId")
                .is_some_and(|value| !value.is_null());
        if kind == "assistant.usage" {
            self.record_usage(event, data)?;
            if subagent {
                return Err(Failure::new(
                    FailureKind::Permission,
                    "Copilot unexpectedly invoked another agent",
                ));
            }
            if data.get("isByok").and_then(Value::as_bool) == Some(true) {
                return Err(Failure::new(
                    FailureKind::Unsupported,
                    "Copilot selected BYOK instead of the requested subscription",
                ));
            }
            if data.get("contentFilterTriggered").and_then(Value::as_bool) == Some(true)
                || data.get("finishReason").and_then(Value::as_str) == Some("content_filter")
            {
                return Err(Failure::new(
                    FailureKind::Refusal,
                    "Copilot refused or filtered the response",
                ));
            }
            if data.get("finishReason").and_then(Value::as_str) == Some("length") {
                return Err(Failure::new(
                    FailureKind::Truncated,
                    "Copilot response was truncated",
                ));
            }
            if data
                .get("availableToolCount")
                .and_then(Value::as_u64)
                .is_some_and(|count| count > 0)
                || data
                    .get("numToolCalls")
                    .and_then(Value::as_u64)
                    .is_some_and(|count| count > 0)
            {
                return Err(Failure::new(
                    FailureKind::Permission,
                    "Copilot unexpectedly requested tools",
                ));
            }
            return Ok(());
        }
        if subagent {
            return Err(Failure::new(
                FailureKind::Permission,
                "Copilot unexpectedly invoked another agent",
            ));
        }
        match kind.as_str() {
            "permission.requested"
            | "external_tool.requested"
            | "tool.execution_start"
            | "user_input.requested"
            | "auto_mode_switch.requested" => Err(Failure::new(
                FailureKind::Permission,
                "Copilot requested an unsupported tool or permission",
            )),
            "session.error" => Err(match data.get("errorType").and_then(Value::as_str) {
                Some("authentication" | "authorization") => Failure::new(
                    FailureKind::Authentication,
                    "Copilot authentication or authorization failed",
                ),
                Some("rate_limit" | "quota") => Failure::new(
                    FailureKind::RateLimit,
                    "Copilot subscription quota or rate limit was reached",
                ),
                Some("query" | "model_not_supported") => Failure::new(
                    FailureKind::InvalidRequest,
                    "Copilot rejected the requested model or input",
                ),
                Some("context_limit") => Failure::new(
                    FailureKind::Truncated,
                    "Copilot could not fit the requested document",
                ),
                _ => Failure::new(
                    FailureKind::Transport,
                    "Copilot reported a terminal model error",
                ),
            }),
            "session.idle" => {
                if data.get("aborted").and_then(Value::as_bool) == Some(true) {
                    return Err(Failure::new(
                        FailureKind::Cancelled,
                        "Copilot request was interrupted",
                    ));
                }
                if data.get("mode").and_then(Value::as_str) == Some("autopilot") {
                    return Err(protocol());
                }
                self.idle = true;
                Ok(())
            }
            "assistant.message" => self.record_message(data),
            _ => Ok(()),
        }
    }
    fn record_usage(&mut self, event: &Value, data: &Value) -> Result<(), Failure> {
        let id = required_string(event, "id", 512)?;
        let call = ObservedCall {
            model: required_string(data, "model", 512)?,
            input_tokens: counter(data, "inputTokens")?,
            output_tokens: counter(data, "outputTokens")?,
            cache_read_tokens: counter(data, "cacheReadTokens")?,
            cache_write_tokens: counter(data, "cacheWriteTokens")?,
        };
        if let Some(previous) = self.event_ids.get(&id) {
            return if previous == &call {
                Ok(())
            } else {
                Err(protocol())
            };
        }
        if self.event_ids.len() == MAX_CALLS {
            return Err(limit());
        }
        let key = optional_string(data, "apiCallId", 512)?.unwrap_or_else(|| id.clone());
        if let Some(previous) = self.calls.get(&key) {
            if previous != &call {
                return Err(protocol());
            }
        } else {
            self.calls.insert(key, call.clone());
            self.usage.calls.push(call.clone());
        }
        // Keep only observed counters, not potentially large quota/debug payloads.
        self.event_ids.insert(id, call.clone());
        // `auto` lets Copilot choose the model, as Python markitai's default
        // does; any other model must be the one answering.
        if self.expected_model != "auto" && call.model != self.expected_model {
            return Err(Failure::new(
                FailureKind::Unsupported,
                "Copilot switched away from the requested model",
            ));
        }
        Ok(())
    }
    fn record_message(&mut self, data: &Value) -> Result<(), Failure> {
        if matches!(
            data.get("phase").and_then(Value::as_str),
            Some("analysis" | "reasoning")
        ) {
            return Ok(());
        }
        let origin = optional_string(data, "originatingMessageId", 512)?;
        if origin
            .as_ref()
            .zip(self.expected_origin.as_ref())
            .is_some_and(|(left, right)| left != right)
        {
            return Err(protocol());
        }
        if origin.is_some() {
            self.origin = origin;
        }
        let content = required_string(data, "content", MAX_TEXT)?;
        let count = counter(data, "chunkCount")?.unwrap_or(1);
        let index = counter(data, "chunkIndex")?.unwrap_or(0);
        if count == 0 || count > 256 || index >= count {
            return Err(protocol());
        }
        let key = if count == 1 {
            required_string(data, "messageId", 512)?
        } else {
            required_string(data, "apiCallId", 512)?
        };
        if self.message_key.as_ref() != Some(&key) {
            self.message_key = Some(key);
            self.chunks.clear();
            self.chunk_count = count as usize;
        }
        if self.chunk_count != count as usize {
            return Err(protocol());
        }
        if let Some(previous) = self.chunks.get(&(index as usize)) {
            if previous != &content {
                return Err(protocol());
            }
        } else {
            self.chunks.insert(index as usize, content);
        }
        if self.chunks.values().map(String::len).sum::<usize>() > MAX_TEXT {
            return Err(limit());
        }
        Ok(())
    }
    fn text(&self) -> Result<String, Failure> {
        if !self.idle || self.chunk_count == 0 || self.chunks.len() != self.chunk_count {
            return Err(Failure::new(
                FailureKind::Truncated,
                "Copilot completed without a complete final message",
            ));
        }
        let result: String = self.chunks.values().map(String::as_str).collect();
        if result.trim().is_empty() {
            return Err(Failure::new(
                FailureKind::Protocol,
                "Copilot completed with an empty response",
            ));
        }
        Ok(result)
    }
}
fn counter(value: &Value, key: &str) -> Result<Option<u64>, Failure> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(protocol),
    }
}
fn optional_string(value: &Value, key: &str, limit: usize) -> Result<Option<String>, Failure> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .filter(|value| value.len() <= limit)
            .map(|value| Some(value.to_owned()))
            .ok_or_else(protocol),
    }
}
fn required_string(value: &Value, key: &str, limit: usize) -> Result<String, Failure> {
    optional_string(value, key, limit)?
        .filter(|value| !value.is_empty())
        .ok_or_else(protocol)
}
