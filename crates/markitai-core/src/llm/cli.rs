//! Shared validation and routing for the official subscription CLIs.
use super::*;
use crate::subscription;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

type Env = HashMap<String, String>;
pub(super) type Response = std::result::Result<String, Failure>;

pub(super) struct Runtime {
    pub name: &'static str,
    pub auth: &'static str,
    pub valid_model: fn(&str) -> bool,
    pub invalid_model: &'static str,
    pub efforts: &'static [&'static str],
    pub scheme: &'static str,
    pub scope: &'static [&'static str],
    pub executable: fn(&Env) -> Result<PathBuf>,
    pub request: fn(Call<'_>) -> Response,
}

pub(super) fn find(provider: &str) -> Option<&'static Runtime> {
    match provider {
        "agy" => Some(&agy::RUNTIME),
        "chatgpt" => Some(&chatgpt::RUNTIME),
        "cursor-agent" => Some(&cursor_agent::RUNTIME),
        "claude-agent" => Some(&claude::RUNTIME),
        "copilot" => Some(&copilot::RUNTIME),
        _ => None,
    }
}

pub(super) fn valid_model(model: &str) -> bool {
    !model.is_empty() && model.len() <= 512 && !model.chars().any(char::is_control)
}

impl Runtime {
    pub(super) fn deployment(
        &self,
        entry: &Value,
        env: &Env,
        grouped: bool,
        id: &str,
    ) -> Result<Deployment> {
        let params = &entry["litellm_params"];
        let name = self.name;
        // Validate the shape here. Runtimes with a model catalog check
        // availability against the installed CLI when sending a request.
        let (provider, model) = id
            .split_once('/')
            .filter(|(_, model)| (self.valid_model)(model))
            .ok_or_else(|| Error::Config(self.invalid_model.into()))?;
        for field in ["api_key", "api_base", "max_tokens"] {
            if params
                .get(field)
                .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
            {
                return Err(Error::Unsupported(format!(
                    "{name} subscription runtime does not accept {field}; use official {} authentication and model defaults",
                    self.auth
                )));
            }
        }
        let reasoning_effort = match params.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(value) if value.as_str().is_some_and(|s| s.trim().is_empty()) => None,
            Some(value) => Some(
                value
                    .as_str()
                    .and_then(|s| {
                        self.efforts
                            .iter()
                            .find(|level| s.trim().eq_ignore_ascii_case(level))
                    })
                    .ok_or_else(|| {
                        Error::Config(format!(
                            "{name} reasoning_effort must be one of: {}",
                            self.efforts.join(", ")
                        ))
                    })?
                    .to_string(),
            ),
        };
        if entry
            .pointer("/model_info/max_tokens")
            .is_some_and(|v| !v.is_null())
        {
            return Err(Error::Unsupported(format!(
                "{name} subscription runtime cannot enforce model_info.max_tokens"
            )));
        }
        let endpoint = self.endpoint(env)?;
        Ok(Deployment {
            id: id.into(),
            explicit_id: nonempty(entry.pointer("/model_info/id")).map(str::to_owned),
            hidden_endpoint: super::hidden_endpoint(entry),
            public_only: super::public_only(entry),
            group: if grouped {
                entry
                    .get("model_name")
                    .and_then(Value::as_str)
                    .unwrap_or("default")
                    .into()
            } else {
                "default".into()
            },
            model: model.into(),
            provider: provider.into(),
            weight: params.get("weight").and_then(Value::as_u64).unwrap_or(1),
            key: None,
            key_variable: None,
            endpoint,
            protocol: Protocol::Chat,
            max_tokens: None,
            reasoning_effort,
            supports_vision: entry
                .pointer("/model_info/supports_vision")
                .and_then(Value::as_bool),
            cloud: None,
        })
    }

    /// This digest scopes routing metrics. Accounts may change, so it
    /// cannot identify requests for persistent caching or coalescing.
    fn endpoint(&self, env: &Env) -> Result<String> {
        let executable = (self.executable)(env)?;
        let mut hash = Sha256::new();
        let path = executable.to_string_lossy();
        let variables = self
            .scope
            .iter()
            .map(|k| env.get(*k).map(String::as_str).unwrap_or(""));
        for value in std::iter::once(path.as_ref()).chain(variables) {
            hash.update((value.len() as u64).to_le_bytes());
            hash.update(value.as_bytes());
        }
        if self.scheme == "copilot-cli" {
            let token = ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"]
                .iter()
                .find_map(|key| env.get(*key).filter(|value| !value.is_empty()));
            if let Some(token) = token {
                hash.update(token.len().to_le_bytes());
                hash.update(token.as_bytes());
            }
        }
        Ok(format!("{}://{}", self.scheme, crate::hex(hash.finalize())))
    }
}

pub(super) type Tokens = (Option<u64>, Option<u64>);

pub(super) struct Call<'a> {
    pub entry: &'a Deployment,
    pub prompts: &'a Prompts,
    pub env: &'a Env,
    pub timeout: Duration,
    pub stop: Option<&'a AtomicBool>,
    pub usage: &'a mut ConversionUsage,
    pub observation: Option<&'a mut routing::Observation>,
}

impl Call<'_> {
    pub fn text_only(&self, name: &str) -> Result<()> {
        if self
            .prompts
            .image
            .as_deref()
            .is_some_and(|imgs| !imgs.is_empty())
        {
            return Err(Error::Unsupported(format!(
                "{name} headless mode does not support image attachments; use a vision-capable model"
            )));
        }
        Ok(())
    }

    pub fn images(
        &self,
        name: &str,
        encoded_limit: usize,
        total_limit: usize,
        label: &str,
    ) -> std::result::Result<Vec<(&str, Vec<u8>)>, Failure> {
        let too_large = || Failure::resource_limit(&format!("{name} image payload is oversized"));
        let mut decoded = Vec::new();
        let mut size = 0usize;
        for (mime, encoded) in self.prompts.image.as_deref().unwrap_or(&[]) {
            // Bound the allocation before decoding, then check the combined size.
            if encoded.len() > encoded_limit {
                return Err(too_large());
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|_| {
                    Failure::resource_limit(&format!("{name} image payload is invalid"))
                })?;
            size = size.checked_add(bytes.len()).ok_or_else(too_large)?;
            if size > total_limit {
                return Err(Failure::resource_limit(&format!(
                    "{name} image payload exceeds {label} MiB"
                )));
            }
            decoded.push((mime.as_str(), bytes));
        }
        Ok(decoded)
    }

    pub fn request<'a>(&'a self, images: &'a [(&'a str, &'a [u8])]) -> subscription::Request<'a> {
        subscription::Request {
            model: &self.entry.id,
            system: &self.prompts.system,
            user: &self.prompts.user,
            images,
            reasoning_effort: self.entry.reasoning_effort.as_deref(),
            timeout: self.timeout,
            cancel: self.stop,
        }
    }

    pub fn record(
        &mut self,
        started: std::time::Instant,
        result: std::result::Result<Tokens, subscription::FailureKind>,
    ) {
        if let Some(observation) = &mut self.observation {
            **observation = match result {
                Ok((total_tokens, output_tokens)) => routing::Observation::Success {
                    elapsed: started.elapsed(),
                    total_tokens,
                    output_tokens,
                },
                Err(subscription::FailureKind::Timeout) => routing::Observation::Timeout,
                Err(_) => return,
            };
        }
    }
}

pub(super) fn invalid(error: Error) -> Failure {
    Failure {
        kind: FailureKind::InvalidRequest,
        error,
        retryable: false,
        fatal: false,
        document_fatal: true,
        retry_after: None,
        deployment: None,
    }
}

/// Only request-level failures before a CLI reports billable usage may
/// qualify for a retry. Headless tool attempts stop the current document.
pub(super) enum Policy {
    Strict,
    Codex { reported: bool },
    Headless { reported: bool },
}

pub(super) fn failure(kind: subscription::FailureKind, error: Error, policy: Policy) -> Failure {
    use subscription::FailureKind as K;
    let retryable = matches!(kind, K::RateLimit | K::Transport)
        && matches!(
            policy,
            Policy::Codex { reported: false } | Policy::Headless { reported: false }
        );
    let fatal = matches!(kind, K::ResourceLimit | K::Cancelled)
        || (matches!(kind, K::Permission) && !matches!(policy, Policy::Headless { .. }));
    let kind = match kind {
        K::Authentication => FailureKind::Authentication,
        K::Refusal => FailureKind::Refusal,
        K::Truncated => FailureKind::Truncated,
        K::InvalidRequest | K::Unsupported => FailureKind::InvalidRequest,
        K::Permission | K::ResourceLimit | K::Cancelled => FailureKind::Blocked,
        _ => FailureKind::Transport,
    };
    Failure {
        kind,
        error,
        retryable,
        fatal,
        document_fatal: !retryable,
        retry_after: None,
        deployment: None,
    }
}

/// Aggregate-only runtimes cannot tell how many requests they made.
/// Cached input belongs to the reported input total.
pub(super) fn aggregate(
    usage: &mut ConversionUsage,
    entry: &Deployment,
    input: u64,
    output: u64,
    cached: u64,
    created: u64,
) -> Tokens {
    let mut delta = ConversionUsage {
        input_tokens: input,
        output_tokens: output,
        ..Default::default()
    };
    delta.by_model.insert(
        entry.id.clone(),
        json!({
            "requests": 0,
            "input_tokens": input,
            "output_tokens": output,
            "cached_input_tokens": cached,
            "cache_creation_input_tokens": created,
            "cost_usd": 0.0,
            "priced_requests": 0,
            "unpriced_requests": 0,
            "cost_status": "unknown",
            "incomplete_request_observations": 1,
        }),
    );
    DOCUMENT_ACCOUNTING.with(|slot| {
        if let Some(state) = slot.borrow().as_ref() {
            let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
            state
                .dollars
                .observe(pricing::Quote::Unknown(pricing::UnknownPrice::Provider));
            merge_usage(&mut state.usage, &delta);
        }
    });
    merge_usage(usage, &delta);
    if input == 0 && output == 0 {
        (None, None)
    } else {
        (input.checked_add(output), Some(output))
    }
}
