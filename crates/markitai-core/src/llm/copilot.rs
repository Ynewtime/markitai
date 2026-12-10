//! Official subscription runtime integration; no HTTP endpoint or dollar estimate.
use super::*;
use crate::subscription;
use sha2::{Digest, Sha256};
use std::sync::atomic::AtomicBool;

pub(super) const WARNING: &str = "Copilot subscription dollar cost and unreported token counts are unknown. Persistent response caching and cross-call merging are disabled for pools containing Copilot because the official runtime account may change.";

pub(super) fn pool_has_copilot(entries: &[Value]) -> bool {
    entries.iter().any(|entry| {
        entry
            .pointer("/litellm_params/weight")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            > 0
            && entry
                .pointer("/litellm_params/model")
                .and_then(Value::as_str)
                .is_some_and(|model| model.starts_with("copilot/"))
    })
}
pub(super) fn deployment(
    entry: &Value,
    env: &HashMap<String, String>,
    grouped: bool,
) -> Result<Deployment> {
    let params = &entry["litellm_params"];
    let id = nonempty(params.get("model"))
        .ok_or_else(|| Error::Config("Copilot model is required".into()))?;
    let model = id
        .strip_prefix("copilot/")
        .filter(|model| {
            !model.is_empty() && model.len() <= 512 && !model.chars().any(char::is_control)
        })
        .ok_or_else(|| Error::Config("Copilot model identifier is invalid".into()))?;
    for field in ["api_key", "api_base", "max_tokens"] {
        if params
            .get(field)
            .is_some_and(|value| !value.is_null() && value.as_str() != Some(""))
        {
            return Err(Error::Unsupported(format!(
                "Copilot subscription runtime does not accept {field}; use official CLI authentication and model defaults"
            )));
        }
    }
    let reasoning_effort = match params.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) if value.trim().is_empty() => None,
        Some(Value::String(value)) => Some(
            ["low", "medium", "high", "xhigh"]
                .into_iter()
                .find(|allowed| value.trim().eq_ignore_ascii_case(allowed))
                .ok_or_else(|| {
                    Error::Config(
                        "Copilot reasoning_effort must be one of: low, medium, high, xhigh".into(),
                    )
                })?
                .to_owned(),
        ),
        _ => {
            return Err(Error::Config(
                "Copilot reasoning_effort must be one of: low, medium, high, xhigh".into(),
            ));
        }
    };
    if entry
        .pointer("/model_info/max_tokens")
        .is_some_and(|value| !value.is_null())
    {
        return Err(Error::Unsupported(
            "Copilot subscription runtime cannot enforce model_info.max_tokens".into(),
        ));
    }
    let config = subscription::CopilotConfig::from_env(env)?;
    // This digest isolates adaptive routing metrics. It is not an authenticated
    // account identity and must never enable persistent cache or single-flight.
    let mut hash = Sha256::new();
    let executable = config.executable().to_string_lossy();
    for value in [
        executable.as_ref(),
        env.get("COPILOT_HOME").map(String::as_str).unwrap_or(""),
        env.get("HOME").map(String::as_str).unwrap_or(""),
    ] {
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value.as_bytes());
    }
    let token = ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"]
        .iter()
        .find_map(|key| env.get(*key).filter(|value| !value.is_empty()));
    if let Some(token) = token {
        hash.update(token.len().to_le_bytes());
        hash.update(token.as_bytes());
    }
    let endpoint = format!("copilot-cli://{}", crate::hex(hash.finalize()));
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
        provider: "copilot".into(),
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
fn observed(
    usage: &mut ConversionUsage,
    entry: &Deployment,
    evidence: &subscription::UsageEvidence,
) {
    for call in &evidence.calls {
        let mut data = json!({"model":format!("copilot/{}",call.model),"usage":{}});
        let fields = [
            ("prompt_tokens", call.input_tokens),
            ("completion_tokens", call.output_tokens),
        ];
        for (name, value) in fields {
            if let Some(value) = value {
                data["usage"][name] = json!(value);
            }
        }
        if let Some(value) = call.cache_read_tokens {
            data["usage"]["prompt_tokens_details"] = json!({"cached_tokens":value});
        }
        // The subscription identity has no catalog tariff; the runtime multiplier
        // is intentionally absent. Each distinct observed API call is unpriced.
        record_usage(usage, entry, &data);
    }
}
fn failure(error: subscription::Failure) -> Failure {
    use subscription::FailureKind as K;
    let kind = match error.kind {
        K::Authentication => FailureKind::Authentication,
        K::Refusal => FailureKind::Refusal,
        K::Truncated => FailureKind::Truncated,
        K::InvalidRequest | K::Unsupported => FailureKind::InvalidRequest,
        K::Permission | K::ResourceLimit | K::Cancelled => FailureKind::Blocked,
        _ => FailureKind::Transport,
    };
    let fatal = matches!(error.kind, K::Permission | K::ResourceLimit | K::Cancelled);
    Failure {
        kind,
        error: error.error,
        retryable: false,
        fatal,
        document_fatal: true,
        retry_after: None,
        deployment: None,
    }
}
/// How long a Copilot request may take for its size, as Python markitai
/// scales it: 60 seconds plus one per 500 characters of text, half again for
/// pictures and 10 seconds per further picture, within 60 to 600 seconds. A
/// longer configured `router_settings.timeout` still applies.
fn scaled_timeout(prompts: &Prompts) -> Duration {
    let characters = prompts.system.chars().count() + prompts.user.chars().count();
    let mut seconds = 60.0 + characters as f64 / 500.0;
    let pictures = prompts.image.as_ref().map_or(0, Vec::len);
    if pictures > 0 {
        seconds = seconds * 1.5 + 10.0 * (pictures - 1) as f64;
    }
    Duration::from_secs(seconds.clamp(60.0, 600.0) as u64)
}

pub(super) fn request(
    entry: &Deployment,
    prompts: &Prompts,
    env: &HashMap<String, String>,
    timeout: Duration,
    stop: Option<&AtomicBool>,
    usage: &mut ConversionUsage,
    observation: Option<&mut routing::Observation>,
) -> std::result::Result<String, Failure> {
    let config = subscription::CopilotConfig::from_env(env).map_err(|error| Failure {
        kind: FailureKind::InvalidRequest,
        error,
        retryable: false,
        fatal: false,
        document_fatal: true,
        retry_after: None,
        deployment: None,
    })?;
    let mut decoded = Vec::new();
    let mut size = 0usize;
    for (mime, encoded) in prompts.image.as_deref().unwrap_or(&[]) {
        // Avoid allocating an oversized decoded buffer before the adapter check.
        if encoded.len() > 90 * 1024 * 1024 {
            return Err(Failure::resource_limit(
                "Copilot image payload is oversized",
            ));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|_| Failure::resource_limit("Copilot image payload is invalid"))?;
        size = size
            .checked_add(bytes.len())
            .ok_or_else(|| Failure::resource_limit("Copilot image payload is oversized"))?;
        if size > 64 * 1024 * 1024 {
            return Err(Failure::resource_limit(
                "Copilot image payload exceeds 64 MiB",
            ));
        }
        decoded.push((mime.as_str(), bytes));
    }
    let images: Vec<_> = decoded
        .iter()
        .map(|(mime, bytes)| (*mime, bytes.as_slice()))
        .collect();
    let started = std::time::Instant::now();
    let result = subscription::complete(
        &config,
        subscription::Request {
            model: &entry.id,
            system: &prompts.system,
            user: &prompts.user,
            images: &images,
            reasoning_effort: entry.reasoning_effort.as_deref(),
            timeout: timeout.max(scaled_timeout(prompts)),
            cancel: stop,
        },
    );
    let evidence = match &result {
        Ok(value) => &value.usage,
        Err(error) => &error.usage,
    };
    observed(usage, entry, evidence);
    if let Some(observation) = observation {
        if let Ok(value) = &result {
            let input = value
                .usage
                .calls
                .iter()
                .try_fold(0u64, |sum, call| sum.checked_add(call.input_tokens?));
            let output = value
                .usage
                .calls
                .iter()
                .try_fold(0u64, |sum, call| sum.checked_add(call.output_tokens?));
            let known = !value.usage.calls.is_empty();
            *observation = routing::Observation::Success {
                elapsed: started.elapsed(),
                total_tokens: if known {
                    input.zip(output).and_then(|(a, b)| a.checked_add(b))
                } else {
                    None
                },
                output_tokens: if known { output } else { None },
            };
        } else if matches!(
            result.as_ref().err().map(|error| error.kind),
            Some(subscription::FailureKind::Timeout)
        ) {
            *observation = routing::Observation::Timeout;
        }
    }
    result.map(|value| value.text).map_err(failure)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_timeout_grows_with_the_request() {
        let prompts = |characters: usize, pictures: usize| Prompts {
            system: String::new(),
            user: "x".repeat(characters),
            image: (pictures > 0).then(|| vec![("image/png".to_owned(), String::new()); pictures]),
            labels: Vec::new(),
            cache_scope: String::new(),
            is_public_url: false,
        };
        assert_eq!(scaled_timeout(&prompts(1_000, 0)), Duration::from_secs(62));
        assert_eq!(
            scaled_timeout(&prompts(100_000, 0)),
            Duration::from_secs(260)
        );
        assert_eq!(scaled_timeout(&prompts(1_000, 3)), Duration::from_secs(113));
        assert_eq!(
            scaled_timeout(&prompts(1_000_000, 0)),
            Duration::from_secs(600)
        );
    }
    #[test]
    fn an_unauthenticated_runtime_is_an_authentication_refusal_and_policy_stays_fatal() {
        use subscription::FailureKind as K;
        let classify = |kind| {
            failure(subscription::Failure {
                kind,
                error: Error::Conversion("authored runtime failure".into()),
                usage: Default::default(),
            })
        };
        let refused = classify(K::Authentication);
        assert_eq!(refused.kind, FailureKind::Authentication);
        assert!(!refused.fatal && !refused.retryable && refused.document_fatal);
        let policy = classify(K::Permission);
        assert_eq!(policy.kind, FailureKind::Blocked);
        assert!(policy.fatal);
    }
}
