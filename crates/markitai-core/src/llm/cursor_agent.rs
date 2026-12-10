//! Subscription-only official Cursor CLI execution under the common LLM budget.
use super::*;
use crate::subscription;
use sha2::{Digest, Sha256};
use std::sync::atomic::AtomicBool;

pub(super) fn deployment(
    entry: &Value,
    env: &HashMap<String, String>,
    grouped: bool,
) -> Result<Deployment> {
    let params = &entry["litellm_params"];
    let id = nonempty(params.get("model"))
        .ok_or_else(|| Error::Config("Cursor CLI model is required".into()))?;
    let model = id
        .strip_prefix("cursor-agent/")
        .filter(|model| subscription::cursor_agent::valid_model(model))
        .ok_or_else(|| {
            Error::Config(
                "Cursor CLI model name is invalid; name one Cursor offers, as cursor-agent/<model>"
                    .into(),
            )
        })?;
    for field in ["api_key", "api_base", "max_tokens"] {
        if params
            .get(field)
            .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
        {
            return Err(Error::Unsupported(format!(
                "Cursor CLI subscription runtime does not accept {field}; use official Cursor CLI authentication and model defaults"
            )));
        }
    }
    let reasoning_effort = match params.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) if value.trim().is_empty() => None,
        Some(Value::String(value)) => Some(
            subscription::cursor_agent::valid_reasoning_effort(value)
                .ok_or_else(|| {
                    Error::Config(
                        "Cursor CLI reasoning_effort must be one of: none, minimal, low, medium, high, xhigh, max"
                            .into(),
                    )
                })?
                .to_owned(),
        ),
        _ => {
            return Err(Error::Config(
                "Cursor CLI reasoning_effort must be one of: none, minimal, low, medium, high, xhigh, max".into(),
            ));
        }
    };
    if entry
        .pointer("/model_info/max_tokens")
        .is_some_and(|v| !v.is_null())
    {
        return Err(Error::Unsupported(
            "Cursor CLI subscription runtime cannot enforce model_info.max_tokens".into(),
        ));
    }
    let config = subscription::cursor_agent::Config::from_env(env)?;
    let mut hash = Sha256::new();
    let executable = config.executable().to_string_lossy();
    for value in [
        executable.as_ref(),
        env.get("CURSOR_CONFIG_DIR")
            .map(String::as_str)
            .unwrap_or(""),
        env.get("XDG_CONFIG_HOME").map(String::as_str).unwrap_or(""),
        env.get("HOME").map(String::as_str).unwrap_or(""),
    ] {
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value.as_bytes());
    }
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
        provider: "cursor-agent".into(),
        weight: params.get("weight").and_then(Value::as_u64).unwrap_or(1),
        key: None,
        key_variable: None,
        endpoint: format!("cursor-cli://{}", crate::hex(hash.finalize())),
        protocol: Protocol::Chat,
        max_tokens: None,
        reasoning_effort,
        supports_vision: entry
            .pointer("/model_info/supports_vision")
            .and_then(Value::as_bool),
        cloud: None,
    })
}

fn observe(
    usage: &mut ConversionUsage,
    entry: &Deployment,
    evidence: &subscription::cursor_agent::UsageEvidence,
) {
    let Some(total) = &evidence.aggregate else {
        return;
    };
    let mut delta = ConversionUsage {
        input_tokens: total.input_tokens,
        output_tokens: total.output_tokens,
        ..Default::default()
    };
    delta.by_model.insert(
        entry.id.clone(),
        json!({
            "requests": 0,
            "input_tokens": total.input_tokens,
            "output_tokens": total.output_tokens,
            "cached_input_tokens": total.cached_input_tokens,
            "cache_creation_input_tokens": total.cache_creation_input_tokens,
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
}

fn failure(error: subscription::cursor_agent::Failure) -> Failure {
    use subscription::FailureKind as K;
    let kind = match error.kind {
        K::Authentication => FailureKind::Authentication,
        K::Refusal => FailureKind::Refusal,
        K::Truncated => FailureKind::Truncated,
        K::InvalidRequest | K::Unsupported => FailureKind::InvalidRequest,
        K::Permission | K::ResourceLimit | K::Cancelled => FailureKind::Blocked,
        _ => FailureKind::Transport,
    };
    let transient =
        matches!(error.kind, K::RateLimit | K::Transport) && error.usage.aggregate.is_none();
    Failure {
        kind,
        error: error.error,
        retryable: transient,
        // Cursor `--mode ask` still exposes read-only tools, so a model attempting
        // a tool call is a document-level failure rather than a batch-fatal breach.
        fatal: matches!(error.kind, K::ResourceLimit | K::Cancelled),
        document_fatal: !transient,
        retry_after: None,
        deployment: None,
    }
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
    if prompts
        .image
        .as_deref()
        .is_some_and(|imgs| !imgs.is_empty())
    {
        return Err(Failure {
            kind: FailureKind::InvalidRequest,
            error: Error::Unsupported(
                "Cursor CLI headless mode does not support image attachments; use a vision-capable model"
                    .into(),
            ),
            retryable: false,
            fatal: false,
            document_fatal: true,
            retry_after: None,
            deployment: None,
        });
    }
    let config = subscription::cursor_agent::Config::from_env(env).map_err(|error| Failure {
        kind: FailureKind::InvalidRequest,
        error,
        retryable: false,
        fatal: false,
        document_fatal: true,
        retry_after: None,
        deployment: None,
    })?;
    let started = std::time::Instant::now();
    let result = subscription::cursor_agent::complete(
        &config,
        subscription::Request {
            model: &entry.id,
            system: &prompts.system,
            user: &prompts.user,
            images: &[],
            reasoning_effort: entry.reasoning_effort.as_deref(),
            timeout,
            cancel: stop,
        },
    );
    observe(
        usage,
        entry,
        match &result {
            Ok(value) => &value.usage,
            Err(error) => &error.usage,
        },
    );
    if let Some(observation) = observation {
        if let Ok(value) = &result {
            let known = value
                .usage
                .aggregate
                .as_ref()
                .filter(|t| t.input_tokens > 0 || t.output_tokens > 0);
            *observation = routing::Observation::Success {
                elapsed: started.elapsed(),
                total_tokens: known.and_then(|t| t.input_tokens.checked_add(t.output_tokens)),
                output_tokens: known.map(|t| t.output_tokens),
            };
        } else if matches!(
            result.as_ref().err().map(|e| e.kind),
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
    fn permission_failure_is_document_fatal_not_batch_fatal() {
        let perm = failure(subscription::cursor_agent::Failure {
            kind: subscription::FailureKind::Permission,
            error: Error::Conversion("Cursor CLI attempted an unrequested tool call".into()),
            usage: Default::default(),
        });
        assert!(!perm.fatal);
        assert!(perm.document_fatal);
        assert!(!perm.retryable);
        assert_eq!(perm.kind, FailureKind::Blocked);

        let limit = failure(subscription::cursor_agent::Failure {
            kind: subscription::FailureKind::ResourceLimit,
            error: Error::Conversion("limit".into()),
            usage: Default::default(),
        });
        assert!(limit.fatal);
        assert!(limit.document_fatal);
    }
}
