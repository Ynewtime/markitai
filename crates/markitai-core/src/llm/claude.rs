//! Official subscription runtime integration; no HTTP endpoint or dollar estimate.
use super::*;
use crate::subscription;

pub(super) const WARNING: &str = "Subscription dollar cost and unreported request or token counts are unknown. Persistent response caching and cross-call merging are disabled for pools containing official subscription runtimes because their account may change.";
pub(super) fn subscription_pool(entries: &[Value]) -> bool {
    copilot::pool_has_copilot(entries)
        || entries.iter().any(|entry| {
            entry
                .pointer("/litellm_params/weight")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                > 0
                && entry
                    .pointer("/litellm_params/model")
                    .and_then(Value::as_str)
                    .is_some_and(|model| {
                        model.starts_with("claude-agent/")
                            || model.starts_with("chatgpt/")
                            || model.starts_with("cursor-agent/")
                            || model.starts_with("agy/")
                    })
        })
}
pub(super) const RUNTIME: cli::Runtime = cli::Runtime {
    name: "Claude",
    auth: "CLI",
    valid_model: cli::valid_model,
    invalid_model: "Claude model identifier is invalid",
    efforts: subscription::claude::REASONING_EFFORTS,
    scheme: "claude-cli",
    scope: &["CLAUDE_CONFIG_DIR", "HOME"],
    executable: |env| Ok(subscription::claude::Config::from_env(env)?.into_executable()),
    request,
};
fn route_tokens(evidence: &subscription::claude::UsageEvidence) -> (Option<u64>, Option<u64>) {
    use subscription::claude::TokenCounts;
    fn totals<'a>(mut items: impl Iterator<Item = &'a TokenCounts>) -> Option<(u64, u64)> {
        items.try_fold((0u64, 0u64), |(input, output), row| {
            Some((
                input
                    .checked_add(row.input_tokens?)?
                    .checked_add(row.cache_read_tokens?)?
                    .checked_add(row.cache_write_tokens?)?,
                output.checked_add(row.output_tokens?)?,
            ))
        })
    }
    let known = if let Some(aggregate) = &evidence.aggregate {
        if aggregate.by_model.is_empty() {
            totals(std::iter::once(&aggregate.totals))
        } else {
            totals(aggregate.by_model.values())
        }
    } else if !evidence.calls.is_empty() {
        evidence
            .calls
            .iter()
            .try_fold((0u64, 0u64), |(input, output), call| {
                Some((
                    input
                        .checked_add(call.input_tokens?)?
                        .checked_add(call.cache_read_tokens?)?
                        .checked_add(call.cache_write_tokens?)?,
                    output.checked_add(call.output_tokens?)?,
                ))
            })
    } else {
        None
    };
    (
        known.and_then(|(input, output)| input.checked_add(output)),
        known.map(|(_, output)| output),
    )
}
fn failure(error: subscription::claude::Failure) -> Failure {
    cli::failure(error.kind, error.error, cli::Policy::Strict)
}
fn request(mut call: cli::Call<'_>) -> cli::Response {
    let config = subscription::claude::Config::from_env(call.env).map_err(cli::invalid)?;
    let decoded = call.images("Claude", 10 * 1024 * 1024, 15 * 1024 * 1024 / 2, "7.5")?;
    let images: Vec<_> = decoded
        .iter()
        .map(|(mime, bytes)| (*mime, bytes.as_slice()))
        .collect();
    let started = std::time::Instant::now();
    let result = subscription::claude::complete(&config, call.request(&images));
    let evidence = match &result {
        Ok(value) => &value.usage,
        Err(error) => &error.usage,
    };
    subscription_accounting::observe_claude(call.usage, call.entry, evidence).map_err(|error| {
        Failure {
            kind: FailureKind::Blocked,
            error,
            retryable: false,
            fatal: true,
            document_fatal: true,
            retry_after: None,
            deployment: None,
        }
    })?;
    let tokens = route_tokens(evidence);
    call.record(started, result.as_ref().map(|_| tokens).map_err(|e| e.kind));
    result.map(|v| v.text).map_err(failure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subscription::{
        ObservedCall,
        claude::{AggregateUsage, TokenCounts, UsageEvidence},
    };
    #[test]
    fn adaptive_token_metrics_never_add_overlapping_totals_or_guess_missing_fields() {
        let complete = TokenCounts {
            input_tokens: Some(11),
            output_tokens: Some(7),
            cache_read_tokens: Some(3),
            cache_write_tokens: Some(2),
        };
        let mut evidence = UsageEvidence {
            calls: vec![ObservedCall {
                model: "claude-agent/model".into(),
                input_tokens: Some(11),
                output_tokens: Some(7),
                cache_read_tokens: Some(3),
                cache_write_tokens: Some(2),
            }],
            aggregate: Some(AggregateUsage {
                totals: complete.clone(),
                by_model: Default::default(),
            }),
        };
        assert_eq!(route_tokens(&evidence), (Some(23), Some(7)));
        evidence
            .aggregate
            .as_mut()
            .unwrap()
            .totals
            .cache_write_tokens = None;
        assert_eq!(route_tokens(&evidence), (None, None));
        evidence.aggregate = None;
        assert_eq!(route_tokens(&evidence), (Some(23), Some(7)));
        evidence.calls.clear();
        assert_eq!(route_tokens(&evidence), (None, None));
    }
    #[test]
    fn subscription_pool_checks_all_enabled_fallbacks_without_claiming_account_identity() {
        let rows = vec![
            json!({"litellm_params":{"model":"openai/gpt-4.1"}}),
            json!({"model_name":"fallback","litellm_params":{"model":"claude-agent/sonnet"}}),
        ];
        assert!(subscription_pool(&rows));
        let mut disabled = rows.clone();
        disabled[1]["litellm_params"]["weight"] = json!(0);
        assert!(!subscription_pool(&disabled));
        assert!(subscription_pool(&[
            json!({"litellm_params":{"model":"copilot/fixture"}})
        ]));
        assert!(subscription_pool(&[
            json!({"litellm_params":{"model":"cursor-agent/claude-opus-4-8"}})
        ]));
        assert!(subscription_pool(&[
            json!({"litellm_params":{"model":"agy/gemini-4-hydrogen"}})
        ]));
    }
}
