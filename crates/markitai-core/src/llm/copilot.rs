//! Official subscription runtime integration; no HTTP endpoint or dollar estimate.
use super::*;
use crate::subscription;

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
pub(super) const RUNTIME: cli::Runtime = cli::Runtime {
    name: "Copilot",
    auth: "CLI",
    valid_model: cli::valid_model,
    invalid_model: "Copilot model identifier is invalid",
    efforts: subscription::COPILOT_REASONING_EFFORTS,
    scheme: "copilot-cli",
    scope: &["COPILOT_HOME", "HOME"],
    executable: |env| Ok(subscription::CopilotConfig::from_env(env)?.into_executable()),
    request,
};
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
    cli::failure(error.kind, error.error, cli::Policy::Strict)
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

fn request(mut call: cli::Call<'_>) -> cli::Response {
    let config = subscription::CopilotConfig::from_env(call.env).map_err(cli::invalid)?;
    call.timeout = call.timeout.max(scaled_timeout(call.prompts));
    let decoded = call.images("Copilot", 90 * 1024 * 1024, 64 * 1024 * 1024, "64")?;
    let images: Vec<_> = decoded
        .iter()
        .map(|(mime, bytes)| (*mime, bytes.as_slice()))
        .collect();
    let started = std::time::Instant::now();
    let result = subscription::complete(&config, call.request(&images));
    let evidence = match &result {
        Ok(value) => &value.usage,
        Err(error) => &error.usage,
    };
    observed(call.usage, call.entry, evidence);
    let tokens = if call.observation.is_some() && result.is_ok() && !evidence.calls.is_empty() {
        let input = evidence
            .calls
            .iter()
            .try_fold(0u64, |sum, c| sum.checked_add(c.input_tokens?));
        let output = evidence
            .calls
            .iter()
            .try_fold(0u64, |sum, c| sum.checked_add(c.output_tokens?));
        (
            input.zip(output).and_then(|(a, b)| a.checked_add(b)),
            output,
        )
    } else {
        (None, None)
    };
    call.record(started, result.as_ref().map(|_| tokens).map_err(|e| e.kind));
    result.map(|v| v.text).map_err(failure)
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
