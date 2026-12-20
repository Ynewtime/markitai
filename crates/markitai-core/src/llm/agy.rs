//! Subscription-only official Antigravity CLI (`agy`) execution under the common LLM budget.
use super::*;
use crate::subscription;

pub(super) const RUNTIME: cli::Runtime = cli::Runtime {
    name: "Antigravity CLI",
    auth: "Antigravity CLI",
    valid_model: subscription::agy::valid_model,
    invalid_model: "Antigravity CLI model name is invalid; name one agy offers, as agy/<model>",
    efforts: subscription::agy::REASONING_EFFORTS,
    scheme: "agy-cli",
    scope: &["HOME", "USERPROFILE"],
    executable: |env| Ok(subscription::agy::Config::from_env(env)?.into_executable()),
    request,
};

fn observe(
    usage: &mut ConversionUsage,
    entry: &Deployment,
    evidence: &subscription::agy::UsageEvidence,
) -> cli::Tokens {
    let Some(total) = &evidence.aggregate else {
        return (None, None);
    };
    cli::aggregate(
        usage,
        entry,
        total.input_tokens,
        total.output_tokens,
        total.cached_input_tokens,
        0,
    )
}

fn failure(error: subscription::agy::Failure) -> Failure {
    cli::failure(
        error.kind,
        error.error,
        cli::Policy::Headless {
            reported: error.usage.aggregate.is_some(),
        },
    )
}

fn request(mut call: cli::Call<'_>) -> cli::Response {
    call.text_only(RUNTIME.name).map_err(cli::invalid)?;
    let config = subscription::agy::Config::from_env(call.env).map_err(cli::invalid)?;
    let started = std::time::Instant::now();
    let result = subscription::agy::complete(&config, call.request(&[]));
    let evidence = match &result {
        Ok(value) => &value.usage,
        Err(error) => &error.usage,
    };
    let tokens = observe(call.usage, call.entry, evidence);
    call.record(started, result.as_ref().map(|_| tokens).map_err(|e| e.kind));
    result.map(|v| v.text).map_err(failure)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_failure_is_document_fatal_not_batch_fatal() {
        let perm = failure(subscription::agy::Failure {
            kind: subscription::FailureKind::Permission,
            error: Error::Conversion(
                "Antigravity CLI attempted an unrequested tool or subagent".into(),
            ),
            usage: Default::default(),
        });
        assert!(!perm.fatal);
        assert!(perm.document_fatal);
        assert!(!perm.retryable);
        assert_eq!(perm.kind, FailureKind::Blocked);

        let limit = failure(subscription::agy::Failure {
            kind: subscription::FailureKind::ResourceLimit,
            error: Error::Conversion("limit".into()),
            usage: Default::default(),
        });
        assert!(limit.fatal);
        assert!(limit.document_fatal);
    }
}
