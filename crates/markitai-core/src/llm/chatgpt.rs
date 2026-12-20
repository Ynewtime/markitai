//! Subscription-only official Codex execution under the common LLM budget.
use super::*;
use crate::subscription;

pub(super) const RUNTIME: cli::Runtime = cli::Runtime {
    name: "ChatGPT",
    auth: "Codex",
    valid_model: subscription::chatgpt::valid_model,
    invalid_model: "ChatGPT model name is invalid; name one the installed Codex offers, as chatgpt/<model>",
    efforts: subscription::chatgpt::REASONING_EFFORTS,
    scheme: "codex-cli",
    scope: &["CODEX_HOME", "HOME"],
    executable: |env| Ok(subscription::chatgpt::Config::from_env(env)?.into_executable()),
    request,
};
fn observe(
    usage: &mut ConversionUsage,
    entry: &Deployment,
    evidence: &subscription::chatgpt::UsageEvidence,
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
        total.cache_creation_input_tokens,
    )
}
fn failure(error: subscription::chatgpt::Failure) -> Failure {
    cli::failure(
        error.kind,
        error.error,
        cli::Policy::Codex {
            reported: error.usage.aggregate.is_some(),
        },
    )
}
fn request(mut call: cli::Call<'_>) -> cli::Response {
    let config = subscription::chatgpt::Config::from_env(call.env).map_err(cli::invalid)?;
    let decoded = call.images("Codex", 44 * 1024 * 1024, 32 * 1024 * 1024, "32")?;
    let images: Vec<_> = decoded
        .iter()
        .map(|(mime, bytes)| (*mime, bytes.as_slice()))
        .collect();
    let started = std::time::Instant::now();
    let result = subscription::chatgpt::complete(&config, call.request(&images));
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
    fn a_newer_codex_release_is_named_once_in_the_document_warnings() {
        let root = tempfile::tempdir().unwrap();
        crate::subscription::fake_runtime::install(
            root.path(),
            &json!({"name":"ok","version":"0.171.0"}),
        );
        let env = HashMap::from([
            (
                "CODEX_CLI_PATH".to_owned(),
                crate::subscription::fake_runtime::program()
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "CODEX_HOME".to_owned(),
                root.path().to_string_lossy().into_owned(),
            ),
            ("PATH".to_owned(), std::env::var("PATH").unwrap()),
        ]);
        let cfg = crate::config::normalize(&json!({"llm":{"model_list":[{"model_name":"default",
            "litellm_params":{"model":"chatgpt/gpt-5.5"}}],
            "router_settings":{"timeout":20}},"cache":{"enabled":false},
            "prompts":{"dir":"/nonexistent/markitai-test-prompts"}}))
        .unwrap();
        let prompts = Prompts {
            system: "Clean.".into(),
            user: "Body".into(),
            image: None,
            labels: Vec::new(),
            cache_scope: String::new(),
            is_public_url: false,
        };
        let scope = DocumentScope::new(&cfg);
        super::super::run(&prompts, &cfg, &env, &mut |_| {}).unwrap();
        super::super::run(&prompts, &cfg, &env, &mut |_| {}).unwrap();
        let warnings = scope.take_warnings();
        let newer: Vec<_> = warnings
            .iter()
            .filter(|warning| warning.starts_with("Codex 0.171.0 is newer than 0.159.0"))
            .collect();
        assert_eq!(newer.len(), 1, "{warnings:?}");
    }

    #[test]
    fn a_failed_codex_turn_is_sent_again_instead_of_failing_the_document() {
        let root = tempfile::tempdir().unwrap();
        crate::subscription::fake_runtime::install(root.path(), &json!({"name":"flaky"}));
        let env = HashMap::from([
            (
                "CODEX_CLI_PATH".to_owned(),
                crate::subscription::fake_runtime::program()
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "CODEX_HOME".to_owned(),
                root.path().to_string_lossy().into_owned(),
            ),
            ("PATH".to_owned(), std::env::var("PATH").unwrap()),
        ]);
        let cfg = crate::config::normalize(&json!({"llm":{"model_list":[{"model_name":"default",
            "litellm_params":{"model":"chatgpt/gpt-5.5"}}],
            "router_settings":{"timeout":20}},"cache":{"enabled":false},
            "prompts":{"dir":"/nonexistent/markitai-test-prompts"}}))
        .unwrap();
        let prompts = Prompts {
            system: "Clean.".into(),
            user: "Body".into(),
            image: None,
            labels: Vec::new(),
            cache_scope: String::new(),
            is_public_url: false,
        };
        let mut waited = 0;
        let (text, _) = super::super::run(&prompts, &cfg, &env, &mut |_| waited += 1).unwrap();
        assert!(!text.is_empty());
        assert_eq!(waited, 1);
    }
    fn entry() -> Deployment {
        Deployment {
            id: "chatgpt/gpt-5.5".into(),
            explicit_id: None,
            hidden_endpoint: false,
            public_only: false,
            group: "default".into(),
            model: "gpt-5.5".into(),
            provider: "chatgpt".into(),
            weight: 1,
            key_variable: None,
            key: None,
            endpoint: "codex-cli://fixture".into(),
            protocol: Protocol::Chat,
            max_tokens: None,
            reasoning_effort: None,
            supports_vision: None,
            cloud: None,
        }
    }
    #[test]
    fn a_signed_out_runtime_is_an_authentication_refusal_and_policy_stays_fatal() {
        use subscription::FailureKind as K;
        let classify = |kind| {
            failure(subscription::chatgpt::Failure {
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
    #[test]
    fn aggregate_totals_do_not_double_count_cached_input_or_invent_requests() {
        let mut usage = ConversionUsage::default();
        let evidence = subscription::chatgpt::UsageEvidence {
            aggregate: Some(subscription::chatgpt::TokenTotals {
                input_tokens: 11,
                output_tokens: 5,
                cached_input_tokens: 3,
                ..Default::default()
            }),
        };
        observe(&mut usage, &entry(), &evidence);
        assert_eq!(
            (usage.requests, usage.input_tokens, usage.output_tokens),
            (0, 11, 5)
        );
        assert!(!usage.cost_complete());
        assert_eq!(
            usage.by_model["chatgpt/gpt-5.5"]["incomplete_request_observations"],
            1
        );
        let before = usage.clone();
        observe(&mut usage, &entry(), &evidence);
        let delta = usage_difference(&usage, &before);
        assert_eq!(
            (delta.requests, delta.input_tokens, delta.output_tokens),
            (0, 11, 5)
        );
        observe(
            &mut usage,
            &entry(),
            &subscription::chatgpt::UsageEvidence::default(),
        );
        assert_eq!(usage.input_tokens, 22);
    }
    #[test]
    fn zero_totals_remain_unknown_and_whole_fallback_pool_bypasses_cache() {
        let mut usage = ConversionUsage::default();
        observe(
            &mut usage,
            &entry(),
            &subscription::chatgpt::UsageEvidence {
                aggregate: Some(Default::default()),
            },
        );
        assert!(!usage.cost_complete());
        assert_eq!(usage.requests, 0);
        let rows = vec![
            json!({"litellm_params":{"model":"openai/gpt-4.1"}}),
            json!({"model_name":"fallback","litellm_params":{"model":"chatgpt/gpt-5.5"}}),
        ];
        assert!(claude::subscription_pool(&rows));
        let mut disabled = rows;
        disabled[1]["litellm_params"]["weight"] = json!(0);
        assert!(!claude::subscription_pool(&disabled));
    }
}
