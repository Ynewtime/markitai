use super::*;
use serde_json::{Value, json};
use std::io::Cursor;

#[test]
fn releases_compare_number_by_number_with_a_revision_last() {
    use super::Release::{Newer, Older, Verified};
    for (installed, verified, line, expected) in [
        ("1.0.90-2", "1.0.90-2", 0, Verified),
        ("1.0.95", "1.0.90-2", 0, Newer),
        ("1.0.90-3", "1.0.90-2", 0, Newer),
        ("1.0.90", "1.0.90-2", 0, Older),
        ("1.0.89", "1.0.90-2", 0, Older),
        ("0.160.0", "0.159.0", 0, Newer),
        ("0.159.0", "0.159.0", 0, Verified),
        ("0.99.0", "0.159.0", 0, Older),
        ("2.1.300", "2.1.284", 2, Verified),
        ("2.2.0", "2.1.284", 2, Newer),
        ("10.0.0", "9.9.9", 0, Newer),
        ("2.1.284.1", "2.1.284", 2, Older),
        ("2.x.1", "2.1.284", 2, Older),
        ("", "2.1.284", 2, Older),
    ] {
        assert_eq!(
            compare_release(installed, verified, line),
            expected,
            "{installed}"
        );
    }
}

#[test]
fn framing_rejects_ambiguity_truncation_and_budgets() {
    for packet in [
        b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}".as_slice(),
        b"Content-Length: 3\r\n\r\n{}",
        b"Content-Length: +2\r\n\r\n{}",
        b"Content-Length: 999999999999\r\n\r\n",
        b"Content-Length: 2\r\n\r\nxx",
    ] {
        assert!(process::read_frame(&mut Cursor::new(packet), &mut 0).is_err());
    }
    let body = serde_json::to_vec(&json!({"text":"结束🚀"})).unwrap();
    let mut packet = format!(
        "Content-Length: {}\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n",
        body.len()
    )
    .into_bytes();
    packet.extend(body);
    assert_eq!(
        process::read_frame(&mut Cursor::new(packet), &mut 0).unwrap()["text"],
        "结束🚀"
    );
}

#[test]
fn runtime_lookup_honours_platform_names_and_reports_each_failure_plainly() {
    let root = tempfile::tempdir().unwrap();
    let missing = locate(
        &HashMap::from([("PATH".into(), root.path().to_string_lossy().into_owned())]),
        "COPILOT_CLI_PATH",
        "copilot",
        "Copilot",
        "not installed",
    )
    .unwrap_err();
    assert!(matches!(&missing, crate::Error::Unsupported(text) if text == "not installed"));
    let unavailable = locate(
        &HashMap::from([(
            "COPILOT_CLI_PATH".into(),
            root.path().join("absent").to_string_lossy().into_owned(),
        )]),
        "COPILOT_CLI_PATH",
        "copilot",
        "Copilot",
        "not installed",
    )
    .unwrap_err();
    assert_eq!(
        unavailable.to_string(),
        crate::Error::InvalidInput("Copilot executable is unavailable".into()).to_string()
    );
    let directory = locate(
        &HashMap::from([(
            "COPILOT_CLI_PATH".into(),
            root.path().to_string_lossy().into_owned(),
        )]),
        "COPILOT_CLI_PATH",
        "copilot",
        "Copilot",
        "not installed",
    )
    .unwrap_err();
    assert!(directory.to_string().contains("must be a regular file"));
    // A PATH search finds the runtime even when Windows spells the variable `Path`.
    let found = locate(
        &HashMap::from([(
            if cfg!(windows) { "Path" } else { "PATH" }.into(),
            fake_runtime::program()
                .parent()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        )]),
        "COPILOT_CLI_PATH",
        fake_runtime::program()
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap(),
        "Copilot",
        "not installed",
    )
    .unwrap();
    assert_eq!(found, process_groups_plain(fake_runtime::program()));
    let kept = retain(
        &HashMap::from([
            ("LANG".into(), "C.UTF-8".into()),
            ("OPENAI_API_KEY".into(), "must-not-leak".into()),
        ]),
        &["COPILOT_HOME"],
    );
    assert_eq!(kept.get("LANG").map(String::as_str), Some("C.UTF-8"));
    assert!(!kept.contains_key("OPENAI_API_KEY"));
}

fn process_groups_plain(path: std::path::PathBuf) -> std::path::PathBuf {
    crate::process_groups::plain(path.canonicalize().unwrap())
}

mod runtime {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::Instant;
    struct Fixture {
        root: tempfile::TempDir,
        cfg: CopilotConfig,
    }
    impl Fixture {
        fn new(mode: &str) -> Self {
            Self::with_program(mode, fake_runtime::program())
        }
        /// A runtime started through `program`: the stand-in itself, or a
        /// script that runs it.
        fn with_program(mode: &str, program: std::path::PathBuf) -> Self {
            let root = tempfile::Builder::new()
                .prefix("copilot fake space ")
                .tempdir()
                .unwrap();
            fake_runtime::install(
                root.path(),
                &json!({"mode":mode,"home":std::env::var("HOME").ok(),"cache_home":root.path().join("private cache")}),
            );
            let env = HashMap::from([
                (
                    "COPILOT_CLI_PATH".into(),
                    program.to_string_lossy().into_owned(),
                ),
                (
                    "COPILOT_HOME".into(),
                    root.path().to_string_lossy().into_owned(),
                ),
                (
                    "COPILOT_CACHE_HOME".into(),
                    root.path()
                        .join("private cache")
                        .to_string_lossy()
                        .into_owned(),
                ),
                ("COPILOT_GITHUB_TOKEN".into(), "test-only-secret".into()),
                ("GH_TOKEN".into(), "lower-priority-secret".into()),
                ("OPENAI_API_KEY".into(), "must-not-leak-to-child".into()),
                (
                    "COPILOT_PROVIDER_API_KEY".into(),
                    "must-not-select-BYOK".into(),
                ),
            ]);
            let cfg = CopilotConfig::from_env(&env).unwrap();
            Self { root, cfg }
        }
        fn request<'a>(&self, text: &'a str, cancel: Option<&'a AtomicBool>) -> Request<'a> {
            Request {
                model: "copilot/fixture",
                system: "fixed system",
                user: text,
                images: &[],
                reasoning_effort: None,
                timeout: Duration::from_secs(5),
                cancel,
            }
        }
        fn calls(&self) -> Vec<Value> {
            std::fs::read_to_string(self.root.path().join("requests.jsonl"))
                .unwrap_or_default()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }
        fn assert_private_cwd_removed(&self) {
            let cwd = std::fs::read_to_string(self.root.path().join("cwd")).unwrap();
            assert!(!std::path::Path::new(&cwd).exists());
            #[cfg(unix)]
            assert_eq!(
                std::fs::read_to_string(self.root.path().join("cwd-mode")).unwrap(),
                "0o700"
            );
        }
    }
    /// npm installs `copilot.cmd`; it is started through the command
    /// processor, whose argument quoting must hold through a path with spaces.
    #[cfg(windows)]
    #[test]
    fn a_command_script_shim_runs_the_runtime_with_its_arguments_intact() {
        let shims = tempfile::Builder::new()
            .prefix("npm shim space ")
            .tempdir()
            .unwrap();
        let shim = shims.path().join("copilot.cmd");
        std::fs::write(
            &shim,
            format!("@\"{}\" %*\r\n", fake_runtime::program().display()),
        )
        .unwrap();
        let fixture = Fixture::with_program("normal", shims.path().join("copilot"));
        assert_eq!(
            fixture.cfg.executable().extension().unwrap(),
            std::ffi::OsStr::new("cmd")
        );
        assert!(
            status(&fixture.cfg, Duration::from_secs(10))
                .unwrap()
                .authenticated
        );
        let result = complete(&fixture.cfg, fixture.request("through a shim", None)).unwrap();
        assert_eq!(result.text, "through a shim");
        fixture.assert_private_cwd_removed();
    }
    #[test]
    fn official_status_and_models_are_not_estimated_from_path_presence() {
        let fixture = Fixture::new("normal");
        let observed_status = status(&fixture.cfg, Duration::from_secs(5)).unwrap();
        assert!(observed_status.authenticated);
        assert_eq!(observed_status.user.as_deref(), Some("fixture-user"));
        assert_eq!(
            observed_status.details["verification"],
            "runtime-auth-status"
        );
        let models = models(&fixture.cfg, Duration::from_secs(5)).unwrap();
        assert_eq!(
            models
                .iter()
                .map(|model| model.model.as_str())
                .collect::<Vec<_>>(),
            ["copilot/a", "copilot/z"]
        );
        assert!(!models[0].supports_vision);
        assert!(models[1].supports_vision);
        fixture.assert_private_cwd_removed();
        let fixture = Fixture::new("unauth");
        assert!(
            !status(&fixture.cfg, Duration::from_secs(5))
                .unwrap()
                .authenticated
        );
        assert_eq!(
            complete(&fixture.cfg, fixture.request("text", None))
                .unwrap_err()
                .kind,
            FailureKind::Authentication
        );
        assert!(
            !fixture
                .calls()
                .iter()
                .any(|call| call["method"] == "session.send")
        );
    }
    #[test]
    fn connect_rejects_legacy_display_fields_and_preserves_private_cache_override() {
        let fixture = Fixture::new("normal");
        {
            let mut process =
                process::Process::spawn(&fixture.cfg, Duration::from_secs(5), None).unwrap();
            let failure = process.call("connect", json!({"clientInfo":{"name":"markitai","version":"0.1.0"},"supportedTaskKinds":[]}), None, &mut |_| Ok(())).unwrap_err();
            assert_eq!(failure.kind, FailureKind::Protocol);
        }
        assert!(
            status(&fixture.cfg, Duration::from_secs(5))
                .unwrap()
                .authenticated
        );
        assert_eq!(
            std::fs::read_to_string(
                fixture
                    .root
                    .path()
                    .join("private cache/fixture-cache-access")
            )
            .unwrap(),
            "private cache preserved"
        );
        let calls = fixture.calls();
        let valid = calls
            .iter()
            .rev()
            .find(|v| v["method"] == "connect")
            .unwrap();
        assert_eq!(valid["params"]["clientInfo"]["editorName"], "markitai");
        assert!(valid["params"]["clientInfo"].get("name").is_none());
        assert!(valid["params"]["clientInfo"].get("version").is_none());
        fixture.assert_private_cwd_removed();
    }
    #[test]
    fn complete_preserves_unicode_chunks_and_ordered_memory_images() {
        let fixture = Fixture::new("split");
        let text =
            "first\n\n```rust\nlet s = \"结束🚀\";\n```\n[link](target)\nPage number: 21\nEND";
        let images = [
            ("image/png", b"\x89PNG\r\n\x1a\nfixture".as_slice()),
            ("image/png", b"\x89PNG\r\n\x1a\nfixture".as_slice()),
        ];
        let mut request = fixture.request(text, None);
        request.images = &images;
        let result = complete(&fixture.cfg, request).unwrap();
        assert_eq!(result.text, text);
        assert_eq!(result.usage.calls.len(), 1);
        assert_eq!(result.usage.calls[0].input_tokens, Some(7));
        assert_eq!(result.usage.calls[0].output_tokens, Some(3));
        assert!(
            !serde_json::to_string(&result.usage)
                .unwrap()
                .contains("12.5")
        );
        fixture.assert_private_cwd_removed();
    }
    #[test]
    fn duplicate_usage_events_and_api_ids_do_not_double_count() {
        let fixture = Fixture::new("duplicate");
        let result = complete(&fixture.cfg, fixture.request("text", None)).unwrap();
        assert_eq!(result.usage.calls.len(), 1);
        let fixture = Fixture::new("conflict");
        let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
        assert_eq!(failure.kind, FailureKind::Protocol);
        assert_eq!(failure.usage.calls.len(), 1);
        assert_eq!(failure.usage.calls[0].input_tokens, Some(7));
    }
    #[test]
    fn no_usage_is_unknown_and_paid_terminal_error_retains_observations() {
        let fixture = Fixture::new("no_usage");
        let result = complete(&fixture.cfg, fixture.request("text", None)).unwrap();
        assert!(result.usage.calls.is_empty());
        let fixture = Fixture::new("paid_error");
        let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
        assert_eq!(failure.kind, FailureKind::Authentication);
        assert_eq!(failure.usage.calls.len(), 1);
        assert!(!failure.error.to_string().contains("credential-must"));
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|call| call["method"] == "session.send")
                .count(),
            1
        );
    }
    #[test]
    fn missing_or_unsuccessful_terminal_never_publishes_partial_text() {
        for (mode, kind) in [
            ("eof", FailureKind::Transport),
            ("empty", FailureKind::Truncated),
            ("aborted", FailureKind::Cancelled),
            ("length", FailureKind::Truncated),
        ] {
            let fixture = Fixture::new(mode);
            let failure = complete(
                &fixture.cfg,
                fixture.request("must not become success", None),
            )
            .unwrap_err();
            assert_eq!(failure.kind, kind, "{mode}");
            assert_eq!(failure.usage.calls.len(), 1);
            fixture.assert_private_cwd_removed();
        }
    }
    #[test]
    fn callback_and_permission_requests_are_denied_without_replay() {
        for mode in ["callback", "permission"] {
            let fixture = Fixture::new(mode);
            let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
            assert_eq!(failure.kind, FailureKind::Permission);
            assert!(!failure.error.to_string().contains("credential-must"));
            assert_eq!(
                fixture
                    .calls()
                    .iter()
                    .filter(|call| call["method"] == "session.send")
                    .count(),
                1
            );
            fixture.assert_private_cwd_removed();
        }
    }
    #[test]
    fn model_and_billing_route_switches_fail_but_preserve_actual_usage() {
        for (mode, kind) in [
            ("subagent", FailureKind::Permission),
            ("byok", FailureKind::Unsupported),
            ("wrong_model", FailureKind::Unsupported),
        ] {
            let fixture = Fixture::new(mode);
            let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
            assert_eq!(failure.kind, kind, "{mode}");
            assert_eq!(failure.usage.calls.len(), 1);
        }
    }
    #[test]
    fn auto_lets_copilot_choose_the_model() {
        let fixture = Fixture::new("normal");
        let mut request = fixture.request("text", None);
        request.model = "copilot/auto";
        let done = complete(&fixture.cfg, request).unwrap();
        assert_eq!(done.usage.calls[0].model, "fixture");
        // A named model must still be the one answering.
        let fixture = Fixture::new("wrong_model");
        let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
        assert_eq!(failure.kind, FailureKind::Unsupported);
    }
    #[test]
    fn a_newer_cli_release_is_used_and_an_older_one_refused() {
        let fixture = Fixture::new("normal");
        let reinstall = |version: &str| {
            fake_runtime::install(
                fixture.root.path(),
                &json!({"mode":"normal","home":std::env::var("HOME").ok(),
                    "cache_home":fixture.root.path().join("private cache"),"version":version}),
            );
        };
        reinstall("1.0.95");
        let status = status(&fixture.cfg, Duration::from_secs(10)).unwrap();
        assert_eq!(status.details["cli_version"], "1.0.95");
        assert_eq!(status.details["newer_than_verified"], true);
        assert!(complete(&fixture.cfg, fixture.request("text", None)).is_ok());
        reinstall("1.0.90-1");
        let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
        assert_eq!(failure.kind, FailureKind::Unsupported);
        assert!(
            failure
                .error
                .to_string()
                .contains("older than the supported release 1.0.90-2")
        );
        fixture.assert_private_cwd_removed();
    }
    #[test]
    fn protocol_version_and_response_limits_fail_closed() {
        for (mode, kind) in [
            ("wrong_protocol", FailureKind::Unsupported),
            ("oversized", FailureKind::ResourceLimit),
        ] {
            let fixture = Fixture::new(mode);
            assert_eq!(
                complete(&fixture.cfg, fixture.request("text", None))
                    .unwrap_err()
                    .kind,
                kind
            );
            fixture.assert_private_cwd_removed();
        }
    }
    #[test]
    fn a_stderr_flood_fails_the_request_before_its_deadline() {
        // Stderr used to be drained without a bound, so this ran to the timeout.
        let fixture = Fixture::new("stderr-flood");
        let failure = complete(&fixture.cfg, fixture.request("text", None)).unwrap_err();
        assert_eq!(failure.kind, FailureKind::ResourceLimit);
        assert!(!failure.error.to_string().contains("secret"));
        fixture.assert_private_cwd_removed();
    }
    #[test]
    fn timeout_and_cancellation_terminate_descendant_pipe_holders() {
        for cancelled in [false, true] {
            // A slow start of the fake runtime (a scanner holding a new
            // executable) can use up the deadline before it records anything;
            // that turn proves nothing about cleanup, so it is run again with
            // a longer deadline.
            let started = [1, 5, 15]
                .into_iter()
                .any(|scale| pipe_holder_turn(cancelled, scale));
            assert!(
                started,
                "the runtime never started (cancelled: {cancelled})"
            );
        }
    }
    /// One turn of the test above with deadlines `scale` times the usual;
    /// whether the runtime started before the turn ended.
    fn pipe_holder_turn(cancelled: bool, scale: u64) -> bool {
        let fixture = Fixture::new("hang");
        let cancel = Arc::new(AtomicBool::new(false));
        let notify = cancel.clone();
        let ready = fixture.root.path().join("descendant");
        let sender = cancelled.then(|| {
            std::thread::spawn(move || {
                let wait = Instant::now();
                while !ready.exists() && wait.elapsed() < Duration::from_secs(2 * scale) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                notify.store(true, Ordering::Release);
            })
        });
        let mut request = fixture.request("text", Some(&cancel));
        request.timeout = Duration::from_secs(if cancelled { 3 } else { 1 } * scale);
        let started = Instant::now();
        let failure = complete(&fixture.cfg, request).unwrap_err();
        assert_eq!(
            failure.kind,
            if cancelled {
                FailureKind::Cancelled
            } else {
                FailureKind::Timeout
            }
        );
        assert!(started.elapsed() < Duration::from_secs(4 * scale));
        if let Some(sender) = sender {
            sender.join().unwrap();
        }
        if !fixture.root.path().join("cwd").exists() {
            return false;
        }
        fixture.assert_private_cwd_removed();
        // The descendant holding the runtime's pipes, when the turn got
        // far enough to start it, was ended with the runtime.
        if let Ok(text) = std::fs::read_to_string(fixture.root.path().join("descendant")) {
            let pid: u32 = text.parse().unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while running(pid) {
                assert!(Instant::now() < deadline, "descendant {pid} survived");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        true
    }
    /// Whether `pid` names a process that has not ended (a Unix zombie has).
    fn running(pid: u32) -> bool {
        #[cfg(unix)]
        {
            let output = std::process::Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "stat="])
                .output()
                .unwrap();
            let state = String::from_utf8_lossy(&output.stdout);
            !state.trim().is_empty() && !state.trim().starts_with('Z')
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::{CloseHandle, FALSE, WAIT_TIMEOUT};
            use windows_sys::Win32::System::Threading::{
                OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
            };
            let process = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, FALSE, pid) };
            if process.is_null() {
                return false;
            }
            let alive = unsafe { WaitForSingleObject(process, 0) } == WAIT_TIMEOUT;
            unsafe { CloseHandle(process) };
            alive
        }
    }
    #[test]
    fn request_validation_happens_before_spawn() {
        let fixture = Fixture::new("normal");
        let mut request = fixture.request("text", None);
        request.model = "fixture\ninvalid";
        assert_eq!(
            complete(&fixture.cfg, request).unwrap_err().kind,
            FailureKind::ResourceLimit
        );
        assert!(!fixture.root.path().join("pid").exists());
    }
    #[test]
    fn copilot_local_config_defaults_and_reasoning_effort_forwarding() {
        let fixture = Fixture::new("normal");
        assert_eq!(
            copilot::default_model(&fixture.cfg, Duration::from_secs(5)),
            "copilot/auto"
        );
        let (_, defaults) = models_with_default(&fixture.cfg, Duration::from_secs(5)).unwrap();
        assert_eq!(defaults.model.as_deref(), Some("copilot/auto"));
        assert_eq!(defaults.effort, None);
        assert_eq!(defaults.source, Some(DefaultSource::RuntimeDefault));

        // Tier 1: local config.json reads ONLY model and reasoning_effort.
        std::fs::write(
            fixture.root.path().join("config.json"),
            json!({
                "model": "gpt-5.2",
                "reasoning_effort": "high",
                "token": "must-never-be-read"
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            copilot::default_model(&fixture.cfg, Duration::from_secs(5)),
            "copilot/gpt-5.2"
        );
        let (_, defaults) = models_with_default(&fixture.cfg, Duration::from_secs(5)).unwrap();
        assert_eq!(defaults.model.as_deref(), Some("copilot/gpt-5.2"));
        assert_eq!(defaults.effort.as_deref(), Some("high"));
        assert_eq!(defaults.source, Some(DefaultSource::LocalConfig));

        // Forwarding reasoning_effort sets `reasoningEffort` in `session.create`.
        let mut req = fixture.request("hello", None);
        req.reasoning_effort = Some("low");
        complete(&fixture.cfg, req).unwrap();
        let create = fixture
            .calls()
            .into_iter()
            .rev()
            .find(|call| call["method"] == "session.create")
            .unwrap();
        assert_eq!(create["params"]["reasoningEffort"], "low");

        // Invalid or unsupported per-provider reasoning_effort fails before spawning Copilot.
        for rejected in ["extreme", "none", "minimal", "max"] {
            let mut bad = fixture.request("hello", None);
            bad.reasoning_effort = Some(rejected);
            assert_eq!(
                complete(&fixture.cfg, bad).unwrap_err().kind,
                FailureKind::InvalidRequest,
                "{rejected}"
            );
        }
        fixture.assert_private_cwd_removed();
    }
}

#[test]
fn installed_runtime_detection_uses_only_program_locations() {
    let root = tempfile::tempdir().unwrap();
    let program = root
        .path()
        .join(if cfg!(windows) { "probe.cmd" } else { "probe" });
    std::fs::write(&program, "not executed").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut env = HashMap::from([
        ("PATH".into(), root.path().to_string_lossy().into_owned()),
        (
            "CODEX_CLI_PATH".into(),
            program.to_string_lossy().into_owned(),
        ),
        (
            "COPILOT_CLI_PATH".into(),
            root.path().to_string_lossy().into_owned(),
        ),
        (
            "CLAUDE_CLI_PATH".into(),
            root.path().join("missing").to_string_lossy().into_owned(),
        ),
        (
            "COPILOT_GITHUB_TOKEN".into(),
            "invalid\nsynthetic credential".into(),
        ),
    ]);
    assert_eq!(
        installed_runtimes(&env),
        vec![InstalledRuntime {
            provider: "chatgpt",
            label: "Codex CLI"
        }]
    );
    env.insert(
        "CODEX_CLI_PATH".into(),
        root.path().join("missing").to_string_lossy().into_owned(),
    );
    assert!(installed_runtimes(&env).is_empty());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        env.insert(
            "CODEX_CLI_PATH".into(),
            program.to_string_lossy().into_owned(),
        );
        std::fs::set_permissions(program, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(installed_runtimes(&env).is_empty());
    }
}

#[test]
fn signed_in_cache_skips_missing_home_and_writes_when_present() {
    let root = tempfile::tempdir().unwrap();
    let missing_dir = root.path().join("missing-home");
    let cache_path = missing_dir.join("subscription-cache.json");
    let entries = [SignedIn {
        provider: "chatgpt",
        label: "ChatGPT (Codex)",
        model: "chatgpt/gpt-5.4".into(),
    }];

    write_signed_in_cache_at(&cache_path, "fp-test", &entries);
    assert!(!missing_dir.exists());
    assert!(!cache_path.exists());

    std::fs::create_dir(&missing_dir).unwrap();
    write_signed_in_cache_at(&cache_path, "fp-test", &entries);
    assert!(cache_path.is_file());
    let bytes = std::fs::read(&cache_path).unwrap();
    let saved: SignedInCache = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(saved.version, 1);
    assert_eq!(saved.fingerprint, "fp-test");
    assert_eq!(saved.entries.len(), 1);
    assert_eq!(saved.entries[0].provider, "chatgpt");
    assert_eq!(saved.entries[0].model, "chatgpt/gpt-5.4");
}

#[test]
fn signed_in_detects_cursor_agent_and_agy_with_two_tier_defaults() {
    let cursor_dir = tempfile::tempdir().unwrap();
    let agy_home = tempfile::tempdir().unwrap();
    fake_runtime::install(cursor_dir.path(), &json!({"name":"ok"}));
    fake_runtime::install_agy(agy_home.path(), &json!({"name":"ok"}));
    let program = fake_runtime::program().to_string_lossy().into_owned();
    let empty_bin = tempfile::tempdir().unwrap();
    let env = HashMap::from([
        (
            "PATH".into(),
            empty_bin.path().to_string_lossy().into_owned(),
        ),
        ("CURSOR_AGENT_CLI_PATH".into(), program.clone()),
        (
            "CURSOR_CONFIG_DIR".into(),
            cursor_dir.path().to_string_lossy().into_owned(),
        ),
        ("AGY_CLI_PATH".into(), program),
        (
            "HOME".into(),
            agy_home.path().to_string_lossy().into_owned(),
        ),
        (
            "USERPROFILE".into(),
            agy_home.path().to_string_lossy().into_owned(),
        ),
    ]);
    let found = signed_in(&env);
    assert_eq!(
        found,
        vec![
            SignedIn {
                provider: "cursor-agent",
                label: "Cursor CLI",
                model: "cursor-agent/claude-opus-4-8".into(),
            },
            SignedIn {
                provider: "agy",
                label: "Antigravity CLI",
                model: "agy/gemini-4-hydrogen".into(),
            },
        ]
    );
}

#[test]
fn signed_in_keeps_codex_with_fallback_model_when_catalog_fails() {
    let codex_dir = tempfile::tempdir().unwrap();
    fake_runtime::install(codex_dir.path(), &json!({"name":"ok","catalog":"none"}));
    let empty_bin = tempfile::tempdir().unwrap();
    let env = HashMap::from([
        (
            "PATH".into(),
            empty_bin.path().to_string_lossy().into_owned(),
        ),
        (
            "CODEX_CLI_PATH".into(),
            fake_runtime::program().to_string_lossy().into_owned(),
        ),
        (
            "CODEX_HOME".into(),
            codex_dir.path().to_string_lossy().into_owned(),
        ),
        (
            "HOME".into(),
            codex_dir.path().to_string_lossy().into_owned(),
        ),
        (
            "USERPROFILE".into(),
            codex_dir.path().to_string_lossy().into_owned(),
        ),
    ]);
    let found = signed_in(&env);
    assert_eq!(
        found,
        vec![SignedIn {
            provider: "chatgpt",
            label: "ChatGPT (Codex)",
            model: format!("chatgpt/{}", chatgpt::FALLBACK_MODEL),
        }]
    );
}

#[test]
fn installed_runtimes_ignores_unrelated_agent_binary_on_path() {
    let root = tempfile::tempdir().unwrap();
    let bin_dir = root.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let unrelated = bin_dir.join(if cfg!(windows) { "agent.cmd" } else { "agent" });
    std::fs::write(&unrelated, "not cursor").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&unrelated, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let env = HashMap::from([(
        if cfg!(windows) { "Path" } else { "PATH" }.into(),
        bin_dir.to_string_lossy().into_owned(),
    )]);
    assert!(
        installed_runtimes(&env).is_empty(),
        "unrelated `agent` binary on PATH must not be detected as Cursor CLI"
    );

    // A binary named `cursor-agent` on PATH IS detected even when unrelated `agent` also exists.
    let cursor_bin = bin_dir.join(if cfg!(windows) {
        "cursor-agent.cmd"
    } else {
        "cursor-agent"
    });
    std::fs::write(&cursor_bin, "cursor").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cursor_bin, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    assert_eq!(
        installed_runtimes(&env),
        vec![InstalledRuntime {
            provider: "cursor-agent",
            label: "Cursor CLI",
        }]
    );
}
