//! `serve --supervised`: a server run for the app that started it, which
//! holds the token, updates the program and stops the server through its
//! standard input: a line `drain` or the input's end drains it as a signal
//! does, a line `now` stops it at once.
use super::*;
use crate::{fake_runtime, interrupt};
use std::ffi::OsStr;
use std::process::ChildStdin;

const TOKEN: &str = "supervised-test-token-0001";
const DRAINING: &str = "Server stopping: draining active conversions and saving history.";
/// The exit status after `now`: 128 + SIGHUP.
const STOPPED_NOW: i32 = 129;
/// The features that follow from the server issuing tokens of its own.
const TOKEN_FEATURES: [&str; 4] = [
    "token_regenerate",
    "user_tokens",
    "user_models",
    "user_config",
];

/// A supervised server with the app's token, whose standard input this test
/// holds; its standard output is piped too.
fn start(root: &Path, variables: &[(&str, &OsStr)]) -> (Server, ChildStdin) {
    let mut all = vec![("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN))];
    all.extend_from_slice(variables);
    let mut command = Server::command(root, &all);
    command
        .arg("--supervised")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let mut server = Server::spawn(root, command);
    let stdin = server.child.as_mut().unwrap().stdin.take().unwrap();
    (server, stdin)
}
fn reason(reply: &Reply) -> (u16, Value) {
    (reply.status, reply.json()["reason"].clone())
}
fn get(server: &Server, path: &str, authorization: &str) -> Reply {
    server.request("GET", path, &[("Authorization", authorization)], &[])
}
/// Submits a job as the app does; its id.
fn submit(server: &Server, files: &[(&str, &[u8])], urls: Value, options: Value) -> String {
    let (content_type, body) = multipart(files, urls, options);
    let admin = format!("Bearer {TOKEN}");
    let reply = server.request(
        "POST",
        "/api/jobs",
        &[("Content-Type", &content_type), ("Authorization", &admin)],
        &body,
    );
    assert_eq!(reply.status, 201, "{}", reply.text());
    reply.json()["job_id"].as_str().unwrap().to_owned()
}
fn ask(stdin: &mut ChildStdin, lines: &str) {
    stdin.write_all(lines.as_bytes()).unwrap();
    stdin.flush().unwrap();
}
/// Waits for the server to exit by itself: its exit code and its stderr. One
/// still running after the wait is killed as the server is dropped.
fn exit(mut server: Server) -> (Option<i32>, String) {
    until("server exit", || {
        server.child.as_mut().unwrap().try_wait().unwrap().is_some()
    });
    let status = server.child.take().unwrap().wait().unwrap();
    server.stderr.take().unwrap().join().unwrap();
    let text = server.captured.lock().unwrap().clone();
    (status.code(), text)
}

#[test]
fn closing_standard_input_drains_as_a_signal_does() {
    let origin = Origin::start();
    let temp = tempfile::tempdir().unwrap();
    let (server, mut stdin) = start(temp.path(), &[]);
    let id = submit(
        &server,
        &[],
        json!([origin.url("/hold"), origin.url("/queued")]),
        json!({"strategy":"static"}),
    );
    until("first URL reaches origin", || {
        origin.entered.load(Ordering::SeqCst) == 1
    });
    let path = server.jobdir(&id);
    // Lines that are not requests change nothing.
    ask(&mut stdin, "stop\nNOW\n now\nnow please\n");
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        get(&server, "/api/capabilities", &format!("Bearer {TOKEN}")).status,
        200
    );
    let said = server.captured.lock().unwrap().clone();
    assert!(!said.contains("Server stopping"), "{said}");
    drop(stdin);
    until("shutdown acknowledgement", || {
        server.captured.lock().unwrap().contains(DRAINING)
    });
    origin.release();
    server.finish(true);
    assert_eq!(
        origin.entered.load(Ordering::SeqCst),
        1,
        "queued URL must not dispatch after standard input closed"
    );
    let saved: Value =
        serde_json::from_slice(&std::fs::read(path.join("meta.json")).unwrap()).unwrap();
    assert_eq!(saved["items"][0]["status"], "done");
    assert_eq!(saved["items"][1]["status"], "error");
    assert_eq!(saved["items"][1]["error"], "cancelled (server shutdown)");
    assert!(!temp.path().join("home/serve/control").exists());
}

#[test]
fn the_app_that_starts_a_supervised_server_holds_its_token() {
    let temp = tempfile::tempdir().unwrap();
    let admin = format!("Bearer {TOKEN}");
    let variables = [("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN))];
    // An ordinary server of this home issues a user token.
    let server = Server::start_with(temp.path(), &variables);
    let capabilities = get(&server, "/api/capabilities", &admin).json();
    assert_eq!(capabilities["supervised"], false);
    for feature in TOKEN_FEATURES {
        assert_eq!(capabilities["features"][feature], true, "{feature}");
    }
    let created = server.request(
        "POST",
        "/api/access-tokens",
        &[
            ("Authorization", &admin),
            ("Content-Type", "application/json"),
        ],
        br#"{"label":"phone"}"#,
    );
    assert_eq!(created.status, 201, "{}", created.text());
    let user = format!("Bearer {}", created.json()["token"].as_str().unwrap());
    assert_eq!(get(&server, "/api/me/models", &user).status, 200);
    server.stop();

    let (mut server, stdin) = start(temp.path(), &variables);
    let capabilities = get(&server, "/api/capabilities", &admin).json();
    assert_eq!(capabilities["supervised"], true);
    for feature in TOKEN_FEATURES {
        assert_eq!(capabilities["features"][feature], false, "{feature}");
    }
    // Only the app's token opens it: the user token and its own models are shut out.
    for path in ["/api/capabilities", "/api/me/models", "/api/me/config"] {
        assert_eq!(
            reason(&get(&server, path, &user)),
            (401, json!("token_required")),
            "{path}"
        );
    }
    for (method, path, body) in [
        ("POST", "/api/access-token/regenerate", &b""[..]),
        ("GET", "/api/access-tokens", &b""[..]),
        ("POST", "/api/access-tokens", &br#"{"label":"x"}"#[..]),
        ("DELETE", "/api/access-tokens/u_000000000000", &b""[..]),
    ] {
        let reply = server.request(
            method,
            path,
            &[
                ("Authorization", &admin),
                ("Content-Type", "application/json"),
            ],
            body,
        );
        assert_eq!(
            reason(&reply),
            (409, json!("token_disabled")),
            "{method} {path}"
        );
    }
    // A user's own models and configuration are a user token's, as on any server.
    for path in ["/api/me/models", "/api/me/config"] {
        assert_eq!(
            reason(&get(&server, path, &admin)),
            (403, json!("user_token_required")),
            "{path}"
        );
    }
    assert_eq!(get(&server, "/api/capabilities", &admin).status, 200);
    let mut stdout = server.child.as_mut().unwrap().stdout.take().unwrap();
    drop(stdin);
    let (code, stderr) = exit(server);
    assert_eq!(code, Some(0), "{stderr}");
    let mut printed = String::new();
    stdout.read_to_string(&mut printed).unwrap();
    // Nor does the server print the token, alone or in an address: the app
    // writes what it prints to a log.
    assert!(!printed.contains(TOKEN), "{printed}");
    assert!(!stderr.contains(TOKEN), "{stderr}");
    assert!(
        stderr.contains("The app that started this server stops it through standard input.")
            && !stderr.contains("Ctrl-C"),
        "{stderr}"
    );
    // The home's user token is left for its own server.
    let kept = std::fs::read_to_string(temp.path().join("home/serve/access.json")).unwrap();
    assert!(kept.contains("\"phone\""), "{kept}");
}

#[test]
fn a_supervised_server_neither_checks_for_nor_offers_an_update() {
    // A release host that only notes that someone asked.
    let host = TcpListener::bind("127.0.0.1:0").unwrap();
    host.set_nonblocking(true).unwrap();
    let base = format!("http://{}", host.local_addr().unwrap());
    let admin = format!("Bearer {TOKEN}");
    // Posing as a release, a server checks at once and offers the web update.
    let variables = [
        ("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN)),
        ("MARKITAI_TEST_UPDATE_AS", OsStr::new("2.3.2")),
        ("MARKITAI_DOWNLOAD_URL", OsStr::new(&base)),
    ];
    let ordinary = tempfile::tempdir().unwrap();
    let server = Server::start_with(ordinary.path(), &variables);
    assert!(get(&server, "/api/capabilities", &admin).json()["update"].is_object());
    until("the ordinary server's check", || host.accept().is_ok());
    server.stop();
    assert!(ordinary.path().join("home/update-check.json").exists());

    let temp = tempfile::tempdir().unwrap();
    let (server, stdin) = start(temp.path(), &variables);
    let capabilities = get(&server, "/api/capabilities", &admin).json();
    assert_eq!(capabilities["supervised"], true);
    assert!(capabilities.get("update").is_none(), "{capabilities}");
    for (method, path) in [("GET", "/api/update"), ("POST", "/api/update/check")] {
        let reply = server.request(method, path, &[("Authorization", &admin)], &[]);
        assert_eq!(
            reason(&reply),
            (404, json!("route_not_found")),
            "{method} {path}"
        );
    }
    // `markitai update` finds the server, which says it is supervised and
    // refuses to restart.
    let control: Value =
        serde_json::from_slice(&std::fs::read(temp.path().join("home/serve/control")).unwrap())
            .unwrap();
    let secret = control["secret"].as_str().unwrap();
    let header = [("X-Markitai-Control", secret)];
    let status = server.request("GET", "/api/update/control", &header, &[]);
    assert_eq!(
        (status.status, &status.json()["supervised"]),
        (200, &json!(true)),
        "{}",
        status.text()
    );
    assert_eq!(
        reason(&server.request("POST", "/api/update/restart", &header, &[])),
        (409, json!("update_unavailable"))
    );
    // The ordinary server asked within its startup; this one has had longer.
    std::thread::sleep(Duration::from_secs(1));
    assert!(
        host.accept().is_err(),
        "the supervised server asked for a release"
    );
    assert!(!temp.path().join("home/update-check.json").exists());
    drop(stdin);
    server.finish(true);
}

#[test]
fn a_line_now_stops_at_once_and_ends_the_runtime_a_conversion_started() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    // The conversion's model is the Codex stand-in, whose turn starts a
    // descendant of its own and hangs.
    let runtime = root.join("runtime");
    let tmp = root.join("tmp");
    fake_runtime::install(&runtime, &json!({"name":"sleep"}));
    std::fs::create_dir(&tmp).unwrap();
    std::fs::write(
        root.join("config.json"),
        json!({"log":{"dir":null},"history":{"record":false},"cache":{"enabled":false},
            "image":{"alt_enabled":false,"desc_enabled":false},
            "llm":{"enabled":true,"on_failure":"fail","router_settings":{"num_retries":0,"timeout":120},
                "model_list":[{"model_name":"default","litellm_params":{"model":"chatgpt/gpt-5.5"}}]}})
        .to_string(),
    )
    .unwrap();
    let program = fake_runtime::program();
    let (server, mut stdin) = start(
        root,
        &[
            ("CODEX_CLI_PATH", program.as_os_str()),
            ("CODEX_HOME", runtime.as_os_str()),
            ("TMPDIR", tmp.as_os_str()),
        ],
    );
    let id = submit(
        &server,
        &[("source.md", b"# Title\n\nBody.\n")],
        json!([]),
        json!({"llm":true}),
    );
    let mut grandchild = 0;
    until("the runtime's turn starts", || {
        std::fs::read_to_string(runtime.join("grandchild.pid"))
            .ok()
            .and_then(|text| text.trim().parse().ok())
            .is_some_and(|pid| {
                grandchild = pid;
                true
            })
    });
    ask(&mut stdin, "now\n");
    let (code, stderr) = exit(server);
    assert_eq!(code, Some(STOPPED_NOW), "{stderr}");
    assert!(
        stderr.contains("Server stopping now:") && !stderr.contains(DRAINING),
        "{stderr}"
    );
    // The runtime's tree and its private workspace end with the server.
    let deadline = Instant::now() + Duration::from_secs(10);
    while interrupt::alive(grandchild) {
        if Instant::now() > deadline {
            interrupt::kill(grandchild);
            panic!("the runtime's descendant outlived the server");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let left: Vec<_> = std::fs::read_dir(&tmp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().starts_with("markitai-"))
        .collect();
    assert!(
        left.is_empty(),
        "runtime workspaces outlived the server: {left:?}"
    );
    // The conversion did not finish; the next start says it was interrupted.
    let server = Server::start_with(root, &[("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN))]);
    let job = get(
        &server,
        &format!("/api/jobs/{id}"),
        &format!("Bearer {TOKEN}"),
    )
    .json();
    assert_eq!(job["items"][0]["status"], "error", "{job}");
    assert_eq!(job["items"][0]["error_code"], "interrupted", "{job}");
    server.stop();
}

#[test]
fn a_line_drain_drains_with_input_open_so_now_can_still_stop_at_once() {
    let origin = Origin::start();
    let temp = tempfile::tempdir().unwrap();
    let (server, mut stdin) = start(temp.path(), &[]);
    let id = submit(
        &server,
        &[],
        json!([origin.url("/hold"), origin.url("/queued")]),
        json!({"strategy":"static"}),
    );
    until("first URL reaches origin", || {
        origin.entered.load(Ordering::SeqCst) == 1
    });
    let path = server.jobdir(&id);
    // As a Windows app may end it.
    ask(&mut stdin, "drain\r\n");
    until("shutdown acknowledgement", || {
        server.captured.lock().unwrap().contains(DRAINING)
    });
    // The held conversion keeps the drain waiting; `now` ends it there.
    ask(&mut stdin, "now\n");
    let (code, stderr) = exit(server);
    assert_eq!(code, Some(STOPPED_NOW), "{stderr}");
    assert_eq!(
        origin.entered.load(Ordering::SeqCst),
        1,
        "queued URL must not dispatch after drain"
    );
    // Abandoned, not saved: the next start marks the job's conversions interrupted.
    let saved: Value =
        serde_json::from_slice(&std::fs::read(path.join("meta.json")).unwrap()).unwrap();
    assert_eq!(saved["status"], "running", "{saved}");
    assert_ne!(saved["items"][0]["status"], "done", "{saved}");
}

#[test]
fn standard_input_at_its_end_from_the_start_stops_the_server_once_it_listens() {
    // An app hands over a pipe it keeps open. With nothing to read the server
    // starts, then drains at once, as when the app closes its end.
    let temp = tempfile::tempdir().unwrap();
    let mut command = Server::command(temp.path(), &[("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN))]);
    command.arg("--supervised").stdin(Stdio::null());
    let (code, stderr) = Server::exited(command);
    assert_eq!(code, Some(0), "{stderr}");
    let listening = stderr.find("Markitai server listening on http://127.0.0.1:");
    let draining = stderr.find(DRAINING);
    assert!(
        listening.is_some() && draining.is_some() && listening < draining,
        "{stderr}"
    );
}

#[test]
fn a_supervised_server_needs_the_apps_token_and_refuses_no_auth() {
    let temp = tempfile::tempdir().unwrap();
    for set in [true, false] {
        let mut command =
            Server::command(temp.path(), &[("MARKITAI_SERVE_TOKEN", OsStr::new(" "))]);
        if !set {
            command.env_remove("MARKITAI_SERVE_TOKEN");
        }
        command.arg("--supervised");
        let (code, stderr) = Server::exited(command);
        assert_eq!(code, Some(1), "{stderr}");
        assert!(
            stderr.contains("MARKITAI_SERVE_TOKEN") && !stderr.contains("listening"),
            "{stderr}"
        );
    }
    let mut command = Server::command(temp.path(), &[("MARKITAI_SERVE_TOKEN", OsStr::new(TOKEN))]);
    command.args(["--supervised", "--no-auth"]);
    let (code, stderr) = Server::exited(command);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("'--supervised' cannot be used with '--no-auth'"),
        "{stderr}"
    );
}

#[test]
fn coexisting_cli_and_desktop_do_not_interrupt_each_others_running_jobs() {
    let origin = Origin::start();
    let temp = tempfile::tempdir().unwrap();
    let cli_token = "cli-coexist-token-0001";
    let cli_auth = format!("Bearer {cli_token}");
    let desktop_auth = format!("Bearer {TOKEN}");

    // Start CLI first, then Desktop `--supervised` on the exact same MARKITAI_HOME.
    let cli = Server::start_with(
        temp.path(),
        &[("MARKITAI_SERVE_TOKEN", OsStr::new(cli_token))],
    );
    let control_before = std::fs::read(temp.path().join("home/serve/control")).unwrap();

    let (desktop, desktop_stdin) = start(temp.path(), &[]);
    // Desktop must not overwrite CLI's control file when CLI is already running.
    assert_eq!(
        std::fs::read(temp.path().join("home/serve/control")).unwrap(),
        control_before
    );

    // Start a held URL job on CLI (`service_scope: "cli"`) and one on Desktop (`service_scope: "desktop"`).
    let cli_job = {
        let (content_type, body) = multipart(
            &[],
            json!([origin.url("/hold")]),
            json!({"strategy":"static"}),
        );
        let reply = cli.request(
            "POST",
            "/api/jobs",
            &[
                ("Content-Type", &content_type),
                ("Authorization", &cli_auth),
            ],
            &body,
        );
        assert_eq!(reply.status, 201, "{}", reply.text());
        reply.json()["job_id"].as_str().unwrap().to_owned()
    };
    let desktop_job = submit(
        &desktop,
        &[],
        json!([origin.url("/hold")]),
        json!({"strategy":"static"}),
    );
    until("both servers hold active URL jobs", || {
        origin.entered.load(Ordering::SeqCst) == 2
    });

    // Cross-polling `/api/history` triggers `store::rehydrate_for` on both instances;
    // neither instance may mark the other's running job as interrupted!
    assert_eq!(get(&desktop, "/api/history", &desktop_auth).status, 200);
    assert_eq!(get(&cli, "/api/history", &cli_auth).status, 200);
    let cli_meta: Value =
        serde_json::from_slice(&std::fs::read(cli.jobdir(&cli_job).join("meta.json")).unwrap())
            .unwrap();
    let desktop_meta: Value = serde_json::from_slice(
        &std::fs::read(desktop.jobdir(&desktop_job).join("meta.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cli_meta["status"], "running", "{cli_meta}");
    assert_eq!(desktop_meta["status"], "running", "{desktop_meta}");

    // Release both held requests and confirm both jobs finish cleanly without interruption.
    origin.release();
    until("CLI job finishes", || {
        get(&cli, &format!("/api/jobs/{cli_job}"), &cli_auth).json()["status"] != "running"
    });
    until("Desktop job finishes", || {
        get(&desktop, &format!("/api/jobs/{desktop_job}"), &desktop_auth).json()["status"]
            != "running"
    });
    assert_eq!(
        get(&cli, &format!("/api/jobs/{cli_job}"), &cli_auth).json()["items"][0]["status"],
        "done"
    );
    assert_eq!(
        get(&desktop, &format!("/api/jobs/{desktop_job}"), &desktop_auth).json()["items"][0]["status"],
        "done"
    );

    drop(desktop_stdin);
    let (code, stderr) = exit(desktop);
    assert_eq!(code, Some(0), "{stderr}");
    // CLI's control file is still untouched after Desktop exits.
    assert_eq!(
        std::fs::read(temp.path().join("home/serve/control")).unwrap(),
        control_before
    );
    cli.stop();
}

#[cfg(any(unix, windows))]
#[test]
fn supervised_signals_bound_port_on_ready_pipe_and_never_when_bind_fails() {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::sync::mpsc;

    struct ChildGuard(Option<std::process::Child>);
    impl ChildGuard {
        fn take(&mut self) -> std::process::Child {
            self.0.take().unwrap()
        }
    }
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn read_pipe_bounded(mut reader: std::io::PipeReader, timeout: Duration) -> Result<String, ()> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = reader.read_to_string(&mut buf);
            let _ = tx.send(buf);
        });
        rx.recv_timeout(timeout).map_err(|_| ())
    }

    fn expected_proof(token: &str, challenge: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"markitai-ready-v1:");
        hasher.update(token.as_bytes());
        hasher.update(b":");
        hasher.update(challenge.as_bytes());
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    let spawn_with_ready_pipe = |root: &Path, port: u16| -> (ChildGuard, String) {
        let (ready_r, ready_w) = std::io::pipe().unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_markitai"));
        command
            .args([
                "serve",
                "--supervised",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--no-open",
            ])
            .env("HOME", root)
            .env("USERPROFILE", root)
            .env("MARKITAI_HOME", root.join("home"))
            .env("MARKITAI_LANG", "en")
            .env("MARKITAI_NO_UPDATE_CHECK", "1")
            .env("MARKITAI_SERVE_TOKEN", TOKEN)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            use std::os::unix::process::CommandExt;
            let ready_w_fd = ready_w.as_raw_fd();
            command.env("MARKITAI_READY_FD", "3");
            // SAFETY: only async-signal-safe `dup2`/`fcntl` are called in the child before exec.
            unsafe {
                command.pre_exec(move || {
                    if libc::dup2(ready_w_fd, 3) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::fcntl(3, libc::F_SETFD, 0) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::{
                HANDLE, HANDLE_FLAG_INHERIT, SetHandleInformation,
            };
            let raw = ready_w.as_raw_handle() as HANDLE;
            // SAFETY: setting inheritance on our own anonymous-pipe write handle.
            assert_ne!(
                unsafe { SetHandleInformation(raw, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) },
                0
            );
            command.env("MARKITAI_READY_HANDLE", (raw as usize).to_string());
        }

        let mut guard = ChildGuard(Some(command.spawn().unwrap()));
        drop(ready_w);
        let signal = read_pipe_bounded(ready_r, WAIT).unwrap_or_else(|_| {
            drop(guard.0.as_mut().and_then(|c| c.stdin.take()));
            panic!("timed out waiting for ready pipe signal");
        });
        (guard, signal)
    };

    // 1. Successful bind writes `ready <port>\n`, proves token possession on
    //    unauthenticated challenge, and serves authenticated `/api/capabilities`.
    let temp = tempfile::tempdir().unwrap();
    let (mut child_guard, signal) = spawn_with_ready_pipe(temp.path(), 0);
    let port_str = signal
        .strip_suffix('\n')
        .map(|s| s.strip_suffix('\r').unwrap_or(s))
        .and_then(|s| s.strip_prefix("ready "))
        .unwrap_or_else(|| panic!("expected exact `ready <port>\\n`, got {signal:?}"));
    let port: u16 = port_str.parse().unwrap();
    assert_ne!(port, 0);

    let challenge = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let unauth = request(
        port,
        "GET",
        "/api/capabilities",
        &[("X-Markitai-Challenge", challenge)],
        &[],
    );
    assert_eq!(unauth.status, 401);
    assert_eq!(
        unauth.headers.get("x-markitai-proof").map(String::as_str),
        Some(expected_proof(TOKEN, challenge).as_str()),
        "supervised server must prove token possession on unauthenticated challenge"
    );

    let auth = format!("Bearer {TOKEN}");
    let caps = request(
        port,
        "GET",
        "/api/capabilities",
        &[("Authorization", &auth)],
        &[],
    );
    assert_eq!(caps.status, 200, "{}", caps.text());
    assert_eq!(caps.json()["supervised"], Value::Bool(true));

    let mut child = child_guard.take();
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "supervised server exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Occupied port fails before `signal_ready` and closes the pipe with zero bytes.
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let busy_port = occupied.local_addr().unwrap().port();
    let temp2 = tempfile::tempdir().unwrap();
    let (mut failed_guard, failed_signal) = spawn_with_ready_pipe(temp2.path(), busy_port);
    let mut failed_child = failed_guard.take();
    drop(failed_child.stdin.take());
    let failed_out = failed_child.wait_with_output().unwrap();
    assert!(!failed_out.status.success());
    assert!(
        failed_signal.is_empty(),
        "expected empty ready pipe on bind failure, got {failed_signal:?}"
    );
    drop(occupied);

    // 3. Stale/bogus readiness env vars never crash or corrupt unrelated descriptors.
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        let temp3 = tempfile::tempdir().unwrap();
        let sentinel = temp3.path().join("sentinel.txt");
        std::fs::write(&sentinel, b"untouched").unwrap();
        let file = std::fs::OpenOptions::new()
            .append(true)
            .open(&sentinel)
            .unwrap();
        let file_fd = file.as_raw_fd();
        let mut command = Command::new(env!("CARGO_BIN_EXE_markitai"));
        command
            .args([
                "serve",
                "--supervised",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--no-open",
            ])
            .env("HOME", temp3.path())
            .env("MARKITAI_HOME", temp3.path().join("home"))
            .env("MARKITAI_LANG", "en")
            .env("MARKITAI_NO_UPDATE_CHECK", "1")
            .env("MARKITAI_SERVE_TOKEN", TOKEN)
            .env("MARKITAI_READY_FD", "3")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // SAFETY: async-signal-safe `dup2`/`fcntl` in child before exec.
        unsafe {
            command.pre_exec(move || {
                if libc::dup2(file_fd, 3) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::fcntl(3, libc::F_SETFD, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = command.spawn().unwrap();
        drop(file);
        // Wait for startup log line or exit, then close stdin to drain cleanly.
        drop(child.stdin.take());
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"untouched");
    }
}
