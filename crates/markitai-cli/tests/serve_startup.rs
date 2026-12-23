#![cfg(unix)]
//! What `markitai serve` prints when it starts, and why it refuses to.
use crate::console;

use std::{
    io::{BufRead, BufReader},
    net::TcpListener,
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{Receiver, channel},
    time::{Duration, Instant},
};

const WAIT: Duration = Duration::from_secs(30);

struct Serve {
    child: Child,
    lines: Receiver<String>,
}

impl Serve {
    fn start(home: &Path, language: Option<&str>, args: &[&str]) -> Self {
        Self::start_with(home, language, &[], args)
    }

    fn start_with(
        home: &Path,
        language: Option<&str>,
        env: &[(&str, &str)],
        args: &[&str],
    ) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_markitai"));
        console::english(command.env_clear());
        for key in ["PATH", "HOME", "TMPDIR"] {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        if let Some(language) = language {
            command.env("MARKITAI_LANG", language);
        }
        let mut child = command
            .current_dir(home)
            .env("MARKITAI_HOME", home.join("home"))
            .env("NO_PROXY", "127.0.0.1,localhost")
            .envs(env.iter().copied())
            .arg("serve")
            .arg("--no-open")
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let reader = child.stderr.take().unwrap();
        let (sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(reader).lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Self { child, lines }
    }

    /// Everything printed up to and including the first line containing `last`.
    fn until(&self, last: &str) -> Vec<String> {
        let deadline = Instant::now() + WAIT;
        let mut seen = Vec::new();
        while let Ok(line) = self
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            let done = line.contains(last);
            seen.push(line);
            if done {
                return seen;
            }
        }
        panic!("no line containing {last:?}; saw {seen:#?}");
    }

    fn finish(mut self) -> (Option<i32>, Vec<String>) {
        let deadline = Instant::now() + WAIT;
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "server did not exit");
            std::thread::sleep(Duration::from_millis(10));
        };
        // The reader thread may still be forwarding the last lines; it ends at end of file.
        let mut lines = Vec::new();
        while let Ok(line) = self.lines.recv_timeout(WAIT) {
            lines.push(line);
        }
        (status.code(), lines)
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn is_short_access_code(token: &str) -> bool {
    const ALPHABET: &[u8] = b"23456789ABCDEFGHJKLMNPQRSTUVWXYZ";
    let bytes = token.as_bytes();
    bytes.len() == 9
        && bytes[4] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(i, b)| i == 4 || ALPHABET.contains(b))
}

fn port_of(line: &str) -> u16 {
    line.rsplit(':').next().unwrap().parse().unwrap()
}

#[test]
fn a_local_server_prints_the_address_the_data_location_and_how_to_stop() {
    let temp = tempfile::tempdir().unwrap();
    let serve = Serve::start(temp.path(), None, &["--host", "127.0.0.1", "--port", "0"]);
    let lines = serve.until("Ctrl-C");
    let port = port_of(&lines[0]);
    // The title carries the address, then a blank line and the items.
    assert_eq!(
        lines[0],
        format!("◆ Markitai server listening on http://127.0.0.1:{port}")
    );
    assert_eq!(lines[1], "");
    let token = lines[2]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{lines:?}"));
    assert!(is_short_access_code(token), "{lines:?}");
    // The address to open sits on a line of its own, so it copies whole.
    assert_eq!(lines[3], "  → Open in your browser:");
    assert_eq!(
        lines[4],
        format!("    http://127.0.0.1:{port}/#token={token}")
    );
    assert_eq!(
        lines[5],
        format!(
            "  • Jobs and history: {}",
            temp.path().join("home/serve/jobs").display()
        )
    );
    assert!(
        lines[6].starts_with("  • Press Ctrl-C to stop"),
        "{lines:?}"
    );
    assert_eq!(
        lines.len(),
        7,
        "a loopback server has nothing to warn about: {lines:?}"
    );
    // The data location is real: the service created it.
    assert!(temp.path().join("home/serve/jobs").is_dir());
}

#[test]
fn with_colour_forced_the_title_still_ends_with_the_bare_address() {
    let temp = tempfile::tempdir().unwrap();
    for language in ["en", "zh"] {
        let serve = Serve::start_with(
            temp.path(),
            Some(language),
            &[("FORCE_COLOR", "1")],
            &["--host", "127.0.0.1", "--port", "0"],
        );
        let lines = serve.until("Ctrl-C");
        assert!(lines[0].contains('\x1b'), "colour is on: {lines:?}");
        // What a script reads: the title's last word and the token line's value.
        let address = lines[0].split_whitespace().last().unwrap();
        let port = port_of(address);
        assert_eq!(address, format!("http://127.0.0.1:{port}"), "{lines:?}");
        let token = lines[2].split_whitespace().last().unwrap();
        let token = token.rsplit('：').next().unwrap();
        assert!(is_short_access_code(token), "{lines:?}");
    }
}

#[test]
fn the_terminal_language_changes_every_line_but_not_where_the_values_are() {
    let temp = tempfile::tempdir().unwrap();
    let serve = Serve::start(
        temp.path(),
        Some("zh"),
        &["--host", "127.0.0.1", "--port", "0"],
    );
    let lines = serve.until("Ctrl-C");
    let port = port_of(&lines[0]);
    assert_eq!(
        lines[0],
        format!("◆ Markitai 服务正在监听 http://127.0.0.1:{port}"),
        "{lines:?}"
    );
    let token = lines[2]
        .strip_prefix("  • 访问令牌：")
        .unwrap_or_else(|| panic!("{lines:?}"));
    assert!(is_short_access_code(token), "{lines:?}");
    assert_eq!(lines[3], "  → 在浏览器中打开：", "{lines:?}");
    assert_eq!(
        lines[4],
        format!("    http://127.0.0.1:{port}/#token={token}")
    );
    assert!(lines[5].starts_with("  • 任务和历史："), "{lines:?}");
    assert!(lines[6].starts_with("  • 按 Ctrl-C 停止"), "{lines:?}");
    assert!(
        lines.iter().all(|line| !line.contains("listening")
            && !line.contains("token:")
            && !line.contains("Open in")),
        "{lines:?}"
    );
}

#[test]
fn listening_beyond_this_computer_warns_and_hands_out_the_token_only_where_it_is_needed() {
    let temp = tempfile::tempdir().unwrap();
    let serve = Serve::start(temp.path(), None, &["--host", "0.0.0.0", "--port", "0"]);
    let lines = serve.until("Ctrl-C");
    let port = port_of(&lines[0]);
    assert_eq!(
        lines[0],
        format!("◆ Markitai server listening on http://0.0.0.0:{port}")
    );
    assert!(
        lines[2].starts_with(&format!(
            "  ! Binding to 0.0.0.0:{port} makes this server reachable"
        )),
        "{lines:?}"
    );
    assert!(
        lines[3].starts_with("    Other machines") && lines[3].contains("like a password"),
        "{lines:?}"
    );
    // Local and remote browsers both receive the token in a fragment.
    let token = lines[4]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{lines:?}"));
    let local = lines
        .iter()
        .position(|line| line == "  → Open in your browser:")
        .unwrap_or_else(|| panic!("{lines:?}"));
    assert_eq!(
        lines[local + 1],
        format!("    http://127.0.0.1:{port}/#token={token}")
    );
    // Any address offered to other devices carries the token, and says so.
    for (index, line) in lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with("  → From another device"))
    {
        assert!(line.contains("contains the access token"), "{line}");
        assert!(
            lines[index + 1].starts_with("    http://")
                && lines[index + 1].ends_with(&format!("#token={token}")),
            "{lines:?}"
        );
    }
}

#[test]
fn a_port_that_is_taken_is_named_with_the_way_out() {
    let temp = tempfile::tempdir().unwrap();
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    for (language, expected) in [
        (None, "the port is already in use"),
        (Some("zh"), "端口已被占用"),
    ] {
        let serve = Serve::start(
            temp.path(),
            language,
            &["--host", "127.0.0.1", "--port", &port],
        );
        let (code, lines) = serve.finish();
        assert_eq!(code, Some(1), "{lines:?}");
        let text = lines.join("\n");
        assert!(text.contains(&format!("127.0.0.1:{port}")), "{text}");
        assert!(text.contains(expected), "{text}");
        assert!(text.contains("--port"), "{text}");
        assert!(!text.contains("os error"), "{text}");
        // Nothing was announced: the server never started.
        assert!(!text.contains("listening on"), "{text}");
    }
}

#[test]
fn a_second_server_on_the_same_home_is_refused_with_the_way_out() {
    let temp = tempfile::tempdir().unwrap();
    let first = Serve::start(temp.path(), None, &["--host", "127.0.0.1", "--port", "0"]);
    first.until("Ctrl-C");
    for (language, expected, absent) in [
        (
            None,
            "another serve instance is using this MARKITAI_HOME; stop it before starting a new server",
            "另一个",
        ),
        (
            Some("zh"),
            "另一个 serve 实例正在使用这个 MARKITAI_HOME；请先停止它，再启动新的服务",
            "another serve instance",
        ),
    ] {
        let serve = Serve::start(
            temp.path(),
            language,
            &["--host", "127.0.0.1", "--port", "0"],
        );
        let (code, lines) = serve.finish();
        assert_eq!(code, Some(1), "{lines:?}");
        let text = lines.join("\n");
        assert!(text.contains(expected), "{text}");
        assert!(!text.contains(absent), "{text}");
    }
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, Vec<u8>) {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(WAIT)).unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    )
    .unwrap();
    for (name, value) in headers {
        write!(stream, "{name}: {value}\r\n").unwrap();
    }
    stream.write_all(b"\r\n").unwrap();
    stream.write_all(body).unwrap();
    stream.flush().unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap();
    let head = String::from_utf8_lossy(&response[..split]);
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, response[split + 4..].to_vec())
}

fn submit_text(port: u16, token: &str, filename: &str, content: &str) -> String {
    let boundary = "markitai-coexist-boundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{filename}\"\r\nContent-Type: text/plain\r\n\r\n{content}\r\n--{boundary}--\r\n"
    );
    let content_type = format!("multipart/form-data; boundary={boundary}");
    let auth = format!("Bearer {token}");
    let (status, bytes) = http_request(
        port,
        "POST",
        "/api/jobs",
        &[("Content-Type", &content_type), ("Authorization", &auth)],
        body.as_bytes(),
    );
    assert_eq!(status, 201, "{}", String::from_utf8_lossy(&bytes));
    let payload: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    payload["job_id"].as_str().unwrap().to_owned()
}

fn wait_done(port: u16, token: &str, id: &str) -> serde_json::Value {
    let auth = format!("Bearer {token}");
    let deadline = Instant::now() + WAIT;
    loop {
        let (status, bytes) = http_request(
            port,
            "GET",
            &format!("/api/jobs/{id}"),
            &[("Authorization", &auth)],
            &[],
        );
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        if value["status"] != "running" {
            return value;
        }
        assert!(Instant::now() < deadline, "job {id} did not finish");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn cli_and_desktop_supervised_coexist_on_the_same_home() {
    let temp = tempfile::tempdir().unwrap();
    let home_dir = temp.path().to_str().unwrap();
    // 1. Start CLI `markitai serve` on this MARKITAI_HOME.
    let cli = Serve::start_with(
        temp.path(),
        None,
        &[("HOME", home_dir)],
        &["--host", "127.0.0.1", "--port", "0"],
    );
    let cli_lines = cli.until("Ctrl-C");
    let cli_port = port_of(&cli_lines[0]);
    let cli_token = cli_lines[2]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{cli_lines:?}"))
        .to_owned();

    // 2. Start Desktop `markitai serve --supervised` concurrently on the SAME MARKITAI_HOME.
    let desktop_token = "desktop-coexist-token-0001";
    let mut desktop_cmd = Command::new(env!("CARGO_BIN_EXE_markitai"));
    console::english(desktop_cmd.env_clear());
    for key in ["PATH", "HOME", "TMPDIR"] {
        if let Some(value) = std::env::var_os(key) {
            desktop_cmd.env(key, value);
        }
    }
    let mut desktop_child = desktop_cmd
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("MARKITAI_HOME", temp.path().join("home"))
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("MARKITAI_SERVE_TOKEN", desktop_token)
        .args([
            "serve",
            "--supervised",
            "--no-open",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let desktop_stdin = desktop_child.stdin.take().unwrap();
    let desktop_stderr = desktop_child.stderr.take().unwrap();
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for line in BufReader::new(desktop_stderr).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let desktop = Serve {
        child: desktop_child,
        lines: rx,
    };
    let desktop_lines = desktop.until("standard input");
    let desktop_port = port_of(&desktop_lines[0]);
    assert_ne!(cli_port, desktop_port);

    // A second supervised Desktop on the same MARKITAI_HOME is still refused.
    let second_desktop = Serve::start_with(
        temp.path(),
        None,
        &[("MARKITAI_SERVE_TOKEN", "desktop-coexist-token-0002")],
        &["--supervised", "--host", "127.0.0.1", "--port", "0"],
    );
    let (code, second_lines) = second_desktop.finish();
    assert_eq!(code, Some(1), "{second_lines:?}");
    assert!(
        second_lines
            .join("\n")
            .contains("another serve instance is using this MARKITAI_HOME"),
        "{second_lines:?}"
    );

    // 3. Both instances serve requests, create user tokens on CLI without Desktop
    // interfering, convert items concurrently, and share completed history cleanly.
    let cli_auth = format!("Bearer {cli_token}");
    let desktop_auth = format!("Bearer {desktop_token}");
    let (status, user_token_bytes) = http_request(
        cli_port,
        "POST",
        "/api/access-tokens",
        &[
            ("Authorization", &cli_auth),
            ("Content-Type", "application/json"),
        ],
        br#"{"label":"coexist-cli-user"}"#,
    );
    assert_eq!(
        status,
        201,
        "{}",
        String::from_utf8_lossy(&user_token_bytes)
    );

    let cli_job = submit_text(cli_port, &cli_token, "cli.md", "# From CLI\n");
    let desktop_job = submit_text(
        desktop_port,
        desktop_token,
        "desktop.md",
        "# From Desktop\n",
    );
    let cli_done = wait_done(cli_port, &cli_token, &cli_job);
    let desktop_done = wait_done(desktop_port, desktop_token, &desktop_job);
    assert_eq!(cli_done["items"][0]["status"], "done", "{cli_done}");
    assert_eq!(desktop_done["items"][0]["status"], "done", "{desktop_done}");

    // Verify each job recorded its own scope and both servers see both finished jobs in history.
    let jobs_root = temp.path().join("home/serve/jobs");
    let cli_meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(jobs_root.join(&cli_job).join("meta.json")).unwrap())
            .unwrap();
    let desktop_meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(jobs_root.join(&desktop_job).join("meta.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cli_meta["options"]["service_scope"], "cli");
    assert_eq!(desktop_meta["options"]["service_scope"], "desktop");

    for (port, auth) in [(cli_port, &cli_auth), (desktop_port, &desktop_auth)] {
        let (status, bytes) =
            http_request(port, "GET", "/api/history", &[("Authorization", auth)], &[]);
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        let history: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let ids: Vec<&str> = history
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["job_id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&cli_job.as_str()), "{ids:?}");
        assert!(ids.contains(&desktop_job.as_str()), "{ids:?}");
    }

    // 4. Both shut down cleanly and CLI's access.json remains intact.
    drop(desktop_stdin);
    let (desktop_code, desktop_tail) = desktop.finish();
    assert_eq!(desktop_code, Some(0), "{desktop_tail:?}");

    assert!(
        Command::new("/bin/kill")
            .args(["-INT", &cli.child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let (cli_code, cli_tail) = cli.finish();
    assert_eq!(cli_code, Some(0), "{cli_tail:?}");

    let access_json = std::fs::read_to_string(temp.path().join("home/serve/access.json")).unwrap();
    assert!(access_json.contains("coexist-cli-user"), "{access_json}");
}

#[test]
fn admin_token_persists_across_restarts_and_regeneration() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    // 1. First run generates and persists an 8-char access code under home/serve/admin-token (0600).
    let first = Serve::start(temp.path(), None, &["--host", "127.0.0.1", "--port", "0"]);
    let lines1 = first.until("Ctrl-C");
    let token1 = lines1[2]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{lines1:?}"))
        .to_owned();
    assert!(is_short_access_code(&token1), "{token1}");
    let token_file = temp.path().join("home/serve/admin-token");
    assert_eq!(std::fs::read_to_string(&token_file).unwrap().trim(), token1);
    let mode = std::fs::metadata(&token_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "admin-token must be owner-only: {mode:o}");
    assert!(
        Command::new("/bin/kill")
            .args(["-INT", &first.child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let (code1, _) = first.finish();
    assert_eq!(code1, Some(0));

    // 2. Second run reuses the exact same token without forcing re-login.
    let second = Serve::start(temp.path(), None, &["--host", "127.0.0.1", "--port", "0"]);
    let lines2 = second.until("Ctrl-C");
    let port2 = port_of(&lines2[0]);
    let token2 = lines2[2]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{lines2:?}"))
        .to_owned();
    assert_eq!(token2, token1);

    // 3. Regenerating via the API persists the new token (`persistent: true`) across the next restart.
    let auth2 = format!("Bearer {token2}");
    let (status, bytes) = http_request(
        port2,
        "POST",
        "/api/access-token/regenerate",
        &[("Authorization", &auth2)],
        b"",
    );
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
    let payload: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let regen = payload["token"].as_str().unwrap().to_owned();
    assert_eq!(payload["persistent"], true, "{payload}");
    assert_eq!(payload["startup_variable"], serde_json::Value::Null);
    assert!(is_short_access_code(&regen) && regen != token1, "{regen}");
    assert!(
        Command::new("/bin/kill")
            .args(["-INT", &second.child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let (code2, _) = second.finish();
    assert_eq!(code2, Some(0));

    // 4. Third run boots directly with the regenerated token.
    let third = Serve::start(temp.path(), None, &["--host", "127.0.0.1", "--port", "0"]);
    let lines3 = third.until("Ctrl-C");
    let token3 = lines3[2]
        .strip_prefix("  • Access token: ")
        .unwrap_or_else(|| panic!("{lines3:?}"))
        .to_owned();
    assert_eq!(token3, regen);
}
