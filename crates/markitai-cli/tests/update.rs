//! `markitai update`, the new-version notice and the server's web update
//! against a fake release host on this computer: no request leaves it.
//!
//! The debug build counts as a source build (it never checks); these tests
//! make it pose as a release with `MARKITAI_TEST_UPDATE_AS`.
// A binary of its own: these tests download and restart a ~100 MB debug
// program, and among every other CLI test in one process they failed on Windows.
#[path = "support/console.rs"]
mod console;
#[path = "support/interrupt.rs"]
mod interrupt;
#[path = "../../markitai-core/src/subscription/no_runtimes.rs"]
mod no_runtimes;

use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A fake GitHub release host: `/releases/latest/download/X` redirects to the
/// latest version, `/releases/download/v<version>/<asset>` serves the files.
struct Releases {
    port: u16,
    /// Shared, not copied per request: a Windows release holds the ~100 MB debug program.
    assets: Arc<Mutex<HashMap<String, Arc<Vec<u8>>>>>,
    latest: Arc<Mutex<String>>,
    /// Milliseconds every answer waits; `u64::MAX` never answers.
    stall: Arc<Mutex<u64>>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Releases {
    fn start(latest: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let releases = Self {
            port,
            assets: Arc::default(),
            latest: Arc::new(Mutex::new(latest.into())),
            stall: Arc::default(),
            seen: Arc::default(),
        };
        let (assets, latest, seen, stall) = (
            releases.assets.clone(),
            releases.latest.clone(),
            releases.seen.clone(),
            releases.stall.clone(),
        );
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let (assets, latest, seen, stall) =
                    (assets.clone(), latest.clone(), seen.clone(), stall.clone());
                std::thread::spawn(move || {
                    let wait = *stall.lock().unwrap();
                    if wait == u64::MAX {
                        std::thread::sleep(Duration::from_secs(120));
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(wait));
                    answer(stream, &assets, &latest, &seen)
                });
            }
        });
        releases
    }

    fn base(&self) -> String {
        format!("http://127.0.0.1:{}/releases", self.port)
    }

    fn put(&self, version: &str, name: &str, bytes: Vec<u8>) {
        self.assets.lock().unwrap().insert(
            format!("/releases/download/v{version}/{name}"),
            Arc::new(bytes),
        );
    }

    /// A release whose archive holds `program` as `markitai`; `corrupt`
    /// lists another digest for it.
    fn publish(&self, version: &str, program: &str, corrupt: bool) {
        let target = target();
        let name = format!("markitai-v{version}-{target}.tar.gz");
        let archive = tar_gz(&[
            ("markitai", program.as_bytes(), 0o755),
            ("LICENSE", b"MIT\n", 0o644),
            ("docs/index.md", format!("# {version}\n").as_bytes(), 0o644),
        ]);
        let digest = if corrupt {
            "0".repeat(64)
        } else {
            hex(&<sha2::Sha256 as sha2::Digest>::digest(&archive))
        };
        self.put(version, &name, archive);
        self.put(
            version,
            "SHA256SUMS",
            format!("{digest}  {name}\n").into_bytes(),
        );
        self.put(
            version,
            "RELEASE-NOTES.md",
            b"Faster tables and a new command.\n\n### Added\n\n- One\n".to_vec(),
        );
        self.put(
            version,
            "RELEASE-NOTES.zh.md",
            "表格更快，并新增一个命令。\n\n### 新增\n\n- 一\n"
                .as_bytes()
                .to_vec(),
        );
    }

    /// A dual-format Unix release carrying both `.tar.xz` and `.tar.gz` in SHA256SUMS.
    #[cfg(unix)]
    fn publish_dual_xz(&self, version: &str, program: &str) -> bool {
        let target = target();
        let gz_name = format!("markitai-v{version}-{target}.tar.gz");
        let xz_name = format!("markitai-v{version}-{target}.tar.xz");
        let readme = format!("# {version}\n");
        let files = [
            ("markitai", program.as_bytes(), 0o755),
            ("LICENSE", b"MIT\n".as_slice(), 0o644),
            ("docs/index.md", readme.as_bytes(), 0o644),
        ];
        let Some(xz_archive) = tar_xz(&files) else {
            return false;
        };
        let gz_archive = tar_gz(&files);
        let gz_digest = hex(&<sha2::Sha256 as sha2::Digest>::digest(&gz_archive));
        let xz_digest = hex(&<sha2::Sha256 as sha2::Digest>::digest(&xz_archive));
        self.put(version, &gz_name, gz_archive);
        self.put(version, &xz_name, xz_archive);
        self.put(
            version,
            "SHA256SUMS",
            format!("{gz_digest}  {gz_name}\n{xz_digest}  {xz_name}\n").into_bytes(),
        );
        self.put(
            version,
            "RELEASE-NOTES.md",
            b"Smaller xz archive.\n".to_vec(),
        );
        true
    }

    /// A Windows release laid out as the real zip (release_build.py: the
    /// three EXEs, LICENSE, NOTICE): this binary as `markitai.exe`, posed as
    /// `version` by its pose file, which also says whether it fails to start.
    /// `mkai.exe` and `markitai-mcp.exe` are stand-ins: the update only
    /// requires them, and three debug copies would pass the archive limit.
    #[cfg(windows)]
    fn publish_exe(&self, version: &str, fail: bool) {
        use std::io::Write as _;
        let name = format!("markitai-v{version}-{}.zip", target());
        let pose = format!("{version}\n{}", if fail { "fail-start\n" } else { "" });
        let program = std::fs::read(env!("CARGO_BIN_EXE_markitai")).unwrap();
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        // Stored: the debug program is large, and this is no test of deflate.
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .large_file(program.len() > u32::MAX as usize / 2);
        for (entry, bytes) in [
            ("markitai.exe", program.as_slice()),
            ("mkai.exe", b"mkai stand-in".as_slice()),
            ("markitai-mcp.exe", b"markitai-mcp stand-in".as_slice()),
            (POSE, pose.as_bytes()),
            ("LICENSE", b"MIT\n".as_slice()),
            ("NOTICE", b"notices\n".as_slice()),
        ] {
            writer.start_file(entry, options).unwrap();
            writer.write_all(bytes).unwrap();
        }
        let archive = writer.finish().unwrap().into_inner();
        let digest = hex(&<sha2::Sha256 as sha2::Digest>::digest(&archive));
        self.put(version, &name, archive);
        self.put(
            version,
            "SHA256SUMS",
            format!("{digest}  {name}\n").into_bytes(),
        );
        self.put(version, "RELEASE-NOTES.md", b"Faster tables.\n".to_vec());
    }

    fn requests(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}

fn answer(
    stream: TcpStream,
    assets: &Mutex<HashMap<String, Arc<Vec<u8>>>>,
    latest: &Mutex<String>,
    seen: &Mutex<Vec<String>>,
) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let mut agent = String::new();
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
            break;
        }
        if let Some(value) = header.to_ascii_lowercase().strip_prefix("user-agent:") {
            agent = value.trim().to_owned();
        }
    }
    let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
    seen.lock().unwrap().push(format!("{path} ({agent})"));
    let mut stream = stream;
    let (head, body) = if path.starts_with("/limited/") {
        // GitHub's rate limit.
        (
            "HTTP/1.1 429 Too Many Requests\r\nretry-after: 1800\r\ncontent-length: 0\r\n".into(),
            Arc::default(),
        )
    } else if let Some(asset) = path.strip_prefix("/releases/latest/download/") {
        let version = latest.lock().unwrap().clone();
        (
            format!(
                "HTTP/1.1 302 Found\r\nlocation: https://github.com/Ynewtime/markitai/releases/download/v{version}/{asset}\r\ncontent-length: 0\r\n"
            ),
            Arc::default(),
        )
    } else if let Some(bytes) = assets.lock().unwrap().get(&path).cloned() {
        (
            format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n", bytes.len()),
            bytes,
        )
    } else {
        (
            "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n".into(),
            Arc::default(),
        )
    };
    let _ = stream.write_all(format!("{head}connection: close\r\n\r\n").as_bytes());
    // In pieces: Windows locks a send's whole buffer in kernel memory, and one
    // send of a ~100 MB program can fail (WSAENOBUFS) when memory is short,
    // which the client sees as a cut connection.
    for piece in body.chunks(64 * 1024) {
        if stream.write_all(piece).is_err() {
            break;
        }
    }
}

fn target() -> &'static str {
    if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "aarch64-unknown-linux-gnu"
    } else if cfg!(target_os = "linux") {
        "x86_64-unknown-linux-gnu"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else if cfg!(target_os = "macos") {
        "x86_64-apple-darwin"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64-pc-windows-msvc"
    } else {
        "x86_64-pc-windows-msvc"
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn tar_gz(files: &[(&str, &[u8], u32)]) -> Vec<u8> {
    let mut builder = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::fast(),
    ));
    for (name, bytes, mode) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(*mode);
        builder.append_data(&mut header, name, *bytes).unwrap();
    }
    for link in ["mkai", "markitai-mcp"] {
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        builder.append_link(&mut header, link, "markitai").unwrap();
    }
    builder.into_inner().unwrap().finish().unwrap()
}

#[cfg(unix)]
fn tar_xz(files: &[(&str, &[u8], u32)]) -> Option<Vec<u8>> {
    let mut builder = tar::Builder::new(Vec::new());
    for (name, bytes, mode) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(*mode);
        builder.append_data(&mut header, name, *bytes).unwrap();
    }
    for link in ["mkai", "markitai-mcp"] {
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        builder.append_link(&mut header, link, "markitai").unwrap();
    }
    let raw = builder.into_inner().unwrap();
    if let Ok(mut child) = Command::new("xz")
        .args(["-c", "-1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        child.stdin.take()?.write_all(&raw).ok()?;
        let output = child.wait_with_output().ok()?;
        if output.status.success() {
            return Some(output.stdout);
        }
    }
    let tmp = tempfile::tempdir().ok()?;
    let raw_path = tmp.path().join("in.tar");
    let xz_path = tmp.path().join("out.tar.xz");
    std::fs::write(&raw_path, &raw).ok()?;
    let mut at_raw = std::ffi::OsString::from("@");
    at_raw.push(raw_path.as_os_str());
    let status = Command::new("tar")
        .args(["-P", "-cJf"])
        .arg(&xz_path)
        .arg(at_raw)
        .status()
        .ok()?;
    status
        .success()
        .then(|| std::fs::read(&xz_path).ok())
        .flatten()
}

/// An isolated home; `program` is the markitai the commands run.
struct Home {
    root: tempfile::TempDir,
    program: PathBuf,
}

impl Home {
    /// The test binary itself, which no setup script installed.
    fn plain() -> Self {
        let root = tempfile::tempdir().unwrap();
        Self {
            root,
            program: PathBuf::from(env!("CARGO_BIN_EXE_markitai")),
        }
    }

    /// A setup.sh install of `version` whose `bin_dir/markitai` is (a link to)
    /// the test binary.
    #[cfg(unix)]
    fn setup_sh(version: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("home/.local/bin");
        let current = root.path().join("home/.local/share/markitai/current");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&current).unwrap();
        std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_markitai"), bin.join("markitai")).unwrap();
        std::os::unix::fs::symlink("markitai", bin.join("mkai")).unwrap();
        std::fs::write(current.join("LICENSE"), "old\n").unwrap();
        std::fs::write(
            current.join("receipt"),
            format!(
                "version={version}\ntarget={}\nbin_dir={}\n",
                target(),
                bin.display()
            ),
        )
        .unwrap();
        Self {
            program: bin.join("markitai"),
            root,
        }
    }

    /// A setup.ps1 install of `version`: a copy of this binary posed by its
    /// pose file, in a folder whose receipt lists both.
    #[cfg(windows)]
    fn setup_ps1(version: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("home/AppData/Local/Programs/markitai");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(env!("CARGO_BIN_EXE_markitai"), dir.join("markitai.exe")).unwrap();
        std::fs::write(dir.join(POSE), format!("{version}\n")).unwrap();
        for name in ["mkai.exe", "markitai-mcp.exe", "LICENSE", "NOTICE"] {
            std::fs::write(dir.join(name), "old\n").unwrap();
        }
        std::fs::write(
            dir.join("receipt"),
            format!(
                "version={version}\ntarget={}\nfile=LICENSE\nfile=NOTICE\nfile={POSE}\nfile=markitai-mcp.exe\nfile=markitai.exe\nfile=mkai.exe\n",
                target()
            ),
        )
        .unwrap();
        Self {
            program: dir.join("markitai.exe"),
            root,
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn command(&self, releases: &Releases, extra: &[(&str, &str)]) -> Command {
        let mut command = Command::new(&self.program);
        console::detached(&mut command);
        console::english(command.env_clear());
        for name in ["PATH", "SYSTEMROOT", "TMPDIR"] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
            .current_dir(self.root.path())
            .env("HOME", self.path("home"))
            .env("USERPROFILE", self.path("home"))
            .env("MARKITAI_HOME", self.path("mh"))
            .env("MARKITAI_TEST_UPDATE_AS", "2.1.0")
            .env("MARKITAI_DOWNLOAD_URL", releases.base())
            .envs(extra.iter().copied())
            .stdin(Stdio::null());
        command
    }

    fn run(&self, releases: &Releases, args: &[&str], extra: &[(&str, &str)]) -> Output {
        self.command(releases, extra).args(args).output().unwrap()
    }

    fn cache(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.path("mh/update-check.json")).unwrap()).unwrap()
    }
}

fn text(output: &Output) -> (String, String, i32) {
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

#[cfg(unix)]
fn seed_cache(home: &Home, latest: &str, due: bool) {
    std::fs::create_dir_all(home.path("mh")).unwrap();
    let checked_at = if due { Value::Null } else { json!(unix_now()) };
    std::fs::write(
        home.path("mh/update-check.json"),
        json!({
            "format": 1,
            "checked_at": checked_at,
            "latest": latest,
            "failures": 0,
            "retry_at": null,
            "notified": null
        })
        .to_string(),
    )
    .unwrap();
}

#[cfg(unix)]
fn rearm_notice(home: &Home) {
    let mut cache = home.cache();
    cache["checked_at"] = json!(unix_now());
    cache["retry_at"] = Value::Null;
    cache["failures"] = json!(0);
    cache["notified"] = Value::Null;
    std::fs::write(home.path("mh/update-check.json"), cache.to_string()).unwrap();
}

/// A server run from the setup install, with its token and port as it printed them.
struct Serve {
    child: std::process::Child,
    port: u16,
    token: String,
    log: Arc<Mutex<String>>,
}

/// A debug build's pose file (`update::TEST_POSE`).
#[cfg(windows)]
const POSE: &str = "markitai-test-pose";

#[cfg(unix)]
const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

impl Serve {
    /// On any free port (the system picks it as the server binds), with a known
    /// token.
    #[cfg(unix)]
    fn start(home: &Home, releases: &Releases) -> Self {
        Self::start_with(home, releases, &[("MARKITAI_SERVE_TOKEN", TOKEN)], false)
    }

    /// With `extra` environment, on any port, or on one from `fixed_port`: any
    /// program on this machine can take that before the server binds it.
    fn start_with(home: &Home, releases: &Releases, extra: &[(&str, &str)], fixed: bool) -> Self {
        for _ in 0..5 {
            let port = if fixed { fixed_port() } else { 0 };
            let mut command = home.command(releases, extra);
            command.args(["serve", "--port", &port.to_string(), "--no-open"]);
            match Self::spawn(command, None) {
                Ok(server) => return server,
                Err(said) if fixed && said.contains("the port is already in use") => {}
                Err(said) => panic!("{said}"),
            }
        }
        panic!("five free ports were taken before the server bound them");
    }

    /// `serve --supervised` from the install, as an app runs it: with the
    /// app's token, which it does not print, and its standard input held open.
    #[cfg(unix)]
    fn supervised(home: &Home, releases: &Releases, extra: &[(&str, &str)]) -> Self {
        let mut command = home.command(releases, extra);
        command
            .env("MARKITAI_SERVE_TOKEN", TOKEN)
            .args(["serve", "--supervised", "--port", "0"])
            .stdin(Stdio::piped());
        Self::spawn(command, Some(TOKEN)).unwrap_or_else(|said| panic!("{said}"))
    }

    /// Runs `command`, reading the port, and the token unless given, from
    /// what it prints. `Err`: what it printed, if it exits first.
    fn spawn(mut command: Command, token: Option<&str>) -> Result<Self, String> {
        // Windows: a process group of its own on this console, for Ctrl-Break.
        interrupt::interruptible(&mut command);
        command.stdout(Stdio::null()).stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let log = Arc::new(Mutex::new(String::new()));
        let (copy, stderr) = (log.clone(), child.stderr.take().unwrap());
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                copy.lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .push_str(&format!("{line}\n"));
            }
        });
        let started = Instant::now();
        let limit = Duration::from_secs(60);
        let after = |text: &str, marker: &str, valid: fn(char) -> bool| {
            text.split(marker)
                .nth(1)
                .and_then(|rest| rest.split(|c: char| !valid(c)).next())
                .filter(|found| !found.is_empty())
                .map(str::to_owned)
        };
        let (port, token) = loop {
            let text = log.lock().unwrap().clone();
            let port = after(&text, "http://127.0.0.1:", |c| c.is_ascii_digit());
            let token = token
                .map(str::to_owned)
                .or_else(|| after(&text, "Access token: ", |c| c.is_ascii_alphanumeric()));
            if let (Some(port), Some(token)) = (port, token) {
                break (port.parse().unwrap(), token);
            }
            assert!(started.elapsed() < limit, "{text}");
            if child.try_wait().unwrap().is_some() {
                while !reader.is_finished() && started.elapsed() < limit {
                    std::thread::sleep(Duration::from_millis(20));
                }
                return Err(log.lock().unwrap().clone());
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        Ok(Self {
            child,
            port,
            token,
            log,
        })
    }

    fn call(&self, method: &str, path: &str, body: Option<Value>) -> Option<(u16, Value)> {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).ok()?;
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .ok()?;
        let body = body.map(|body| body.to_string()).unwrap_or_default();
        let request = format!(
            "{method} {path} HTTP/1.1\r\nhost: 127.0.0.1:{}\r\nauthorization: Bearer {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            self.port,
            self.token,
            body.len()
        );
        stream.write_all(request.as_bytes()).ok()?;
        let mut reply = String::new();
        std::io::Read::read_to_string(&mut stream, &mut reply).ok()?;
        let status = reply.split_whitespace().nth(1)?.parse().ok()?;
        let body = reply.split_once("\r\n\r\n")?.1;
        Some((status, serde_json::from_str(body).unwrap_or(Value::Null)))
    }

    /// The captured log once it holds `line`.
    fn log_with(&self, line: &str) -> String {
        let started = Instant::now();
        loop {
            let log = self.log.lock().unwrap().clone();
            if log.contains(line) || started.elapsed() > Duration::from_secs(90) {
                return log;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// `GET /api/update` until `done` holds.
    fn wait(&self, label: &str, done: impl Fn(&Value) -> bool) -> Value {
        let started = Instant::now();
        loop {
            if let Some((200, view)) = self.call("GET", "/api/update", None)
                && done(&view)
            {
                return view;
            }
            assert!(
                started.elapsed() < Duration::from_secs(90),
                "{label}: {}",
                self.log.lock().unwrap_or_else(|error| error.into_inner())
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Serve {
    /// As Ctrl-C would; a Windows server's restarted child gets it too.
    fn drop(&mut self) {
        interrupt::interrupt(&self.child);
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(30) {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A port for a server that binds the number itself a second time: one rolled
/// back to 2.1.0, which takes no handover (`--port 0` would move it), or
/// restarted on Windows. Below what systems give out for port 0 and for
/// connections (from 49152; Linux from 32768), so no parallel test can take it
/// before the server binds it, or while it is closed for the restart.
fn fixed_port() -> u16 {
    use std::hash::{BuildHasher, RandomState};
    (0..1000)
        .map(|_| 20_000 + (RandomState::new().hash_one(0) % 12_000) as u16)
        .find(|port| TcpListener::bind(("127.0.0.1", *port)).is_ok())
        .expect("a free port from 20000 to 31999")
}

#[test]
fn check_answers_with_its_exit_status_and_json() {
    let releases = Releases::start("2.2.0");
    releases.publish("2.2.0", "#!/bin/sh\n", false);
    let home = Home::plain();
    let (_, stderr, code) = text(&home.run(&releases, &["update", "--check"], &[]));
    assert_eq!(code, 10, "{stderr}");
    assert!(
        stderr.contains("New version 2.2.0 (current 2.1.0): markitai update"),
        "{stderr}"
    );
    let (stdout, _, code) = text(&home.run(&releases, &["update", "--check", "--json"], &[]));
    assert_eq!(code, 10);
    let answer: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        (
            &answer["current"],
            &answer["latest"],
            &answer["newer"],
            &answer["action"]
        ),
        (
            &json!("2.1.0"),
            &json!("2.2.0"),
            &json!(true),
            &json!("none")
        )
    );
    assert_eq!(
        answer["notes_url"],
        format!("{}/tag/v2.2.0", releases.base())
    );
    // What was learnt is kept for the notice, with the release's description.
    assert_eq!(home.cache()["latest"], "2.2.0");
    assert_eq!(home.cache()["lead"], "Faster tables and a new command.");
    assert_eq!(home.cache()["lead_zh"], "表格更快，并新增一个命令。");
    // The same release: up to date.
    let (_, stderr, code) = text(&home.run(
        &releases,
        &["update", "--check"],
        &[("MARKITAI_TEST_UPDATE_AS", "2.2.0")],
    ));
    assert_eq!((code, stderr.trim()), (0, "✓ markitai 2.2.0 is up to date"));
    // Every request names itself `markitai` and nothing else.
    assert!(
        releases
            .requests()
            .iter()
            .all(|request| request.ends_with("(markitai)")),
        "{:?}",
        releases.requests()
    );
}

#[test]
fn a_failed_check_is_exit_one_and_a_source_build_never_asks() {
    let closed = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let releases = Releases::start("2.2.0");
    let home = Home::plain();
    let offline = format!("http://{closed}/releases");
    let (_, stderr, code) = text(&home.run(
        &releases,
        &["update", "--check"],
        &[("MARKITAI_DOWNLOAD_URL", &offline)],
    ));
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("Can't reach 127.0.0.1"), "{stderr}");
    // The failure starts the backoff.
    assert_eq!(home.cache()["failures"], 1);
    assert_eq!(home.cache()["rate_limited_until"], Value::Null);
    let (_, stderr, code) = text(&home.run(
        &releases,
        &["update"],
        &[("MARKITAI_LANG", "zh"), ("MARKITAI_DOWNLOAD_URL", &offline)],
    ));
    assert_eq!(code, 1);
    assert!(stderr.contains("✗ 无法连接 127.0.0.1"), "{stderr}");
    assert!(
        stderr.contains("• 未做改动") && stderr.contains("✗ 更新失败"),
        "{stderr}"
    );
    // Without posing as a release, the debug build is a source build.
    let mut command = home.command(&releases, &[]);
    command.env_remove("MARKITAI_TEST_UPDATE_AS");
    let (_, stderr, code) = text(&command.args(["update"]).output().unwrap());
    assert_eq!(code, 0);
    assert!(stderr.contains("Source build ("), "{stderr}");
    assert!(releases.requests().is_empty(), "{:?}", releases.requests());
    // A plain http base elsewhere than this computer is refused.
    let (_, stderr, code) = text(&home.run(
        &releases,
        &["update", "--check"],
        &[("MARKITAI_DOWNLOAD_URL", "http://mirror.example/releases")],
    ));
    assert_eq!(code, 1);
    assert!(stderr.contains("not HTTPS"), "{stderr}");
    // A rate limit is recorded apart from it, for the workbench's ↻ too.
    let limited = releases.base().replace("/releases", "/limited");
    let before = unix_now();
    let (_, stderr, code) = text(&home.run(
        &releases,
        &["update", "--check"],
        &[("MARKITAI_DOWNLOAD_URL", &limited)],
    ));
    assert_eq!(code, 1, "{stderr}");
    let until = home.cache()["rate_limited_until"].as_i64().unwrap();
    assert!(
        (before + 1799..=unix_now() + 1800).contains(&until),
        "{until}"
    );
    assert!(home.cache()["retry_at"].as_i64().unwrap() >= until);
}

#[test]
fn a_copy_no_setup_script_installed_gets_the_setup_command_and_changes_nothing() {
    let releases = Releases::start("2.2.0");
    releases.publish("2.2.0", "#!/bin/sh\n", false);
    let home = Home::plain();
    let (_, stderr, code) = text(&home.run(&releases, &["update"], &[]));
    assert_eq!(code, 10, "{stderr}");
    assert!(stderr.contains("◆ markitai 2.1.0 → 2.2.0"), "{stderr}");
    assert!(
        stderr.contains("  Faster tables and a new command."),
        "{stderr}"
    );
    assert!(
        stderr.contains("! Can't tell how this copy was installed:"),
        "{stderr}"
    );
    assert!(stderr.contains("markitai.dev/setup."), "{stderr}");
    // Only the check and the notes were asked for: no archive.
    assert!(
        releases.requests().iter().all(|request| {
            !request.contains(".tar.gz")
                && !request.contains(".tar.xz")
                && !request.contains(".zip")
        }),
        "{:?}",
        releases.requests()
    );
    // In Chinese, the Chinese description (from the cache now).
    let (_, stderr, code) = text(&home.run(&releases, &["update"], &[("MARKITAI_LANG", "zh")]));
    assert_eq!(code, 10, "{stderr}");
    assert!(stderr.contains("  表格更快，并新增一个命令。"), "{stderr}");
    let (_, stderr, code) = text(&home.run(&releases, &["update", "--version", "1.2.0"], &[]));
    assert_eq!(code, 1);
    assert!(stderr.contains("Python package"), "{stderr}");
}

/// A run's standard output on Windows is a handle it was given inheritable,
/// as a pipe from cmd or PowerShell is (`markitai a.txt | findstr x`). The
/// background check the run starts does not inherit it, so the pipe's reader
/// sees the end when the run ends, not when the check gives up on a release
/// host that never answers.
#[cfg(windows)]
#[test]
fn the_background_check_holds_no_pipe_the_run_was_given() {
    use std::io::Read;
    let releases = Releases::start("2.2.0");
    *releases.stall.lock().unwrap() = u64::MAX;
    let home = Home::plain();
    std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
    // The run shares this test's console (one is made if the runner has
    // none) and writes its marks there, so it shows the notice and checks;
    // its output goes to this test's pipe. The console is opened for reading
    // too, as a terminal's own handle is: a handle that may only write to it
    // (cmd's `2>CON`) is not taken for a terminal.
    let mut command = home.command(&releases, &[]);
    interrupt::interruptible(&mut command);
    let console = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONOUT$")
        .unwrap();
    command
        .args(["a.txt", "-o", "out"])
        .stdout(Stdio::piped())
        .stderr(Stdio::from(console));
    let mut child = command.spawn().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (ended, end) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = stdout.read_to_end(&mut Vec::new());
        let _ = ended.send(());
    });
    assert!(child.wait().unwrap().success());
    // The check records its attempt before it asks, and then waits for the
    // host far longer than this test looks for the end.
    let started = Instant::now();
    while !std::fs::read(home.path("mh/update-check.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .is_some_and(|cache| cache["retry_at"].is_i64())
    {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the background check never wrote the cache"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        end.recv_timeout(Duration::from_secs(5)).is_ok(),
        "the background check holds the run's standard output"
    );
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::io::Read;

    #[test]
    fn a_setup_install_is_replaced_in_place_and_its_receipt_rewritten() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", "#!/bin/sh\necho \"markitai 2.2.0\"\n", false);
        let home = Home::setup_sh("2.1.0");
        let (stdout, stderr, code) = text(&home.run(&releases, &["update", "--json"], &[]));
        assert_eq!(code, 0, "{stderr}");
        let answer: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(
            (&answer["method"], &answer["action"]),
            (&json!("setup"), &json!("updated"))
        );
        let program = home.path("home/.local/bin/markitai");
        let version = Command::new(&program).arg("--version").output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&version.stdout).trim(),
            "markitai 2.2.0"
        );
        let current = home.path("home/.local/share/markitai/current");
        assert_eq!(
            std::fs::read_to_string(current.join("LICENSE")).unwrap(),
            "MIT\n"
        );
        let receipt = std::fs::read_to_string(current.join("receipt")).unwrap();
        for line in [
            "version=2.2.0".to_owned(),
            format!("base={}", releases.base()),
            "installer=setup.sh".into(),
            "format=1".into(),
        ] {
            assert!(
                receipt.lines().any(|found| found == line),
                "{line}: {receipt}"
            );
        }
        // The links stay, and nothing is left beside the program.
        let mut names: Vec<String> = std::fs::read_dir(home.path("home/.local/bin"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["markitai", "markitai-mcp", "mkai"]);
    }

    #[test]
    fn a_setup_install_prefers_tar_xz_over_tar_gz_when_available() {
        let releases = Releases::start("2.2.0");
        if !releases.publish_dual_xz("2.2.0", "#!/bin/sh\necho \"markitai 2.2.0\"\n") {
            return;
        }
        let home = Home::setup_sh("2.1.0");
        let (stdout, stderr, code) = text(&home.run(&releases, &["update", "--json"], &[]));
        assert_eq!(code, 0, "{stderr}");
        let answer: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(
            (&answer["method"], &answer["action"]),
            (&json!("setup"), &json!("updated"))
        );
        let requests = releases.requests();
        assert!(
            requests.iter().any(|r| r.contains(".tar.xz")),
            "expected .tar.xz request, got {requests:?}"
        );
        assert!(
            requests.iter().all(|r| !r.contains(".tar.gz")),
            "should not fetch .tar.gz when .tar.xz is available: {requests:?}"
        );
        let program = home.path("home/.local/bin/markitai");
        let version = Command::new(&program).arg("--version").output().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&version.stdout).trim(),
            "markitai 2.2.0"
        );
    }

    #[test]
    fn a_mismatching_archive_changes_nothing() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", "#!/bin/sh\necho \"markitai 2.2.0\"\n", true);
        let home = Home::setup_sh("2.1.0");
        let (_, stderr, code) = text(&home.run(&releases, &["update"], &[("MARKITAI_LANG", "zh")]));
        assert_eq!(code, 1, "{stderr}");
        assert!(
            stderr.contains("✗ SHA-256 不匹配，已删除下载的文件"),
            "{stderr}"
        );
        assert!(stderr.contains("• 未做改动"), "{stderr}");
        let program = home.path("home/.local/bin/markitai");
        assert!(
            std::fs::symlink_metadata(&program)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let receipt =
            std::fs::read_to_string(home.path("home/.local/share/markitai/current/receipt"))
                .unwrap();
        assert!(receipt.starts_with("version=2.1.0\n"), "{receipt}");
        assert_eq!(
            std::fs::read_dir(home.path("home/.local/bin"))
                .unwrap()
                .count(),
            2
        );
    }

    #[test]
    fn a_new_program_that_does_not_start_is_not_installed() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", "#!/bin/sh\necho broken >&2\nexit 3\n", false);
        let home = Home::setup_sh("2.1.0");
        let (_, stderr, code) = text(&home.run(&releases, &["update"], &[]));
        assert_eq!(code, 1, "{stderr}");
        assert!(
            stderr.contains("The new version didn't start: broken"),
            "{stderr}"
        );
        assert!(stderr.contains("• Nothing changed"), "{stderr}");
        let program = home.path("home/.local/bin/markitai");
        assert!(
            std::fs::symlink_metadata(&program)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn a_downgrade_without_a_terminal_needs_yes() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.0.1", "#!/bin/sh\necho \"markitai 2.0.1\"\n", false);
        let home = Home::setup_sh("2.1.0");
        let (_, stderr, code) = text(&home.run(&releases, &["update", "--version", "2.0.1"], &[]));
        assert_eq!(code, 2, "{stderr}");
        assert!(stderr.contains("Needs confirmation"), "{stderr}");
        let (_, stderr, code) =
            text(&home.run(&releases, &["update", "--version", "2.0.1", "--yes"], &[]));
        assert_eq!(code, 0, "{stderr}");
        assert!(stderr.contains("✓ Downgraded to 2.0.1"), "{stderr}");
    }

    /// A pseudo-terminal: its master, and its slave to give a run.
    fn pty() -> (std::fs::File, std::os::fd::OwnedFd) {
        use std::os::fd::{FromRawFd, OwnedFd};
        let (master, slave) = unsafe {
            let (mut master, mut slave) = (0, 0);
            let mut window = libc::winsize {
                ws_row: 24,
                ws_col: 100,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            let window: *mut libc::winsize = &mut window;
            assert_eq!(
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    window
                ),
                0
            );
            // Close-on-exec: only the run's stderr may hold the terminal, not
            // a background check it starts.
            libc::fcntl(master, libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(slave, libc::F_SETFD, libc::FD_CLOEXEC);
            (
                std::fs::File::from(OwnedFd::from_raw_fd(master)),
                OwnedFd::from_raw_fd(slave),
            )
        };
        (master, slave)
    }

    /// Run with stderr on a pseudo-terminal; what it wrote there, its
    /// stdout and its exit status.
    fn on_a_terminal_with_stdout(command: &mut Command) -> (String, String, i32) {
        run_on_a_terminal(command, false)
    }

    fn on_a_terminal(command: &mut Command) -> (String, i32) {
        let (terminal, _, code) = run_on_a_terminal(command, false);
        (terminal, code)
    }

    /// Run with stdout and stderr on one pseudo-terminal; what it showed.
    fn all_on_a_terminal(command: &mut Command) -> (String, i32) {
        let (terminal, _, code) = run_on_a_terminal(command, true);
        (terminal, code)
    }

    /// What is there to read now, without waiting for more or for the end.
    fn take(from: &mut impl Read, into: &mut Vec<u8>) {
        let mut buffer = [0_u8; 4096];
        loop {
            match from.read(&mut buffer) {
                Ok(count) if count > 0 => into.extend(&buffer[..count]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                // The end, nothing more for now, or a terminal whose other
                // side is closed.
                _ => return,
            }
        }
    }

    /// The run's terminal and standard output are read while it runs and
    /// once more when it has ended, not to their end: a copy of either may
    /// be open in a process another test started at the moment this one
    /// opened them (they are made close-on-exec just after), and in the
    /// background check that process starts, which waits as long as a
    /// release host that does not answer. Waiting for their end then timed
    /// that process, not this run.
    fn run_on_a_terminal(command: &mut Command, stdout_too: bool) -> (String, String, i32) {
        use std::os::fd::AsRawFd;
        let (mut master, slave) = pty();
        let stdout = if stdout_too {
            Stdio::from(slave.try_clone().unwrap())
        } else {
            Stdio::piped()
        };
        command.stdout(stdout).stderr(Stdio::from(slave));
        let mut child = command.spawn().unwrap();
        // Replacing the command's copies of the slave closes them.
        command.stdout(Stdio::null()).stderr(Stdio::null());
        let mut piped = child.stdout.take();
        let descriptors: Vec<_> = std::iter::once(master.as_raw_fd())
            .chain(piped.as_ref().map(AsRawFd::as_raw_fd))
            .collect();
        for &descriptor in &descriptors {
            unsafe {
                let flags = libc::fcntl(descriptor, libc::F_GETFL);
                assert_eq!(
                    libc::fcntl(descriptor, libc::F_SETFL, flags | libc::O_NONBLOCK),
                    0
                );
            }
        }
        let (mut terminal, mut output) = (Vec::new(), Vec::new());
        let status = loop {
            // Whether it has ended is asked first: what it wrote before is
            // then read below.
            let ended = child.try_wait().unwrap();
            take(&mut master, &mut terminal);
            if let Some(piped) = &mut piped {
                take(piped, &mut output);
            }
            if let Some(status) = ended {
                break status;
            }
            let mut waiting: Vec<_> = descriptors
                .iter()
                .map(|&fd| libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                })
                .collect();
            unsafe { libc::poll(waiting.as_mut_ptr(), waiting.len() as libc::nfds_t, 5) };
        };
        (
            String::from_utf8_lossy(&terminal).into_owned(),
            String::from_utf8_lossy(&output).into_owned(),
            status.code().unwrap_or(-1),
        )
    }

    #[test]
    fn the_notice_follows_a_run_on_a_terminal_once_a_day_and_never_elsewhere() {
        let releases = Releases::start("2.2.0");
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        // Without colour, so the lines read as plain text.
        let convert = |extra: &[(&str, &str)]| {
            let mut command = home.command(&releases, extra);
            command.env("NO_COLOR", "1").args(["a.txt", "-o", "out"]);
            command
        };
        // Off a terminal: no check, no notice.
        let (_, stderr, code) = text(&convert(&[]).output().unwrap());
        assert_eq!(code, 0, "{stderr}");
        assert!(releases.requests().is_empty());
        // On one: checked in the background (the run does not wait), then
        // the next run names the release.
        let notice = "• 有新版本 2.2.0（当前 2.1.0）：";
        let (first, code) = on_a_terminal(&mut convert(&[("TERM", "xterm")]));
        assert_eq!(code, 0, "{first}");
        wait_for_cache(&home, |cache| cache["latest"] == "2.2.0");
        // Then it asks for the release's description (there is none here).
        wait_for_requests(&releases, 2);
        // A busy machine may end the first run after the check, which then
        // names the release already; the next one is the run under test.
        rearm_notice(&home);
        let (shown, code) = on_a_terminal(&mut convert(&[
            ("MARKITAI_LANG", "zh"),
            ("TERM", "xterm"),
            ("LANG", "zh_CN.UTF-8"),
        ]));
        assert_eq!(code, 0, "{shown}");
        assert!(
            shown.contains(notice) && shown.contains("markitai update"),
            "{shown:?}"
        );
        assert_eq!(releases.requests().len(), 2, "{:?}", releases.requests());
        // Not again today, and no new request either.
        let (again, _) = on_a_terminal(&mut convert(&[
            ("MARKITAI_LANG", "zh"),
            ("TERM", "xterm"),
            ("LANG", "zh_CN.UTF-8"),
        ]));
        assert!(!again.contains("有新版本"), "{again:?}");
        assert_eq!(releases.requests().len(), 2);
        // A newer release is news at once, unless checking is off, quiet, in CI or JSON.
        let mut cache = home.cache();
        cache["latest"] = json!("2.3.0");
        std::fs::write(home.path("mh/update-check.json"), cache.to_string()).unwrap();
        for extra in [
            vec![("MARKITAI_NO_UPDATE_CHECK", "1")],
            vec![("CI", "true")],
        ] {
            let (quiet, _) = on_a_terminal(&mut convert(&extra));
            assert!(!quiet.contains("New version"), "{extra:?}: {quiet:?}");
        }
        for args in [
            &["a.txt", "-o", "out", "-q"][..],
            &["a.txt", "-o", "out", "--json"],
        ] {
            let mut command = home.command(&releases, &[]);
            command.args(args);
            let (quiet, _) = on_a_terminal(&mut command);
            assert!(!quiet.contains("New version"), "{args:?}: {quiet:?}");
        }
        std::fs::write(home.path("cfg.json"), r#"{"update":{"check":false}}"#).unwrap();
        let (off, _) = on_a_terminal(convert(&[]).args(["-c", "cfg.json"]));
        assert!(!off.contains("New version"), "{off:?}");
        let (shown, _) = on_a_terminal(&mut convert(&[]));
        assert!(
            shown.contains("• New version 2.3.0 (current 2.1.0): markitai update"),
            "{shown:?}"
        );
    }

    fn terminal_command(home: &Home, releases: &Releases, args: &[&str]) -> Command {
        let mut command = home.command(releases, &[("TERM", "xterm"), ("NO_COLOR", "1")]);
        command.args(args);
        command
    }

    #[test]
    fn the_notice_follows_any_command_on_stderr_and_stdout_stays_clean() {
        let releases = Releases::start("2.2.0");
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        seed_cache(&home, "2.2.0", false);
        let notice = "• New version 2.2.0 (current 2.1.0): markitai update";
        // Markdown on stdout: the notice goes to the terminal only.
        let (terminal, stdout, code) =
            on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, &["a.txt"]));
        assert_eq!(code, 0, "{terminal}");
        assert!(stdout.ends_with("\n\nWords.\n"), "{stdout:?}");
        assert!(!stdout.contains("New version"), "{stdout:?}");
        assert!(terminal.contains(notice), "{terminal:?}");
        // Once a day.
        let (terminal, _, code) =
            on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, &["config", "path"]));
        assert_eq!(code, 0, "{terminal}");
        assert!(!terminal.contains("New version"), "{terminal:?}");
        for args in [
            &["config", "path"][..],
            &["config", "list", "-f", "table"],
            &["cache", "stats"],
            &["doctor"],
            &["init", "--yes", "--local"],
            &["-h"],
            &["doctor", "-h"],
        ] {
            rearm_notice(&home);
            let (terminal, stdout, code) =
                on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, args));
            assert_eq!(code, 0, "{args:?}: {terminal}");
            assert!(terminal.contains(notice), "{args:?}: {terminal:?}");
            assert!(!stdout.contains("New version"), "{args:?}: {stdout}");
        }
        // A command that fails at run time still ended normally.
        rearm_notice(&home);
        let missing = home.path("missing-copilot");
        let mut command = home.command(
            &releases,
            &[
                ("TERM", "xterm"),
                ("NO_COLOR", "1"),
                ("COPILOT_CLI_PATH", missing.to_str().unwrap()),
            ],
        );
        let (terminal, _, code) =
            on_a_terminal_with_stdout(command.args(["auth", "copilot", "status"]));
        assert_eq!(code, 1, "{terminal}");
        assert!(terminal.contains(notice), "{terminal:?}");
        // Doctor's report on a terminal names the release itself.
        rearm_notice(&home);
        let (terminal, code) =
            all_on_a_terminal(&mut terminal_command(&home, &releases, &["doctor"]));
        assert_eq!(code, 0, "{terminal}");
        assert!(terminal.contains("2.2.0 is available"), "{terminal:?}");
        assert!(!terminal.contains(notice), "{terminal:?}");
        // Its help is no report.
        let (terminal, code) =
            all_on_a_terminal(&mut terminal_command(&home, &releases, &["doctor", "-h"]));
        assert_eq!(code, 0, "{terminal}");
        assert!(terminal.contains(notice), "{terminal:?}");
        assert!(releases.requests().is_empty(), "{:?}", releases.requests());
    }

    #[test]
    fn json_quiet_usage_mcp_source_and_opt_outs_stay_silent() {
        let releases = Releases::start("2.2.0");
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        std::fs::write(
            home.path("json.json"),
            r#"{"output":{"format":"json"},"llm":{"enabled":false}}"#,
        )
        .unwrap();
        // JSON on stdout: no notice, and no check either, even when one is due.
        for args in [
            &["a.txt", "-o", "out", "--json"][..],
            &["a.txt", "-f", "json"],
            &["-c", "json.json", "a.txt"],
            &["--config-json", r#"{"output":{"format":"json"}}"#, "a.txt"],
            &["doctor", "--json"],
            &["config", "list"],
            &["config", "get", "output"],
            &["-c", "json.json", "config", "get", "llm.enabled"],
            &["cache", "stats", "--json"],
            &["cache", "spa-domains", "--json"],
        ] {
            seed_cache(&home, "2.2.0", true);
            let (terminal, stdout, code) =
                on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, args));
            assert_eq!(code, 0, "{args:?}: {terminal}");
            assert!(!terminal.contains("New version"), "{args:?}: {terminal:?}");
            serde_json::from_str::<Value>(&stdout).unwrap_or_else(|error| {
                panic!("{args:?}: stdout is not clean JSON: {error}: {stdout}")
            });
        }
        seed_cache(&home, "2.2.0", true);
        let missing = home.path("missing-copilot");
        let mut command = home.command(
            &releases,
            &[
                ("TERM", "xterm"),
                ("NO_COLOR", "1"),
                ("COPILOT_CLI_PATH", missing.to_str().unwrap()),
            ],
        );
        let (terminal, stdout, code) =
            on_a_terminal_with_stdout(command.args(["auth", "copilot", "status", "--json"]));
        assert_eq!(code, 0, "{terminal}");
        assert!(!terminal.contains("New version"), "{terminal:?}");
        serde_json::from_str::<Value>(&stdout).unwrap();
        // `config get` prints a value for a script, even a plain string.
        let (terminal, stdout, _) = on_a_terminal_with_stdout(&mut terminal_command(
            &home,
            &releases,
            &["config", "get", "output.on_conflict"],
        ));
        assert_eq!(stdout, "rename\n");
        assert!(!terminal.contains("New version"), "{terminal:?}");
        // Quiet, previews, usage errors, MCP and update itself.
        for args in [
            &["mcp"][..],
            &["mcp", "--version"],
            &["update", "-h"],
            &["--bogus"],
            &["a.txt", "--json"],
            &["a.txt", "--dry-run"],
            &["-q", "config", "path"],
            &["-q", "-V"],
        ] {
            rearm_notice(&home);
            let (terminal, _, _) =
                on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, args));
            assert!(!terminal.contains("New version"), "{args:?}: {terminal:?}");
        }
        for (name, value) in [("CI", "true"), ("MARKITAI_NO_UPDATE_CHECK", "1")] {
            rearm_notice(&home);
            let mut command = home.command(
                &releases,
                &[("TERM", "xterm"), ("NO_COLOR", "1"), (name, value)],
            );
            let (terminal, _, code) = on_a_terminal_with_stdout(command.args(["config", "path"]));
            assert_eq!(code, 0, "{terminal}");
            assert!(!terminal.contains("New version"), "{name}: {terminal:?}");
        }
        std::fs::write(home.path("cfg.json"), r#"{"update":{"check":false}}"#).unwrap();
        rearm_notice(&home);
        let (terminal, _, code) = on_a_terminal_with_stdout(&mut terminal_command(
            &home,
            &releases,
            &["-c", "cfg.json", "config", "path"],
        ));
        assert_eq!(code, 0, "{terminal}");
        assert!(!terminal.contains("New version"), "{terminal:?}");
        // A source build.
        rearm_notice(&home);
        let mut source = terminal_command(&home, &releases, &["config", "path"]);
        source.env_remove("MARKITAI_TEST_UPDATE_AS");
        let (terminal, _, code) = on_a_terminal_with_stdout(&mut source);
        assert_eq!(code, 0, "{terminal}");
        assert!(!terminal.contains("New version"), "{terminal:?}");
        std::thread::sleep(Duration::from_millis(300));
        assert!(releases.requests().is_empty(), "{:?}", releases.requests());
    }

    #[test]
    fn version_uses_the_cache_without_waiting_and_keeps_stdout_to_one_line() {
        let version_line = format!("markitai {}\n", markitai_core::VERSION);
        let releases = Releases::start("2.2.0");
        *releases.stall.lock().unwrap() = u64::MAX;
        // A due check does not hold -V up. Its detached check saves the
        // cache whenever it gets to run, so this home is used for the timing
        // only and the notice's record is followed in one without a check.
        let due = Home::plain();
        seed_cache(&due, "2.2.0", true);
        start_once(&due, &releases);
        let mut baseline = due.command(
            &releases,
            &[
                ("TERM", "xterm"),
                ("NO_COLOR", "1"),
                ("MARKITAI_NO_UPDATE_CHECK", "1"),
            ],
        );
        baseline.arg("-V");
        let started = Instant::now();
        let (_, stdout, code) = on_a_terminal_with_stdout(&mut baseline);
        let baseline_time = started.elapsed();
        assert_eq!(code, 0);
        assert_eq!(stdout, version_line);
        seed_cache(&due, "2.2.0", true);
        let started = Instant::now();
        let (terminal, stdout, code) =
            on_a_terminal_with_stdout(&mut terminal_command(&due, &releases, &["-V"]));
        let took = started.elapsed();
        assert_eq!(code, 0, "{terminal}");
        assert_eq!(stdout, version_line);
        assert!(
            terminal.contains("• New version 2.2.0 (current 2.1.0): markitai update"),
            "{terminal:?}"
        );
        assert!(
            took < baseline_time + Duration::from_millis(900),
            "{took:?} vs {baseline_time:?}"
        );
        let home = Home::plain();
        seed_cache(&home, "2.2.0", false);
        let (terminal, stdout, code) =
            on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, &["-V"]));
        assert_eq!(code, 0, "{terminal}");
        assert_eq!(stdout, version_line);
        assert!(terminal.contains("• New version 2.2.0"), "{terminal:?}");
        let (terminal, stdout, code) =
            on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, &["-V"]));
        assert_eq!(code, 0, "{terminal}");
        assert_eq!(stdout, version_line);
        assert!(!terminal.contains("New version"), "{terminal:?}");
        rearm_notice(&home);
        let mut chinese = home.command(
            &releases,
            &[
                ("TERM", "xterm"),
                ("NO_COLOR", "1"),
                ("MARKITAI_LANG", "zh"),
            ],
        );
        let (terminal, stdout, code) = on_a_terminal_with_stdout(chinese.arg("--version"));
        assert_eq!(code, 0, "{terminal}");
        assert_eq!(stdout, version_line);
        assert!(
            terminal.contains("• 有新版本 2.2.0（当前 2.1.0）：markitai update"),
            "{terminal:?}"
        );
        // Checking turned off in the configuration the command line names
        // ("false" is false there too).
        std::fs::write(home.path("cfg.json"), r#"{"update":{"check":false}}"#).unwrap();
        for args in [
            &["-c", "cfg.json", "-V"][..],
            &[
                "--config-json",
                r#"{"update":{"check":"false"}}"#,
                "--version",
            ],
        ] {
            rearm_notice(&home);
            let (terminal, stdout, code) =
                on_a_terminal_with_stdout(&mut terminal_command(&home, &releases, args));
            assert_eq!(code, 0, "{args:?}: {terminal}");
            assert_eq!(stdout, version_line);
            assert!(!terminal.contains("New version"), "{args:?}: {terminal:?}");
        }
        let output = home.run(&releases, &["-V"], &[]);
        let (stdout, stderr, code) = text(&output);
        assert_eq!(code, 0);
        assert_eq!(stdout, version_line);
        assert!(stderr.is_empty(), "{stderr:?}");
    }

    fn terminal_server(
        home: &Home,
        releases: &Releases,
        language: &str,
        quiet: bool,
        args: &[&str],
    ) -> Serve {
        let (mut master, stderr) = pty();
        let mut command = home.command(
            releases,
            &[
                ("TERM", "xterm"),
                ("NO_COLOR", "1"),
                ("MARKITAI_LANG", language),
                ("MARKITAI_SERVE_TOKEN", TOKEN),
            ],
        );
        interrupt::interruptible(&mut command);
        if quiet {
            command.arg("-q");
        }
        command
            .arg("serve")
            .args(args)
            .args(["--port", "0", "--no-open"])
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr));
        let child = command.spawn().unwrap();
        command.stderr(Stdio::null());
        let log = Arc::new(Mutex::new(String::new()));
        let copy = log.clone();
        std::thread::spawn(move || {
            let mut buffer = [0_u8; 4096];
            while let Ok(count) = master.read(&mut buffer) {
                if count == 0 {
                    break;
                }
                copy.lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .push_str(&String::from_utf8_lossy(&buffer[..count]));
            }
        });
        Serve {
            child,
            port: 0,
            token: TOKEN.into(),
            log,
        }
    }

    #[test]
    fn serve_names_a_cached_release_in_its_terminal_banner() {
        let releases = Releases::start("2.2.0");
        let home = Home::plain();
        seed_cache(&home, "2.2.0", false);
        let mut server = terminal_server(
            &home,
            &releases,
            "en",
            false,
            &["--allowed-host", "proxy.example"],
        );
        let log = server.log_with("Press Ctrl-C to stop");
        assert!(
            log.contains("  • New version 2.2.0 (current 2.1.0): markitai update"),
            "{log:?}"
        );
        server.port = log
            .split("http://127.0.0.1:")
            .nth(1)
            .and_then(|rest| {
                rest.split(|character: char| !character.is_ascii_digit())
                    .next()
            })
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            server.call("GET", "/api/update", None).map(|reply| reply.0),
            Some(404)
        );
        drop(server);
        let server = terminal_server(&home, &releases, "zh", false, &[]);
        let log = server.log_with("按 Ctrl-C 停止");
        assert!(
            log.contains("  • 有新版本 2.2.0（当前 2.1.0）：markitai update"),
            "{log:?}"
        );
        drop(server);
        let server = terminal_server(&home, &releases, "en", true, &[]);
        let log = server.log_with("Press Ctrl-C to stop");
        assert!(!log.contains("New version"), "{log:?}");
    }

    fn wait_for_cache(home: &Home, done: impl Fn(&Value) -> bool) -> Value {
        let started = std::time::Instant::now();
        loop {
            if let Ok(bytes) = std::fs::read(home.path("mh/update-check.json"))
                && let Ok(cache) = serde_json::from_slice::<Value>(&bytes)
                && done(&cache)
            {
                return cache;
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "the background check never wrote the cache"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Once the release host has had `count` requests: a detached check
    /// may still be asking after the cache shows its first answer.
    fn wait_for_requests(releases: &Releases, count: usize) {
        let started = std::time::Instant::now();
        while releases.requests().len() < count {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "the background check never asked: {:?}",
                releases.requests()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Start the program once, off the clock: the first start of a new file is
    /// slow whatever the run does. macOS scans it then (Gatekeeper, about a
    /// second for this debug build), and cargo leaves a new copy each time it
    /// runs, so a test run on its own would otherwise time the scan.
    fn start_once(home: &Home, releases: &Releases) {
        let output = home.run(releases, &["--version"], &[]);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
    }

    /// One conversion on a terminal, and how long it took.
    fn timed(home: &Home, releases: &Releases) -> (String, Duration) {
        start_once(home, releases);
        let mut command = home.command(releases, &[("TERM", "xterm"), ("NO_COLOR", "1")]);
        command.args(["a.txt", "-o", "out"]);
        let started = std::time::Instant::now();
        let (text, code) = on_a_terminal(&mut command);
        assert_eq!(code, 0, "{text}");
        (text, started.elapsed())
    }

    #[test]
    fn a_release_host_that_never_answers_costs_a_run_nothing_and_backs_off() {
        let releases = Releases::start("2.2.0");
        *releases.stall.lock().unwrap() = u64::MAX;
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        let (_, quiet) = timed(&home, &releases);
        let (_, baseline) = {
            let mut off = home.command(
                &releases,
                &[("TERM", "xterm"), ("MARKITAI_NO_UPDATE_CHECK", "1")],
            );
            off.args(["a.txt", "-o", "out"]);
            let started = std::time::Instant::now();
            let result = on_a_terminal(&mut off);
            (result.0, started.elapsed())
        };
        assert!(
            quiet < baseline + Duration::from_millis(900),
            "{quiet:?} vs {baseline:?}"
        );
        // The attempt is recorded before the request: the next run does not ask again.
        let cache = wait_for_cache(&home, |cache| cache["retry_at"].is_i64());
        assert_eq!(cache["failures"], 1);
        let asked = releases.requests().len();
        let (_, again) = timed(&home, &releases);
        assert!(again < baseline + Duration::from_millis(900), "{again:?}");
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(
            releases.requests().len(),
            asked,
            "{:?}",
            releases.requests()
        );
    }

    #[test]
    fn a_slow_release_host_is_read_after_the_run_and_named_by_the_next() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", "#!/bin/sh\n", false);
        *releases.stall.lock().unwrap() = 1200;
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        let (first, took) = timed(&home, &releases);
        assert!(
            took < Duration::from_millis(1200),
            "the run waited for the check: {took:?}"
        );
        assert!(!first.contains("New version"), "{first:?}");
        // The version is saved as soon as it is known, before the description.
        let cache = wait_for_cache(&home, |cache| cache["latest"] == "2.2.0");
        assert_eq!(cache["failures"], 0);
        let (second, took) = timed(&home, &releases);
        assert!(took < Duration::from_millis(1200), "{took:?}");
        assert!(
            second.contains("New version 2.2.0 (current 2.1.0)"),
            "{second:?}"
        );
    }

    /// A file the run was given besides its standard streams, as a shell's
    /// process substitution (`> >(tee log)`) gives one, is not held open by
    /// the background check it starts: its reader sees the end when the run
    /// ends, not when the check gives up on a release host that never answers.
    #[test]
    fn the_background_check_holds_nothing_else_the_run_was_given() {
        use std::os::fd::FromRawFd;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::process::CommandExt;
        let releases = Releases::start("2.2.0");
        *releases.stall.lock().unwrap() = u64::MAX;
        let home = Home::plain();
        std::fs::write(home.path("a.txt"), "Words.\n").unwrap();
        let fifo = std::ffi::CString::new(home.path("given").as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        // The reading end is this test's alone, close-on-exec as it opens.
        // The writing end is opened in the run's process only, so no process
        // another test starts can hold it, and says it is open with one byte.
        let reader = unsafe {
            libc::open(
                fifo.as_ptr(),
                libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        assert!(reader >= 0, "{}", std::io::Error::last_os_error());
        let mut reader = unsafe { std::fs::File::from_raw_fd(reader) };
        let mut command = home.command(&releases, &[("TERM", "xterm"), ("NO_COLOR", "1")]);
        command.args(["a.txt", "-o", "out"]);
        unsafe {
            command.pre_exec(move || {
                let writer = libc::open(fifo.as_ptr(), libc::O_WRONLY);
                if writer < 0 || libc::write(writer, b"x".as_ptr().cast(), 1) != 1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let (text, code) = on_a_terminal(&mut command);
        assert_eq!(code, 0, "{text}");
        // The check records its attempt before it asks, and then waits for
        // the host far longer than this test looks for the end.
        wait_for_cache(&home, |cache| cache["retry_at"].is_i64());
        let (mut given, started) = (Vec::<u8>::new(), Instant::now());
        loop {
            let mut buffer = [0_u8; 16];
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => given.extend(&buffer[..count]),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(
                        started.elapsed() < Duration::from_secs(5),
                        "the background check holds what the run was given"
                    );
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(error) => panic!("{error}"),
            }
        }
        assert_eq!(given, b"x");
    }

    /// The new release's program: this binary posing as 2.2.0.
    pub(super) fn posing_program(extra: &str) -> String {
        format!(
            "#!/bin/sh\n[ \"$1\" = --version ] && {{ echo \"markitai 2.2.0\"; exit 0; }}\nMARKITAI_TEST_UPDATE_AS=2.2.0 {extra} exec '{}' \"$@\"\n",
            env!("CARGO_BIN_EXE_markitai")
        )
    }

    #[test]
    fn the_workbench_updates_a_loopback_server_which_restarts_in_place() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", &posing_program(""), false);
        let home = Home::setup_sh("2.1.0");
        let server = Serve::start(&home, &releases);
        let pid = server.child.id();
        let view = server.wait("the daily check", |view| view["latest"] == "2.2.0");
        assert_eq!(
            (&view["can_apply"], &view["method"]),
            (&json!(true), &json!("setup"))
        );
        // The page cannot pick another version.
        let (status, refused) = server
            .call("POST", "/api/update", Some(json!({"version": "2.0.1"})))
            .unwrap();
        assert_eq!(
            (status, refused["reason"].as_str()),
            (409, Some("version_changed"))
        );
        let (status, started) = server
            .call("POST", "/api/update", Some(json!({"version": "2.2.0"})))
            .unwrap();
        assert_eq!(
            (status, started["state"].as_str()),
            (202, Some("downloading")),
            "{started}"
        );
        let view = server.wait("the restart", |view| view["updated_from"] == "2.1.0");
        assert_eq!(
            (&view["current"], &view["state"]),
            (&json!("2.2.0"), &json!("idle"))
        );
        // The same process, the same port and token; the old files are gone.
        assert_eq!(server.child.id(), pid);
        assert!(
            home.path("home/.local/bin")
                .read_dir()
                .unwrap()
                .all(|entry| {
                    !entry
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".markitai")
                })
        );
        assert!(!home.path("mh/update-pending.json").exists());
        let receipt =
            std::fs::read_to_string(home.path("home/.local/share/markitai/current/receipt"))
                .unwrap();
        assert!(receipt.starts_with("version=2.2.0\n"), "{receipt}");
        // The server answered; its last startup line may still be on its way
        // through the pipe.
        let log = server.log_with("✓ Updated from 2.1.0");
        for line in [
            "→ Updating to 2.2.0 (from the web workbench)",
            "✓ Downloaded and verified 2.2.0",
            "→ Restarting",
            "◆ Markitai 2.2.0 restarted, listening on http://127.0.0.1:",
            "✓ Updated from 2.1.0; the access token is unchanged",
        ] {
            assert!(log.contains(line), "{line}: {log}");
        }
    }

    #[test]
    fn the_workbench_refuses_a_release_whose_program_is_another_version() {
        let releases = Releases::start("2.2.0");
        releases.publish("2.2.0", "#!/bin/sh\necho 'markitai 2.3.0'\n", false);
        let home = Home::setup_sh("2.1.0");
        let server = Serve::start(&home, &releases);
        server.wait("the daily check", |view| view["latest"] == "2.2.0");
        server
            .call("POST", "/api/update", Some(json!({"version": "2.2.0"})))
            .unwrap();
        let view = server.wait("the failure", |view| view["state"] == "failed");
        assert_eq!(view["error"]["code"], "start_failed", "{view}");
        assert_eq!(view["error"]["rolled_back"], false, "{view}");
        let reason = view["error"]["reason"].as_str().unwrap();
        assert!(reason.contains("it reports markitai 2.3.0"), "{reason}");
        assert!(
            std::fs::symlink_metadata(home.path("home/.local/bin/markitai"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn a_new_version_that_fails_before_it_is_ready_puts_the_old_one_back() {
        let releases = Releases::start("2.2.0");
        releases.publish(
            "2.2.0",
            &posing_program("MARKITAI_TEST_UPDATE_FAIL_START=1"),
            false,
        );
        let home = Home::setup_sh("2.1.0");
        let server = Serve::start_with(&home, &releases, &[("MARKITAI_SERVE_TOKEN", TOKEN)], true);
        server.wait("the daily check", |view| view["latest"] == "2.2.0");
        server
            .call("POST", "/api/update", Some(json!({"version": "2.2.0"})))
            .unwrap();
        // The old version serves again and says why.
        let view = server.wait("the rollback", |view| {
            view["error"]["code"] == "start_failed"
        });
        assert_eq!(view["current"], "2.1.0");
        assert_eq!(view["error"]["rolled_back"], true);
        let program = home.path("home/.local/bin/markitai");
        assert!(
            std::fs::symlink_metadata(&program)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let receipt =
            std::fs::read_to_string(home.path("home/.local/share/markitai/current/receipt"))
                .unwrap();
        assert!(receipt.starts_with("version=2.1.0\n"), "{receipt}");
        // The old version says why on its own console; its line may still be
        // on its way through the pipe.
        let log = server.log_with("! The update to 2.2.0 failed; still 2.1.0");
        for line in [
            "✗ 2.2.0 didn't start:",
            "→ Back on 2.1.0",
            "! The update to 2.2.0 failed; still 2.1.0",
        ] {
            assert!(log.contains(line), "{line}: {log}");
        }
    }

    #[test]
    fn a_new_version_that_hangs_before_it_is_ready_is_rolled_back() {
        let releases = Releases::start("2.2.0");
        releases.publish(
            "2.2.0",
            &posing_program("MARKITAI_TEST_UPDATE_HANG_START=1"),
            false,
        );
        let home = Home::setup_sh("2.1.0");
        // The watchdog's 30 seconds, shortened; nothing here is timed.
        let server = Serve::start_with(
            &home,
            &releases,
            &[
                ("MARKITAI_SERVE_TOKEN", TOKEN),
                ("MARKITAI_TEST_UPDATE_READY_MS", "300"),
            ],
            true,
        );
        let pid = server.child.id();
        server.wait("the daily check", |view| view["latest"] == "2.2.0");
        server
            .call("POST", "/api/update", Some(json!({"version": "2.2.0"})))
            .unwrap();
        let view = server.wait("the rollback", |view| {
            view["error"]["code"] == "start_failed"
        });
        assert_eq!(view["current"], "2.1.0");
        assert!(
            view["error"]["reason"]
                .as_str()
                .unwrap()
                .contains("did not get ready"),
            "{view}"
        );
        // The same process and port; the old program is back.
        assert_eq!(server.child.id(), pid);
        assert!(
            std::fs::symlink_metadata(home.path("home/.local/bin/markitai"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!home.path("mh/update-pending.json").exists());
    }
}

/// `markitai update` restarting the server it finds (R2). Windows installs
/// copies of this binary, each posed by its pose file; on Unix the setup.sh
/// install and a posing script stand in for them. Both versions are newer
/// than 2.1.0, so both take a handover.
mod restart_by_cli {
    use super::*;

    const OLD: &[(&str, &str)] = &[("MARKITAI_TEST_UPDATE_AS", "2.1.1")];

    /// A setup install of 2.1.1 and a release 2.2.0 that fails before it is
    /// ready when `fail`.
    fn installed(releases: &Releases, fail: bool) -> Home {
        #[cfg(unix)]
        {
            let extra = if fail {
                "MARKITAI_TEST_UPDATE_FAIL_START=1"
            } else {
                ""
            };
            releases.publish("2.2.0", &unix::posing_program(extra), false);
            Home::setup_sh("2.1.1")
        }
        #[cfg(windows)]
        {
            releases.publish_exe("2.2.0", fail);
            Home::setup_ps1("2.1.1")
        }
    }

    /// Unix keeps the socket, so any port stays; Windows binds the same
    /// port number again.
    const FIXED: bool = cfg!(windows);

    /// `markitai update`, answering Enter (yes) at the restart prompt.
    fn update(home: &Home, releases: &Releases) -> (String, i32) {
        let mut command = home.command(
            releases,
            &[
                ("MARKITAI_TEST_UPDATE_AS", "2.1.1"),
                ("MARKITAI_TEST_UPDATE_INTERACTIVE", "1"),
            ],
        );
        let mut child = command
            .arg("update")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"\n").unwrap();
        let output = child.wait_with_output().unwrap();
        let (stdout, stderr, code) = text(&output);
        (format!("{stdout}{stderr}"), code)
    }

    #[test]
    fn markitai_update_restarts_the_server_on_its_port_with_its_token() {
        let releases = Releases::start("2.2.0");
        let home = installed(&releases, false);
        // The token is the server's own (none in the environment).
        let server = Serve::start_with(&home, &releases, OLD, FIXED);
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 0, "{said}");
        assert!(said.contains("Restart it now? [Y/n]"), "{said}");
        assert!(said.contains("markitai serve restarted: 2.2.0"), "{said}");
        // The same port and token answer, from the new version.
        let view = server.wait("the restart", |view| view["current"] == "2.2.0");
        assert_eq!(view["updated_from"], "2.1.1", "{view}");
        assert!(!home.path("mh/update-pending.json").exists());
    }

    /// `--port 0` that finds a [`fixed_port`], as a server told its port does:
    /// a port from what systems give out could go to a parallel test while it
    /// is closed for the restart.
    #[cfg(windows)]
    fn on_any_free_port(home: &Home, releases: &Releases) -> Serve {
        let port = fixed_port().to_string();
        let extra = [OLD[0], ("MARKITAI_SERVE_RESTART_PORT", port.as_str())];
        Serve::start_with(home, releases, &extra, false)
    }

    /// Windows hands over no socket: the new program is told the port `--port 0`
    /// found, so an open tab keeps working (the Unix test above keeps the socket).
    #[cfg(windows)]
    #[test]
    fn a_server_on_any_free_port_comes_back_on_that_port() {
        let releases = Releases::start("2.2.0");
        let home = installed(&releases, false);
        let server = on_any_free_port(&home, &releases);
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 0, "{said}");
        assert!(said.contains("markitai serve restarted: 2.2.0"), "{said}");
        // The restarted server's title is the log's last address.
        let log = server.log_with("Updated from 2.1.1");
        let port: u16 = log
            .rsplit("http://127.0.0.1:")
            .next()
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|port| port.parse().ok())
            .unwrap_or_else(|| panic!("{log}"));
        assert_eq!(port, server.port, "{log}");
    }

    /// And the old version, serving again after its restart failed, binds it again.
    #[cfg(windows)]
    #[test]
    fn a_new_version_that_does_not_start_leaves_the_old_one_on_its_free_port() {
        let releases = Releases::start("2.2.0");
        let home = installed(&releases, true);
        let server = on_any_free_port(&home, &releases);
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 1, "{said}");
        assert!(said.contains("The new version didn't start"), "{said}");
        let view = server.wait("the rollback", |view| {
            view["current"] == "2.1.1" && view["error"]["code"] == "start_failed"
        });
        assert_eq!(view["error"]["rolled_back"], true, "{view}");
    }

    /// The app that runs a supervised server updates and restarts it:
    /// `markitai update` neither offers a restart nor names one.
    #[cfg(unix)]
    #[test]
    fn markitai_update_leaves_a_server_an_app_runs_to_that_app() {
        let releases = Releases::start("2.2.0");
        let home = installed(&releases, false);
        let server = Serve::supervised(&home, &releases, OLD);
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 0, "{said}");
        assert!(said.contains("Installed:"), "{said}");
        for offer in [
            "markitai serve is running",
            "Restart it now",
            "didn't restart",
            "Restart serve to use",
        ] {
            assert!(!said.contains(offer), "{offer}: {said}");
        }
        // The app's server runs on as it was.
        let (status, capabilities) = server.call("GET", "/api/capabilities", None).unwrap();
        assert_eq!((status, &capabilities["supervised"]), (200, &json!(true)));
        assert!(!home.path("mh/update-pending.json").exists());
    }

    #[test]
    fn a_new_version_that_does_not_start_leaves_the_old_one_serving() {
        let releases = Releases::start("2.2.0");
        let home = installed(&releases, true);
        let server = Serve::start_with(&home, &releases, OLD, FIXED);
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 1, "{said}");
        // The failure is the new version's start, nothing earlier: else
        // there is no rollback to wait for.
        assert!(said.contains("The new version didn't start"), "{said}");
        assert!(!said.contains("came back as"), "{said}");
        // The old version answers on the same port with the same token.
        let view = server.wait("the rollback", |view| {
            view["current"] == "2.1.1" && view["error"]["code"] == "start_failed"
        });
        assert_eq!(view["error"]["rolled_back"], true, "{view}");
        #[cfg(windows)]
        {
            let dir = home.program.parent().unwrap();
            assert_eq!(std::fs::read_to_string(dir.join(POSE)).unwrap(), "2.1.1\n");
            let receipt = std::fs::read_to_string(dir.join("receipt")).unwrap();
            assert!(receipt.starts_with("version=2.1.1\n"), "{receipt}");
        }
        #[cfg(unix)]
        assert!(
            std::fs::symlink_metadata(&home.program)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    /// Unix: the new version's own watchdog (the Windows parent's wait is
    /// the other test's path) gives the port and token back.
    #[cfg(unix)]
    #[test]
    fn a_new_version_that_hangs_before_it_is_ready_leaves_the_old_one_serving() {
        let releases = Releases::start("2.2.0");
        releases.publish(
            "2.2.0",
            &unix::posing_program("MARKITAI_TEST_UPDATE_HANG_START=1"),
            false,
        );
        let home = Home::setup_sh("2.1.1");
        let server = Serve::start_with(
            &home,
            &releases,
            &[
                ("MARKITAI_TEST_UPDATE_AS", "2.1.1"),
                ("MARKITAI_TEST_UPDATE_READY_MS", "300"),
            ],
            false,
        );
        let (said, code) = update(&home, &releases);
        assert_eq!(code, 1, "{said}");
        assert!(said.contains("did not get ready"), "{said}");
        let view = server.wait("the rollback", |view| {
            view["current"] == "2.1.1" && view["error"]["code"] == "start_failed"
        });
        assert_eq!(view["error"]["rolled_back"], true, "{view}");
    }
}
