use super::SettingsSource;
use markitai_core::config;
use serde_json::Value;
use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub(crate) fn settings_source(
    explicit: Option<&Path>,
    overrides: Option<Value>,
) -> Result<SettingsSource, String> {
    let cwd = std::env::current_dir().map_err(|error| error.to_string())?;
    let environment = config::environment();
    let configured = environment
        .get("MARKITAI_CONFIG")
        .filter(|value| !value.is_empty());
    let (path, origin) = select_source(explicit, configured.map(Path::new), &cwd, &config::home());
    let path = config::expand_home(&path);
    Ok(SettingsSource {
        path: if path.is_absolute() {
            path
        } else {
            cwd.join(path)
        },
        origin: origin.into(),
        overrides,
    })
}

fn select_source(
    explicit: Option<&Path>,
    configured: Option<&Path>,
    cwd: &Path,
    home: &Path,
) -> (PathBuf, &'static str) {
    if let Some(path) = explicit {
        (path.into(), "explicit")
    } else if let Some(path) = configured {
        (path.into(), "environment")
    } else if cwd.join("markitai.json").exists() {
        (cwd.join("markitai.json"), "project")
    } else if home.join("config.json").exists() {
        (home.join("config.json"), "user")
    } else {
        (home.join("config.json"), "default")
    }
}

pub(super) fn browser_url(mut address: SocketAddr, token: Option<&str>) -> String {
    if address.ip().is_unspecified() {
        address.set_ip(match address.ip() {
            IpAddr::V4(_) => Ipv4Addr::LOCALHOST.into(),
            IpAddr::V6(_) => Ipv6Addr::LOCALHOST.into(),
        });
    }
    address_url(address, token)
}

/// The address exactly as given, with the token (when there is one) in the fragment.
pub(super) fn address_url(address: SocketAddr, token: Option<&str>) -> String {
    let mut url = format!("http://{address}/");
    if let Some(token) = token {
        url.push('#');
        url.push_str(
            &url::form_urlencoded::Serializer::new(String::new())
                .append_pair("token", token)
                .finish(),
        );
    }
    url
}

pub(crate) fn open_config(path: &Path) -> Result<(), String> {
    // Windows asks which app to use for a file of a type no app opens, as a
    // `.json` is on a new system; the configuration opens in Notepad then.
    #[cfg(windows)]
    if !association::opens(path) {
        return association::open_in_notepad(path);
    }
    open_target(path.as_os_str())
}

#[cfg(windows)]
mod association {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use windows_sys::Win32::Foundation::ERROR_NO_ASSOCIATION;
    use windows_sys::Win32::UI::Shell::{
        ASSOCF_INIT_IGNOREUNKNOWN, ASSOCSTR_COMMAND, ASSOCSTR_DELEGATEEXECUTE, AssocQueryStringW,
    };

    /// Whether an app opens files of `path`'s type: its default verb has a
    /// command, or a delegate as a packaged app's has. Unless Windows says
    /// there is no association, the system's opener decides as before.
    pub(super) fn opens(path: &Path) -> bool {
        let Some(extension) = path.extension() else {
            return true;
        };
        let name: Vec<u16> = OsStr::new(".")
            .encode_wide()
            .chain(extension.encode_wide())
            .chain([0])
            .collect();
        let none = (0x8007_0000 | (ERROR_NO_ASSOCIATION & 0xFFFF)) as i32;
        [ASSOCSTR_COMMAND, ASSOCSTR_DELEGATEEXECUTE]
            .into_iter()
            .any(|kind| {
                let mut size = 0;
                // Asks for the size alone: S_FALSE where there is one.
                let result = unsafe {
                    AssocQueryStringW(
                        ASSOCF_INIT_IGNOREUNKNOWN,
                        kind,
                        name.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        &mut size,
                    )
                };
                result != none
            })
    }

    /// Notepad, which every Windows has, holding nothing of the server's: an
    /// inherited handle would keep the desktop app's log of the server open
    /// as long as the file is.
    pub(super) fn open_in_notepad(path: &Path) -> Result<(), String> {
        let root = std::env::var_os("SystemRoot")
            .ok_or_else(|| "the Windows directory is unknown".to_owned())?;
        let notepad = Path::new(&root).join("System32").join("notepad.exe");
        crate::detached::spawn(&notepad, &[path.as_os_str()])
            .map_err(|_| "Notepad could not be started".to_owned())
    }
}

pub(super) fn open_browser(url: &str) -> Result<(), String> {
    open_target(std::ffi::OsStr::new(url))
}

#[cfg(target_os = "macos")]
pub(crate) fn open_app_management_settings() -> Result<(), String> {
    open_target(std::ffi::OsStr::new(
        "x-apple.systempreferences:com.apple.preference.security?Privacy_AppBundles",
    ))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn open_app_management_settings() -> Result<(), String> {
    Err("macOS App Management settings are only available on macOS".into())
}

#[cfg(target_os = "macos")]
pub(crate) fn open_full_disk_access_settings() -> Result<(), String> {
    open_target(std::ffi::OsStr::new(
        "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles",
    ))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn open_full_disk_access_settings() -> Result<(), String> {
    Err("macOS Full Disk Access settings are only available on macOS".into())
}

fn open_target(target: &std::ffi::OsStr) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let mut command = Command::new("/usr/bin/open");
    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = Command::new("rundll32.exe");
        command.arg("url.dll,FileProtocolHandler");
        command
    };
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut command = Command::new("xdg-open");
    let mut child = command
        .arg(target)
        .env_remove("MARKITAI_SERVE_TOKEN")
        .env_remove("MARKITAI_READY_FD")
        .env_remove("MARKITAI_READY_HANDLE")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "system opener could not be started".to_owned())?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    Ok(())
                } else {
                    Err("system opener rejected the request".into())
                };
            }
            Err(_) => return Err("system opener status could not be read".into()),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a new Windows no app opens a `.json`: Windows says there is no
    /// association, as for a type it has never heard of; a program has its
    /// command, and a name without a type is left to the system's opener.
    #[cfg(windows)]
    #[test]
    fn a_type_no_app_opens_is_told_from_one_an_app_opens() {
        assert!(!association::opens(Path::new(
            "a.markitai-unassociated-type"
        )));
        assert!(association::opens(Path::new("a.exe")));
        assert!(association::opens(Path::new("no-type")));
    }

    #[test]
    fn browser_address_is_local_and_fragment_token_is_encoded() {
        assert_eq!(
            browser_url("0.0.0.0:1234".parse().unwrap(), None),
            "http://127.0.0.1:1234/"
        );
        let url = browser_url("[::]:1234".parse().unwrap(), Some("a& b#?/"));
        let parsed = url::Url::parse(&url).unwrap();
        assert_eq!(parsed.host_str(), Some("[::1]"));
        assert!(parsed.query().is_none());
        let pairs: Vec<_> =
            url::form_urlencoded::parse(parsed.fragment().unwrap().as_bytes()).collect();
        assert_eq!(pairs, [("token".into(), "a& b#?/".into())]);
        assert_eq!(
            browser_url("192.0.2.1:1234".parse().unwrap(), None),
            "http://192.0.2.1:1234/"
        );
    }

    #[test]
    fn configuration_destination_retains_precedence_and_default_creation_path() {
        let temp = tempfile::tempdir().unwrap();
        let cwd = temp.path().join("project");
        let home = temp.path().join("state");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::create_dir_all(&home).unwrap();
        assert_eq!(
            select_source(None, None, &cwd, &home),
            (home.join("config.json"), "default")
        );
        std::fs::write(home.join("config.json"), "{}").unwrap();
        assert_eq!(select_source(None, None, &cwd, &home).1, "user");
        std::fs::write(cwd.join("markitai.json"), "{}").unwrap();
        assert_eq!(select_source(None, None, &cwd, &home).1, "project");
        assert_eq!(
            select_source(None, Some(Path::new("missing.json")), &cwd, &home),
            (PathBuf::from("missing.json"), "environment")
        );
        assert_eq!(
            select_source(
                Some(Path::new("explicit.json")),
                Some(Path::new("missing.json")),
                &cwd,
                &home
            ),
            (PathBuf::from("explicit.json"), "explicit")
        );
    }
}
