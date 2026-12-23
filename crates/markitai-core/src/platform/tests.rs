use super::*;
use std::io::Write;

#[test]
fn limited_reads_return_everything_up_to_the_limit_and_nothing_above_it() {
    assert_eq!(read_limited(&b""[..], 0).unwrap(), Some(Vec::new()));
    assert_eq!(
        read_limited(&b"abc"[..], 3).unwrap().as_deref(),
        Some(&b"abc"[..])
    );
    assert_eq!(read_limited(&b"abcd"[..], 3).unwrap(), None);
    assert_eq!(
        read_limited(&b"a"[..], u64::MAX).unwrap().as_deref(),
        Some(&b"a"[..])
    );
}

#[test]
fn verbatim_drive_and_unc_paths_lose_the_prefix_only_when_spelled_alike() {
    for (verbatim, plain) in [
        (r"\\?\C:\", Some(r"C:\")),
        (
            r"\\?\C:\Users\runneradmin\out",
            Some(r"C:\Users\runneradmin\out"),
        ),
        (r"\\?\d:\a b\c.d.md", Some(r"d:\a b\c.d.md")),
        (r"\\?\UNC\server\share\x", Some(r"\\server\share\x")),
        (r"\\?\UNC\server", None),
        (r"\\?\C:\out\CON", None),
        (r"\\?\C:\out\con.md", None),
        (r"\\?\C:\out\Lpt1.txt", None),
        (r"\\?\C:\out\COM².log", None),
        (r"\\?\C:\out\CONOUT$", None),
        (r"\\?\C:\out\trailing.", None),
        (r"\\?\C:\out\trailing ", None),
        (r"\\?\C:\out\a:b", None),
        (r"\\?\C:\out\a|b", None),
        (r"\\?\C:\out\..\x", None),
        (r"\\?\Volume{0f0f0f0f-0000-0000-0000-000000000000}\x", None),
        (r"\\?\GLOBALROOT\Device\x", None),
        (r"C:\already\plain", None),
    ] {
        assert_eq!(plain_spelling(verbatim).as_deref(), plain, "{verbatim}");
    }
    // Names that only look like devices stay ordinary.
    for name in [
        "console",
        "COM10",
        "LPT",
        "nul0",
        "AUX_",
        ".markitai",
        "a.b.c",
    ] {
        assert!(ordinary_name(name), "{name}");
    }
}

#[test]
fn only_transient_windows_rename_errors_are_retried_within_the_bound() {
    for code in [5, 32, 33] {
        let delays: Vec<_> = (0..RENAME_ATTEMPTS)
            .map(|attempt| retry_delay(true, Some(code), attempt))
            .collect();
        assert_eq!(
            delays,
            [
                Some(RENAME_BACKOFF),
                Some(RENAME_BACKOFF * 2),
                Some(RENAME_BACKOFF * 3),
                Some(RENAME_BACKOFF * 4),
                None,
            ]
        );
        // Unix never retries: a rename there is not blocked by other opens.
        assert_eq!(retry_delay(false, Some(code), 0), None);
    }
    // ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS, ERROR_PATH_NOT_FOUND, none.
    for code in [Some(80), Some(183), Some(3), None] {
        assert_eq!(retry_delay(true, code, 0), None);
    }
}

#[test]
fn identity_is_shared_by_path_and_handle_and_survives_rename() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("file");
    std::fs::write(&path, b"bytes").unwrap();
    let file = File::open(&path).unwrap();
    let by_path = status(&path).unwrap();
    let by_handle = file_status(&file).unwrap();
    assert_eq!(by_path.id(), by_handle.id());
    assert_eq!(by_path.links(), 1);
    assert!(by_path.metadata().is_file());
    let renamed = root.path().join("renamed");
    std::fs::rename(&path, &renamed).unwrap();
    assert_eq!(status(&renamed).unwrap().id(), by_path.id());
    std::fs::write(&path, b"other").unwrap();
    assert_ne!(status(&path).unwrap().id(), by_path.id());
    // Directories have identities too, on the same volume.
    let directory = status(root.path()).unwrap();
    assert!(directory.metadata().is_dir());
    assert_ne!(directory.id(), by_path.id());
    assert_eq!(directory.id().volume, by_path.id().volume);
    assert_eq!(
        file_status(&open_directory(root.path()).unwrap())
            .unwrap()
            .id(),
        directory.id()
    );
}

#[test]
fn hard_links_are_counted() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("file");
    std::fs::write(&path, b"bytes").unwrap();
    std::fs::hard_link(&path, root.path().join("alias")).unwrap();
    assert_eq!(status(&path).unwrap().links(), 2);
    assert_eq!(
        status(&path).unwrap().id(),
        status(&root.path().join("alias")).unwrap().id()
    );
}

#[test]
fn entries_this_process_creates_privately_are_private_and_its_own() {
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("private");
    private_directory().create(&directory).unwrap();
    let path = directory.join("file");
    private_file(OpenOptions::new().write(true).create_new(true))
        .open(&path)
        .unwrap();
    for entry in [&directory, &path] {
        let observed = status(entry).unwrap();
        assert!(observed.private(), "{entry:?}");
        assert!(observed.owned_by_current_user(), "{entry:?}");
    }
    assert!(
        status(&directory)
            .unwrap()
            .same_owner(&status(&path).unwrap())
    );
}

#[cfg(unix)]
#[test]
fn unix_privacy_is_the_mode_and_ownership_the_user_id() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("file");
    std::fs::write(&path, b"x").unwrap();
    for (mode, private) in [(0o600, true), (0o640, false), (0o604, false), (0o700, true)] {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(status(&path).unwrap().private(), private, "{mode:o}");
    }
    assert!(status(&path).unwrap().owned_by_current_user());
}

#[test]
fn directories_open_only_as_directories_and_sync() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("file");
    std::fs::write(&path, b"x").unwrap();
    assert!(open_directory(&path).is_err());
    assert!(open_directory(&root.path().join("missing")).is_err());
    open_directory(root.path()).unwrap();
    sync_directory(root.path()).unwrap();
    assert_eq!(
        sync_directory(&root.path().join("missing"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    sync_file(&path).unwrap();
    let file = open_for_sync(&path).unwrap();
    file.sync_all().unwrap();
    sync_renamed(&file).unwrap();
    sync_renamed_path(&path).unwrap();
}

#[test]
fn persisting_publishes_or_refuses_without_retrying_an_existing_name() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    let mut staged = tempfile::NamedTempFile::new_in(root.path()).unwrap();
    staged.write_all(b"first").unwrap();
    let published = persist_noclobber(staged, &target).unwrap();
    sync_renamed(&published).unwrap();
    // Windows cannot replace a file this process still holds open.
    drop(published);
    assert_eq!(std::fs::read(&target).unwrap(), b"first");
    let mut staged = tempfile::NamedTempFile::new_in(root.path()).unwrap();
    staged.write_all(b"second").unwrap();
    let error = persist_noclobber(staged, &target).unwrap_err();
    assert_eq!(error.error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&target).unwrap(), b"first");
    persist(error.file, &target).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), b"second");
    let moved = root.path().join("moved");
    rename(&target, &moved).unwrap();
    assert!(rename(&target, &moved).is_err());
    assert_eq!(std::fs::read(&moved).unwrap(), b"second");
}

#[test]
fn canonical_spellings_agree_for_a_path_and_its_parent() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("child")).unwrap();
    let parent = canonicalize(root.path()).unwrap();
    let child = canonicalize(&root.path().join("child")).unwrap();
    assert_eq!(child, parent.join("child"));
    assert!(child.starts_with(&parent));
    assert!(canonicalize(&root.path().join("missing")).is_err());
}

#[test]
fn no_follow_opens_regular_files_and_creates_new_ones() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("file");
    std::fs::write(&path, b"bytes").unwrap();
    let mut read = OpenOptions::new();
    read.read(true);
    let file = open_no_follow(&read, &path).unwrap();
    assert_eq!(
        file_status(&file).unwrap().id(),
        status(&path).unwrap().id()
    );
    open_read(&path, true).unwrap();
    open_read(&path, false).unwrap();
    let created = root.path().join("created");
    let mut create = OpenOptions::new();
    create.read(true).write(true).create(true).truncate(false);
    open_no_follow(&create, &created).unwrap();
    assert!(created.is_file());
}

#[cfg(unix)]
#[test]
fn unix_no_follow_refuses_links_and_never_blocks_on_a_fifo() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    std::fs::write(&target, b"protected").unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let mut write = OpenOptions::new();
    write.write(true).create(true).truncate(true);
    assert!(open_no_follow(&write, &link).is_err());
    assert!(open_directory(&link).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), b"protected");
    assert!(status(&link).unwrap().metadata().file_type().is_symlink());
    open_read(&link, true).unwrap();
    assert!(open_read(&link, false).is_err());
    let fifo = root.path().join("fifo");
    let name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: a valid C string naming a new entry in a private directory.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let opened = open_read(&fifo, false).unwrap();
    assert!(!opened.metadata().unwrap().is_file());
}

#[cfg(windows)]
mod windows_paths {
    use super::*;
    use std::process::Command;

    /// A directory junction, which needs no privilege to create.
    fn junction(link: &Path, target: &Path) {
        let status = Command::new("cmd")
            .arg("/d")
            .arg("/c")
            .arg("mklink")
            .arg("/J")
            .arg(link)
            .arg(target)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success(), "mklink /J failed");
    }

    #[test]
    fn a_junction_is_observed_as_a_link_and_never_followed() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("target");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("inside"), b"protected").unwrap();
        let link = root.path().join("link");
        junction(&link, &target);
        let observed = status(&link).unwrap();
        assert!(observed.metadata().file_type().is_symlink());
        assert!(!observed.metadata().is_dir());
        assert_ne!(observed.id(), status(&target).unwrap().id());
        assert!(open_directory(&link).is_err());
        let mut read = OpenOptions::new();
        read.read(true);
        assert!(open_no_follow(&read, &link).is_err());
        // Following it reaches the target's spelling.
        assert_eq!(
            canonicalize(&link.join("inside")).unwrap(),
            canonicalize(&target.join("inside")).unwrap()
        );
        assert_eq!(std::fs::read(target.join("inside")).unwrap(), b"protected");
    }

    #[test]
    fn case_aliases_share_one_identity_and_one_spelling() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("Member.md");
        std::fs::write(&path, b"x").unwrap();
        let alias = root.path().join("mEMBER.MD");
        assert_eq!(status(&alias).unwrap().id(), status(&path).unwrap().id());
        assert_eq!(canonicalize(&alias).unwrap(), canonicalize(&path).unwrap());
        assert!(canonicalize(&alias).unwrap().ends_with("Member.md"));
    }

    #[test]
    fn verbatim_and_plain_spellings_name_the_same_file() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("file.md");
        std::fs::write(&path, b"x").unwrap();
        let verbatim = std::fs::canonicalize(&path).unwrap();
        assert!(verbatim.to_str().unwrap().starts_with(r"\\?\"));
        let plain = canonicalize(&path).unwrap();
        assert!(!plain.to_str().unwrap().starts_with(r"\\?\"));
        assert_eq!(
            status(&verbatim).unwrap().id(),
            status(&plain).unwrap().id()
        );
        assert_eq!(canonicalize(&verbatim).unwrap(), plain);
        assert_eq!(resolve(&verbatim).unwrap(), plain);
    }

    #[test]
    fn resolution_spells_existing_prefixes_finally_and_keeps_the_missing_rest() {
        let root = tempfile::tempdir().unwrap();
        let base = canonicalize(root.path()).unwrap();
        assert_eq!(
            resolve(&root.path().join(r"missing\..\future\.\file")).unwrap(),
            base.join("future").join("file")
        );
        assert!(!root.path().join("future").exists());
        assert_eq!(resolve(root.path()).unwrap(), base);
        // A short (8.3) or differently cased spelling resolves to the stored one.
        let upper = PathBuf::from(root.path().to_str().unwrap().to_uppercase());
        assert_eq!(resolve(&upper.join("x")).unwrap(), base.join("x"));
    }

    #[test]
    fn drive_relative_paths_resolve_against_that_drives_directory() {
        // `D:name` names an entry of the current directory when D: is the
        // current drive. The working directory is only read, never changed.
        let current = std::env::current_dir().unwrap();
        let text = current.to_str().unwrap();
        if text.as_bytes().get(1) != Some(&b':') {
            return; // A UNC working directory has no drive-relative form.
        }
        let name = "markitai-absent-drive-relative.md";
        assert_eq!(
            resolve(Path::new(&format!("{}{name}", &text[..2]))).unwrap(),
            canonicalize(&current).unwrap().join(name)
        );
    }
}

#[test]
fn restricting_to_the_owner_keeps_the_file_readable_by_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("secret");
    std::fs::write(&path, "s").unwrap();
    restrict_to_owner(&path).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "s");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    // One entry (this user), nothing inherited from the folder.
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use std::ptr::null_mut;
        use windows_sys::Win32::Foundation::LocalFree;
        use windows_sys::Win32::Security::Authorization::{GetNamedSecurityInfoW, SE_FILE_OBJECT};
        use windows_sys::Win32::Security::{
            ACL, ACL_SIZE_INFORMATION, AclSizeInformation, DACL_SECURITY_INFORMATION,
            GetAclInformation, GetSecurityDescriptorControl, PSECURITY_DESCRIPTOR,
            SE_DACL_PROTECTED,
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut dacl: *mut ACL = null_mut();
        let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
        // SAFETY: a NUL-terminated path and valid out pointers; the
        // descriptor is freed below, after the DACL inside it was read.
        unsafe {
            assert_eq!(
                GetNamedSecurityInfoW(
                    wide.as_ptr(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    &mut dacl,
                    null_mut(),
                    &mut descriptor,
                ),
                0
            );
            let mut size = std::mem::zeroed::<ACL_SIZE_INFORMATION>();
            assert_ne!(
                GetAclInformation(
                    dacl,
                    (&mut size as *mut ACL_SIZE_INFORMATION).cast(),
                    std::mem::size_of::<ACL_SIZE_INFORMATION>() as u32,
                    AclSizeInformation,
                ),
                0
            );
            let (mut control, mut revision) = (0u16, 0u32);
            assert_ne!(
                GetSecurityDescriptorControl(descriptor, &mut control, &mut revision),
                0
            );
            LocalFree(descriptor);
            assert_eq!(size.AceCount, 1);
            assert_ne!(control & SE_DACL_PROTECTED, 0);
        }
    }
}

fn lan(ip: &str) -> InterfaceAddress {
    InterfaceAddress {
        ip: ip.parse().unwrap(),
        on_local_network: true,
    }
}
fn tunnel(ip: &str) -> InterfaceAddress {
    InterfaceAddress {
        ip: ip.parse().unwrap(),
        on_local_network: false,
    }
}
fn network(route: Option<&str>, interfaces: &[InterfaceAddress]) -> Option<String> {
    let route = route.map(|ip| ip.parse().unwrap());
    choose_network_address(route, interfaces).map(|ip| ip.to_string())
}

#[test]
fn the_network_address_is_the_routes_on_a_real_interface() {
    let interfaces = [
        lan("127.0.0.1"),
        lan("192.168.1.5"),
        lan("10.0.0.2"),
        lan("203.0.113.5"),
        tunnel("100.64.0.1"),
    ];
    for route in ["10.0.0.2", "192.168.1.5", "203.0.113.5"] {
        assert_eq!(
            network(Some(route), &interfaces).as_deref(),
            Some(route),
            "{route}"
        );
    }
    // The list could not be read: the route is all there is.
    assert_eq!(
        network(Some("192.168.1.5"), &[]).as_deref(),
        Some("192.168.1.5")
    );
}

#[test]
fn behind_a_tun_proxy_the_network_address_comes_from_the_interfaces() {
    // Clash and Surge take 198.18.0.1, sing-box a private 172.19.0.1.
    for proxy in ["198.18.0.1", "172.19.0.1"] {
        let interfaces = [lan("127.0.0.1"), tunnel(proxy), lan("192.168.1.5")];
        assert_eq!(
            network(Some(proxy), &interfaces).as_deref(),
            Some("192.168.1.5"),
            "{proxy}"
        );
    }
    // A proxy's interface that does not say it is a tunnel (a TAP adapter).
    assert_eq!(
        network(Some("198.18.0.1"), &[lan("198.18.0.1"), lan("192.168.1.5")]).as_deref(),
        Some("192.168.1.5")
    );
}

#[test]
fn the_interfaces_offer_a_private_address_first_and_never_one_no_device_can_reach() {
    let interfaces = [
        lan("127.0.0.1"),
        lan("169.254.10.1"),
        lan("203.0.113.5"),
        lan("192.168.1.5"),
    ];
    assert_eq!(network(None, &interfaces).as_deref(), Some("192.168.1.5"));
    assert_eq!(
        network(None, &[lan("203.0.113.5")]).as_deref(),
        Some("203.0.113.5")
    );
    for nothing in [
        network(None, &[]),
        network(None, &[lan("127.0.0.1"), lan("169.254.10.1")]),
        network(Some("127.0.0.1"), &[lan("127.0.0.1")]),
        network(Some("0.0.0.0"), &[]),
        network(Some("172.19.0.1"), &[tunnel("172.19.0.1")]),
    ] {
        assert_eq!(nothing, None);
    }
}

#[test]
fn every_system_lists_its_interfaces() {
    let interfaces = imp::interface_addresses();
    assert!(
        interfaces.iter().any(|found| found.ip.is_loopback()),
        "{interfaces:?}"
    );
    // A hosted runner has a network: the tests that stand a server on this
    // address must not skip there.
    if std::env::var_os("GITHUB_ACTIONS").is_some() {
        assert!(network_address().is_some(), "{interfaces:?}");
    }
}

#[test]
fn private_secret_helpers_enforce_owner_permissions_and_preserve_existing_winner() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("serve").join("secret-key");

    let created =
        load_or_create_private_secret(&path, 256, |s| s.len() == 9, || "K7M3-P9W2".to_owned())
            .unwrap();
    assert_eq!(created, "K7M3-P9W2");
    assert_eq!(
        read_private_text(&path, 256)
            .unwrap()
            .as_deref()
            .map(str::trim),
        Some("K7M3-P9W2")
    );
    let st = status(&path).unwrap();
    assert!(st.owned_by_current_user());
    assert!(st.private());

    // Subsequent loads return the existing winning secret without clobbering it.
    let loaded =
        load_or_create_private_secret(&path, 256, |s| s.len() == 9, || "XXXX-YYYY".to_owned())
            .unwrap();
    assert_eq!(loaded, "K7M3-P9W2");

    // Corrupt content is replaced atomically with a valid owner-only secret.
    write_private(&path, b"corrupt\n", true).unwrap();
    let healed =
        load_or_create_private_secret(&path, 256, |s| s.len() == 9, || "N4Q8-R6T5".to_owned())
            .unwrap();
    assert_eq!(healed, "N4Q8-R6T5");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Overly permissive secret files are refused on read and replaced on load.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        let err = read_private_text(&path, 256).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        let replaced =
            load_or_create_private_secret(&path, 256, |s| s.len() == 9, || "V2W3-X4Y5".to_owned())
                .unwrap();
        assert_eq!(replaced, "V2W3-X4Y5");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Symlinks are refused by read_private_text and replaced atomically.
        let target = temp.path().join("outside.txt");
        fs::write(&target, "K7M3-P9W2\n").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        let link = temp.path().join("serve").join("link-secret");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(read_private_text(&link, 256).is_err());
        let from_link =
            load_or_create_private_secret(&link, 256, |s| s.len() == 9, || "Z9A8-B7C6".to_owned())
                .unwrap();
        assert_eq!(from_link, "Z9A8-B7C6");
        assert!(
            !fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
}
