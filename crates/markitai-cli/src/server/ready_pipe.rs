//! Startup acquisition and validation of the supervising desktop wrapper's
//! private readiness pipe (`MARKITAI_READY_FD` on Unix, `MARKITAI_READY_HANDLE`
//! on Windows).
//!
//! [`claim`] must run once at single-threaded process entry in `main()` before
//! any threads, async runtime, logging sinks, or helper processes open
//! descriptors or handles. That establishes exclusive ownership before calling
//! `FromRawFd` / `FromRawHandle`, clears inheritance so child helpers cannot
//! keep the pipe open, and prevents late signaling from touching a runtime
//! descriptor/handle if a stale environment variable was present.

use std::ffi::OsString;
use std::fs::File;
use std::sync::{Mutex, OnceLock};

static READY_PIPE: OnceLock<Mutex<Option<File>>> = OnceLock::new();

fn is_supervised_serve(args: &[OsString]) -> bool {
    let mut saw_serve = false;
    let mut saw_supervised = false;
    for arg in args.iter().skip(1) {
        if arg == "--" {
            break;
        }
        if arg == "serve" {
            saw_serve = true;
        } else if arg == "--supervised" {
            saw_supervised = true;
        }
    }
    saw_serve && saw_supervised
}

/// Validates and takes exclusive ownership of the inherited readiness pipe at
/// single-threaded process entry. Subsequent calls are no-ops.
pub fn claim(args: &[OsString]) {
    let _ = READY_PIPE.get_or_init(|| {
        if !is_supervised_serve(args) {
            return Mutex::new(None);
        }
        Mutex::new(acquire_inherited_pipe())
    });
}

/// Signals the supervising wrapper with `ready <port>\n` and closes the pipe.
pub(crate) fn signal_ready(port: u16) {
    use std::io::Write;
    let Some(slot) = READY_PIPE.get() else {
        return;
    };
    let mut guard = slot.lock().unwrap_or_else(|err| err.into_inner());
    let Some(mut file) = guard.take() else {
        return;
    };
    let _ = writeln!(file, "ready {port}");
    let _ = file.flush();
}

/// Closes any unsignaled readiness pipe before returning from `run`.
pub(crate) fn close_unsignaled() {
    if let Some(slot) = READY_PIPE.get() {
        let mut guard = slot.lock().unwrap_or_else(|err| err.into_inner());
        let _ = guard.take();
    }
}

#[cfg(unix)]
fn acquire_inherited_pipe() -> Option<File> {
    use std::os::fd::FromRawFd;

    let fd = std::env::var("MARKITAI_READY_FD")
        .ok()
        .and_then(|s| s.parse::<std::os::fd::RawFd>().ok())
        .filter(|&fd| fd >= 3)?;

    // SAFETY: `fcntl` and `fstat` only inspect the descriptor without taking
    // ownership. Calling `claim()` once at single-threaded process entry ensures
    // no runtime resource has allocated `fd`, and requiring `FD_CLOEXEC == 0`,
    // `S_IFIFO`, and `O_WRONLY` verifies it is the inherited write-end pipe.
    unsafe {
        let fd_flags = libc::fcntl(fd, libc::F_GETFD);
        if fd_flags < 0 || (fd_flags & libc::FD_CLOEXEC) != 0 {
            return None;
        }
        let status_flags = libc::fcntl(fd, libc::F_GETFL);
        if status_flags < 0 || (status_flags & libc::O_ACCMODE) != libc::O_WRONLY {
            return None;
        }
        let mut st: libc::stat = std::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFIFO {
            return None;
        }
        if libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) < 0 {
            return None;
        }
        Some(File::from_raw_fd(fd))
    }
}

#[cfg(windows)]
fn acquire_inherited_pipe() -> Option<File> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::{
        GetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, HANDLE_FLAG_PROTECT_FROM_CLOSE,
        INVALID_HANDLE_VALUE, SetHandleInformation,
    };
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType, WriteFile};
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };

    let raw = std::env::var("MARKITAI_READY_HANDLE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&h| h != 0 && h != INVALID_HANDLE_VALUE as usize)?;
    let handle = raw as HANDLE;

    // SAFETY: handle inspection and zero-byte write check do not take ownership.
    // Calling `claim()` once at single-threaded process entry ensures no runtime
    // handle has reused this value; verifying it is distinct from stdio,
    // inheritable, not protected from close, a writable pipe, and clearing
    // `HANDLE_FLAG_INHERIT` establishes exclusive ownership for `FromRawHandle`.
    unsafe {
        if handle == GetStdHandle(STD_INPUT_HANDLE)
            || handle == GetStdHandle(STD_OUTPUT_HANDLE)
            || handle == GetStdHandle(STD_ERROR_HANDLE)
        {
            return None;
        }
        let mut flags = 0u32;
        if GetHandleInformation(handle, &mut flags) == 0 {
            return None;
        }
        if (flags & HANDLE_FLAG_INHERIT) == 0 || (flags & HANDLE_FLAG_PROTECT_FROM_CLOSE) != 0 {
            return None;
        }
        if GetFileType(handle) != FILE_TYPE_PIPE {
            return None;
        }
        let probe: [u8; 1] = [0];
        let mut written = 0u32;
        if WriteFile(
            handle,
            probe.as_ptr(),
            0,
            &mut written,
            std::ptr::null_mut(),
        ) == 0
        {
            return None;
        }
        if SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) == 0 {
            return None;
        }
        Some(File::from_raw_handle(
            raw as std::os::windows::io::RawHandle,
        ))
    }
}

#[cfg(not(any(unix, windows)))]
fn acquire_inherited_pipe() -> Option<File> {
    None
}
