//! File handling and statistics shared by the three persistent caches.
//! Each cache owns its schema, admission policy and transaction boundaries.

use crate::config;
use crate::store_retry::{Attempt, Fault};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_CAPACITY: i64 = 512 * 1024 * 1024;
pub(crate) const BUSY_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) fn directory(cfg: &Value) -> PathBuf {
    config::state_path(Path::new(
        cfg.pointer("/cache/global_dir")
            .and_then(Value::as_str)
            .unwrap_or("~/.markitai"),
    ))
}

pub(crate) fn capacity(cfg: &Value) -> i64 {
    let value = cfg.pointer("/cache/max_size_bytes");
    value
        .and_then(Value::as_i64)
        .or_else(|| {
            value
                .and_then(Value::as_u64)
                .map(|n| n.min(i64::MAX as u64) as i64)
        })
        .unwrap_or(DEFAULT_CAPACITY)
        .max(0)
}

pub(crate) fn megabytes(bytes: i64) -> f64 {
    (bytes as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0
}

pub(crate) fn summary(cfg: &Value, path: &Path, count: i64, bytes: i64) -> Value {
    json!({"count":count,"size_bytes":bytes,"size_mb":megabytes(bytes),"max_size_mb":megabytes(capacity(cfg)),"db_path":path})
}

/// Create the database owner-only before SQLite copies its mode to side files.
pub(crate) fn prepare(path: &Path) -> Attempt<()> {
    if let Some(parent) = path.parent() {
        crate::platform::private_directory()
            .recursive(true)
            .create(parent)?;
    }
    match crate::platform::private_file(std::fs::OpenOptions::new().write(true).create_new(true))
        .open(path)
    {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    private(path)
}

/// Narrow the store and the SQLite side files present to their owner; a link
/// or other non-file in their place is refused rather than written through.
/// SQLite removes `-journal`, `-wal`, and `-shm` as connections close, so a
/// side file that disappears before its permissions are tightened is ignored.
pub(crate) fn private(path: &Path) -> Attempt<()> {
    for suffix in ["", "-journal", "-wal", "-shm"] {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        let file = PathBuf::from(name);
        let sidecar = !suffix.is_empty();
        match std::fs::symlink_metadata(&file) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Ok(metadata) if metadata.is_file() => {
                #[cfg(unix)]
                let tightened = {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = metadata.permissions().mode();
                    if mode & 0o077 != 0 {
                        crate::platform::open_no_follow(
                            std::fs::OpenOptions::new().read(true),
                            &file,
                        )
                        .and_then(|opened| {
                            opened.set_permissions(std::fs::Permissions::from_mode(mode & 0o700))
                        })
                    } else {
                        Ok(())
                    }
                };
                #[cfg(windows)]
                let tightened = crate::platform::restrict_to_owner(&file);
                match tightened {
                    Ok(()) => {}
                    Err(error) if sidecar && error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(_) => return Err(Fault::permanent("a store file is not a regular file")),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Opens on this thread that fail as a file held by another process.
    pub(crate) static HELD_OPENS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn open(path: &Path, flags: OpenFlags) -> Attempt<Connection> {
    #[cfg(test)]
    if HELD_OPENS.with(|left| left.replace(left.get().saturating_sub(1))) > 0 {
        // ERROR_SHARING_VIOLATION on Windows; an interrupted call elsewhere.
        #[cfg(windows)]
        let error = std::io::Error::from_raw_os_error(32);
        #[cfg(not(windows))]
        let error = std::io::Error::from(std::io::ErrorKind::Interrupted);
        return Err(error.into());
    }
    let connection = Connection::open_with_flags(path, flags)?;
    connection.busy_timeout(BUSY_TIMEOUT)?;
    connection.pragma_update(None, "trusted_schema", "OFF")?;
    Ok(connection)
}

pub(crate) fn existing(path: &Path, readonly: bool) -> Attempt<Option<Connection>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Ok(_) => return Err(Fault::permanent("the store is not a regular file")),
        Err(error) => return Err(error.into()),
    }
    if !readonly {
        private(path)?;
    }
    open(
        path,
        if readonly {
            OpenFlags::SQLITE_OPEN_READ_ONLY
        } else {
            OpenFlags::SQLITE_OPEN_READ_WRITE
        },
    )
    .map(Some)
}
