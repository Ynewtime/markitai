//! Scoped, validated directory-FD cache (`openat(O_NOFOLLOW)`) for Unix output
//! directory trees, with a zero-cost fallback on Windows.
//!
//! Each `DirCache` lives strictly inside one protocol step (for example one
//! `PathStep`, one admission subwindow, or one publication phase) and is NEVER
//! persisted across protocol boundaries. On Unix, every cached directory handle
//! is opened step-by-step from `/` (or an already-validated ancestor FD in the
//! same cache) using `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`. Any
//! symlink, non-directory, or unexpected error immediately returns `None` so
//! the caller falls back to the exact `check_user_directory` / `resolve_path`
//! policy checks with identical error messages.

use std::path::Path;
#[cfg(unix)]
use std::path::{Component, PathBuf};

#[cfg(unix)]
use markitai_core::platform::FileId;
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::ffi::CString;
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

#[cfg(unix)]
const MAX_CACHED_DIRS: usize = 64;

#[cfg(unix)]
pub(crate) struct ValidatedDir {
    fd: OwnedFd,
    id: FileId,
}

#[cfg(unix)]
impl ValidatedDir {
    pub(crate) fn as_raw_fd(&self) -> libc::c_int {
        self.fd.as_raw_fd()
    }
}

/// A bounded, operation-scoped cache of verified directory file descriptors.
#[derive(Default)]
pub(crate) struct DirCache {
    #[cfg(unix)]
    entries: HashMap<PathBuf, ValidatedDir>,
}

impl DirCache {
    #[cfg(all(test, unix))]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(unix)]
    pub(crate) fn validate_dir(&mut self, absolute: &Path) -> Option<FileId> {
        let normalized = normalize_trailing_slash(absolute);
        if !is_canonical_unix(&normalized) {
            return None;
        }
        if let Some(entry) = self.entries.get(normalized.as_ref()) {
            return Some(entry.id);
        }
        self.walk_and_cache(&normalized).map(|entry| entry.id)
    }

    #[cfg(not(unix))]
    pub(crate) fn validate_dir(
        &mut self,
        _absolute: &Path,
    ) -> Option<markitai_core::platform::FileId> {
        None
    }

    /// Check whether a direct child `name` under an already-validated canonical
    /// `parent` directory is a symbolic link, using `fstatat(dir_fd, name,
    /// AT_SYMLINK_NOFOLLOW)` without walking any ancestor components.
    ///
    /// Returns:
    /// - `Some(true)` if the leaf exists and is a symlink
    /// - `Some(false)` if the leaf does not exist or is not a symlink
    /// - `None` if `parent` could not be validated via `DirCache` or `fstatat`
    ///   returned an unexpected error (caller falls back to full check).
    #[cfg(unix)]
    pub(crate) fn is_leaf_symlink(&mut self, parent: &Path, name: &str) -> Option<bool> {
        if name.is_empty() || name.contains('/') || name.contains('\0') {
            return None;
        }
        let dir_fd = self.get_or_open_fd(parent)?;
        let c_name = CString::new(name.as_bytes()).ok()?;
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `dir_fd` is a live directory descriptor owned by `self`,
        // `c_name` is a valid NUL-terminated C string, and `stat` is valid
        // writable memory.
        let rc = unsafe {
            libc::fstatat(
                dir_fd,
                c_name.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc == 0 {
            // SAFETY: `fstatat` succeeded and initialized `stat`.
            let mode = unsafe { stat.assume_init().st_mode };
            Some((mode & libc::S_IFMT) == libc::S_IFLNK)
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                Some(false)
            } else {
                None
            }
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn is_leaf_symlink(&mut self, _parent: &Path, _name: &str) -> Option<bool> {
        None
    }

    /// Check whether a direct child `name` exists (without following symlinks)
    /// inside a validated canonical `parent` directory via `fstatat`.
    /// Returns `None` if `parent` is not cached/validatable (caller falls back).
    #[cfg(unix)]
    pub(crate) fn leaf_exists(&mut self, parent: &Path, name: &str) -> Option<io::Result<bool>> {
        if name.is_empty() || name.contains('/') || name.contains('\0') {
            return None;
        }
        let dir_fd = self.get_or_open_fd(parent)?;
        let c_name = CString::new(name.as_bytes()).ok()?;
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `dir_fd` is a valid directory FD, `c_name` is NUL-terminated,
        // and `stat` is valid writable memory.
        let rc = unsafe {
            libc::fstatat(
                dir_fd,
                c_name.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc == 0 {
            Some(Ok(true))
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                Some(Ok(false))
            } else {
                Some(Err(err))
            }
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn leaf_exists(
        &mut self,
        _parent: &Path,
        _name: &str,
    ) -> Option<std::io::Result<bool>> {
        None
    }

    #[cfg(unix)]
    fn get_or_open_fd(&mut self, absolute: &Path) -> Option<libc::c_int> {
        let normalized = normalize_trailing_slash(absolute);
        if !is_canonical_unix(&normalized) {
            return None;
        }
        if let Some(entry) = self.entries.get(normalized.as_ref()) {
            return Some(entry.as_raw_fd());
        }
        self.walk_and_cache(&normalized)
            .map(ValidatedDir::as_raw_fd)
    }

    #[cfg(unix)]
    fn walk_and_cache(&mut self, absolute: &Path) -> Option<&ValidatedDir> {
        // Find the deepest already-validated ancestor in this operation's cache.
        let mut start_depth = 0usize;
        let mut start_prefix = PathBuf::from("/");
        let mut deepest_cached: Option<PathBuf> = None;
        let mut prefix = PathBuf::new();
        for (depth, comp) in absolute.components().enumerate() {
            prefix.push(comp);
            if self.entries.contains_key(&prefix) {
                start_depth = depth + 1;
                start_prefix = prefix.clone();
                deepest_cached = Some(prefix.clone());
            }
        }

        // Open `/` if no ancestor is cached yet.
        let mut cur_fd_owned: Option<OwnedFd> = None;
        let mut cur_raw = if let Some(cached) = &deepest_cached {
            self.entries[cached].as_raw_fd()
        } else {
            let root_fd = open_root_dir()?;
            let root_id = fstat_id(root_fd.as_raw_fd())?;
            if self.entries.len() < MAX_CACHED_DIRS {
                self.entries.insert(
                    PathBuf::from("/"),
                    ValidatedDir {
                        fd: root_fd,
                        id: root_id,
                    },
                );
                start_depth = 1;
                start_prefix = PathBuf::from("/");
                self.entries[Path::new("/")].as_raw_fd()
            } else {
                let raw = root_fd.as_raw_fd();
                cur_fd_owned = Some(root_fd);
                start_depth = 1;
                start_prefix = PathBuf::from("/");
                raw
            }
        };

        let mut current_path = start_prefix;
        for (depth, comp) in absolute.components().enumerate() {
            if depth < start_depth {
                continue;
            }
            let Component::Normal(name) = comp else {
                return None;
            };
            let next_fd = openat_dir_nofollow(cur_raw, name.as_bytes())?;
            let next_id = fstat_id(next_fd.as_raw_fd())?;
            current_path.push(name);
            if self.entries.len() < MAX_CACHED_DIRS {
                self.entries.insert(
                    current_path.clone(),
                    ValidatedDir {
                        fd: next_fd,
                        id: next_id,
                    },
                );
                cur_fd_owned = None;
                cur_raw = self.entries[&current_path].as_raw_fd();
            } else {
                // Evict cache only if full; we still must keep the final entry
                // cached if caller asks for its fd, so clear non-root entries
                // when hitting the cap.
                let root_entry = self.entries.remove(Path::new("/"));
                self.entries.clear();
                if let Some(root) = root_entry {
                    self.entries.insert(PathBuf::from("/"), root);
                }
                self.entries.insert(
                    current_path.clone(),
                    ValidatedDir {
                        fd: next_fd,
                        id: next_id,
                    },
                );
                cur_fd_owned = None;
                cur_raw = self.entries[&current_path].as_raw_fd();
            }
        }
        let _ = cur_fd_owned;
        self.entries.get(absolute)
    }
}

#[cfg(unix)]
fn normalize_trailing_slash(path: &Path) -> std::borrow::Cow<'_, Path> {
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() > 1 && bytes.ends_with(b"/") && !bytes.ends_with(b"//") {
        use std::os::unix::ffi::OsStrExt;
        let trimmed = std::ffi::OsStr::from_bytes(&bytes[..bytes.len() - 1]);
        std::borrow::Cow::Owned(PathBuf::from(trimmed))
    } else {
        std::borrow::Cow::Borrowed(path)
    }
}

#[cfg(unix)]
fn is_canonical_unix(path: &Path) -> bool {
    let mut components = path.components();
    components.next() == Some(Component::RootDir)
        && components.all(|component| matches!(component, Component::Normal(_)))
        && path.as_os_str() == path.components().collect::<PathBuf>().as_os_str()
}

#[cfg(unix)]
fn open_root_dir() -> Option<OwnedFd> {
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: literal C string `"/"` is valid and NUL-terminated.
    let fd = unsafe { libc::open(c"/".as_ptr(), flags) };
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

#[cfg(unix)]
fn openat_dir_nofollow(dir_fd: libc::c_int, name: &[u8]) -> Option<OwnedFd> {
    let c_name = CString::new(name).ok()?;
    let flags =
        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
    // SAFETY: `dir_fd` is an open directory FD and `c_name` is a valid C string.
    let fd = unsafe { libc::openat(dir_fd, c_name.as_ptr(), flags) };
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

#[cfg(unix)]
fn fstat_id(fd: libc::c_int) -> Option<FileId> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `fd` is a live file descriptor and `stat` is valid writable memory.
    if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: `fstat` succeeded.
    let stat = unsafe { stat.assume_init() };
    // `st_dev` is `i32` on macOS and `u64` on Linux x86_64.
    #[allow(clippy::unnecessary_cast)]
    let volume = stat.st_dev as u64;
    Some(FileId {
        volume,
        file: u128::from(stat.st_ino),
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn dir_cache_validates_real_chains_and_rejects_symlinks_at_every_level() {
        let temp = tempfile::tempdir().unwrap();
        let root = markitai_core::platform::canonicalize(temp.path()).unwrap();
        let deep = root.join("a/b/c");
        fs::create_dir_all(&deep).unwrap();
        fs::write(deep.join("doc.md"), b"ok").unwrap();
        symlink(root.join("a/b/c"), root.join("a/link-b")).unwrap();
        symlink(deep.join("doc.md"), deep.join("leaf-link.md")).unwrap();

        let mut cache = DirCache::new();
        let expected_id = markitai_core::platform::status(&deep).unwrap().id();
        assert_eq!(cache.validate_dir(&deep), Some(expected_id));
        // Second call hits cache with identical identity.
        assert_eq!(cache.validate_dir(&deep), Some(expected_id));
        // Symlinked ancestor returns None so caller falls back to policy check.
        assert_eq!(cache.validate_dir(&root.join("a/link-b")), None);
        // Leaf symlink detection works via fstatat without ancestor walk.
        assert_eq!(cache.is_leaf_symlink(&deep, "doc.md"), Some(false));
        assert_eq!(cache.is_leaf_symlink(&deep, "missing.md"), Some(false));
        assert_eq!(cache.is_leaf_symlink(&deep, "leaf-link.md"), Some(true));
        // Leaf existence check works via fstatat.
        assert!(cache.leaf_exists(&deep, "doc.md").unwrap().unwrap());
        assert!(!cache.leaf_exists(&deep, "missing.md").unwrap().unwrap());
        assert!(cache.leaf_exists(&deep, "leaf-link.md").unwrap().unwrap());
    }

    #[test]
    fn fresh_dir_cache_detects_ancestor_swapped_for_symlink() {
        let temp = tempfile::tempdir().unwrap();
        let root = markitai_core::platform::canonicalize(temp.path()).unwrap();
        let parent = root.join("tree/out");
        fs::create_dir_all(&parent).unwrap();
        let mut first = DirCache::new();
        assert!(first.validate_dir(&parent).is_some());

        fs::rename(root.join("tree"), root.join("moved")).unwrap();
        symlink(root.join("moved"), root.join("tree")).unwrap();

        let mut second = DirCache::new();
        assert_eq!(
            second.validate_dir(&parent),
            None,
            "fresh DirCache must detect swapped symlink ancestor via openat(O_NOFOLLOW)"
        );
    }
}
