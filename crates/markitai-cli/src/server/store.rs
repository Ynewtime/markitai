use super::{
    jobs::{Job, JobData},
    types::{ApiError, ApiResult, Item, JobOptions, now},
};
use markitai_core::output::create_private_dir;
use markitai_core::platform;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex},
};

/// Which server mode owns a lifetime lock, upload staging folder or running job.
/// CLI (`markitai serve`) and Desktop (`markitai serve --supervised`) hold
/// distinct locks so both can coexist on the same `MARKITAI_HOME`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ServiceScope {
    Cli,
    Desktop,
}

impl ServiceScope {
    pub(super) fn from_supervised(supervised: bool) -> Self {
        if supervised { Self::Desktop } else { Self::Cli }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Desktop => "desktop",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "cli" => Some(Self::Cli),
            "desktop" => Some(Self::Desktop),
            _ => None,
        }
    }

    fn from_meta(value: &Value) -> Option<Self> {
        value
            .pointer("/options/service_scope")
            .or_else(|| value.get("native_scope"))
            .and_then(Value::as_str)
            .and_then(Self::from_name)
    }

    fn lock_file(self) -> &'static str {
        match self {
            Self::Cli => ".serve.lock",
            Self::Desktop => ".serve-desktop.lock",
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Cli => Self::Desktop,
            Self::Desktop => Self::Cli,
        }
    }

    fn upload_owner(self) -> &'static [u8] {
        match self {
            Self::Cli => UPLOAD_OWNER_CLI,
            Self::Desktop => UPLOAD_OWNER_DESKTOP,
        }
    }
}

/// One service owns recovery and temporary uploads for its scope for the
/// lifetime of this handle.
/// Do not unlink the lock: another process must observe the same locked inode.
pub(super) struct ServiceLock {
    file: File,
    scope: ServiceScope,
}
impl Drop for ServiceLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Whether a live server currently holds `scope`'s lifetime lock.
/// Never creates the lock file; returns `true` conservatively if an existing
/// lock file cannot be opened or probed.
pub(super) fn scope_locked(root: &Path, scope: ServiceScope) -> bool {
    let path = root.join(scope.lock_file());
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    let Ok(file) = platform::open_no_follow(&options, &path) else {
        return !matches!(
            fs::symlink_metadata(&path),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
        );
    };
    match file.try_lock() {
        Ok(()) => {
            let _ = file.unlock();
            false
        }
        Err(_) => true,
    }
}

pub(super) fn other_scope_locked(root: &Path, scope: ServiceScope) -> bool {
    scope_locked(root, scope.other())
}

pub(super) fn service_lock(root: &Path, scope: ServiceScope) -> std::io::Result<ServiceLock> {
    markitai_core::output::check_path(root, false).map_err(std::io::Error::other)?;
    if !root.try_exists()? {
        create_private_dir(root)?;
    }
    let directory = platform::status(root)?;
    if !directory.metadata().is_dir() || !directory.owned_by_current_user() {
        return Err(std::io::Error::other(
            "serve jobs directory must be owned by the current user",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if directory.metadata().permissions().mode() & 0o022 != 0 {
            return Err(std::io::Error::other(
                "serve jobs directory must not be writable by other users",
            ));
        }
    }
    let path = root.join(scope.lock_file());
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    platform::private_file(&mut options);
    let file = platform::open_no_follow(&options, &path)?;
    let opened = platform::file_status(&file)?;
    let named = platform::status(&path)?;
    if !opened.metadata().is_file()
        || !opened.private()
        || !opened.owned_by_current_user()
        || opened.links() != 1
        || opened.id() != named.id()
        || opened.id().volume != directory.id().volume
    {
        return Err(std::io::Error::other("invalid serve lifetime lock"));
    }
    file.try_lock().map_err(|_| std::io::Error::other(
        "another serve instance is using this MARKITAI_HOME; stop it before starting a new server",
    ))?;
    let held = ServiceLock { file, scope };
    if platform::status(root)?.id() != directory.id()
        || platform::status(&path)?.id() != opened.id()
    {
        return Err(std::io::Error::other("serve lock path changed"));
    }
    // Tighten a legacy directory only after exclusion has been obtained. Every
    // job directory lives below this root, so the root keeps them private.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(root, fs::Permissions::from_mode(0o700))?;
    }
    Ok(held)
}

const UPLOAD_MARKER: &str = ".markitai-upload-v1";
const UPLOAD_OWNER_LEGACY: &[u8] = b"markitai serve upload v1\n";
const UPLOAD_OWNER_CLI: &[u8] = b"markitai serve upload v1 cli\n";
const UPLOAD_OWNER_DESKTOP: &[u8] = b"markitai serve upload v1 desktop\n";
const MAX_UPLOAD_OWNER_LEN: usize = UPLOAD_OWNER_DESKTOP.len();

pub(super) fn mark_upload(stage: &Path, scope: ServiceScope) -> std::io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    platform::private_file(&mut options);
    let mut marker = platform::open_no_follow(&options, &stage.join(UPLOAD_MARKER))?;
    marker.write_all(scope.upload_owner())?;
    marker.sync_all()?;
    platform::sync_directory(stage)
}
pub(super) fn unmark_upload(folder: &Path) -> std::io::Result<()> {
    fs::remove_file(folder.join(UPLOAD_MARKER))
}

/// Only called at startup while holding the service lifetime lock. Unknown old
/// temporary directories are retained: their name alone does not prove ownership.
/// Staging folders tagged with the other scope are left for that scope; legacy
/// untagged staging folders are cleaned only when the other scope is not active.
pub(super) fn clean_uploads(root: &Path, owner: &ServiceLock) -> std::io::Result<()> {
    clean_uploads_at(
        root,
        owner.scope,
        || other_scope_locked(root, owner.scope),
        std::time::SystemTime::now(),
    )
}
fn clean_uploads_at(
    root: &Path,
    scope: ServiceScope,
    mut other_active: impl FnMut() -> bool,
    now: std::time::SystemTime,
) -> std::io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_name().to_string_lossy().starts_with(".upload-") {
            continue;
        }
        let folder = entry.path();
        if !entry.file_type()?.is_dir()
            || markitai_core::output::check_path(&folder, false).is_err()
        {
            continue;
        }
        let marker = folder.join(UPLOAD_MARKER);
        let Ok(status) = platform::status(&marker) else {
            continue;
        };
        let len = status.metadata().len();
        if !status.metadata().is_file()
            || !status.private()
            || !status.owned_by_current_user()
            || status.links() != 1
            || len < UPLOAD_OWNER_LEGACY.len() as u64
            || len > MAX_UPLOAD_OWNER_LEN as u64
            || status
                .metadata()
                .modified()
                .ok()
                .and_then(|time| now.duration_since(time).ok())
                .is_none_or(|age| age < std::time::Duration::from_secs(24 * 60 * 60))
        {
            continue;
        }
        let Ok(mut file) = platform::open_read(&marker, false) else {
            continue;
        };
        if platform::file_status(&file)?.id() != status.id() {
            continue;
        }
        let mut bytes = vec![0; MAX_UPLOAD_OWNER_LEN + 1];
        use std::io::Read;
        let length = file.read(&mut bytes)?;
        let content = &bytes[..length];
        let owned =
            content == scope.upload_owner() || (content == UPLOAD_OWNER_LEGACY && !other_active());
        if !owned {
            continue;
        }
        let mut count = 0;
        if !owned_upload_tree(&folder, 0, &mut count)? {
            continue;
        }
        if platform::status(&marker)?.id() != status.id() {
            continue;
        }
        fs::remove_dir_all(&folder)?;
    }
    Ok(())
}
fn owned_upload_tree(path: &Path, depth: usize, count: &mut usize) -> std::io::Result<bool> {
    *count += 1;
    if depth > 32 || *count > 100_000 {
        return Ok(false);
    }
    let status = platform::status(path)?;
    if status.metadata().file_type().is_symlink()
        || !status.owned_by_current_user()
        || markitai_core::output::check_path(path, false).is_err()
    {
        return Ok(false);
    }
    if status.metadata().is_file() {
        return Ok(status.links() == 1);
    }
    if !status.metadata().is_dir() || !status.private() {
        return Ok(false);
    }
    for entry in fs::read_dir(path)? {
        if !owned_upload_tree(&entry?.path(), depth + 1, count)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Make a freshly staged job's uploads durable before the job is published.
///
/// The uploads are kept so an item can be retried, so they must outlive a power
/// loss once the job has been reported created. Asking the drive to persist every
/// file separately is what made a 1,000-file job take seconds to create: on macOS
/// `File::sync_all` is a full cache flush (`F_FULLFSYNC`), several milliseconds
/// each. The guarantee needs only one ordering: every byte has been handed to
/// the drive, and one full flush then covers all of it. So each file gets an
/// ordinary `fsync`, and a single full flush of the directory follows; the
/// metadata and parent-directory syncs that publish the job come after that, as
/// before. Where `fsync` itself already includes the drive flush (Linux,
/// Windows), each file is synced once, here, instead of as it arrives. Windows
/// cannot flush the directory; the job's metadata, flushed after it is
/// renamed into place, commits the new names.
pub(super) fn sync_uploads(uploads: &Path, names: &[&str]) -> std::io::Result<()> {
    for name in names {
        let file = fs::OpenOptions::new()
            .write(true)
            .open(uploads.join(name))?;
        hand_to_drive(&file)?;
    }
    platform::sync_directory(uploads)
}

#[cfg(target_vendor = "apple")]
fn hand_to_drive(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor stays open for the duration of the call.
    if unsafe { libc::fsync(file.as_raw_fd()) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(target_vendor = "apple"))]
fn hand_to_drive(file: &File) -> std::io::Result<()> {
    file.sync_all()
}

pub(super) fn safe_file(root: &Path, name: &str) -> ApiResult<PathBuf> {
    let relative = Path::new(name);
    if name.is_empty()
        || name.contains('\\')
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(ApiError::new(404, "file_not_found", "file not found"));
    }
    let path = root.join(relative);
    markitai_core::output::check_path(&path, false)
        .map_err(|_| ApiError::new(404, "file_not_found", "file not found"))?;
    if !path.is_file() {
        return Err(ApiError::new(404, "file_not_found", "file not found"));
    }
    let canonical = platform::canonicalize(&path)
        .map_err(|_| ApiError::new(404, "file_not_found", "file not found"))?;
    if !canonical.starts_with(platform::canonicalize(root).map_err(ApiError::internal)?) {
        return Err(ApiError::new(404, "file_not_found", "file not found"));
    }
    Ok(canonical)
}

/// A file's name inside `root` as the API spells it: segments joined with `/`
/// on every platform (a Windows path's backslashes would never resolve through
/// `safe_file`). `None` when `path` is not inside `root`.
pub(super) fn relpath(path: &Path, root: &Path) -> Option<String> {
    let inside = path.strip_prefix(root).ok()?;
    let parts = inside
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>();
    (!parts.is_empty()).then(|| parts.join("/"))
}

pub(super) fn files(root: &Path) -> std::io::Result<Vec<(String, PathBuf)>> {
    fn walk(
        root: &Path,
        path: &Path,
        result: &mut Vec<(String, PathBuf)>,
        depth: usize,
    ) -> std::io::Result<()> {
        if depth > 32 || result.len() > 100_000 {
            return Err(std::io::Error::other("archive exceeds structural limit"));
        }
        for entry in fs::read_dir(path)? {
            let path = entry?.path();
            let metadata = fs::symlink_metadata(&path)?;
            if metadata.is_dir() {
                walk(root, &path, result, depth + 1)?;
            } else if metadata.is_file() {
                if path.file_name().is_some_and(|s| {
                    s.to_string_lossy().starts_with('.') && s.to_string_lossy().ends_with(".tmp")
                }) {
                    continue;
                }
                result.push((
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                    path,
                ));
            } else {
                return Err(std::io::Error::other("nonregular archive member"));
            }
        }
        Ok(())
    }
    markitai_core::output::check_path(root, false).map_err(std::io::Error::other)?;
    let mut result = Vec::new();
    walk(root, root, &mut result, 0)?;
    crate::sort::by(&mut result, |a, b| a.0.cmp(&b.0));
    Ok(result)
}

pub(super) const MAX_META_BYTES: usize = 16 * 1024 * 1024;

/// Outcome of an atomic label update on disk: distinguishes pre-replacement
/// failures (disk untouched) from post-replacement directory fsync failures.
pub(super) enum LabelPersist {
    Replaced { synced: bool },
}

struct JobLock(File);
impl Drop for JobLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn lock_job(folder: &Path) -> std::io::Result<JobLock> {
    markitai_core::output::check_path(folder, false).map_err(std::io::Error::other)?;
    let path = folder.join(".job.lock");
    markitai_core::output::check_path(&path, false).map_err(std::io::Error::other)?;
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = platform::open_no_follow(&options, &path)?;
    file.lock()?;
    Ok(JobLock(file))
}

fn write_meta_bytes(folder: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    if bytes.len() > MAX_META_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            "job metadata exceeds 16 MiB limit",
        ));
    }
    let mut temporary = tempfile::NamedTempFile::new_in(folder)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    temporary.write_all(bytes)?;
    temporary.as_file().sync_all()?;
    let installed =
        platform::persist(temporary, &folder.join("meta.json")).map_err(|error| error.error)?;
    let synced =
        platform::sync_renamed(&installed).is_ok() && platform::sync_directory(folder).is_ok();
    Ok(synced)
}

pub(super) fn persist(folder: &Path, data: &JobData) -> std::io::Result<()> {
    let _lock = lock_job(folder)?;
    let mut items = serde_json::to_value(&data.items).map_err(std::io::Error::other)?;
    for (item, kept) in items.as_array_mut().unwrap().iter_mut().zip(&data.items) {
        if kept.address_withheld {
            item["address_withheld"] = json!(true);
        }
        item["options"] = data
            .item_options
            .get(item["item_id"].as_str().unwrap_or(""))
            .unwrap_or(&data.options)
            .clone();
    }
    let mut meta = json!({"job_id":data.id,"created_at":data.created_at,"finished_at":data.finished_at,
        "status":data.status,"options":data.options,"dir_size_bytes":data.size,"version":FORMAT,"items":items,
        "native_bases":data.bases,"native_assets":data.assets,"native_transactions":data.transactions});
    if let Some(label) = &data.label {
        meta["label"] = json!(label);
    }
    if let Some(owner) = &data.owner {
        meta["owner"] = json!(owner);
    }
    let mut bytes = serde_json::to_vec_pretty(&meta).map_err(std::io::Error::other)?;
    bytes.push(b'\n');
    let synced = write_meta_bytes(folder, &bytes)?;
    if !synced {
        return Err(std::io::Error::other(
            "job metadata replaced, but directory durability could not be confirmed",
        ));
    }
    Ok(())
}

/// Update ONLY the `label` field of the committed `meta.json` under the
/// cross-process job lock, preserving all committed item/transaction/retry
/// state written by this or another server scope.
pub(super) fn persist_label(folder: &Path, label: Option<&str>) -> std::io::Result<LabelPersist> {
    if !folder.join("meta.json").is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "job metadata does not exist",
        ));
    }
    let _lock = lock_job(folder)?;
    let path = safe_file(folder, "meta.json")
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::NotFound, "job metadata missing"))?;
    if fs::metadata(&path)?.len() as usize > MAX_META_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            "job metadata exceeds 16 MiB limit",
        ));
    }
    let raw = fs::read(&path)?;
    let mut meta: Value = serde_json::from_slice(&raw).map_err(std::io::Error::other)?;
    let Some(map) = meta.as_object_mut() else {
        return Err(std::io::Error::other("job metadata is not a JSON object"));
    };
    match label {
        Some(value) => {
            map.insert("label".into(), json!(value));
        }
        None => {
            map.remove("label");
        }
    }
    let mut bytes = serde_json::to_vec_pretty(&meta).map_err(std::io::Error::other)?;
    bytes.push(b'\n');
    let synced = write_meta_bytes(folder, &bytes)?;
    Ok(LabelPersist::Replaced { synced })
}

/// Whether `name` is a job folder's name: twelve lowercase hex digits.
pub(super) fn job_id(name: &str) -> bool {
    name.len() == 12
        && name
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn rehydrate(
    root: &Path,
    known: &Mutex<HashMap<String, Arc<Job>>>,
) -> std::io::Result<()> {
    rehydrate_inner(root, known, None)
}

pub(super) fn rehydrate_for(
    root: &Path,
    known: &Mutex<HashMap<String, Arc<Job>>>,
    scope: ServiceScope,
) -> std::io::Result<()> {
    rehydrate_inner(root, known, Some(scope))
}

fn rehydrate_inner(
    root: &Path,
    known: &Mutex<HashMap<String, Arc<Job>>>,
    scope: Option<ServiceScope>,
) -> std::io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let id = entry.file_name().to_string_lossy().into_owned();
        if !job_id(&id) {
            continue;
        }
        if known.lock().unwrap().contains_key(&id) {
            continue;
        }
        let folder = entry.path();
        // Read and parse meta.json once per job folder (instead of up to three
        // times across newer(), transaction::recover(), and load()).
        let preloaded = read_meta(&folder);
        if let Some(version) = preloaded
            .as_ref()
            .and_then(|value| value["version"].as_u64())
            .filter(|version| *version > FORMAT)
        {
            // Not read, recovered, rewritten or swept: this one would drop
            // what it does not know.
            static REPORTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
            let mut reported = REPORTED.lock().unwrap();
            if !reported.contains(&id) {
                eprintln!(
                    "Warning: Serve: job {id} was written by a newer markitai (format {version}, this markitai reads {FORMAT}); it is not listed and is left unchanged"
                );
                reported.push(id);
            }
            continue;
        }
        // One damaged job folder must not hide every other job or stop the
        // server. It stays in place and is tried again on the next scan.
        let data = match load(root, &folder, &id, preloaded, scope) {
            Ok(Some(data)) => data,
            Ok(None) => continue,
            Err(error) => {
                static REPORTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
                let mut reported = REPORTED.lock().unwrap();
                if !reported.contains(&id) {
                    eprintln!("Warning: Serve: skipped unreadable history job {id}: {error}");
                    reported.push(id);
                }
                continue;
            }
        };
        known
            .lock()
            .unwrap()
            .entry(id)
            .or_insert_with(|| Arc::new(Job::new(folder, data)));
    }
    Ok(())
}

/// The format number (`version`) of the job records this build writes.
const FORMAT: u64 = 2;

/// Reads and parses `folder/meta.json` if it is a regular private file within
/// the 16 MiB limit.
fn read_meta(folder: &Path) -> Option<Value> {
    let path = safe_file(folder, "meta.json").ok()?;
    if fs::metadata(&path).ok()?.len() > 16 * 1024 * 1024 {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// The format number of the job saved in `folder` when a newer markitai
/// wrote it.
pub(super) fn newer(folder: &Path) -> Option<u64> {
    let value = read_meta(folder)?;
    value["version"]
        .as_u64()
        .filter(|version| *version > FORMAT)
}

/// Whether `folder` holds any staged `.retry-*` transaction directory that
/// needs crash recovery before `meta.json` is trusted.
pub(super) fn has_pending_transaction(folder: &Path) -> std::io::Result<bool> {
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(".retry-"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Reads one job folder; `None` for folders that are not saved jobs or
/// currently belong to another live server scope.
fn load(
    root: &Path,
    folder: &Path,
    id: &str,
    preloaded: Option<Value>,
    scope: Option<ServiceScope>,
) -> std::io::Result<Option<JobData>> {
    if !fs::symlink_metadata(folder)?.is_dir()
        || markitai_core::output::check_path(folder, false).is_err()
    {
        return Ok(None);
    }
    let mut value = if has_pending_transaction(folder)? {
        let safe_to_recover_tx = match scope {
            Some(my_scope) => !other_scope_locked(root, my_scope),
            None => {
                !scope_locked(root, ServiceScope::Cli) && !scope_locked(root, ServiceScope::Desktop)
            }
        };
        if !safe_to_recover_tx {
            return Ok(None);
        }
        super::transaction::recover(folder)?;
        match read_meta(folder) {
            Some(value) => value,
            None => return Ok(None),
        }
    } else {
        match preloaded {
            Some(value) => value,
            None => return Ok(None),
        }
    };
    let mut interrupted = value["status"] == "running";
    if value["status"] != "done" && !interrupted {
        return Ok(None);
    }
    if interrupted {
        if value["job_id"] != id || value["version"] != FORMAT {
            return Ok(None);
        }
        let job_scope = ServiceScope::from_meta(&value);
        let own_scope = scope.is_some() && job_scope == scope;
        if !own_scope {
            let safe_to_recover = match (scope, job_scope) {
                (Some(my_scope), _) => !other_scope_locked(root, my_scope),
                (None, Some(owner_scope)) => !scope_locked(root, owner_scope),
                (None, None) => {
                    !scope_locked(root, ServiceScope::Cli)
                        && !scope_locked(root, ServiceScope::Desktop)
                }
            };
            if !safe_to_recover {
                return Ok(None);
            }
            // Re-read after confirming the other scope is not running so a job
            // that just finished before the other server exited is loaded as done.
            let Some(fresh) = read_meta(folder) else {
                return Ok(None);
            };
            value = fresh;
            interrupted = value["status"] == "running";
            if value["status"] != "done" && !interrupted {
                return Ok(None);
            }
            if interrupted && (value["job_id"] != id || value["version"] != FORMAT) {
                return Ok(None);
            }
        }
    }
    let Some(raw_items) = value["items"].as_array() else {
        return Ok(None);
    };
    if raw_items.len() > 100_000 {
        return Ok(None);
    }
    let bases: HashMap<String, String> =
        serde_json::from_value(value["native_bases"].clone()).unwrap_or_default();
    let mut items = Vec::new();
    for (index, raw) in raw_items.iter().enumerate() {
        let mut object =
            serde_json::to_value(Item::new(index + 1, String::new(), "file", None)).unwrap();
        if let (Some(target), Some(source)) = (object.as_object_mut(), raw.as_object()) {
            target.extend(source.clone());
        }
        if let Some(diagnostics) = object.get("diagnostics")
            && !diagnostics.is_null()
            && crate::diagnostics::AttemptDiagnostics::from_value(diagnostics).is_err()
        {
            // An invalid optional observation does not erase the retained output row.
            object.as_object_mut().unwrap().remove("diagnostics");
            eprintln!("Warning: Serve: ignored invalid stored attempt diagnostics");
        }
        if let Some(failure) = object.get("rerun_failure")
            && !failure.is_null()
            && (super::types::RerunFailure::from_value(failure).is_err()
                || object["status"] != "done"
                || object["skipped"] == true
                || !object["output"].is_string())
        {
            // A damaged optional outcome must not hide valid retained output.
            object.as_object_mut().unwrap().remove("rerun_failure");
            eprintln!("Warning: Serve: ignored invalid stored rerun failure");
        }
        if let Ok(mut item) = serde_json::from_value::<Item>(object) {
            // Codes follow the core's current families, also for an item
            // saved before v1.26 or by the CLI.
            let warnings = std::mem::take(&mut item.warnings);
            item.set_warnings(warnings);
            // A history saved before URL names were redacted shows none of
            // their credentials either, and saves them no more.
            item.withhold_address();
            // Older history writers saved the actual enhanced name in both
            // fields. Adapt the public base name without renaming any file.
            // Native indexes disambiguate a literal source named notes.llm.
            if !bases.contains_key(&item.item_id)
                && let Some(stem) = item
                    .output_name
                    .as_deref()
                    .and_then(|name| name.strip_suffix(".llm.md"))
            {
                item.output_name = Some(format!("{stem}.md"));
            }
            if raw.get("llm_enhanced").is_none() {
                item.llm_enhanced = item.output.as_deref().is_some_and(|output| {
                    bases.get(&item.item_id).map_or_else(
                        || output.ends_with(".llm.md"),
                        |base| output == format!("{base}.llm.md"),
                    )
                });
            }
            if raw.get("retryable").is_none()
                && value["options"]["origin"] == "cli"
                && item.kind == "file"
            {
                item.retryable = false;
            }
            if item.finished_at.is_none() {
                item.finished_at = value["finished_at"].as_str().map(str::to_owned);
            }
            // Histories written before items named their models: the retained
            // result's own successful attempt names them. A base-only result
            // has no models, whatever its failed requests cost.
            if raw.get("models").is_none()
                && item.status == "done"
                && !item.skipped
                && item.llm_enhanced
                && item.rerun_failure.is_none()
                && let Some(diagnostics) = &item.diagnostics
                && diagnostics.last_attempt.status == crate::diagnostics::Status::Done
            {
                item.models = super::types::models(true, &diagnostics.last_attempt.usage);
            }
            if !item.llm_enhanced {
                item.models.clear();
            }
            if raw.get("source_size").is_none() && item.kind == "file" {
                item.source_size = safe_file(&folder.join("uploads"), &item.name)
                    .ok()
                    .and_then(|path| fs::metadata(path).ok())
                    .map(|metadata| metadata.len());
            }
            if interrupted && matches!(item.status.as_str(), "queued" | "running") {
                item.status = "error".into();
                item.error_code = Some("interrupted".into());
                item.error =
                    Some("conversion interrupted when the server stopped; retry this item".into());
                item.finished_at = Some(now());
            }
            items.push(item);
        }
    }
    if interrupted && items.len() != raw_items.len() {
        // Do not rewrite malformed history while silently dropping rows.
        return Ok(None);
    }
    let mut options = serde_json::to_value(JobOptions::default()).unwrap();
    if let (Some(target), Some(source)) = (options.as_object_mut(), value["options"].as_object()) {
        target.extend(source.clone());
    }
    let size = value["dir_size_bytes"].as_u64().unwrap_or_else(|| {
        files(&folder.join("out"))
            .unwrap_or_default()
            .iter()
            .filter_map(|(_, p)| fs::metadata(p).ok().map(|m| m.len()))
            .sum()
    });
    let mut data = JobData {
        id: id.to_owned(),
        created_at: value["created_at"].as_str().unwrap_or("").into(),
        finished_at: value["finished_at"].as_str().map(str::to_owned),
        status: "done".into(),
        persistence_error: None,
        options,
        items,
        size,
        bases,
        assets: serde_json::from_value(value["native_assets"].clone()).unwrap_or_default(),
        item_options: raw_items
            .iter()
            .filter_map(|item| {
                Some((
                    item["item_id"].as_str()?.to_owned(),
                    item.get("options")?
                        .as_object()
                        .map(|value| Value::Object(value.clone()))?,
                ))
            })
            .collect(),
        transactions: Vec::new(),
        label: value["label"]
            .as_str()
            .and_then(super::types::label)
            .flatten(),
        // An owner that is not a user-token id is no owner: the job is then
        // an admin's, which no user sees.
        owner: value["owner"]
            .as_str()
            .filter(|owner| super::access::valid_id(owner))
            .map(str::to_owned),
    };
    if interrupted {
        data.finished_at = Some(now());
        data.size = measure(folder)?;
        persist(folder, &data)?;
    }
    Ok(Some(data))
}

pub(super) fn measure(folder: &Path) -> std::io::Result<u64> {
    let mut size = 0u64;
    for name in ["out", "uploads", "snapshots"] {
        let path = folder.join(name);
        if !path.try_exists()? {
            continue;
        }
        for (_, file) in files(&path)? {
            size = size
                .checked_add(fs::metadata(file)?.len())
                .ok_or_else(|| std::io::Error::other("job size overflow"))?;
        }
    }
    Ok(size)
}
pub(super) fn finish(job: &Job) -> std::io::Result<()> {
    let calculated = if job.data.lock().unwrap().persistence_error.is_some() {
        Err(std::io::Error::other("job requires recovery"))
    } else {
        measure(&job.folder)
    };
    let mut data = job.data.lock().unwrap();
    data.finished_at = Some(now());
    let result = calculated.and_then(|size| {
        data.size = size;
        data.status = "done".into();
        persist(&job.folder, &data)
    });
    if let Err(error) = &result {
        eprintln!("Error: Serve: history persistence failed: {error}");
        data.status = "error".into();
        data.persistence_error = Some(
            "history could not be persisted; completed artifacts remain available until shutdown"
                .into(),
        );
    }
    if result.is_ok() {
        super::transaction::committed(&job.folder, &mut data);
    }
    let mut progress = data.progress();
    if let Some(error) = &data.persistence_error {
        progress["persistence_error"] = json!(error);
    }
    let _ = job.events.send(("job", progress));
    result
}

#[cfg(test)]
mod relpath_tests {
    use super::*;

    #[test]
    fn a_relpath_joins_its_segments_with_slashes_and_stays_inside_its_root() {
        let root = Path::new("jobs").join("j1").join("out");
        let image = root.join(".markitai").join("assets").join("图 (1).png");
        assert_eq!(
            relpath(&image, &root).as_deref(),
            Some(".markitai/assets/图 (1).png")
        );
        assert_eq!(relpath(&root.join("a.md"), &root).as_deref(), Some("a.md"));
        assert_eq!(relpath(&root, &root), None);
        assert_eq!(relpath(Path::new("elsewhere/a.md"), &root), None);
    }
}

#[cfg(test)]
mod upload_sync_tests {
    use super::*;

    #[test]
    fn staged_uploads_are_synced_as_one_batch_and_a_missing_one_is_reported() {
        let temporary = tempfile::tempdir().unwrap();
        let uploads = temporary.path().join("uploads");
        fs::create_dir(&uploads).unwrap();
        for name in ["a.txt", "b with space.md", "ü.html"] {
            fs::write(uploads.join(name), name).unwrap();
        }
        sync_uploads(&uploads, &["a.txt", "b with space.md", "ü.html"]).unwrap();
        // The bytes are untouched and the batch can run again on the same files.
        sync_uploads(&uploads, &["a.txt"]).unwrap();
        assert_eq!(
            fs::read(uploads.join("ü.html")).unwrap(),
            "ü.html".as_bytes()
        );
        sync_uploads(&uploads, &[]).unwrap();
        let error = sync_uploads(&uploads, &["gone.txt"]).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    #[test]
    fn lifetime_lock_refuses_a_second_server_and_releases_on_drop() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let first = service_lock(&root, ServiceScope::Cli).unwrap();
        assert!(service_lock(&root, ServiceScope::Cli).is_err());
        // Desktop scope coexists on the same MARKITAI_HOME while refusing a second Desktop.
        let desktop = service_lock(&root, ServiceScope::Desktop).unwrap();
        assert!(service_lock(&root, ServiceScope::Desktop).is_err());
        assert!(other_scope_locked(&root, ServiceScope::Cli));
        assert!(other_scope_locked(&root, ServiceScope::Desktop));
        drop(first);
        assert!(!other_scope_locked(&root, ServiceScope::Desktop));
        let _next = service_lock(&root, ServiceScope::Cli).unwrap();
        drop(desktop);
        assert!(!other_scope_locked(&root, ServiceScope::Cli));
        let _next_desktop = service_lock(&root, ServiceScope::Desktop).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn lifetime_lock_tightens_owned_legacy_root_but_rejects_shared_writes() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        let guard = service_lock(&root, ServiceScope::Cli).unwrap();
        assert_eq!(
            fs::metadata(&root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        drop(guard);
        fs::set_permissions(&root, fs::Permissions::from_mode(0o770)).unwrap();
        assert!(service_lock(&root, ServiceScope::Cli).is_err());
        assert_eq!(
            fs::metadata(&root).unwrap().permissions().mode() & 0o777,
            0o770
        );
    }

    #[test]
    fn interrupted_history_keeps_outputs_and_completed_items_and_can_reload() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let _owner = service_lock(&root, ServiceScope::Cli).unwrap();
        let folder = root.join("012345abcdef");
        create_private_dir(&folder.join("out")).unwrap();
        create_private_dir(&folder.join("uploads")).unwrap();
        fs::write(folder.join("out/kept.md"), "retained output").unwrap();
        fs::write(folder.join("uploads/pending.txt"), "retry input").unwrap();
        let mut kept = Item::new(1, "kept.txt".into(), "file", Some("kept.md".into()));
        kept.status = "done".into();
        kept.output = Some("kept.md".into());
        kept.cost_usd = Some(0.25);
        let mut active = Item::new(2, "pending.txt".into(), "file", None);
        active.status = "running".into();
        let queued = Item::new(3, "https://example.invalid/".into(), "url", None);
        let mut failed = Item::new(4, "failed.txt".into(), "file", None);
        failed.status = "error".into();
        failed.error_code = Some("unsupported".into());
        let data = JobData {
            id: "012345abcdef".into(),
            created_at: now(),
            finished_at: None,
            status: "running".into(),
            persistence_error: None,
            options: json!({"service_scope":"cli"}),
            items: vec![kept.clone(), active, queued, failed.clone()],
            size: 0,
            bases: HashMap::new(),
            assets: HashMap::new(),
            item_options: HashMap::new(),
            transactions: Vec::new(),
            label: None,
            owner: None,
        };
        persist(&folder, &data).unwrap();
        let known = Mutex::new(HashMap::new());
        rehydrate_for(&root, &known, ServiceScope::Cli).unwrap();
        {
            let registry = known.lock().unwrap();
            let restored = registry["012345abcdef"].data.lock().unwrap();
            assert_eq!(restored.status, "done");
            assert!(restored.finished_at.is_some());
            assert_eq!(restored.items[0].output, kept.output);
            assert_eq!(restored.items[0].cost_usd, Some(0.25));
            assert_eq!(restored.items[3].error_code, failed.error_code);
            for index in [1, 2] {
                assert_eq!(restored.items[index].status, "error");
                assert_eq!(
                    restored.items[index].error_code.as_deref(),
                    Some("interrupted")
                );
                assert!(restored.items[index].retryable);
            }
        }
        assert_eq!(
            fs::read_to_string(folder.join("out/kept.md")).unwrap(),
            "retained output"
        );
        assert_eq!(
            fs::read_to_string(folder.join("uploads/pending.txt")).unwrap(),
            "retry input"
        );
        let before = fs::read(folder.join("meta.json")).unwrap();
        rehydrate_for(&root, &Mutex::new(HashMap::new()), ServiceScope::Cli).unwrap();
        assert_eq!(fs::read(folder.join("meta.json")).unwrap(), before);
    }

    #[test]
    fn rehydrate_leaves_other_live_scopes_running_jobs_alone_and_recovers_dead_ones() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let cli_lock = service_lock(&root, ServiceScope::Cli).unwrap();
        let desktop_lock = service_lock(&root, ServiceScope::Desktop).unwrap();
        let write_running = |id: &str, scope: Option<&str>| {
            let folder = root.join(id);
            create_private_dir(&folder.join("out")).unwrap();
            let mut item = Item::new(1, "doc.txt".into(), "file", None);
            item.status = "running".into();
            let options = match scope {
                Some(scope) => json!({"service_scope": scope}),
                None => json!({}),
            };
            let data = JobData {
                id: id.into(),
                created_at: now(),
                finished_at: None,
                status: "running".into(),
                persistence_error: None,
                options,
                items: vec![item],
                size: 0,
                bases: HashMap::new(),
                assets: HashMap::new(),
                item_options: HashMap::new(),
                transactions: Vec::new(),
                label: None,
                owner: None,
            };
            persist(&folder, &data).unwrap();
            folder
        };
        let cli_job = write_running("aaaaaaaaaaaa", Some("cli"));
        let desktop_job = write_running("bbbbbbbbbbbb", Some("desktop"));
        let legacy_job = write_running("cccccccccccc", None);

        // Desktop rehydrate recovers ONLY its own scope while CLI is alive.
        let desktop_known = Mutex::new(HashMap::new());
        rehydrate_for(&root, &desktop_known, ServiceScope::Desktop).unwrap();
        {
            let registry = desktop_known.lock().unwrap();
            assert!(registry.contains_key("bbbbbbbbbbbb"));
            assert!(!registry.contains_key("aaaaaaaaaaaa"));
            assert!(!registry.contains_key("cccccccccccc"));
        }
        assert_eq!(
            read_meta(&cli_job).unwrap()["status"],
            "running",
            "CLI job must stay running while CLI lock is held"
        );
        assert_eq!(
            read_meta(&legacy_job).unwrap()["status"],
            "running",
            "legacy running job must stay untouched while CLI lock is held"
        );
        assert_eq!(read_meta(&desktop_job).unwrap()["status"], "done");

        // Once CLI exits (lock dropped), Desktop can safely recover legacy and orphaned CLI jobs.
        drop(cli_lock);
        rehydrate_for(&root, &desktop_known, ServiceScope::Desktop).unwrap();
        {
            let registry = desktop_known.lock().unwrap();
            assert!(registry.contains_key("aaaaaaaaaaaa"));
            assert!(registry.contains_key("cccccccccccc"));
        }
        assert_eq!(read_meta(&cli_job).unwrap()["status"], "done");
        assert_eq!(read_meta(&legacy_job).unwrap()["status"], "done");
        drop(desktop_lock);
    }

    #[test]
    fn a_damaged_job_folder_is_skipped_without_hiding_the_others() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let _owner = service_lock(&root, ServiceScope::Cli).unwrap();
        let saved = |id: &str| {
            let folder = root.join(id);
            create_private_dir(&folder.join("out")).unwrap();
            let mut item = Item::new(1, "kept.txt".into(), "file", Some("kept.md".into()));
            item.status = "done".into();
            let data = JobData {
                id: id.into(),
                created_at: now(),
                finished_at: Some(now()),
                status: "done".into(),
                persistence_error: None,
                options: json!({}),
                items: vec![item],
                size: 0,
                bases: HashMap::new(),
                assets: HashMap::new(),
                item_options: HashMap::new(),
                transactions: Vec::new(),
                label: None,
                owner: None,
            };
            persist(&folder, &data).unwrap();
            folder
        };
        saved("0123456789ab");
        // An interrupted retry left a journal that cannot be read.
        let damaged = saved("ba9876543210");
        create_private_dir(&damaged.join(".retry-stage")).unwrap();
        fs::write(damaged.join(".retry-stage/journal.json"), "{").unwrap();
        saved("cccccccccccc");
        let known = Mutex::new(HashMap::new());
        for _ in 0..2 {
            rehydrate_for(&root, &known, ServiceScope::Cli).unwrap();
            let registry = known.lock().unwrap();
            let mut ids: Vec<_> = registry.keys().cloned().collect();
            ids.sort();
            assert_eq!(ids, ["0123456789ab", "cccccccccccc"]);
        }
        // The damaged folder is left for inspection, not removed.
        assert_eq!(
            fs::read_to_string(damaged.join(".retry-stage/journal.json")).unwrap(),
            "{"
        );
        assert!(damaged.join("meta.json").exists());
    }

    #[test]
    fn cleanup_only_removes_expired_marked_private_stages() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let _owner = service_lock(&root, ServiceScope::Cli).unwrap();
        let cli_stage = root.join(".upload-cli");
        let desktop_stage = root.join(".upload-desktop");
        let legacy_tagged = root.join(".upload-legacy-v1");
        let unmarked = root.join(".upload-legacy");
        for stage in [&cli_stage, &desktop_stage, &legacy_tagged, &unmarked] {
            create_private_dir(stage).unwrap();
        }
        mark_upload(&cli_stage, ServiceScope::Cli).unwrap();
        mark_upload(&desktop_stage, ServiceScope::Desktop).unwrap();
        {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            platform::private_file(&mut options);
            let mut marker =
                platform::open_no_follow(&options, &legacy_tagged.join(UPLOAD_MARKER)).unwrap();
            marker.write_all(UPLOAD_OWNER_LEGACY).unwrap();
        }
        let now = std::time::SystemTime::now();
        let expired = now + std::time::Duration::from_secs(25 * 60 * 60);
        clean_uploads_at(&root, ServiceScope::Cli, || false, now).unwrap();
        assert!(cli_stage.exists());
        // With the other scope active, CLI removes only its own expired stage;
        // desktop-tagged and legacy untagged stages stay untouched.
        clean_uploads_at(&root, ServiceScope::Cli, || true, expired).unwrap();
        assert!(!cli_stage.exists());
        assert!(desktop_stage.exists());
        assert!(legacy_tagged.exists());
        assert!(unmarked.exists());
        // Once the other scope is not active, legacy untagged stage is cleaned,
        // while desktop-tagged stage still waits for desktop scope.
        clean_uploads_at(&root, ServiceScope::Cli, || false, expired).unwrap();
        assert!(!legacy_tagged.exists());
        assert!(desktop_stage.exists());
        assert!(unmarked.exists());
        // Desktop scope cleans its own expired stage.
        clean_uploads_at(&root, ServiceScope::Desktop, || true, expired).unwrap();
        assert!(!desktop_stage.exists());
        assert!(unmarked.exists());
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_keeps_a_marked_stage_containing_a_link_and_its_target() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        let _owner = service_lock(&root, ServiceScope::Cli).unwrap();
        let stage = root.join(".upload-linked");
        create_private_dir(&stage).unwrap();
        mark_upload(&stage, ServiceScope::Cli).unwrap();
        let outside = tmp.path().join("outside.txt");
        fs::write(&outside, "untouched").unwrap();
        std::os::unix::fs::symlink(&outside, stage.join("link")).unwrap();
        clean_uploads_at(
            &root,
            ServiceScope::Cli,
            || false,
            std::time::SystemTime::now() + std::time::Duration::from_secs(25 * 60 * 60),
        )
        .unwrap();
        assert!(stage.exists());
        assert_eq!(fs::read_to_string(outside).unwrap(), "untouched");
    }

    #[test]
    fn meta_json_loads_without_fetch_strategy_fields_and_roundtrips_them() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("jobs");
        create_private_dir(&root).unwrap();

        // 1. Legacy v2 meta.json without fetch_strategy or fetch_chain loads cleanly.
        let legacy_id = "111111111111";
        let legacy_dir = root.join(legacy_id);
        create_private_dir(&legacy_dir).unwrap();
        let legacy_meta = json!({
            "job_id": legacy_id,
            "created_at": "2026-10-01T00:00:00.000Z",
            "finished_at": "2026-10-01T00:00:02.000Z",
            "status": "done",
            "options": {"preset": "minimal"},
            "dir_size_bytes": 0,
            "version": FORMAT,
            "items": [{
                "item_id": "i1",
                "name": "https://example.test/legacy",
                "kind": "url",
                "status": "done",
                "error": null,
                "output": "legacy.md",
                "output_name": "legacy.md",
                "duration_ms": 120,
                "finished_at": "2026-10-01T00:00:02.000Z",
                "cost_usd": 0.0,
                "llm_enhanced": false,
                "operation": "convert",
                "skipped": false,
                "skip_reason": null,
                "retryable": true,
                "warnings": []
            }]
        });
        fs::write(
            legacy_dir.join("meta.json"),
            serde_json::to_vec_pretty(&legacy_meta).unwrap(),
        )
        .unwrap();

        // 2. Round-trip persist + load with fetch_strategy, fetch_chain, and fetch_attempts (and file item omission).
        let current_id = "222222222222";
        let current_dir = root.join(current_id);
        create_private_dir(&current_dir).unwrap();
        let mut url_item = Item::url(1, "https://example.test/post".into(), None);
        url_item.status = "done".into();
        url_item.output = Some("post.md".into());
        url_item.fetch_strategy = Some("builtin_browser".into());
        url_item.fetch_chain = vec![
            "static".into(),
            "playwright".into(),
            "builtin_browser".into(),
        ];
        url_item.fetch_attempts = vec![
            markitai_core::FetchAttempt::failed(
                "static",
                Some("HTTP 403: the site refused access".into()),
            ),
            markitai_core::FetchAttempt::failed_with_code(
                "playwright",
                "browser_unavailable",
                Some("No local browser available".into()),
            ),
            markitai_core::FetchAttempt::ok_with_code("builtin_browser", "partial_text"),
        ];
        let mut file_item = Item::new(2, "notes.txt".into(), "file", None);
        file_item.status = "done".into();
        file_item.output = Some("notes.md".into());
        let data = JobData {
            id: current_id.into(),
            created_at: "2026-10-01T00:00:00.000Z".into(),
            finished_at: Some("2026-10-01T00:00:02.000Z".into()),
            status: "done".into(),
            persistence_error: None,
            options: json!({}),
            items: vec![url_item, file_item],
            size: 0,
            bases: HashMap::new(),
            assets: HashMap::new(),
            item_options: HashMap::new(),
            transactions: Vec::new(),
            label: None,
            owner: None,
        };
        persist(&current_dir, &data).unwrap();
        let persisted: Value =
            serde_json::from_slice(&fs::read(current_dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(persisted["items"][0]["fetch_strategy"], "builtin_browser");
        assert_eq!(
            persisted["items"][0]["fetch_chain"],
            json!(["static", "playwright", "builtin_browser"])
        );
        assert_eq!(
            persisted["items"][0]["fetch_attempts"],
            json!([
                {
                    "strategy": "static",
                    "outcome": "failed",
                    "reason": "HTTP 403: the site refused access"
                },
                {
                    "strategy": "playwright",
                    "outcome": "failed",
                    "code": "browser_unavailable",
                    "reason": "No local browser available"
                },
                {
                    "strategy": "builtin_browser",
                    "outcome": "ok",
                    "code": "partial_text"
                }
            ])
        );
        assert!(persisted["items"][1].get("fetch_strategy").is_none());
        assert!(persisted["items"][1].get("fetch_chain").is_none());
        assert!(persisted["items"][1].get("fetch_attempts").is_none());

        // 3. Malformed optional fetch_strategy / fetch_chain / fetch_attempts in meta.json are dropped safely.
        let damaged_fields_id = "333333333333";
        let damaged_dir = root.join(damaged_fields_id);
        create_private_dir(&damaged_dir).unwrap();
        let mut malformed_meta = legacy_meta.clone();
        malformed_meta["job_id"] = json!(damaged_fields_id);
        malformed_meta["items"][0]["fetch_strategy"] = json!(123);
        malformed_meta["items"][0]["fetch_chain"] = json!(["static", 42, "", "playwright"]);
        malformed_meta["items"][0]["fetch_attempts"] = json!([
            "not-an-object",
            {"strategy": "", "outcome": "failed", "reason": "bad"},
            {"strategy": "static", "outcome": "unknown", "reason": "bad"},
            {"strategy": "static", "outcome": "failed", "code": "timeout", "reason": "HTTP 403: blocked"},
            {"strategy": "playwright", "outcome": "failed", "code": "BAD CODE!", "reason": "line1\nline2"},
            {"strategy": "builtin_browser", "outcome": "ok", "code": "partial_text", "reason": "should be stripped"}
        ]);
        fs::write(
            damaged_dir.join("meta.json"),
            serde_json::to_vec_pretty(&malformed_meta).unwrap(),
        )
        .unwrap();

        let known = Mutex::new(HashMap::new());
        rehydrate(&root, &known).unwrap();
        let registry = known.lock().unwrap();

        let legacy = registry[legacy_id].data.lock().unwrap();
        assert_eq!(legacy.items[0].fetch_strategy, None);
        assert!(legacy.items[0].fetch_chain.is_empty());
        assert!(legacy.items[0].fetch_attempts.is_empty());

        let current = registry[current_id].data.lock().unwrap();
        assert_eq!(
            current.items[0].fetch_strategy.as_deref(),
            Some("builtin_browser")
        );
        assert_eq!(
            current.items[0].fetch_chain,
            ["static", "playwright", "builtin_browser"]
        );
        assert_eq!(
            current.items[0].fetch_attempts,
            [
                markitai_core::FetchAttempt::failed(
                    "static",
                    Some("HTTP 403: the site refused access".into()),
                ),
                markitai_core::FetchAttempt::failed_with_code(
                    "playwright",
                    "browser_unavailable",
                    Some("No local browser available".into()),
                ),
                markitai_core::FetchAttempt::ok_with_code("builtin_browser", "partial_text"),
            ]
        );
        assert_eq!(current.items[1].fetch_strategy, None);
        assert!(current.items[1].fetch_chain.is_empty());
        assert!(current.items[1].fetch_attempts.is_empty());

        let sanitized = registry[damaged_fields_id].data.lock().unwrap();
        assert_eq!(sanitized.items[0].fetch_strategy, None);
        assert_eq!(sanitized.items[0].fetch_chain, ["static", "playwright"]);
        assert_eq!(
            sanitized.items[0].fetch_attempts,
            [
                markitai_core::FetchAttempt::failed_with_code(
                    "static",
                    "timeout",
                    Some("HTTP 403: blocked".into()),
                ),
                markitai_core::FetchAttempt::failed("playwright", None),
                markitai_core::FetchAttempt::ok_with_code("builtin_browser", "partial_text"),
            ]
        );
    }
}
