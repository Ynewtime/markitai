//! v3 SQLite WAL ownership ledger and session-scoped cross-process leases.
//!
//! Replaces per-item `.markitai/ownership/records/<sha256>.json` files and
//! per-member `.markitai/ownership/names-v2/<member>` lock files with:
//! 1. A transactional SQLite WAL receipt ledger at
//!    `<parent>/.markitai/ownership/records/ledger.db` (created lazily only
//!    when an owned receipt is written; `user_version = 3`).
//! 2. A session-scoped cross-process lease table at
//!    `<parent>/.markitai/ownership/sessions/leases.db` paired with one OS
//!    `flock`ed session file per `(process, parent)` so `SIGKILL` releases all
//!    held leases automatically without leaving per-member files behind.
//!
//! All existing v1 (`members/` directory) and v2 (`records/<sha256>.json` +
//! `names-v2/`) artifacts remain readable without migration. A ledger with
//! `PRAGMA user_version > 3` (written by a newer Markitai) is refused with a
//! message naming the file and left completely unchanged (`docs/versioning.md`).

use super::{Error, Result, leases::validate_name};
use markitai_core::platform::{self, FileId, Status};
use markitai_core::rusqlite::{
    Connection, OpenFlags, OptionalExtension, TransactionBehavior, params,
};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) const LEDGER_VERSION: i32 = 3;
const RECEIPT_LIMIT: usize = 64 * 1024;
const WAL_CHECKPOINT_THRESHOLD: u64 = 512 * 1024;
const LEDGER_NAME: &str = "ledger.db";
const LEASES_DB_NAME: &str = "leases.db";
const SESSIONS_DIR: &str = "sessions";
const MAX_CACHED_RECEIPT_LEDGERS: usize = 16;

const RECEIPTS_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS receipts (
    locator TEXT PRIMARY KEY NOT NULL,
    receipt_json BLOB NOT NULL
) WITHOUT ROWID;";

const LEASES_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS active_leases (
    member_key TEXT PRIMARY KEY NOT NULL,
    session_id TEXT NOT NULL,
    exact_name TEXT NOT NULL
) WITHOUT ROWID;";

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

fn mismatch(message: impl Into<String>) -> Error {
    Error::Ownership(message.into())
}

fn sqlite_error(context: &str, error: markitai_core::rusqlite::Error) -> Error {
    use markitai_core::rusqlite::{Error as SqlError, ErrorCode};
    match error {
        SqlError::SqliteFailure(ffi, _)
            if matches!(
                ffi.code,
                ErrorCode::NotADatabase | ErrorCode::DatabaseCorrupt
            ) =>
        {
            mismatch(format!("{context} is malformed or corrupted"))
        }
        SqlError::SqliteFailure(ffi, _)
            if matches!(
                ffi.code,
                ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked
            ) =>
        {
            Error::Busy
        }
        other => Error::Io(io::Error::other(format!("{context}: {other}"))),
    }
}

/// Validate a SQLite database file (main `.db`, `-wal`, or `-shm`) before
/// opening or trusting it. Refuses symlinks, FIFOs, hard links, foreign
/// owners, cross-volume files, and non-private permissions.
fn check_db_file(path: &Path, dir_status: &Status) -> Result<Option<Status>> {
    let status = match platform::status(path) {
        Ok(status) => status,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = status.metadata();
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(mismatch("ownership ledger file is not a regular file"));
    }
    if status.id().volume != dir_status.id().volume
        || !status.same_owner(dir_status)
        || !status.owned_by_current_user()
        || !status.private()
        || status.links() != 1
    {
        return Err(mismatch(
            "ownership ledger file is not private on this filesystem",
        ));
    }
    Ok(Some(status))
}

fn sidecar_paths(db_path: &Path) -> [PathBuf; 2] {
    let mut wal = db_path.as_os_str().to_os_string();
    wal.push("-wal");
    let mut shm = db_path.as_os_str().to_os_string();
    shm.push("-shm");
    [PathBuf::from(wal), PathBuf::from(shm)]
}

fn check_db_trio(db_path: &Path, dir_status: &Status) -> Result<Option<Status>> {
    let main = check_db_file(db_path, dir_status)?;
    for sidecar in sidecar_paths(db_path) {
        check_db_file(&sidecar, dir_status)?;
    }
    Ok(main)
}

fn restrict_db_trio(db_path: &Path) -> Result<()> {
    for path in std::iter::once(db_path.to_path_buf()).chain(sidecar_paths(db_path)) {
        match platform::restrict_to_owner(&path) {
            Ok(()) => (),
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// Pre-create a private (`0o600` / owner-only ACL) empty regular file if absent.
/// Returns `true` if this call created it, `false` if it already existed.
fn ensure_private_db_file(db_path: &Path, dir_status: &Status) -> Result<bool> {
    if check_db_trio(db_path, dir_status)?.is_some() {
        return Ok(false);
    }
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    platform::private_file(&mut options);
    match platform::open_no_follow(&options, db_path) {
        Ok(_file) => {
            platform::restrict_to_owner(db_path)?;
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            check_db_trio(db_path, dir_status)?;
            Ok(false)
        }
        Err(error) => Err(error.into()),
    }
}

/// Read `PRAGMA user_version` BEFORE mutating the database so a ledger written
/// by a newer Markitai is refused and left byte-for-byte unchanged.
fn verify_user_version(conn: &Connection, db_path: &Path, allow_zero: bool) -> Result<i32> {
    let version: i32 = conn
        .query_row("PRAGMA user_version;", [], |row| row.get(0))
        .map_err(|error| sqlite_error("ownership ledger", error))?;
    if version > LEDGER_VERSION {
        return Err(invalid(format!(
            "Ownership ledger {} was written by a newer markitai (format v{version}, this markitai reads v{LEDGER_VERSION}) and is left unchanged; upgrade markitai to resume it, or write to another output directory",
            db_path.display()
        )));
    }
    if version == LEDGER_VERSION || (version == 0 && allow_zero) {
        return Ok(version);
    }
    Err(mismatch(format!(
        "ownership ledger {} has unsupported format version {version}",
        db_path.display()
    )))
}

fn configure_wal_connection(
    conn: &Connection,
    db_path: &Path,
    schema: &str,
    read_only: bool,
) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(5))
        .map_err(|error| sqlite_error("ownership ledger busy_timeout", error))?;
    let version = verify_user_version(conn, db_path, !read_only)?;
    if read_only {
        return Ok(());
    }
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA temp_store = MEMORY;
         PRAGMA wal_autocheckpoint = 128;",
    )
    .map_err(|error| sqlite_error("ownership ledger pragma", error))?;
    if version == 0 {
        let tx = conn
            .unchecked_transaction()
            .map_err(|error| sqlite_error("ownership ledger init", error))?;
        let recheck = verify_user_version(&tx, db_path, true)?;
        if recheck == 0 {
            tx.execute_batch(schema)
                .map_err(|error| sqlite_error("ownership ledger schema", error))?;
            tx.pragma_update(None, "user_version", LEDGER_VERSION)
                .map_err(|error| sqlite_error("ownership ledger version", error))?;
        }
        tx.commit()
            .map_err(|error| sqlite_error("ownership ledger init commit", error))?;
    }
    Ok(())
}

fn open_ledger_connection(
    db_path: &Path,
    dir_status: &Status,
    schema: &str,
    create: bool,
) -> Result<Option<(Connection, FileId, bool)>> {
    let created = if create {
        ensure_private_db_file(db_path, dir_status)?
    } else {
        if check_db_trio(db_path, dir_status)?.is_none() {
            return Ok(None);
        }
        false
    };
    let status = check_db_trio(db_path, dir_status)?
        .ok_or_else(|| mismatch("ownership ledger disappeared before opening"))?;
    let db_id = status.id();
    // Inspect existing files read-only first so a newer format (`user_version > 3`)
    // is refused without creating `-wal`/`-shm` or touching any bytes.
    if !created && status.metadata().len() > 0 {
        let probe_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let probe = Connection::open_with_flags(db_path, probe_flags)
            .map_err(|error| sqlite_error("ownership ledger", error))?;
        probe
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(|error| sqlite_error("ownership ledger", error))?;
        verify_user_version(&probe, db_path, create)?;
        if !create {
            return Ok(Some((probe, db_id, false)));
        }
        drop(probe);
    } else if !create {
        // An empty 0-byte existing file on read-only open is malformed.
        return Err(mismatch(format!(
            "ownership ledger {} is empty or malformed",
            db_path.display()
        )));
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(db_path, flags)
        .map_err(|error| sqlite_error("ownership ledger", error))?;
    configure_wal_connection(&conn, db_path, schema, false)?;
    restrict_db_trio(db_path)?;
    // Confirm the file at `db_path` was not replaced during open.
    let after = check_db_trio(db_path, dir_status)?
        .ok_or_else(|| mismatch("ownership ledger disappeared during opening"))?;
    if after.id() != db_id {
        return Err(mismatch("ownership ledger changed while opening"));
    }
    Ok(Some((conn, db_id, created)))
}

fn checkpoint_connection(conn: &Connection, db_path: &Path, force_truncate: bool) -> Result<()> {
    let [wal_path, _] = sidecar_paths(db_path);
    let wal_len = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
    if !force_truncate && wal_len < WAL_CHECKPOINT_THRESHOLD {
        return Ok(());
    }
    let mode = if force_truncate {
        "TRUNCATE"
    } else {
        "PASSIVE"
    };
    // Ignore SQLITE_BUSY if another reader/writer currently holds the WAL.
    let _ = conn.query_row(
        &format!("PRAGMA wal_checkpoint({mode});"),
        [],
        |_row| Ok(()),
    );
    let _ = restrict_db_trio(db_path);
    Ok(())
}

// ---------------------------------------------------------------------------
// Process-local LRU cache for receipt ledger connections (keyed by records dir FileId)
// ---------------------------------------------------------------------------

struct CachedReceiptLedger {
    records_dir: PathBuf,
    db_path: PathBuf,
    db_id: FileId,
    conn: Connection,
    writable: bool,
    wal_restricted: bool,
}

#[derive(Default)]
struct LegacyJsonCache {
    /// `(records_dir_id) -> (records_dir_ctime, has_any_json_files)`
    entries: HashMap<FileId, ((i64, i64), bool)>,
}

#[derive(Default)]
struct ReceiptLedgerPool {
    entries: HashMap<FileId, CachedReceiptLedger>,
    lru: VecDeque<FileId>,
    legacy_json: LegacyJsonCache,
}

impl ReceiptLedgerPool {
    fn touch(&mut self, id: FileId) {
        self.lru.retain(|existing| *existing != id);
        self.lru.push_back(id);
        while self.entries.len() > MAX_CACHED_RECEIPT_LEDGERS {
            let Some(evict) = self.lru.pop_front() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&evict) {
                if entry.writable {
                    let _ = checkpoint_connection(&entry.conn, &entry.db_path, true);
                }
                drop(entry);
            }
        }
    }

    fn get_or_open(
        &mut self,
        records_dir: &Path,
        dir_status: &Status,
        need_write: bool,
    ) -> Result<Option<(&mut CachedReceiptLedger, bool)>> {
        let dir_id = dir_status.id();
        let db_path = records_dir.join(LEDGER_NAME);
        let valid_cached = if let Some(cached) = self.entries.get(&dir_id) {
            cached.records_dir == records_dir
                && (!need_write || cached.writable)
                && check_db_trio(&db_path, dir_status)?
                    .is_some_and(|status| status.id() == cached.db_id)
        } else {
            false
        };
        if valid_cached {
            self.touch(dir_id);
            return Ok(self.entries.get_mut(&dir_id).map(|entry| (entry, false)));
        }
        // Evict stale or read-only cached connection before reopening.
        if let Some(old) = self.entries.remove(&dir_id) {
            if old.writable {
                let _ = checkpoint_connection(&old.conn, &old.db_path, true);
            }
            drop(old);
        }
        let Some((conn, db_id, created)) =
            open_ledger_connection(&db_path, dir_status, RECEIPTS_SCHEMA, need_write)?
        else {
            return Ok(None);
        };
        self.entries.insert(
            dir_id,
            CachedReceiptLedger {
                records_dir: records_dir.to_owned(),
                db_path,
                db_id,
                conn,
                writable: need_write,
                wal_restricted: true,
            },
        );
        self.touch(dir_id);
        Ok(self.entries.get_mut(&dir_id).map(|entry| (entry, created)))
    }
}

fn receipt_pool() -> &'static Mutex<ReceiptLedgerPool> {
    static POOL: OnceLock<Mutex<ReceiptLedgerPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(ReceiptLedgerPool::default()))
}

/// Fast check whether `records_dir` contains any v2 `*.json` receipt files.
/// Cached by `(records_dir FileId, ctime)` so pure-v3 directories pay zero
/// per-item `lstat(<locator>.json)` calls while immediately detecting any new
/// or externally dropped v2 `.json` receipt.
pub(super) fn has_legacy_json_receipts(records_dir: &Path, dir_status: &Status) -> Result<bool> {
    let dir_id = dir_status.id();
    let changed = dir_status.changed();
    if let Ok(pool) = receipt_pool().lock()
        && let Some(&(cached_changed, has_json)) = pool.legacy_json.entries.get(&dir_id)
        && cached_changed == changed
    {
        return Ok(has_json);
    }
    let mut has_json = false;
    for entry in fs::read_dir(records_dir)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.ends_with(".json"))
        {
            has_json = true;
            break;
        }
    }
    if let Ok(mut pool) = receipt_pool().lock() {
        if pool.legacy_json.entries.len() >= 256 {
            pool.legacy_json.entries.clear();
        }
        pool.legacy_json.entries.insert(dir_id, (changed, has_json));
    }
    Ok(has_json)
}

/// Read raw receipt JSON blobs for multiple locators in ONE SQLite read
/// transaction (`check_db_trio` once, one WAL read lock instead of N).
pub(super) fn read_receipts_batch(
    records_dir: &Path,
    dir_status: &Status,
    locators: &[&str],
) -> Result<Vec<Option<Vec<u8>>>> {
    if locators.is_empty() {
        return Ok(Vec::new());
    }
    let mut pool = receipt_pool()
        .lock()
        .map_err(|_| invalid("ownership receipt ledger pool poisoned"))?;
    let Some((cached, _)) = pool.get_or_open(records_dir, dir_status, false)? else {
        return Ok(vec![None; locators.len()]);
    };
    let tx = cached
        .conn
        .transaction_with_behavior(TransactionBehavior::Deferred)
        .map_err(|error| sqlite_error("ownership ledger read begin", error))?;
    let mut out = Vec::with_capacity(locators.len());
    {
        let mut stmt = tx
            .prepare("SELECT receipt_json FROM receipts WHERE locator = ?1")
            .map_err(|error| sqlite_error("ownership ledger query", error))?;
        for &locator in locators {
            let found: Option<Vec<u8>> = stmt
                .query_row(params![locator], |row| row.get(0))
                .optional()
                .map_err(|error| sqlite_error("ownership ledger read", error))?;
            if let Some(bytes) = &found
                && bytes.len() > RECEIPT_LIMIT
            {
                return Err(mismatch("publication receipt exceeds its size limit"));
            }
            out.push(found);
        }
    }
    let _ = tx.commit();
    Ok(out)
}

/// Read a raw receipt JSON blob from `<records_dir>/ledger.db` if present.
/// Never creates `ledger.db`. Refuses newer `user_version > 3` without modifying.
pub(super) fn read_receipt_bytes(
    records_dir: &Path,
    dir_status: &Status,
    locator: &str,
) -> Result<Option<Vec<u8>>> {
    let mut pool = receipt_pool()
        .lock()
        .map_err(|_| invalid("ownership receipt ledger pool poisoned"))?;
    let Some((cached, _)) = pool.get_or_open(records_dir, dir_status, false)? else {
        return Ok(None);
    };
    let mut stmt = cached
        .conn
        .prepare("SELECT receipt_json FROM receipts WHERE locator = ?1")
        .map_err(|error| sqlite_error("ownership ledger query", error))?;
    let found: Option<Vec<u8>> = stmt
        .query_row(params![locator], |row| row.get(0))
        .optional()
        .map_err(|error| sqlite_error("ownership ledger read", error))?;
    if let Some(bytes) = &found
        && bytes.len() > RECEIPT_LIMIT
    {
        return Err(mismatch("publication receipt exceeds its size limit"));
    }
    Ok(found)
}

/// Atomically write one or more receipts into `<records_dir>/ledger.db` in a
/// single `BEGIN IMMEDIATE` WAL transaction. Returns the list of SQLite files
/// (`.db-wal` and, when newly created, `.db`) that the caller must stage into
/// its `SyncGroup` ordering/durability fence before renaming output documents.
pub(super) fn write_receipts_batch(
    records_dir: &Path,
    dir_status: &Status,
    entries: &[(&str, &[u8])],
) -> Result<Vec<PathBuf>> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    for (_, bytes) in entries {
        if bytes.len() > RECEIPT_LIMIT {
            return Err(mismatch("publication receipt exceeds its size limit"));
        }
    }
    let mut pool = receipt_pool()
        .lock()
        .map_err(|_| invalid("ownership receipt ledger pool poisoned"))?;
    let (cached, created) = pool
        .get_or_open(records_dir, dir_status, true)?
        .ok_or_else(|| mismatch("ownership ledger could not be opened"))?;
    let tx = cached
        .conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|error| sqlite_error("ownership ledger begin", error))?;
    {
        let mut stmt = tx
            .prepare("INSERT OR REPLACE INTO receipts (locator, receipt_json) VALUES (?1, ?2)")
            .map_err(|error| sqlite_error("ownership ledger prepare", error))?;
        for &(locator, bytes) in entries {
            stmt.execute(params![locator, bytes])
                .map_err(|error| sqlite_error("ownership ledger write", error))?;
        }
    }
    tx.commit()
        .map_err(|error| sqlite_error("ownership ledger commit", error))?;

    let [wal_path, _] = sidecar_paths(&cached.db_path);
    if created || !cached.wal_restricted {
        restrict_db_trio(&cached.db_path)?;
        cached.wal_restricted = true;
    } else {
        // Ensure any newly recreated `-wal` / `-shm` (e.g. after checkpoint) stays 0600.
        for sidecar in sidecar_paths(&cached.db_path) {
            if let Ok(status) = platform::status(&sidecar)
                && !status.private()
            {
                match platform::restrict_to_owner(&sidecar) {
                    Ok(()) => (),
                    Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }

    let mut sync_paths = Vec::with_capacity(2);
    if wal_path.is_file() {
        sync_paths.push(wal_path);
    }
    if created || sync_paths.is_empty() {
        sync_paths.push(cached.db_path.clone());
    }
    // Keep WAL bounded during long batches.
    checkpoint_connection(&cached.conn, &cached.db_path, false)?;
    Ok(sync_paths)
}

/// Checkpoint and close all cached receipt ledgers (called at end of batch or
/// when cleaning up idle state) so `-wal` files are truncated cleanly to 0 B.
pub(crate) fn checkpoint_and_close_all() {
    if let Ok(mut pool) = receipt_pool().lock() {
        for (_, entry) in pool.entries.drain() {
            if entry.writable {
                let _ = checkpoint_connection(&entry.conn, &entry.db_path, true);
            }
            drop(entry);
        }
        pool.lru.clear();
        pool.legacy_json.entries.clear();
    }
}

/// Test helper: inspect the path of the v3 receipt ledger for a parent.
#[cfg(test)]
pub(crate) fn receipt_ledger_path(parent: &Path) -> PathBuf {
    parent.join(".markitai/ownership/records").join(LEDGER_NAME)
}

// ---------------------------------------------------------------------------
// v3 Session-Scoped Cross-Process Member Leases (zero per-member files!)
// ---------------------------------------------------------------------------

struct V3LeaseState {
    conn: Connection,
    held_in_process: HashMap<String, usize>,
    wal_restricted: bool,
}

/// Process-scoped v3 lease domain for one output parent directory.
/// Holds ONE `flock`ed session file (`sessions/<uuid>`), ONE shared `epoch-v2`
/// lock, and ONE SQLite WAL connection to `sessions/leases.db` — eliminating
/// all per-member probe/writer files in `names-v2/`.
pub(crate) struct V3Epoch {
    parent: PathBuf,
    parent_id: FileId,
    directories: Vec<(PathBuf, FileId, bool)>,
    members_gate_id: FileId,
    epoch_v2_id: FileId,
    epoch_v2_file: Option<File>,
    sessions_dir: PathBuf,
    sessions_id: FileId,
    session_id: String,
    session_path: PathBuf,
    session_file: Option<File>,
    session_file_id: FileId,
    leases_db_path: PathBuf,
    leases_db_id: FileId,
    case_insensitive: bool,
    unicode_normalizing: OnceLock<bool>,
    state: Mutex<V3LeaseState>,
}

impl std::fmt::Debug for V3Epoch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V3Epoch")
            .field("parent", &self.parent)
            .field("parent_id", &self.parent_id)
            .field("session_id", &self.session_id)
            .finish()
    }
}

fn check_private_dir(path: &Path, private: bool, volume: u64) -> Result<Status> {
    let status = platform::status(path)?;
    if !status.metadata().is_dir()
        || status.metadata().file_type().is_symlink()
        || (private && (!status.private() || !status.owned_by_current_user()))
        || status.id().volume != volume
    {
        return Err(invalid(
            "v3 metadata must be regular private directories on the output filesystem",
        ));
    }
    Ok(status)
}

fn check_empty_private_file(path: &Path, volume: u64) -> Result<Status> {
    let status = platform::status(path)?;
    if !status.metadata().is_file()
        || status.metadata().file_type().is_symlink()
        || !status.private()
        || !status.owned_by_current_user()
        || status.links() != 1
        || status.id().volume != volume
        || status.metadata().len() != 0
    {
        return Err(invalid(
            "v3 coordination entry must be an empty private single-link file on the output filesystem",
        ));
    }
    Ok(status)
}

fn create_private_dir(path: &Path) -> Result<()> {
    match platform::private_directory().create(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Probe whether `names-v2` currently has any active v2 probe files. If it
/// does, a v2 process (or v2 test fixture) is actively coordinating there, so
/// callers should use v2 leases to stay in the exact same lock domain.
pub(crate) fn has_active_v2_probes(parent: &Path) -> Result<bool> {
    let names_dir = parent.join(".markitai/ownership/names-v2");
    match fs::read_dir(&names_dir) {
        Ok(mut iter) => Ok(iter.next().is_some()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

impl V3Epoch {
    pub(crate) fn open(parent: &Path) -> Result<Arc<Self>> {
        let status = platform::status(parent)?;
        if !status.metadata().is_dir() || status.metadata().file_type().is_symlink() {
            return Err(invalid("v3 output parent is not a directory"));
        }
        let parent_id = status.id();
        let volume = parent_id.volume;
        let ownership = parent.join(".markitai/ownership");

        // Respect the v2 unknown-writers sentinel.
        match platform::status(&ownership.join("writers-v2")) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
            Ok(_) => return Err(invalid(super::v2::UNKNOWN_WRITERS)),
        }

        let sessions_dir = ownership.join(SESSIONS_DIR);
        create_private_dir(&sessions_dir)?;

        let mut directories = Vec::with_capacity(5);
        for (rel, private) in [
            (".markitai", false),
            (".markitai/ownership", true),
            (".markitai/ownership/names-v2", true),
            (".markitai/ownership/records", true),
            (".markitai/ownership/sessions", true),
        ] {
            let child = parent.join(rel);
            let child_status = check_private_dir(&child, private, volume)?;
            directories.push((child, child_status.id(), private));
        }
        let sessions_status = check_private_dir(&sessions_dir, true, volume)?;
        let sessions_id = sessions_status.id();

        let members_path = ownership.join("members");
        let members_gate_id = check_empty_private_file(&members_path, volume)?.id();
        let epoch_v2_path = ownership.join("epoch-v2");
        let (epoch_v2_file, epoch_v2_id) = super::v2::open_checked(&epoch_v2_path, volume, false)?;
        epoch_v2_file.lock_shared()?;

        // Probe case sensitivity with a single lstat of `MEMBERS` vs `members`
        // (zero files created!).
        let case_insensitive = platform::status(&ownership.join("MEMBERS"))
            .ok()
            .is_some_and(|s| s.id() == members_gate_id);

        // Create and exclusively lock ONE session file for this (process, parent).
        let session_id = uuid::Uuid::new_v4().to_string();
        let session_path = sessions_dir.join(&session_id);
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        platform::private_file(&mut opts);
        let session_file = platform::open_no_follow(&opts, &session_path)?;
        platform::restrict_to_owner(&session_path)?;
        let session_held = platform::file_status(&session_file)?;
        if session_held.id().volume != volume
            || !session_held.private()
            || session_held.links() != 1
        {
            return Err(invalid("v3 session lock file is invalid"));
        }
        let session_file_id = session_held.id();
        session_file.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => Error::Busy,
            TryLockError::Error(error) => Error::Io(error),
        })?;

        // Open/initialize `sessions/leases.db` (SQLite WAL).
        let leases_db_path = sessions_dir.join(LEASES_DB_NAME);
        let (conn, leases_db_id, _) =
            open_ledger_connection(&leases_db_path, &sessions_status, LEASES_SCHEMA, true)?
                .ok_or_else(|| invalid("v3 leases ledger could not be opened"))?;

        let epoch = Arc::new(Self {
            parent: parent.to_owned(),
            parent_id,
            directories,
            members_gate_id,
            epoch_v2_id,
            epoch_v2_file: Some(epoch_v2_file),
            sessions_dir,
            sessions_id,
            session_id,
            session_path,
            session_file: Some(session_file),
            session_file_id,
            leases_db_path,
            leases_db_id,
            case_insensitive,
            unicode_normalizing: OnceLock::new(),
            state: Mutex::new(V3LeaseState {
                conn,
                held_in_process: HashMap::new(),
                wal_restricted: true,
            }),
        });
        epoch.validate()?;
        Ok(epoch)
    }

    pub(crate) fn parent(&self) -> &Path {
        &self.parent
    }

    pub(crate) fn parent_id(&self) -> FileId {
        self.parent_id
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let ownership = self.parent.join(".markitai/ownership");
        match platform::status(&ownership.join("writers-v2")) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
            Ok(_) => return Err(invalid(super::v2::UNKNOWN_WRITERS)),
        }
        let parent_status = platform::status(&self.parent)?;
        if !parent_status.metadata().is_dir()
            || parent_status.metadata().file_type().is_symlink()
            || parent_status.id() != self.parent_id
        {
            return Err(invalid("v3 output parent changed"));
        }
        for (path, id, private) in &self.directories {
            let status = check_private_dir(path, *private, self.parent_id.volume)?;
            if status.id() != *id {
                return Err(invalid("v3 metadata directory changed"));
            }
        }
        if check_empty_private_file(&ownership.join("members"), self.parent_id.volume)?.id()
            != self.members_gate_id
            || check_empty_private_file(&ownership.join("epoch-v2"), self.parent_id.volume)?.id()
                != self.epoch_v2_id
        {
            return Err(invalid("v3 stable coordination file changed"));
        }
        if let Some(epoch_file) = &self.epoch_v2_file
            && platform::file_status(epoch_file)?.id() != self.epoch_v2_id
        {
            return Err(invalid("v3 held epoch changed"));
        }
        let session_named = check_empty_private_file(&self.session_path, self.parent_id.volume)?;
        if session_named.id() != self.session_file_id {
            return Err(invalid("v3 session lock file was replaced"));
        }
        if let Some(session_file) = &self.session_file
            && platform::file_status(session_file)?.id() != self.session_file_id
        {
            return Err(invalid("v3 held session lock changed"));
        }
        let sessions_status = check_private_dir(&self.sessions_dir, true, self.parent_id.volume)?;
        if sessions_status.id() != self.sessions_id {
            return Err(invalid("v3 sessions directory changed"));
        }
        let db_status = check_db_trio(&self.leases_db_path, &sessions_status)?
            .ok_or_else(|| invalid("v3 leases ledger disappeared"))?;
        if db_status.id() != self.leases_db_id {
            return Err(invalid("v3 leases ledger was replaced"));
        }
        Ok(())
    }

    fn is_unicode_normalizing(&self) -> bool {
        *self.unicode_normalizing.get_or_init(|| {
            // Probe once on first non-ASCII filename whether this filesystem
            // folds NFC (`café`) and NFD (`cafe\u{301}`) to the same inode.
            let nfc = self
                .sessions_dir
                .join(format!("probe-{}-caf\u{e9}", self.session_id));
            let nfd = self
                .sessions_dir
                .join(format!("probe-{}-cafe\u{301}", self.session_id));
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            platform::private_file(&mut opts);
            let Ok(_f) = platform::open_no_follow(&opts, &nfc) else {
                return false;
            };
            let nfc_id = platform::status(&nfc).ok().map(|s| s.id());
            let nfd_id = platform::status(&nfd).ok().map(|s| s.id());
            let _ = fs::remove_file(&nfc);
            nfc_id.is_some() && nfc_id == nfd_id
        })
    }

    /// Map a validated direct filename to its canonical alias key for this
    /// parent's filesystem (zero syscalls for ASCII names!).
    pub(crate) fn canonical_key(&self, name: &str) -> Result<String> {
        validate_name(name)?;
        if name.is_ascii() {
            return Ok(if self.case_insensitive {
                name.to_ascii_lowercase()
            } else {
                name.to_owned()
            });
        }
        let mut folded = if self.case_insensitive {
            caseless::default_case_fold_str(name)
        } else {
            name.to_owned()
        };
        if self.is_unicode_normalizing() {
            // Canonicalize NFC/NFD equivalence on normalizing filesystems (e.g. macOS APFS/HFS+).
            // Use `caseless::canonical_caseless_match_str` or NFD/NFC folding:
            // `caseless::default_case_fold_str` already decomposes/casefolds; for
            // case-sensitive normalizing filesystems, probe the exact OS canonical
            // filename only on non-ASCII inputs.
            folded = self.probe_non_ascii_canonical(&folded);
        }
        Ok(folded)
    }

    fn probe_non_ascii_canonical(&self, name: &str) -> String {
        // Normalize combining marks so `caf\u{e9}` and `cafe\u{301}` map to the
        // same key on normalizing filesystems while remaining case-accurate.
        if self.case_insensitive {
            // `caseless::default_case_fold_str` performs Unicode NFD + casefold + NFD.
            // Ensure combining sequences match by passing through NFC/NFD via
            // `caseless::compatibility_caseless_match_str`? No, compatibility folds
            // too much (e.g. ligatures); probe exact filesystem identity instead!
        }
        let probe_path = self
            .sessions_dir
            .join(format!("uprobe-{}-{name}", self.session_id));
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        platform::private_file(&mut opts);
        if platform::open_no_follow(&opts, &probe_path).is_ok() {
            let canonical = platform::canonicalize(&probe_path)
                .ok()
                .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
                .and_then(|fname| {
                    fname
                        .strip_prefix(&format!("uprobe-{}-", self.session_id))
                        .map(str::to_owned)
                });
            let _ = fs::remove_file(&probe_path);
            if let Some(canonical) = canonical {
                return if self.case_insensitive {
                    caseless::default_case_fold_str(&canonical)
                } else {
                    canonical
                };
            }
        }
        name.to_owned()
    }

    pub(crate) fn key_id(&self, canonical_key: &str) -> FileId {
        let mut hasher = Sha256::new();
        hasher.update(b"markitai-v3-key\0");
        hasher.update(self.parent_id.file.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(canonical_key.as_bytes());
        let digest = hasher.finalize();
        let mut id_bytes = [0_u8; 16];
        id_bytes.copy_from_slice(&digest[..16]);
        FileId {
            volume: self.parent_id.volume,
            file: u128::from_be_bytes(id_bytes),
        }
    }

    /// Compute deterministic reservation keys for `members` without taking any
    /// locks or creating any files.
    pub(crate) fn keys(&self, members: &[String]) -> Result<Vec<FileId>> {
        let mut ids = Vec::with_capacity(members.len());
        for member in members {
            let key = self.canonical_key(member)?;
            let id = self.key_id(&key);
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    pub(crate) fn family_keys(&self, families: &[Vec<String>]) -> Result<Vec<Vec<FileId>>> {
        families.iter().map(|members| self.keys(members)).collect()
    }

    /// Test whether `other_session_id` is still alive by probing its session
    /// lock file with a non-blocking exclusive `try_lock()`. If dead (`SIGKILL`),
    /// returns `Ok(false)` and removes the dead 0-byte session file.
    fn is_peer_session_alive(&self, other_session_id: &str) -> Result<bool> {
        if other_session_id.is_empty()
            || other_session_id.contains('/')
            || other_session_id.contains('\\')
            || other_session_id.contains('\0')
            || other_session_id == "."
            || other_session_id == ".."
        {
            return Ok(false);
        }
        let peer_path = self.sessions_dir.join(other_session_id);
        let status = match platform::status(&peer_path) {
            Ok(status) => status,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        if !status.metadata().is_file()
            || status.metadata().file_type().is_symlink()
            || status.id().volume != self.parent_id.volume
            || !status.private()
            || !status.owned_by_current_user()
            || status.links() != 1
            || status.metadata().len() != 0
        {
            // Unknown or tampered session object: refuse to delete it, treat as busy.
            return Err(invalid("v3 peer session lock file is invalid"));
        }
        let mut opts = OpenOptions::new();
        opts.read(true).write(true);
        let file = match platform::open_no_follow(&opts, &peer_path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        match file.try_lock() {
            Ok(()) => {
                // Lock acquired: the peer process died (`SIGKILL` / exited).
                let _ = file.unlock();
                drop(file);
                if platform::status(&peer_path)
                    .ok()
                    .is_some_and(|after| after.id() == status.id() && after.metadata().len() == 0)
                {
                    let _ = fs::remove_file(&peer_path);
                }
                Ok(false)
            }
            Err(TryLockError::WouldBlock) => Ok(true),
            Err(TryLockError::Error(error)) => Err(Error::Io(error)),
        }
    }

    pub(super) fn acquire(self: &Arc<Self>, members: &[String]) -> Result<V3Lease> {
        let mut entries: Vec<(String, String, FileId)> = Vec::with_capacity(members.len());
        for member in members {
            let key = self.canonical_key(member)?;
            let id = self.key_id(&key);
            if entries.iter().any(|(_, _, existing)| *existing == id) {
                continue;
            }
            entries.push((key, member.clone(), id));
        }
        entries.sort_by_key(|(_, _, id)| *id);

        let mut state = self
            .state
            .lock()
            .map_err(|_| invalid("v3 lease epoch mutex poisoned"))?;

        // Fast in-process conflict check (~50 ns, zero SQLite calls).
        for (key, _, _) in &entries {
            if state.held_in_process.contains_key(key) {
                return Err(Error::Busy);
            }
        }

        // Cross-process atomic conflict check + insert in WAL (`synchronous = NORMAL`, 0 fsyncs).
        let tx = state
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|error| sqlite_error("v3 lease begin", error))?;
        let mut dead_sessions: Vec<String> = Vec::new();
        {
            let mut select = tx
                .prepare("SELECT session_id FROM active_leases WHERE member_key = ?1")
                .map_err(|error| sqlite_error("v3 lease select", error))?;
            for (key, _, _) in &entries {
                let owner: Option<String> = select
                    .query_row(params![key], |row| row.get(0))
                    .optional()
                    .map_err(|error| sqlite_error("v3 lease lookup", error))?;
                if let Some(other_session) = owner {
                    if other_session == self.session_id {
                        return Err(Error::Busy);
                    }
                    if dead_sessions.contains(&other_session) {
                        continue;
                    }
                    if self.is_peer_session_alive(&other_session)? {
                        return Err(Error::Busy);
                    }
                    dead_sessions.push(other_session);
                }
            }
        }
        if !dead_sessions.is_empty() {
            let mut reap = tx
                .prepare("DELETE FROM active_leases WHERE session_id = ?1")
                .map_err(|error| sqlite_error("v3 lease reap", error))?;
            for dead in &dead_sessions {
                reap.execute(params![dead])
                    .map_err(|error| sqlite_error("v3 lease reap exec", error))?;
            }
        }
        {
            let mut insert = tx
                .prepare(
                    "INSERT INTO active_leases (member_key, session_id, exact_name) VALUES (?1, ?2, ?3)",
                )
                .map_err(|error| sqlite_error("v3 lease insert", error))?;
            for (key, exact, _) in &entries {
                insert
                    .execute(params![key, &self.session_id, exact])
                    .map_err(|error| sqlite_error("v3 lease insert exec", error))?;
            }
        }
        tx.commit()
            .map_err(|error| sqlite_error("v3 lease commit", error))?;

        if !state.wal_restricted {
            let _ = restrict_db_trio(&self.leases_db_path);
            state.wal_restricted = true;
        }
        let mut canonical_keys = Vec::with_capacity(entries.len());
        let mut keys = Vec::with_capacity(entries.len());
        for (key, _, id) in entries {
            state.held_in_process.insert(key.clone(), 1);
            canonical_keys.push(key);
            keys.push(id);
        }

        Ok(V3Lease {
            epoch: Arc::clone(self),
            keys,
            canonical_keys,
            released: AtomicBool::new(false),
        })
    }

    /// Acquire multiple independent member families in ONE SQLite WAL
    /// transaction (turns 64 admission transactions into 1!). Each entry in the
    /// returned Vec corresponds 1-to-1 with `families`; individual conflicts
    /// return `Err(Error::Busy)` without rolling back non-conflicting siblings.
    pub(super) fn acquire_batch(
        self: &Arc<Self>,
        families: &[Vec<String>],
    ) -> Result<Vec<Result<V3Lease>>> {
        if families.is_empty() {
            return Ok(Vec::new());
        }
        // Pre-canonicalize every family outside the DB transaction.
        let mut prepared: Vec<Result<Vec<(String, String, FileId)>>> =
            Vec::with_capacity(families.len());
        for members in families {
            let parsed = (|| -> Result<Vec<(String, String, FileId)>> {
                let mut entries: Vec<(String, String, FileId)> = Vec::with_capacity(members.len());
                for member in members {
                    let key = self.canonical_key(member)?;
                    let id = self.key_id(&key);
                    if entries.iter().any(|(_, _, existing)| *existing == id) {
                        continue;
                    }
                    entries.push((key, member.clone(), id));
                }
                entries.sort_by_key(|(_, _, id)| *id);
                Ok(entries)
            })();
            prepared.push(parsed);
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| invalid("v3 lease epoch mutex poisoned"))?;
        let V3LeaseState {
            conn,
            held_in_process,
            wal_restricted,
        } = &mut *state;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|error| sqlite_error("v3 batch lease begin", error))?;

        let mut dead_sessions: Vec<String> = Vec::new();
        let mut live_sessions: Vec<String> = Vec::new();
        let mut newly_held: Vec<String> = Vec::new();
        let mut outcomes: Vec<Result<V3Lease>> = Vec::with_capacity(families.len());

        {
            let mut select = tx
                .prepare("SELECT session_id FROM active_leases WHERE member_key = ?1")
                .map_err(|error| sqlite_error("v3 batch lease select", error))?;
            let mut insert = tx
                .prepare(
                    "INSERT INTO active_leases (member_key, session_id, exact_name) VALUES (?1, ?2, ?3)",
                )
                .map_err(|error| sqlite_error("v3 batch lease insert", error))?;
            let mut reap = tx
                .prepare("DELETE FROM active_leases WHERE session_id = ?1")
                .map_err(|error| sqlite_error("v3 batch lease reap", error))?;

            for item in prepared {
                let entries = match item {
                    Ok(entries) => entries,
                    Err(error) => {
                        outcomes.push(Err(error));
                        continue;
                    }
                };
                if entries.iter().any(|(key, _, _)| {
                    held_in_process.contains_key(key) || newly_held.contains(key)
                }) {
                    outcomes.push(Err(Error::Busy));
                    continue;
                }
                let mut conflict = false;
                let mut item_err = None;
                for (key, _, _) in &entries {
                    let owner: Option<String> =
                        match select.query_row(params![key], |row| row.get(0)).optional() {
                            Ok(owner) => owner,
                            Err(error) => {
                                item_err = Some(sqlite_error("v3 batch lease lookup", error));
                                break;
                            }
                        };
                    if let Some(other_session) = owner {
                        if other_session == self.session_id
                            || live_sessions.contains(&other_session)
                        {
                            conflict = true;
                            break;
                        }
                        if !dead_sessions.contains(&other_session) {
                            match self.is_peer_session_alive(&other_session) {
                                Ok(true) => {
                                    live_sessions.push(other_session);
                                    conflict = true;
                                    break;
                                }
                                Ok(false) => {
                                    if let Err(error) = reap.execute(params![&other_session]) {
                                        item_err =
                                            Some(sqlite_error("v3 batch lease reap exec", error));
                                        break;
                                    }
                                    dead_sessions.push(other_session);
                                }
                                Err(error) => {
                                    item_err = Some(error);
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(err) = item_err {
                    outcomes.push(Err(err));
                    continue;
                }
                if conflict {
                    outcomes.push(Err(Error::Busy));
                    continue;
                }
                let mut canonical_keys = Vec::with_capacity(entries.len());
                let mut keys = Vec::with_capacity(entries.len());
                let mut item_newly_held = Vec::with_capacity(entries.len());
                tx.execute_batch("SAVEPOINT v3_item_lease")
                    .map_err(|error| sqlite_error("v3 batch lease savepoint", error))?;
                for (key, exact, id) in entries {
                    if let Err(error) = insert.execute(params![&key, &self.session_id, &exact]) {
                        item_err = Some(sqlite_error("v3 batch lease insert exec", error));
                        break;
                    }
                    item_newly_held.push(key.clone());
                    canonical_keys.push(key);
                    keys.push(id);
                }
                if let Some(err) = item_err {
                    tx.execute_batch(
                        "ROLLBACK TO SAVEPOINT v3_item_lease; RELEASE SAVEPOINT v3_item_lease",
                    )
                    .map_err(|error| sqlite_error("v3 batch lease rollback savepoint", error))?;
                    outcomes.push(Err(err));
                    continue;
                }
                tx.execute_batch("RELEASE SAVEPOINT v3_item_lease")
                    .map_err(|error| sqlite_error("v3 batch lease release savepoint", error))?;
                newly_held.extend(item_newly_held);
                outcomes.push(Ok(V3Lease {
                    epoch: Arc::clone(self),
                    keys,
                    canonical_keys,
                    released: AtomicBool::new(false),
                }));
            }
        }
        tx.commit()
            .map_err(|error| sqlite_error("v3 batch lease commit", error))?;
        if !*wal_restricted {
            let _ = restrict_db_trio(&self.leases_db_path);
            *wal_restricted = true;
        }
        for key in newly_held {
            held_in_process.insert(key, 1);
        }
        Ok(outcomes)
    }

    pub(super) fn release_keys(&self, canonical_keys: &[String]) {
        if canonical_keys.is_empty() {
            return;
        }
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        for key in canonical_keys {
            state.held_in_process.remove(key);
        }
        if let Ok(tx) = state
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
        {
            if let Ok(mut stmt) =
                tx.prepare("DELETE FROM active_leases WHERE session_id = ?1 AND member_key = ?2")
            {
                for key in canonical_keys {
                    let _ = stmt.execute(params![&self.session_id, key]);
                }
            }
            let _ = tx.commit();
        }
    }
}

impl Drop for V3Epoch {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            state.held_in_process.clear();
            let _ = state.conn.execute(
                "DELETE FROM active_leases WHERE session_id = ?1",
                params![&self.session_id],
            );
            let _ = checkpoint_connection(&state.conn, &self.leases_db_path, true);
        }
        if let Some(session_file) = self.session_file.take() {
            let _ = session_file.unlock();
            drop(session_file);
        }
        // Only remove our own verified empty session file (never an externally replaced object).
        if let Ok(status) = platform::status(&self.session_path)
            && status.id() == self.session_file_id
            && status.metadata().len() == 0
            && status.links() == 1
        {
            let _ = fs::remove_file(&self.session_path);
        }
        if let Some(epoch_file) = self.epoch_v2_file.take() {
            let _ = epoch_file.unlock();
            drop(epoch_file);
        }
    }
}

pub(super) struct V3Lease {
    epoch: Arc<V3Epoch>,
    keys: Vec<FileId>,
    canonical_keys: Vec<String>,
    released: AtomicBool,
}

impl V3Lease {
    pub(super) fn keys(&self) -> Vec<FileId> {
        self.keys.clone()
    }

    pub(super) fn epoch(&self) -> Arc<V3Epoch> {
        Arc::clone(&self.epoch)
    }

    pub(super) fn validate(&self) -> Result<()> {
        self.epoch.validate()
    }

    /// Mark this lease as released by a batched transaction so its `Drop` is a
    /// zero-syscall no-op. Returns the keys to include in the batch `DELETE`.
    pub(super) fn take_for_batch_release(&self) -> Option<(&Arc<V3Epoch>, &[String])> {
        if !self.released.swap(true, Ordering::AcqRel) {
            Some((&self.epoch, &self.canonical_keys))
        } else {
            None
        }
    }
}

impl Drop for V3Lease {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.epoch.release_keys(&self.canonical_keys);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output_claims::{Claim, MemberLeases, NamespaceBatch, Owner, Policy};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn newer_ledger_user_version_is_refused_naming_file_and_left_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let parent = platform::canonicalize(dir.path()).unwrap();
        let mut batch = NamespaceBatch::new();
        batch.prepare(&parent, false).unwrap();
        batch.commit().unwrap().validate(&parent, false).unwrap();
        let records_dir = parent.join(".markitai/ownership/records");
        let db_path = records_dir.join(LEDGER_NAME);
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE receipts (locator TEXT PRIMARY KEY, receipt_json BLOB NOT NULL);
                 PRAGMA user_version = 4;",
            )
            .unwrap();
        }
        platform::restrict_to_owner(&db_path).unwrap();
        let before_bytes = fs::read(&db_path).unwrap();
        let dir_status = platform::followed_status(&records_dir).unwrap();

        let read_err = read_receipt_bytes(&records_dir, &dir_status, "abc")
            .unwrap_err()
            .to_string();
        assert!(
            read_err.contains("ledger.db") && read_err.contains("format v4"),
            "unexpected read error: {read_err}"
        );
        let write_err = write_receipts_batch(&records_dir, &dir_status, &[("abc", b"{}")])
            .unwrap_err()
            .to_string();
        assert!(
            write_err.contains("ledger.db") && write_err.contains("format v4"),
            "unexpected write error: {write_err}"
        );
        assert_eq!(fs::read(&db_path).unwrap(), before_bytes);
        for sidecar in sidecar_paths(&db_path) {
            assert!(
                !sidecar.exists(),
                "refused newer ledger must not create sidecar {sidecar:?}"
            );
        }
    }

    #[test]
    fn v3_batch_commit_uses_zero_names_v2_or_json_files_and_truncates_wal() {
        use crate::output_claims::{PublicationGroup, RenderedMember};
        let dir = tempfile::tempdir().unwrap();
        let parent = platform::canonicalize(dir.path()).unwrap();
        let mut batch = NamespaceBatch::new();
        batch.prepare(&parent, false).unwrap();
        batch.commit().unwrap().validate(&parent, false).unwrap();

        let epoch = V3Epoch::open(&parent).unwrap();
        let mut group = PublicationGroup::new();
        let mut claims = Vec::new();
        for idx in 0..32 {
            let stem = format!("doc_{idx:03}");
            let leases = MemberLeases::acquire_with_epoch(
                &parent,
                &[format!("{stem}.md"), format!("{stem}.llm.md")],
                false,
                Some(crate::output_claims::CoordinationEpoch::V3(Arc::clone(
                    &epoch,
                ))),
            )
            .unwrap();
            let owner = Owner {
                generation: uuid::Uuid::new_v4().to_string(),
                mode: "directory".into(),
                input: parent.join("in"),
                output: parent.clone(),
                kind: "file".into(),
                key: format!("{stem}.txt"),
            };
            let claim =
                Arc::new(Claim::new(leases, Some(owner), Policy::NoClobber, false).unwrap());
            let doc = crate::output_claims::PreparedDocument::prepare(
                Arc::clone(&claim),
                vec![RenderedMember {
                    path: parent.join(format!("{stem}.md")),
                    bytes: format!("content {idx}").into_bytes(),
                }],
            )
            .unwrap();
            group.push(doc).unwrap();
            claims.push(claim);
        }
        group.commit().unwrap();

        // Zero ephemeral probe files in `names-v2/` and zero per-item `.json` receipts!
        assert_eq!(
            fs::read_dir(parent.join(".markitai/ownership/names-v2"))
                .unwrap()
                .count(),
            0
        );
        let json_count = fs::read_dir(parent.join(".markitai/ownership/records"))
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .count();
        assert_eq!(json_count, 0);

        let db_path = receipt_ledger_path(&parent);
        assert!(db_path.is_file());
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        drop(claims);
        drop(epoch);
        checkpoint_and_close_all();

        // Bounded WAL is truncated to 0 B (or removed) when idle.
        let [wal_path, _] = sidecar_paths(&db_path);
        let wal_len = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
        assert_eq!(wal_len, 0, "WAL should be truncated to 0 bytes when idle");
    }

    #[test]
    fn v3_replaced_session_file_invalidates_held_lease() {
        let dir = tempfile::tempdir().unwrap();
        let parent = platform::canonicalize(dir.path()).unwrap();
        let mut batch = NamespaceBatch::new();
        batch.prepare(&parent, false).unwrap();
        batch.commit().unwrap().validate(&parent, false).unwrap();

        let epoch = V3Epoch::open(&parent).unwrap();
        let lease = epoch.acquire(&["x.md".into()]).unwrap();
        lease.validate().unwrap();
        // Replace the session lock file externally.
        let session = epoch.session_path.clone();
        fs::rename(&session, parent.join("moved-session")).unwrap();
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        platform::private_file(&mut opts).open(&session).unwrap();
        assert!(lease.validate().is_err());
        drop(lease);
        drop(epoch);
    }

    #[test]
    fn v3_same_filename_in_different_subdirectories_commits_in_one_group() {
        use crate::output_claims::{PublicationGroup, RenderedMember};
        let dir = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(dir.path()).unwrap();
        let parent_a = root.join("a");
        let parent_b = root.join("b");
        fs::create_dir_all(&parent_a).unwrap();
        fs::create_dir_all(&parent_b).unwrap();

        let mut batch = NamespaceBatch::new();
        batch.prepare(&parent_a, false).unwrap();
        batch.prepare(&parent_b, false).unwrap();
        let ready = batch.commit().unwrap();
        ready.validate(&parent_a, false).unwrap();
        ready.validate(&parent_b, false).unwrap();

        let epoch_a = V3Epoch::open(&parent_a).unwrap();
        let epoch_b = V3Epoch::open(&parent_b).unwrap();
        assert_ne!(
            epoch_a.key_id("same.md"),
            epoch_b.key_id("same.md"),
            "identical filenames in distinct subdirectories must have distinct FileIds"
        );

        let mut group = PublicationGroup::new();
        let mut claims = Vec::new();
        for (label, parent, epoch) in [("a", &parent_a, &epoch_a), ("b", &parent_b, &epoch_b)] {
            let leases = MemberLeases::acquire_with_epoch(
                parent,
                &["same.md".into()],
                false,
                Some(crate::output_claims::CoordinationEpoch::V3(Arc::clone(
                    epoch,
                ))),
            )
            .unwrap();
            let owner = Owner {
                generation: uuid::Uuid::new_v4().to_string(),
                mode: "directory".into(),
                input: root.join("in"),
                output: root.clone(),
                kind: "file".into(),
                key: format!("{label}/same.txt"),
            };
            let claim =
                Arc::new(Claim::new(leases, Some(owner), Policy::NoClobber, false).unwrap());
            let doc = crate::output_claims::PreparedDocument::prepare(
                Arc::clone(&claim),
                vec![RenderedMember {
                    path: parent.join("same.md"),
                    bytes: format!("content-{label}").into_bytes(),
                }],
            )
            .unwrap();
            group.push(doc).unwrap();
            claims.push(claim);
        }
        group.commit().unwrap();

        assert_eq!(
            fs::read_to_string(parent_a.join("same.md")).unwrap(),
            "content-a"
        );
        assert_eq!(
            fs::read_to_string(parent_b.join("same.md")).unwrap(),
            "content-b"
        );
        drop(claims);
        drop(epoch_a);
        drop(epoch_b);
        checkpoint_and_close_all();
    }
}
