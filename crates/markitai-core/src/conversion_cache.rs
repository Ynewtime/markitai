//! Content-addressed local conversion cache (SQLite WAL).
//!
//! Stores deterministic local document extraction results (Markdown, metadata
//! without source paths, warnings, processed assets, and PDF screenshots)
//! keyed by a SHA-256 fingerprint of input bytes + effective local conversion
//! options + crate version. Strictly local to `$MARKITAI_HOME`, bounded with
//! LRU eviction, and bypassed automatically whenever `--no-cache`,
//! `--no-cache-for`, or `cache.enabled = false` is active.

use crate::cache_store::{self, capacity, directory};
use crate::{Asset, Document, Error, Result, config, llm_cache};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// Refresh extracted Markdown and pre-asset mail entries from older readers
// without changing the SQLite schema or the MKC1 envelope.
const SCHEMA_VERSION: &str = "local-convert-v3";
const ORIGINAL_ATTACHMENTS: &str = "_markitai_original_attachments";
const MAGIC: &[u8; 4] = b"MKC1";
const MAX_ENTRY_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const MAX_CACHEABLE_INPUT_BYTES: u64 = 64 * 1024 * 1024;
const TINY_TEXT_THRESHOLD: u64 = 64 * 1024;

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS conversion_cache (
    key TEXT PRIMARY KEY,
    payload BLOB NOT NULL,
    created_at INTEGER NOT NULL,
    accessed_at INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversion_cache_accessed ON conversion_cache(accessed_at);";

/// Cached result of local extraction (either before or after asset processing).
pub(crate) struct CachedConversion {
    pub(crate) doc: Document,
    pub(crate) original_attachments: HashSet<String>,
    pub(crate) screenshots: Vec<Asset>,
    pub(crate) pdf_has_reliable_text: bool,
    pub(crate) had_source: bool,
}

/// All inputs that determine the output of a local conversion stage.
pub(crate) struct KeyInputs<'a> {
    pub(crate) stage: &'a str,
    pub(crate) input_sha256: &'a [u8; 32],
    pub(crate) name_extension: &'a str,
    pub(crate) document_extension: &'a str,
    pub(crate) file_name: Option<&'a str>,
    pub(crate) has_output_dir: bool,
    pub(crate) has_asset_dest: bool,
    pub(crate) pdf_media_requested: bool,
    pub(crate) office_ocr_without_renderer: bool,
    pub(crate) cloudflare_wanted_unmet: bool,
    pub(crate) cfg: &'a Value,
}

pub(crate) fn enabled(cfg: &Value, source: &str) -> bool {
    cfg.pointer("/cache/enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true)
        && !llm_cache::bypasses(cfg, source)
}

/// Skip caching tiny plain-text/Markdown files where reading + converting takes
/// less time than a SQLite lookup, so small-file cold batches pay zero DB cost.
pub(crate) fn worth_caching(
    document_extension: &str,
    input_len: u64,
    pdf_media_requested: bool,
) -> bool {
    if input_len > MAX_CACHEABLE_INPUT_BYTES {
        return false;
    }
    if !pdf_media_requested
        && input_len < TINY_TEXT_THRESHOLD
        && matches!(document_extension, "txt" | "md" | "markdown")
    {
        return false;
    }
    true
}

fn db_path(cfg: &Value) -> PathBuf {
    directory(cfg).join("conversion_cache.db")
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .min(i64::MAX as u64) as i64
}

fn feed_bytes(digest: &mut Sha256, bytes: &[u8]) {
    digest.update((bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
}

fn feed_str(digest: &mut Sha256, s: &str) {
    feed_bytes(digest, s.as_bytes());
}

fn feed_json(digest: &mut Sha256, value: &Value) {
    let serialized = serde_json::to_vec(value).unwrap_or_default();
    feed_bytes(digest, &serialized);
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

pub(crate) fn sha256_file(path: &Path) -> Option<[u8; 32]> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finalize().into())
}

/// Build a privacy-safe, content-addressed cache key. No filesystem path is
/// ever persisted in the cache; `file_name` (when needed for screenshot naming)
/// is only hashed into the digest.
pub(crate) fn compute_key(inputs: &KeyInputs<'_>) -> String {
    let mut digest = Sha256::new();
    feed_str(&mut digest, SCHEMA_VERSION);
    feed_str(&mut digest, crate::VERSION);
    feed_str(&mut digest, inputs.stage);
    digest.update(inputs.input_sha256);
    feed_str(&mut digest, inputs.name_extension);
    feed_str(&mut digest, inputs.document_extension);
    feed_str(&mut digest, inputs.file_name.unwrap_or(""));
    digest.update([
        u8::from(inputs.has_output_dir),
        u8::from(inputs.has_asset_dest),
        u8::from(inputs.pdf_media_requested),
        u8::from(inputs.office_ocr_without_renderer),
        u8::from(inputs.cloudflare_wanted_unmet),
        u8::from(config::enabled(inputs.cfg, "/llm/pure")),
    ]);
    // Include effective local conversion settings (never credentials or paths).
    for pointer in [
        "/pdf",
        "/security/pdf_sanitize",
        "/image/compress",
        "/image/format",
        "/image/quality",
        "/image/max_width",
        "/image/max_height",
        "/image/filter",
        "/image/alt_enabled",
        "/image/desc_enabled",
        "/output/page_markers",
        "/output/text_only",
        "/output/profile",
    ] {
        feed_str(&mut digest, pointer);
        if let Some(value) = inputs.cfg.pointer(pointer) {
            feed_json(&mut digest, value);
        } else {
            feed_bytes(&mut digest, b"null");
        }
    }
    if inputs.pdf_media_requested {
        if let Some(value) = inputs.cfg.pointer("/screenshot") {
            feed_json(&mut digest, value);
        }
        // Renderer selection (CoreGraphics vs portable hayro) affects pixels.
        let renderer = std::env::var("MARKITAI_PDF_RENDERER").unwrap_or_default();
        feed_str(&mut digest, &renderer);
    }
    crate::hex(digest.finalize())
}

fn encode(
    doc: &Document,
    screenshots: &[Asset],
    pdf_has_reliable_text: bool,
    original_attachments: Option<&HashSet<String>>,
) -> Option<Vec<u8>> {
    let mut clean_meta = doc.metadata.clone();
    // Never persist input filesystem paths inside the shared local cache.
    let had_source = clean_meta.remove("source").is_some();
    // Only the parser knows which assets are downloads. Keep this private
    // field inside the cache, never in public Document metadata or Markdown.
    if clean_meta.contains_key(ORIGINAL_ATTACHMENTS) {
        return None;
    }
    if let Some(originals) = original_attachments.filter(|set| !set.is_empty()) {
        let mut names: Vec<_> = originals.iter().collect();
        names.sort_unstable();
        clean_meta.insert(
            ORIGINAL_ATTACHMENTS.into(),
            serde_json::to_value(names).ok()?,
        );
    }
    let meta_json = serde_json::to_vec(&clean_meta).ok()?;
    let warnings_json = serde_json::to_vec(&doc.warnings).ok()?;

    let mut total =
        4 + 2 + 4 + doc.markdown.len() + 4 + meta_json.len() + 4 + warnings_json.len() + 8;
    for asset in doc.assets.iter().chain(screenshots.iter()) {
        total = total
            .checked_add(8)?
            .checked_add(asset.name.len())?
            .checked_add(asset.bytes.len())?;
        if total > MAX_ENTRY_BYTES {
            return None;
        }
    }
    if total > MAX_ENTRY_BYTES {
        return None;
    }

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MAGIC);
    out.push(u8::from(pdf_has_reliable_text));
    out.push(u8::from(had_source));
    push_slice(&mut out, doc.markdown.as_bytes())?;
    push_slice(&mut out, &meta_json)?;
    push_slice(&mut out, &warnings_json)?;
    push_assets(&mut out, &doc.assets)?;
    push_assets(&mut out, screenshots)?;
    Some(out)
}

fn push_slice(out: &mut Vec<u8>, bytes: &[u8]) -> Option<()> {
    let len = u32::try_from(bytes.len()).ok()?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Some(())
}

fn push_assets(out: &mut Vec<u8>, assets: &[Asset]) -> Option<()> {
    let count = u32::try_from(assets.len()).ok()?;
    out.extend_from_slice(&count.to_le_bytes());
    for asset in assets {
        push_slice(out, asset.name.as_bytes())?;
        push_slice(out, &asset.bytes)?;
    }
    Some(())
}

fn take_slice<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    if buf.len() < 4 {
        return None;
    }
    let len = u32::from_le_bytes(buf[..4].try_into().ok()?) as usize;
    *buf = &buf[4..];
    if buf.len() < len {
        return None;
    }
    let slice = &buf[..len];
    *buf = &buf[len..];
    Some(slice)
}

fn take_assets(buf: &mut &[u8]) -> Option<Vec<Asset>> {
    if buf.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes(buf[..4].try_into().ok()?) as usize;
    *buf = &buf[4..];
    let mut assets = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let name = std::str::from_utf8(take_slice(buf)?).ok()?.to_owned();
        let bytes = take_slice(buf)?.to_vec();
        assets.push(Asset { name, bytes });
    }
    Some(assets)
}

fn decode(bytes: &[u8]) -> Option<CachedConversion> {
    if bytes.len() < 6 || &bytes[..4] != MAGIC {
        return None;
    }
    let pdf_has_reliable_text = bytes[4] != 0;
    let had_source = bytes[5] != 0;
    let mut rest = &bytes[6..];
    let markdown = std::str::from_utf8(take_slice(&mut rest)?).ok()?.to_owned();
    let mut metadata: Map<String, Value> = serde_json::from_slice(take_slice(&mut rest)?).ok()?;
    let original_attachments = match metadata.remove(ORIGINAL_ATTACHMENTS) {
        Some(names) => serde_json::from_value(names).ok()?,
        None => HashSet::new(),
    };
    let warnings: Vec<String> = serde_json::from_slice(take_slice(&mut rest)?).ok()?;
    let assets = take_assets(&mut rest)?;
    let screenshots = take_assets(&mut rest)?;
    if !rest.is_empty() {
        return None;
    }
    Some(CachedConversion {
        original_attachments,
        doc: Document {
            markdown,
            metadata,
            assets,
            warnings,
        },
        screenshots,
        pdf_has_reliable_text,
        had_source,
    })
}

const WAL_SIZE_LIMIT_BYTES: i64 = 4 * 1024 * 1024;
const WAL_CHECKPOINT_SINGLE_BYTES: usize = 256 * 1024;
const WAL_CHECKPOINT_ACCUMULATED_BYTES: usize = 1024 * 1024;

struct PooledConn {
    conn: Connection,
    uncheckpointed_bytes: usize,
}

/// Process-local pool of open SQLite WAL connections keyed by DB path so batch
/// conversions pay connection setup once per process instead of once per file.
static CONNECTIONS: OnceLock<Mutex<HashMap<PathBuf, PooledConn>>> = OnceLock::new();

fn connections() -> &'static Mutex<HashMap<PathBuf, PooledConn>> {
    CONNECTIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(windows)]
fn restrict_db_files(path: &Path) {
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.as_os_str().to_os_string();
        p.push(suffix);
        let candidate = PathBuf::from(p);
        if candidate.symlink_metadata().is_ok_and(|m| m.is_file()) {
            let _ = crate::platform::restrict_to_owner(&candidate);
        }
    }
}

fn open_connection(path: &Path, create: bool) -> Option<PooledConn> {
    let parent = path.parent()?;
    if create {
        crate::output::create_private_dir(parent).ok()?;
        cache_store::prepare(path).ok()?;
    } else if !path.is_file() {
        return None;
    } else {
        cache_store::private(path).ok()?;
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = cache_store::open(path, flags).ok()?;
    let _ = conn.busy_timeout(Duration::from_millis(2000));
    // A first lookup may see a newly created file before its tables exist.
    // Do not pool that miss: the writer must still initialize the schema.
    if !create {
        conn.prepare("SELECT key, payload, accessed_at FROM conversion_cache")
            .ok()?;
    }
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    let _ = conn.pragma_update(None, "synchronous", "NORMAL");
    let _ = conn.pragma_update(None, "journal_size_limit", WAL_SIZE_LIMIT_BYTES);
    if create {
        conn.execute_batch(SCHEMA).ok()?;
        #[cfg(windows)]
        restrict_db_files(path);
    }
    Some(PooledConn {
        conn,
        uncheckpointed_bytes: 0,
    })
}

fn with_conn<T>(
    path: &Path,
    create: bool,
    f: impl FnOnce(&mut PooledConn) -> Option<T>,
) -> Option<T> {
    let mut guard = connections().lock().ok()?;
    // If the file was removed externally (e.g., `cache clear`), drop the stale handle.
    if guard.contains_key(path) && !path.is_file() {
        guard.remove(path);
    }
    if !guard.contains_key(path) {
        let pooled = open_connection(path, create)?;
        guard.insert(path.to_owned(), pooled);
    }
    let pooled = guard.get_mut(path)?;
    f(pooled)
}

const ACCESS_TOUCH_INTERVAL_SECS: i64 = 3600;

/// Look up a cached local conversion. Returns `None` on miss or any I/O error.
pub(crate) fn get(cfg: &Value, key: &str) -> Option<CachedConversion> {
    let path = db_path(cfg);
    let blob: Vec<u8> = with_conn(&path, false, |pooled| {
        let conn = &mut pooled.conn;
        let row: Option<(Vec<u8>, i64)> = conn
            .query_row(
                "SELECT payload, accessed_at FROM conversion_cache
                 WHERE key = ?1 AND typeof(payload) = 'blob' AND length(payload) <= ?2",
                params![key, MAX_ENTRY_BYTES as i64],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .ok()?;
        let (blob, accessed_at) = row?;
        // Avoid turning every cache read into a SQLite WAL write/checkpoint;
        // only refresh LRU timestamp once per hour per key.
        let ts = now();
        if ts.saturating_sub(accessed_at) >= ACCESS_TOUCH_INTERVAL_SECS {
            let _ = conn.execute(
                "UPDATE conversion_cache SET accessed_at = ?1 WHERE key = ?2",
                params![ts, key],
            );
        }
        Some(blob)
    })?;
    decode(&blob)
}

/// Persist a local conversion result with bounded LRU eviction. Errors are
/// silently ignored so cache issues never fail a user conversion.
pub(crate) fn put(
    cfg: &Value,
    key: &str,
    doc: &Document,
    screenshots: &[Asset],
    pdf_has_reliable_text: bool,
    original_attachments: Option<&HashSet<String>>,
) {
    let max_bytes = capacity(cfg);
    if max_bytes <= 0 {
        return;
    }
    let Some(payload) = encode(
        doc,
        screenshots,
        pdf_has_reliable_text,
        original_attachments,
    ) else {
        return;
    };
    let size = payload.len() as i64;
    if size > max_bytes {
        return;
    }
    let path = db_path(cfg);
    let _ = with_conn(&path, true, |pooled| {
        let conn = &mut pooled.conn;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .ok()?;
        let ts = now();
        tx.execute(
            "INSERT OR REPLACE INTO conversion_cache (key, payload, created_at, accessed_at, size_bytes)
             VALUES (?1, ?2, ?3, ?3, ?4)",
            params![key, payload, ts, size],
        )
        .ok()?;
        let total: i64 = tx
            .query_row(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM conversion_cache",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        if total > max_bytes {
            let mut excess = total - max_bytes;
            let mut victims = Vec::new();
            {
                let mut stmt = tx
                    .prepare(
                        "SELECT key, size_bytes FROM conversion_cache
                         WHERE key != ?1
                         ORDER BY accessed_at ASC, rowid ASC",
                    )
                    .ok()?;
                let rows = stmt
                    .query_map(params![key], |row| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                    })
                    .ok()?;
                for row in rows.flatten() {
                    if excess <= 0 {
                        break;
                    }
                    excess -= row.1;
                    victims.push(row.0);
                }
            }
            for victim in victims {
                let _ = tx.execute(
                    "DELETE FROM conversion_cache WHERE key = ?1",
                    params![victim],
                );
            }
        }
        tx.commit().ok()?;
        // Static pooled connections do not drop at process exit, so truncate
        // the WAL after large writes (or 1 MiB accumulated) to prevent WAL
        // bloat from slowing subsequent CLI opens.
        pooled.uncheckpointed_bytes = pooled.uncheckpointed_bytes.saturating_add(payload.len());
        if payload.len() >= WAL_CHECKPOINT_SINGLE_BYTES
            || pooled.uncheckpointed_bytes >= WAL_CHECKPOINT_ACCUMULATED_BYTES
        {
            let _ = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
            pooled.uncheckpointed_bytes = 0;
        }
        #[cfg(windows)]
        restrict_db_files(&path);
        Some(())
    });
}

fn unavailable() -> Error {
    Error::Conversion("Persistent local conversion cache is unavailable".into())
}

/// Like the other stores, inspection and maintenance must never create a DB.
pub(crate) fn stats(cfg: &Value) -> Result<Value> {
    let path = db_path(cfg);
    let (count, bytes) = crate::store_retry::retrying("conversion cache", unavailable, || {
        let Some(conn) = cache_store::existing(&path, true)? else {
            return Ok((0, 0));
        };
        Ok(conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM conversion_cache",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?)
    })?;
    Ok(cache_store::summary(cfg, &path, count, bytes))
}

const DELETE_ALL: &str = "DELETE FROM conversion_cache";

/// Check writability before the CLI changes any of the other stores.
pub fn preflight_clear(cfg: &Value) -> Result<()> {
    let path = db_path(cfg);
    crate::store_retry::retrying("conversion cache", unavailable, || {
        let Some(mut conn) = cache_store::existing(&path, false)? else {
            return Ok(());
        };
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.prepare(DELETE_ALL)?;
        tx.rollback()?;
        Ok(())
    })
}

/// Delete in place so other processes and pooled connections see the change.
pub fn try_clear(cfg: &Value) -> Result<u64> {
    let path = db_path(cfg);
    crate::store_retry::retrying("conversion cache", unavailable, || {
        let Some(mut conn) = cache_store::existing(&path, false)? else {
            return Ok(0);
        };
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let removed = tx.execute(DELETE_ALL, [])?;
        tx.commit()?;
        let _ = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        Ok(removed as u64)
    })
}

/// Best-effort clearing for existing Rust callers. The CLI uses [`try_clear`].
pub fn clear(cfg: &Value) {
    let _ = try_clear(cfg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_cfg(dir: &Path) -> Value {
        let mut cfg = config::defaults();
        cfg["cache"]["global_dir"] = json!(dir.to_string_lossy());
        cfg
    }

    #[test]
    fn roundtrip_preserves_document_and_assets_without_leaking_source_path() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_cfg(dir.path());
        let sha = sha256_bytes(b"hello document bytes");
        let key = compute_key(&KeyInputs {
            stage: "post-assets",
            input_sha256: &sha,
            name_extension: "pdf",
            document_extension: "pdf",
            file_name: None,
            has_output_dir: true,
            has_asset_dest: true,
            pdf_media_requested: false,
            office_ocr_without_renderer: false,
            cloudflare_wanted_unmet: false,
            cfg: &cfg,
        });
        let mut meta = Map::new();
        meta.insert("format".into(), json!("PDF"));
        meta.insert("source".into(), json!("/private/secret/user/doc.pdf"));
        meta.insert("pages".into(), json!(3));
        let original = CachedConversion {
            original_attachments: HashSet::new(),
            doc: Document {
                markdown: "# Title\n\nBody with unicode: 你好\n".into(),
                metadata: meta,
                assets: vec![Asset {
                    name: "img_01.jpg".into(),
                    bytes: vec![0xff, 0xd8, 0xff, 0xd9],
                }],
                warnings: vec!["sample warning".into()],
            },
            screenshots: vec![Asset {
                name: "doc.pdf_page_0001.jpg".into(),
                bytes: vec![1, 2, 3, 4, 5],
            }],
            pdf_has_reliable_text: true,
            had_source: true,
        };
        put(
            &cfg,
            &key,
            &original.doc,
            &original.screenshots,
            original.pdf_has_reliable_text,
            None,
        );
        let restored = get(&cfg, &key).expect("cache hit");
        assert_eq!(restored.doc.markdown, original.doc.markdown);
        assert_eq!(restored.doc.warnings, original.doc.warnings);
        assert_eq!(restored.doc.assets.len(), 1);
        assert_eq!(restored.doc.assets[0].name, "img_01.jpg");
        assert_eq!(restored.doc.assets[0].bytes, vec![0xff, 0xd8, 0xff, 0xd9]);
        assert_eq!(restored.screenshots.len(), 1);
        assert_eq!(restored.screenshots[0].bytes, vec![1, 2, 3, 4, 5]);
        assert!(restored.had_source);
        // Source path MUST NOT be stored inside the cached metadata.
        assert!(!restored.doc.metadata.contains_key("source"));
        assert_eq!(restored.doc.metadata.get("format"), Some(&json!("PDF")));
        assert_eq!(restored.doc.metadata.get("pages"), Some(&json!(3)));
    }

    #[test]
    fn original_attachment_names_are_private_to_the_cache() {
        let doc = Document {
            assets: vec![
                Asset {
                    name: "msg-1-report.png".into(),
                    bytes: vec![1],
                },
                Asset {
                    name: "msg-2-preview.png".into(),
                    bytes: vec![2],
                },
            ],
            ..Default::default()
        };
        let originals = HashSet::from([doc.assets[0].name.clone()]);
        let bytes = encode(&doc, &[], true, Some(&originals)).unwrap();
        let cached = decode(&bytes).unwrap();
        assert_eq!(cached.original_attachments, originals);
        assert_eq!(cached.doc.metadata, doc.metadata);
        assert!(cached.doc.metadata.is_empty());
        let legacy = encode(&doc, &[], true, None).unwrap();
        assert!(decode(&legacy).unwrap().original_attachments.is_empty());
    }

    #[test]
    fn first_miss_on_an_empty_store_does_not_prevent_initialization() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_cfg(dir.path());
        std::fs::File::create(db_path(&cfg)).unwrap();
        assert!(get(&cfg, "new").is_none());
        put(&cfg, "new", &Document::default(), &[], true, None);
        assert!(get(&cfg, "new").is_some());
    }

    #[cfg(unix)]
    #[test]
    fn linked_store_is_never_read_written_or_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let real = test_cfg(&dir.path().join("real"));
        let linked = test_cfg(dir.path());
        put(&real, "keep", &Document::default(), &[], true, None);
        std::os::unix::fs::symlink(db_path(&real), db_path(&linked)).unwrap();

        assert!(get(&linked, "keep").is_none());
        put(&linked, "extra", &Document::default(), &[], true, None);
        assert!(stats(&linked).is_err());
        assert!(preflight_clear(&linked).is_err());
        assert!(try_clear(&linked).is_err());
        assert!(get(&real, "keep").is_some());
        assert!(get(&real, "extra").is_none());
        assert_eq!(stats(&real).unwrap()["count"], 1);
    }

    #[test]
    fn clearing_a_store_is_visible_to_pooled_readers_and_writers() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_cfg(dir.path());
        put(&cfg, "old", &Document::default(), &[], true, None);
        preflight_clear(&cfg).unwrap();
        assert!(get(&cfg, "old").is_some());
        assert_eq!(try_clear(&cfg).unwrap(), 1);
        assert!(get(&cfg, "old").is_none());
        assert_eq!(try_clear(&cfg).unwrap(), 0);
        put(&cfg, "new", &Document::default(), &[], true, None);
        assert!(get(&cfg, "new").is_some());
        assert_eq!(stats(&cfg).unwrap()["count"], 1);
    }

    #[test]
    fn bypasses_when_disabled_or_no_cache() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_cfg(dir.path());
        assert!(enabled(&cfg, "report.pdf"));
        cfg["cache"]["no_cache"] = json!(true);
        assert!(!enabled(&cfg, "report.pdf"));
        cfg["cache"]["no_cache"] = json!(false);
        cfg["cache"]["enabled"] = json!(false);
        assert!(!enabled(&cfg, "report.pdf"));
        cfg["cache"]["enabled"] = json!(true);
        cfg["cache"]["no_cache_patterns"] = json!(["*.pdf"]);
        assert!(!enabled(&cfg, "report.pdf"));
        assert!(enabled(&cfg, "report.docx"));
    }

    #[test]
    fn key_changes_on_option_or_content_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let cfg1 = test_cfg(dir.path());
        let mut cfg2 = cfg1.clone();
        cfg2["image"]["quality"] = json!(60);
        let sha1 = sha256_bytes(b"v1");
        let sha2 = sha256_bytes(b"v2");
        let base = |sha: &[u8; 32], cfg: &Value| {
            compute_key(&KeyInputs {
                stage: "post-assets",
                input_sha256: sha,
                name_extension: "docx",
                document_extension: "docx",
                file_name: None,
                has_output_dir: true,
                has_asset_dest: true,
                pdf_media_requested: false,
                office_ocr_without_renderer: false,
                cloudflare_wanted_unmet: false,
                cfg,
            })
        };
        let mut cfg3 = cfg1.clone();
        cfg3["security"]["pdf_sanitize"] = json!("remove");
        let mut cfg4 = cfg1.clone();
        cfg4["security"]["pdf_sanitize"] = json!("off");
        assert_ne!(base(&sha1, &cfg1), base(&sha2, &cfg1));
        assert_ne!(base(&sha1, &cfg1), base(&sha1, &cfg2));
        assert_ne!(base(&sha1, &cfg1), base(&sha1, &cfg3));
        assert_ne!(base(&sha1, &cfg3), base(&sha1, &cfg4));
    }

    #[test]
    fn large_write_truncates_wal_and_restricts_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("private-cache");
        let cfg = test_cfg(&nested);
        let doc = Document {
            markdown: "x".repeat(300 * 1024),
            metadata: Map::new(),
            assets: Vec::new(),
            warnings: Vec::new(),
        };
        put(&cfg, "big", &doc, &[], true, None);
        let db = db_path(&cfg);
        assert!(db.is_file());
        let mut wal_os = db.as_os_str().to_os_string();
        wal_os.push("-wal");
        let wal = PathBuf::from(wal_os);
        if wal.is_file() {
            assert_eq!(std::fs::metadata(&wal).unwrap().len(), 0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&nested).unwrap().permissions().mode() & 0o777;
            let db_mode = std::fs::metadata(&db).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(db_mode, 0o600);
        }
        clear(&cfg);
    }

    #[test]
    fn lru_eviction_respects_max_size_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_cfg(dir.path());
        cfg["cache"]["max_size_bytes"] = json!(1500);
        let make = |body: &str| Document {
            markdown: body.to_owned(),
            metadata: Map::new(),
            assets: Vec::new(),
            warnings: Vec::new(),
        };
        put(&cfg, "k1", &make(&"a".repeat(800)), &[], true, None);
        put(&cfg, "k2", &make(&"b".repeat(800)), &[], true, None);
        // Total ~1700 > 1500, so k1 (oldest) is evicted while k2 stays.
        assert!(get(&cfg, "k1").is_none());
        assert!(get(&cfg, "k2").is_some());
        clear(&cfg);
        assert!(get(&cfg, "k2").is_none());
    }

    #[test]
    fn clear_deletes_rows_in_place_without_unlinking_open_database() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_cfg(dir.path());
        let doc = Document {
            markdown: "hello".into(),
            metadata: Map::new(),
            assets: Vec::new(),
            warnings: Vec::new(),
        };
        put(&cfg, "k1", &doc, &[], true, None);
        let db = db_path(&cfg);
        // Simulate an independent open connection (e.g. another process or worker).
        let peer = Connection::open(&db).unwrap();
        #[cfg(unix)]
        let inode_before = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&db).unwrap().ino()
        };

        clear(&cfg);

        assert!(db.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(std::fs::metadata(&db).unwrap().ino(), inode_before);
        }
        let count: i64 = peer
            .query_row("SELECT COUNT(*) FROM conversion_cache", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 0);

        // Subsequent writes remain visible on the same database file to peer.
        put(&cfg, "k2", &doc, &[], true, None);
        let count_after: i64 = peer
            .query_row("SELECT COUNT(*) FROM conversion_cache", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count_after, 1);
    }
}
