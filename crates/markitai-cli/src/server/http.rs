use super::{
    State,
    jobs::{self, Job, JobData},
    security::{Principal, TokenGeneration, Trusted},
    store,
    types::{
        ApiError, ApiResult, Item, JobOptions, MAX_ITEMS, MAX_LABEL, MAX_UPLOAD, instant, now,
    },
};
use axum::{
    Json,
    extract::{
        FromRequest, Multipart, Path, Query, Request, State as ExtractState,
        rejection::QueryRejection,
    },
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use markitai_core::output::create_private_dir;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};
use tokio::{io::AsyncWriteExt, sync::watch};

/// Per-chunk idle timeout for upload/retry body reads so a stalled TCP client
/// cannot hold an `Admission` guard or block graceful shutdown forever.
const UPLOAD_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum total multipart fields accepted on `POST /api/jobs`.
const MAX_MULTIPART_FIELDS: usize = MAX_ITEMS + 32;

pub(super) async fn read_body_bounded(
    body: axum::body::Body,
    limit: usize,
    shutdown: &mut watch::Receiver<bool>,
    too_large_code: &'static str,
    too_large_detail: &'static str,
) -> ApiResult<axum::body::Bytes> {
    read_body_with_timeout(
        body,
        limit,
        shutdown,
        UPLOAD_IDLE_TIMEOUT,
        too_large_code,
        too_large_detail,
    )
    .await
}

async fn read_body_with_timeout(
    body: axum::body::Body,
    limit: usize,
    shutdown: &mut watch::Receiver<bool>,
    idle: Duration,
    too_large_code: &'static str,
    too_large_detail: &'static str,
) -> ApiResult<axum::body::Bytes> {
    if *shutdown.borrow() {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    tokio::select! {
        biased;
        _ = shutdown.wait_for(|closing| *closing) => {
            Err(ApiError::new(503, "shutting_down", "server is shutting down"))
        }
        result = tokio::time::timeout(idle, axum::body::to_bytes(body, limit)) => {
            match result {
                Ok(Ok(bytes)) => Ok(bytes),
                Ok(Err(_)) => Err(ApiError::new(413, too_large_code, too_large_detail)),
                Err(_) => Err(ApiError::new(
                    408,
                    "invalid_multipart",
                    "request timed out while waiting for body data",
                )),
            }
        }
    }
}

async fn next_field_bounded<'a>(
    multipart: &'a mut Multipart,
    shutdown: &mut watch::Receiver<bool>,
    idle: Duration,
) -> ApiResult<Option<axum::extract::multipart::Field<'a>>> {
    if *shutdown.borrow() {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    tokio::select! {
        biased;
        _ = shutdown.wait_for(|closing| *closing) => {
            Err(ApiError::new(503, "shutting_down", "server is shutting down"))
        }
        result = tokio::time::timeout(idle, multipart.next_field()) => {
            match result {
                Ok(Ok(field)) => Ok(field),
                Ok(Err(e)) => Err(ApiError::multipart(e.status())),
                Err(_) => Err(ApiError::new(
                    408,
                    "invalid_multipart",
                    "upload timed out while waiting for multipart data",
                )),
            }
        }
    }
}

async fn next_chunk_bounded(
    field: &mut axum::extract::multipart::Field<'_>,
    shutdown: &mut watch::Receiver<bool>,
    idle: Duration,
) -> ApiResult<Option<axum::body::Bytes>> {
    if *shutdown.borrow() {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    tokio::select! {
        biased;
        _ = shutdown.wait_for(|closing| *closing) => {
            Err(ApiError::new(503, "shutting_down", "server is shutting down"))
        }
        result = tokio::time::timeout(idle, field.chunk()) => {
            match result {
                Ok(Ok(chunk)) => Ok(chunk),
                Ok(Err(e)) => Err(ApiError::multipart(e.status())),
                Err(_) => Err(ApiError::new(
                    408,
                    "invalid_multipart",
                    "upload timed out while waiting for multipart data",
                )),
            }
        }
    }
}

pub(super) async fn missing(
    method: axum::http::Method,
    uri: axum::http::Uri,
    headers: axum::http::HeaderMap,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    super::web::missing_page(&method, uri.path(), &headers)
        .unwrap_or_else(|| ApiError::new(404, "route_not_found", "route not found").into_response())
}
pub(super) async fn method_not_allowed() -> ApiError {
    ApiError::new(405, "method_not_allowed", "method not allowed")
}
pub(super) async fn capabilities(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
) -> Json<Value> {
    let trusted = request.extensions().get::<Trusted>().is_some_and(|v| v.0);
    let auth_required = state.auth_required();
    // Anonymous callers may not use the settings, so they are users here.
    let access = match request.extensions().get::<Principal>() {
        Some(Principal::Admin) => json!({"role":"admin","auth_required":auth_required}),
        Some(Principal::User { label, .. }) => {
            json!({"role":"user","label":label,"auth_required":auth_required})
        }
        _ => json!({"role":"user","auth_required":auth_required}),
    };
    let cfg = state.settings.snapshot();
    // A user's are the pool its conversions route to.
    let llm = match request
        .extensions()
        .get::<Principal>()
        .and_then(Principal::user)
    {
        Some(user) => super::settings::user_capabilities(&state.conversion_config(Some(user))),
        None => json!(super::settings::llm_capabilities(&cfg)),
    };
    // Do not even resolve credentials for a caller that may not use them:
    // Cloudflare bills the server's account, so only the admin may.
    let admin = request.extensions().get::<Principal>() == Some(&Principal::Admin);
    let cloudflare = if trusted && admin {
        markitai_core::cloudflare_capabilities(&cfg)
    } else {
        json!({"configured":false,"available":false,"reason":"client_not_trusted",
            "browser_rendering":false,"file_conversion":false,"file_extensions":[]})
    };
    let presets = markitai_core::config::BUILTIN_PRESETS;
    let options: serde_json::Map<_, _> = presets
        .iter()
        .filter_map(|name| Some((name.to_string(), markitai_core::config::preset(&cfg, name)?)))
        .collect();
    let update = super::update::capability(&state, admin);
    // A release's own version; a debug build posing as a release (the update
    // tests) reports the posed one, as it does after a restart into it.
    let version = crate::update::current_identity().0;
    let direct_loopback = !super::security::has_forwarding_headers(request.headers())
        && request
            .extensions()
            .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
            .is_none_or(|info| info.0.ip().to_canonical().is_loopback());
    let features = json!({
        "cancel":true,"download_tickets":true,"url_lists":true,"history_items":true,
        "original":true,"original_capture":true,"result_excerpt":true,"job_labels":true,"job_rename":true,"item_assets":true,
        "item_archive":true,"token_regenerate":state.issues_tokens(),
        "user_tokens":state.issues_tokens(),"config_edit":true,"batch_delete":true,
        "user_models":state.issues_tokens(),"user_config":state.issues_tokens(),
        "convert_defaults":true,"pdf_outline":true,"document_json":true,"text_only":true,
        "ocr_lang":true,"ocr_all_pages":true,"page_markers":true,"browser_settings":true,
        "clip_inbox":direct_loopback,"captured_html_retry":true,"fetch_attempt_report":true
    });
    let mut capabilities = json!({
        "version":version,
        "build":build(),
        "implementation":"rust",
        "docs_url":DOCS_URL,
        "source_url":SOURCE_URL,
        "llm":llm,
        "remote_services":{"cloudflare":cloudflare},
        "presets":presets,
        "preset_options":options,
        "extras":{"browser":markitai_core::browser_available_for(&cfg),"svg":true},
        "limits":{"max_job_items":MAX_ITEMS,"history_retention_days":super::retention::days(&cfg)},
        "access":access,
        "supervised":state.supervised,
        "ocr_languages":super::types::ocr_languages(&cfg),
        "ocr_lang":super::types::ocr_lang(&cfg),
        "features":features,
    });
    // Only the admin of a loopback server hears of updates (contract v1.24).
    if let Some(update) = update {
        capabilities["update"] = update;
    }
    Json(capabilities)
}

/// Which build answers: the version, the commit it was built from (`null`
/// outside a checkout), when it was built (RFC 3339 UTC; `null` without a
/// clock) and whether the worktree differed from that commit.
fn build() -> Value {
    use markitai_core::build_info;
    let commit = (build_info::COMMIT != "unknown").then_some(build_info::COMMIT);
    let built_at = Some(build_info::epoch())
        .filter(|epoch| *epoch != 0)
        .and_then(|epoch| chrono::DateTime::<chrono::Utc>::from_timestamp(epoch, 0))
        .map(|at| at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true));
    json!({"version":crate::update::current_identity().0,"commit":commit,"built_at":built_at,
        "dirty":build_info::DIRTY == "1"})
}

/// The user guides: the workbench opens their Chinese pages (`/zh/`) for a Chinese page.
const DOCS_URL: &str = "https://markitai.dev/";
const SOURCE_URL: &str = "https://github.com/Ynewtime/markitai";

fn invalid_label() -> ApiError {
    ApiError::new(
        422,
        "invalid_label",
        format!("label must be plain text of at most {MAX_LABEL} characters"),
    )
}

/// Reads an uploaded `.urls` list; its entries become URL items of this job.
/// A hand-written list may carry a comment, a blank line or a line that is not
/// an HTTP(S) URL, which is skipped the way the CLI skips it; a list that holds
/// no usable URL is refused rather than silently converting nothing.
async fn read_url_list(
    field: &mut axum::extract::multipart::Field<'_>,
    filename: &str,
    shutdown: &mut watch::Receiver<bool>,
    idle: Duration,
) -> ApiResult<Vec<(String, Option<String>)>> {
    const MAX_URL_LIST: usize = 1024 * 1024;
    let mut bytes = Vec::new();
    while let Some(chunk) = next_chunk_bounded(field, shutdown, idle).await? {
        if bytes.len() + chunk.len() > MAX_URL_LIST {
            return Err(ApiError::new(
                413,
                "url_list_too_large",
                format!("{filename} exceeds the URL list limit"),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        ApiError::new(
            422,
            "invalid_url_list",
            format!("{filename} is not UTF-8 text"),
        )
    })?;
    let parsed = markitai_core::url_list::parse(&text).map_err(|error| {
        ApiError::new(
            422,
            "invalid_url_list",
            format!("{filename} is not a JSON URL list: {error}"),
        )
    })?;
    let mut entries = Vec::new();
    for entry in parsed.entries {
        let Some(url) = crate::app::list_url(entry.url) else {
            continue;
        };
        let name = match entry.output_name.map(|name| name.trim().to_owned()) {
            None => None,
            Some(name) if name.is_empty() => None,
            Some(name) => {
                let base = name.strip_suffix(".md").unwrap_or(&name).to_owned();
                if name.contains(['/', '\\'])
                    || name.chars().any(char::is_control)
                    || base == "."
                    || base == ".."
                {
                    return Err(ApiError::new(
                        422,
                        "invalid_output_name",
                        format!(
                            "{filename}: a URL output name must be a filename without directory components"
                        ),
                    ));
                }
                Some(base)
            }
        };
        entries.push((url, name));
    }
    if entries.is_empty() {
        return Err(ApiError::new(
            422,
            "empty_url_list",
            format!("{filename} holds no HTTP(S) URLs"),
        ));
    }
    Ok(entries)
}

pub(super) async fn create(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
) -> ApiResult<impl IntoResponse> {
    if state.closing.load(Ordering::SeqCst) {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    let admission = super::update::admit(&state)?;
    let trusted = request.extensions().get::<Trusted>().is_some_and(|v| v.0);
    // Cloudflare processing bills the server's account: the admin's alone.
    let admin = request.extensions().get::<Principal>() == Some(&Principal::Admin);
    let owner = request
        .extensions()
        .get::<Principal>()
        .and_then(Principal::user)
        .map(str::to_owned);
    let stage = tempfile::Builder::new()
        .prefix(".upload-")
        .tempdir_in(&state.root)
        .map_err(ApiError::internal)?;
    create_private_dir(stage.path()).map_err(ApiError::internal)?;
    store::mark_upload(stage.path(), state.scope()).map_err(ApiError::internal)?;
    create_private_dir(&stage.path().join("uploads")).map_err(ApiError::internal)?;
    create_private_dir(&stage.path().join("out")).map_err(ApiError::internal)?;
    let mut items = Vec::new();
    let mut names = jobs::UniqueNames::default();
    // URL entries from either the `urls` field or an uploaded `.urls` list.
    let mut urls: Vec<(String, Option<String>)> = Vec::new();
    let mut url_field = None;
    let mut options = None;
    let mut label = None;
    let mut shutdown = state.shutdown.subscribe();
    if request
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(';').next().is_some_and(|v| {
                v.trim()
                    .eq_ignore_ascii_case("application/x-www-form-urlencoded")
            })
        })
    {
        let body = read_body_bounded(
            request.into_body(),
            1024 * 1024,
            &mut shutdown,
            "form_field_too_large",
            "form field exceeds limit",
        )
        .await?;
        for (name, value) in url::form_urlencoded::parse(&body) {
            if name == "urls" {
                url_field = Some(value.as_bytes().to_vec());
            } else if name == "options" {
                options = Some(value.as_bytes().to_vec());
            } else if name == "label" {
                label = Some(value.as_bytes().to_vec());
            }
        }
    } else {
        // A request with no content type and no body is an empty job, not a
        // malformed upload.
        let headers = request.headers();
        if !headers.contains_key("content-type")
            && !headers.contains_key("transfer-encoding")
            && headers
                .get("content-length")
                .is_none_or(|length| length.as_bytes() == b"0")
        {
            return Err(ApiError::new(
                422,
                "empty_job",
                "provide at least one file or URL",
            ));
        }
        let mut multipart = Multipart::from_request(request, &state)
            .await
            .map_err(|e| ApiError::multipart(e.status()))?;
        let mut fields = 0usize;
        while let Some(mut field) =
            next_field_bounded(&mut multipart, &mut shutdown, UPLOAD_IDLE_TIMEOUT).await?
        {
            fields += 1;
            if fields > MAX_MULTIPART_FIELDS {
                return Err(ApiError::new(422, "too_many_items", "too many job items"));
            }
            let name = field.name().unwrap_or("").to_owned();
            if name == "files"
                && let Some(filename) = field.file_name()
            {
                let sanitized = jobs::sanitize_name(filename);
                if sanitized.to_ascii_lowercase().ends_with(".urls") {
                    if !trusted {
                        return Err(ApiError::new(
                            403,
                            "remote_url_forbidden",
                            "URL conversion requires loopback or token authentication; safe remote URL fetching is not yet available",
                        ));
                    }
                    if items.len() + urls.len() >= MAX_ITEMS {
                        return Err(ApiError::new(422, "too_many_items", "too many job items"));
                    }
                    for entry in
                        read_url_list(&mut field, &sanitized, &mut shutdown, UPLOAD_IDLE_TIMEOUT)
                            .await?
                    {
                        urls.push(entry);
                        if items.len() + urls.len() > MAX_ITEMS {
                            return Err(ApiError::new(422, "too_many_items", "too many job items"));
                        }
                    }
                    continue;
                }
                if items.len() + urls.len() >= MAX_ITEMS {
                    return Err(ApiError::new(422, "too_many_items", "too many job items"));
                }
                let mut filename = names.unique_name(&sanitized);
                let mut file = {
                    let mut attempts = 0usize;
                    loop {
                        let path = stage.path().join("uploads").join(&filename);
                        let mut open = tokio::fs::OpenOptions::new();
                        open.write(true).create_new(true);
                        #[cfg(unix)]
                        open.mode(0o600);
                        match open.open(&path).await {
                            Ok(file) => break file,
                            Err(error)
                                if error.kind() == std::io::ErrorKind::AlreadyExists
                                    && attempts < MAX_MULTIPART_FIELDS =>
                            {
                                attempts += 1;
                                filename = names.unique_name(&sanitized);
                            }
                            Err(error) => return Err(ApiError::internal(error)),
                        }
                    }
                };
                let mut size = 0usize;
                while let Some(bytes) =
                    next_chunk_bounded(&mut field, &mut shutdown, UPLOAD_IDLE_TIMEOUT).await?
                {
                    size = size.checked_add(bytes.len()).ok_or_else(|| {
                        ApiError::new(413, "file_too_large", "file exceeds upload limit")
                    })?;
                    if size > MAX_UPLOAD {
                        return Err(ApiError::new(
                            413,
                            "file_too_large",
                            "file exceeds upload limit",
                        ));
                    }
                    file.write_all(&bytes).await.map_err(ApiError::internal)?;
                }
                // Flushing waits until the whole job is staged; see `store::sync_uploads`.
                file.flush().await.map_err(ApiError::internal)?;
                let mut item = Item::new(items.len() + 1, filename, "file", None);
                item.source_size = Some(size as u64);
                items.push(item);
            } else {
                let mut bytes = Vec::new();
                while let Some(chunk) =
                    next_chunk_bounded(&mut field, &mut shutdown, UPLOAD_IDLE_TIMEOUT).await?
                {
                    if bytes.len() + chunk.len() > 1024 * 1024 {
                        return Err(ApiError::new(
                            413,
                            "form_field_too_large",
                            "form field exceeds limit",
                        ));
                    }
                    bytes.extend_from_slice(&chunk);
                }
                if name == "urls" {
                    url_field = Some(bytes);
                } else if name == "options" {
                    options = Some(bytes);
                } else if name == "label" {
                    label = Some(bytes);
                }
            }
        }
    }
    let label = match label {
        None => None,
        Some(bytes) => String::from_utf8(bytes)
            .ok()
            .as_deref()
            .and_then(super::types::label)
            .ok_or_else(invalid_label)?,
    };
    let listed: Vec<String> =
        match url_field.filter(|bytes| !bytes.iter().all(u8::is_ascii_whitespace)) {
            None => Vec::new(),
            Some(bytes) => serde_json::from_slice(&bytes).map_err(|_| {
                ApiError::new(422, "invalid_urls", "urls must be a JSON array of strings")
            })?,
        };
    if listed.iter().any(|url| url.trim().is_empty()) {
        return Err(ApiError::new(
            422,
            "invalid_urls",
            "urls must be a JSON array of non-empty strings",
        ));
    }
    for url in listed {
        urls.push((url.trim().to_owned(), None));
    }
    if !urls.is_empty() && !trusted {
        return Err(ApiError::new(
            403,
            "remote_url_forbidden",
            "URL conversion requires loopback or token authentication; safe remote URL fetching is not yet available",
        ));
    }
    if items.len() + urls.len() > MAX_ITEMS {
        return Err(ApiError::new(422, "too_many_items", "too many job items"));
    }
    for (url, output_name) in urls {
        let parsed =
            url::Url::parse(&url).map_err(|_| ApiError::new(422, "invalid_url", "invalid URL"))?;
        if !["http", "https"].contains(&parsed.scheme()) || parsed.host_str().is_none() {
            return Err(ApiError::new(
                422,
                "unsupported_url_scheme",
                "URLs must use http or https",
            ));
        }
        // A named entry keeps its name as the base it reserves below. The list
        // reader has already refused a name that is not a plain filename.
        let name = output_name.map(|name| jobs::sanitize_name(&name));
        items.push(Item::url(items.len() + 1, url, name));
    }
    if items.is_empty() {
        return Err(ApiError::new(
            422,
            "empty_job",
            "provide at least one file or URL",
        ));
    }
    let options: JobOptions = match options.filter(|bytes| !bytes.is_empty()) {
        None => JobOptions::default(),
        Some(bytes) => JobOptions::parse(&bytes)?,
    };
    // A user's conversions route to its own and the shared models only.
    let configuration = state.conversion_config(owner.as_deref());
    let cfg = options.config_for_request(&configuration, trusted && admin, owner.is_some())?;
    // Without a routable model every item would fail with the same error, so a
    // request for model processing is refused before anything is stored.
    options.require_model(&configuration, &cfg)?;
    let bases = jobs::reserve_outputs(&items);
    for item in &mut items {
        item.remote_processing = options.remote_disclosure();
        if item.kind == "url" {
            item.output_name = Some(format!("{}.md", bases[&item.item_id]));
        }
    }
    let mut options = options.saved();
    options["settings"] = json!(crate::job_settings::of(&cfg));
    let item_options = items
        .iter()
        .map(|item| (item.item_id.clone(), options.clone()))
        .collect();
    options["service_scope"] = json!(state.scope().name());
    let id = uuid::Uuid::new_v4().simple().to_string()[..12].to_owned();
    let folder = state.root.join(&id);
    let data = JobData {
        id: id.clone(),
        created_at: now(),
        finished_at: None,
        status: "running".into(),
        persistence_error: None,
        options,
        items,
        size: 0,
        bases,
        assets: HashMap::new(),
        item_options,
        transactions: Vec::new(),
        label,
        owner,
    };
    // Run publication and job startup atomically inside a tracked server task
    // so dropping the HTTP request future can never strand a published job in
    // `"running"` without a worker task.
    let (tx, rx) = tokio::sync::oneshot::channel();
    let task_state = state.clone();
    let task = crate::task::spawn(async move {
        let publication_state = task_state.clone();
        let published = crate::task::blocking(move || {
            let uploaded: Vec<&str> = data
                .items
                .iter()
                .filter(|item| item.kind == "file")
                .map(|item| item.name.as_str())
                .collect();
            store::sync_uploads(&stage.path().join("uploads"), &uploaded)
                .map_err(ApiError::internal)?;
            store::persist(stage.path(), &data).map_err(ApiError::internal)?;
            // The stable OS lock is shared with CLI history writers. Waiting for it
            // must not occupy a runtime worker or hold the in-memory registry lock.
            let mut lock_options = std::fs::OpenOptions::new();
            lock_options
                .read(true)
                .write(true)
                .create(true)
                .truncate(false);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                lock_options.mode(0o600);
            }
            let lockpath = publication_state.root.join(".publish.lock");
            markitai_core::output::check_path(&lockpath, false).map_err(ApiError::internal)?;
            let lock = lock_options.open(lockpath).map_err(ApiError::internal)?;
            lock.lock().map_err(ApiError::internal)?;
            let _publication = PublicationLock(lock);
            let job = {
                let mut registry = publication_state.jobs.lock().unwrap();
                if publication_state.closing.load(Ordering::SeqCst) {
                    return Err(ApiError::new(
                        503,
                        "shutting_down",
                        "server is shutting down",
                    ));
                }
                if folder.exists() {
                    return Err(ApiError::new(
                        409,
                        "job_id_collision",
                        "job identifier collision; retry the request",
                    ));
                }
                markitai_core::platform::rename(stage.path(), &folder)
                    .map_err(ApiError::internal)?;
                // Registered with the rename, so a concurrent rescan never reads
                // this running job as interrupted. The flushes below run without
                // the registry lock, which every job route takes.
                let job = Arc::new(Job::new(folder.clone(), data));
                registry.insert(job.data.lock().unwrap().id.clone(), job.clone());
                job
            };
            // Windows cannot flush the jobs directory; flushing the renamed job's
            // metadata commits the rename instead.
            if let Err(error) = store::unmark_upload(&folder)
                .and_then(|()| {
                    markitai_core::platform::sync_renamed_path(&folder.join("meta.json"))
                })
                .and_then(|()| markitai_core::platform::sync_directory(&publication_state.root))
            {
                // Nobody has been given this job's id yet.
                publication_state
                    .jobs
                    .lock()
                    .unwrap()
                    .retain(|_, known| !Arc::ptr_eq(known, &job));
                // Only this transaction's newly created UUID directory is removed.
                // Existing jobs were excluded before rename while holding the lock.
                if let Err(cleanup) = std::fs::remove_dir_all(&folder) {
                    eprintln!("Warning: Serve: rejected upload cleanup failed: {cleanup}");
                }
                let _ = markitai_core::platform::sync_directory(&publication_state.root);
                return Err(ApiError::internal(error));
            }
            Ok(job)
        })
        .await
        .map_err(ApiError::internal);
        let job = match published {
            Ok(Ok(job)) => job,
            Ok(Err(error)) => {
                let _ = tx.send(Err(error));
                drop(admission);
                return;
            }
            Err(error) => {
                let _ = tx.send(Err(error));
                drop(admission);
                return;
            }
        };
        let created = json!({
            "job_id": id,
            "items": job.data.lock().unwrap().items.iter().map(Item::created).collect::<Vec<_>>()
        });
        let prepared = match jobs::prepare_start(&job, &cfg) {
            Ok(prepared) => prepared,
            Err(error) => {
                task_state.jobs.lock().unwrap().remove(&id);
                let folder = job.folder.clone();
                match crate::task::blocking(move || std::fs::remove_dir_all(folder)).await {
                    Ok(Ok(())) => {}
                    Ok(Err(cleanup)) => {
                        eprintln!("Warning: Serve: rejected job cleanup failed: {cleanup}")
                    }
                    Err(cleanup) => {
                        eprintln!("Warning: Serve: rejected job cleanup task failed: {cleanup}")
                    }
                }
                let _ = tx.send(Err(error));
                drop(admission);
                return;
            }
        };
        let _ = tx.send(Ok(created));
        drop(admission);
        jobs::run_prepared(task_state, job, cfg, prepared).await;
    });
    state.tasks.lock().unwrap().push(task);
    let created = rx
        .await
        .map_err(|_| ApiError::internal("upload publication task ended unexpectedly"))??;
    Ok((StatusCode::CREATED, Json(created)))
}

/// Stop the original items that are still waiting for a conversion slot.
/// Items already converting finish; queued retries keep their own lifecycle.
pub(super) async fn stop(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    if state.closing.load(Ordering::SeqCst) {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    let job = jobs::get(&state, &id)?;
    let waiting = {
        let data = job.data.lock().unwrap();
        if data.status != "running" {
            return Err(ApiError::new(409, "job_not_running", "job is not running"));
        }
        let waiting = data
            .items
            .iter()
            .filter(|item| item.status == "queued" && item.operation == "convert")
            .count();
        if waiting == 0 {
            return Err(ApiError::new(
                409,
                "nothing_to_stop",
                "no queued items to stop",
            ));
        }
        // Set stop while holding `job.data` so no worker can transition any of
        // the counted queued items to `"running"` after this snapshot.
        job.stop.send_replace(true);
        waiting
    };
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"job_id":id,"stopping":waiting})),
    ))
}

pub(super) async fn snapshot(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    Ok(Json(
        jobs::get(&state, &id)?.data.lock().unwrap().snapshot(),
    ))
}

/// `PATCH /api/jobs/{job_id}`: set or clear a submission's display label.
/// Persists the updated metadata atomically and returns the updated JobSnapshot.
pub(super) async fn rename(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    if state.closing.load(Ordering::SeqCst) {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    let json = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"));
    let bytes = axum::body::to_bytes(request.into_body(), 4 * 1024)
        .await
        .map_err(|_| ApiError::new(413, "request_too_large", "request exceeds 4 KiB"))?;
    if !json {
        return Err(ApiError::new(
            422,
            "json_required",
            "renaming a job must use application/json",
        ));
    }
    let raw_body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::new(422, "invalid_json", "expected {\"label\": string | null}"))?;
    let object = raw_body
        .as_object()
        .filter(|map| map.len() == 1 && map.contains_key("label"))
        .ok_or_else(|| ApiError::new(422, "invalid_json", "expected {\"label\": string | null}"))?;
    let next_label = match object.get("label") {
        Some(Value::Null) => None,
        Some(Value::String(raw)) => super::types::label(raw).ok_or_else(invalid_label)?,
        _ => {
            return Err(ApiError::new(
                422,
                "invalid_json",
                "expected {\"label\": string | null}",
            ));
        }
    };
    let job = registered(&state, &id).await?;
    let registry_state = state.clone();
    let job_id = id.clone();
    let snapshot = crate::task::blocking(move || -> ApiResult<Value> {
        let _access = job.access.lock().unwrap();
        if !registry_state
            .jobs
            .lock()
            .unwrap()
            .get(&job_id)
            .is_some_and(|known| Arc::ptr_eq(known, &job))
        {
            return Err(ApiError::new(404, "job_not_found", "job not found"));
        }
        {
            let data = job.data.lock().unwrap();
            if data.persistence_error.is_some() {
                return Err(ApiError::new(
                    500,
                    "persistence_failed",
                    "job metadata is in a recovery-required state; restart before editing",
                ));
            }
        }
        match store::persist_label(&job.folder, next_label.as_deref()) {
            Ok(store::LabelPersist::Replaced { synced }) => {
                let mut data = job.data.lock().unwrap();
                data.label = next_label;
                let snapshot = data.snapshot();
                drop(data);
                let _ = job.events.send(("snapshot", snapshot.clone()));
                if !synced {
                    return Err(ApiError::new(
                        500,
                        "persistence_failed",
                        "job label was saved, but directory durability could not be confirmed",
                    ));
                }
                Ok(snapshot)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                registry_state.jobs.lock().unwrap().remove(&job_id);
                Err(ApiError::new(404, "job_not_found", "job not found"))
            }
            Err(error) => Err(ApiError::new(
                500,
                "persistence_failed",
                format!("could not save job metadata: {error}"),
            )),
        }
    })
    .await
    .map_err(ApiError::internal)??;
    Ok(Json(snapshot))
}

pub(super) async fn events(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
    mut request: Request,
) -> ApiResult<Response> {
    // Use the generation watch subscribed BEFORE auth in `security::guard` so a
    // token rotation or revocation between auth and here ends the stream
    // immediately before any snapshot is emitted.
    let generation = request
        .extensions_mut()
        .remove::<TokenGeneration>()
        .map(|g| g.0)
        .unwrap_or_else(|| state.token_generation.subscribe());
    if generation.has_changed().unwrap_or(true) {
        return Err(ApiError::new(
            401,
            "token_required",
            "authentication required: send the startup token in Authorization: Bearer or ?token=",
        ));
    }
    let job = jobs::get(&state, &id)?;
    let (snapshot, receiver) = {
        let data = job.data.lock().unwrap();
        (data.snapshot(), job.events.subscribe())
    };
    let terminal = snapshot["status"] != "running";
    let stream = stream::unfold(
        (
            job,
            receiver,
            (state.shutdown.subscribe(), generation),
            Some(snapshot),
            terminal,
            false,
        ),
        |(job, mut receiver, (mut shutdown, mut generation), initial, terminal, ended)| async move {
            if ended {
                return None;
            }
            if *shutdown.borrow() || generation.has_changed().unwrap_or(true) {
                return None;
            }
            if let Some(snapshot) = initial {
                return Some((
                    Ok::<Event, Infallible>(
                        Event::default()
                            .event("snapshot")
                            .json_data(snapshot)
                            .unwrap(),
                    ),
                    (job, receiver, (shutdown, generation), None, terminal, false),
                ));
            }
            if terminal {
                let progress = job.data.lock().unwrap().progress();
                return Some((
                    Ok(Event::default().event("job").json_data(progress).unwrap()),
                    (job, receiver, (shutdown, generation), None, true, true),
                ));
            }
            tokio::select! {
                _=shutdown.changed()=>None,
                _=generation.changed()=>None,
                message=receiver.recv()=>{
                    let (kind,mut payload)=match message {Ok(value)=>value,Err(tokio::sync::broadcast::error::RecvError::Lagged(_))=>("snapshot",job.data.lock().unwrap().snapshot()),Err(_)=>return None};
                    if kind=="item" { payload=job.data.lock().unwrap().with_item_options(payload); }
                    let ended=kind=="job"&&payload["status"]!="running";
                    let terminal=kind=="snapshot"&&payload["status"]!="running";
                    Some((Ok(Event::default().event(kind).json_data(payload).unwrap()),(job,receiver,(shutdown,generation),None,terminal,ended)))
                }
            }
        },
    );
    let mut response = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("ping"),
        )
        .into_response();
    response
        .headers_mut()
        .insert("x-accel-buffering", "no".parse().unwrap());
    Ok(response)
}

pub(super) async fn refresh(state: &Arc<State>) -> ApiResult<()> {
    let state = state.clone();
    crate::task::blocking(move || store::rehydrate_for(&state.root, &state.jobs, state.scope()))
        .await
        .map_err(ApiError::internal)?
        .map_err(ApiError::internal)
}
/// The registered jobs, copied out so that locking each one never holds the
/// registry that every job route needs.
pub(super) fn registered_jobs(state: &State) -> Vec<Arc<Job>> {
    let jobs: Vec<_> = state.jobs.lock().unwrap().values().cloned().collect();
    let now = std::time::SystemTime::now();
    let retention_days = super::retention::days(&state.settings.snapshot());
    jobs.into_iter()
        .filter(|job| !super::retention::expired(job, now, retention_days))
        .collect()
}
/// A registered job, else one another local process saved since the last
/// scan; a known job needs no scan of every job folder.
pub(super) async fn registered(state: &Arc<State>, id: &str) -> ApiResult<Arc<Job>> {
    if let Ok(job) = jobs::get(state, id) {
        return Ok(job);
    }
    refresh(state).await?;
    jobs::get(state, id)
}
#[derive(serde::Deserialize)]
pub(super) struct HistoryQuery {
    /// `items` adds each job's options and item payloads to its entry.
    include: Option<String>,
}
pub(super) async fn history(
    ExtractState(state): ExtractState<Arc<State>>,
    principal: Principal,
    query: Result<Query<HistoryQuery>, QueryRejection>,
) -> ApiResult<Json<Value>> {
    // Anything but `include=items` keeps the plain summaries.
    let include = query.ok().and_then(|query| query.0.include);
    let items = include
        .as_deref()
        .is_some_and(|include| include.split(',').any(|part| part.trim() == "items"));
    refresh(&state).await?;
    let mut entries = registered_jobs(&state)
        .iter()
        .filter(|job| principal.sees(job))
        .filter_map(|job| {
            let data = job.data.lock().unwrap();
            (data.status == "done").then(|| {
                if items {
                    data.history_with_items()
                } else {
                    data.history()
                }
            })
        })
        .collect::<Vec<_>>();
    crate::sort::by_key(&mut entries, |entry| {
        std::cmp::Reverse(entry["created_at"].as_str().and_then(instant))
    });
    Ok(Json(json!(entries)))
}
pub(super) async fn delete(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    delete_job(state, id).await
}

/// `DELETE /api/history/{job_id}`'s work; the guard has checked the caller
/// may see the job.
pub(super) async fn delete_job(state: Arc<State>, id: String) -> ApiResult<StatusCode> {
    let job = jobs::get(&state, &id)?;
    crate::task::blocking(move || remove_registered(job, &state.jobs, &id))
        .await
        .map_err(ApiError::internal)?
}

/// Entries one batch deletion takes at most.
const MAX_DELETE: usize = 1000;
/// A batch deletion body at most.
const MAX_DELETE_BODY: usize = 256 * 1024;

/// `POST /api/history/delete` with `{"jobs": [...], "items": [{job_id,
/// item_id}]}`: each entry deleted on its own, in order (jobs, then items),
/// exactly as its single route would; the answer reports every entry.
pub(super) async fn delete_many(
    ExtractState(state): ExtractState<Arc<State>>,
    principal: Principal,
    request: Request,
) -> ApiResult<Response> {
    let json = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"));
    let bytes = axum::body::to_bytes(request.into_body(), MAX_DELETE_BODY)
        .await
        .map_err(|_| ApiError::new(413, "request_too_large", "request exceeds 256 KiB"))?;
    if !json {
        return Err(ApiError::new(
            422,
            "json_required",
            "a batch deletion must use application/json",
        ));
    }
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::new(422, "invalid_json", "the request is not valid JSON"))?;
    let entries = delete_entries(&body)
        .map_err(|detail| ApiError::new(422, "invalid_delete_request", detail))?;
    let mut results = Vec::with_capacity(entries.len());
    let mut deleted = 0;
    for (job_id, item_id) in entries {
        // A user's jobs are always registered; others see every job, as the
        // single routes (one of which rescans the history) decide.
        let visible = match principal.user() {
            Some(_) => principal.job(&state, &job_id).map(drop),
            None => Ok(()),
        };
        let outcome = match visible {
            Err(error) => Err(error),
            Ok(()) => match &item_id {
                None => delete_job(state.clone(), job_id.clone()).await,
                Some(item_id) => {
                    super::rerun::delete_item(state.clone(), job_id.clone(), item_id.clone()).await
                }
            },
        };
        let mut result = json!({"job_id":job_id,"item_id":item_id,"ok":outcome.is_ok()});
        match outcome {
            Ok(_) => deleted += 1,
            Err(error) => {
                result["reason"] = json!(error.reason);
                result["detail"] = json!(error.detail);
            }
        }
        results.push(result);
    }
    let failed = results.len() - deleted;
    let mut response =
        Json(json!({"deleted":deleted,"failed":failed,"results":results})).into_response();
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    Ok(response)
}

/// A batch deletion's entries in order, `(job_id, None)` for a job; else what
/// is wrong with the body.
fn delete_entries(body: &Value) -> Result<Vec<(String, Option<String>)>, String> {
    let object = body
        .as_object()
        .ok_or("the body must be a JSON object with jobs and/or items")?;
    if let Some(key) = object
        .keys()
        .find(|key| !["jobs", "items"].contains(&key.as_str()))
    {
        return Err(format!(
            "unknown field '{key}'; supported fields: jobs, items"
        ));
    }
    let list = |name: &str| -> Result<&[Value], String> {
        match object.get(name) {
            None => Ok(&[]),
            Some(value) => value
                .as_array()
                .map(Vec::as_slice)
                .ok_or_else(|| format!("{name} must be an array")),
        }
    };
    let (jobs, items) = (list("jobs")?, list("items")?);
    let count = jobs.len() + items.len();
    if count == 0 {
        return Err("name at least one job or item".into());
    }
    if count > MAX_DELETE {
        return Err(format!(
            "{count} entries; one request deletes at most {MAX_DELETE}"
        ));
    }
    let mut entries = Vec::with_capacity(count);
    for job in jobs {
        let job = job.as_str().ok_or("jobs must be an array of job ids")?;
        entries.push((job.to_owned(), None));
    }
    for item in items {
        let fields = item
            .as_object()
            .filter(|fields| {
                fields.len() == 2 && fields.keys().all(|key| key == "job_id" || key == "item_id")
            })
            .ok_or("items must be an array of {job_id, item_id} objects")?;
        let (Some(job), Some(item)) = (fields["job_id"].as_str(), fields["item_id"].as_str())
        else {
            return Err("items must be an array of {job_id, item_id} objects".into());
        };
        entries.push((job.to_owned(), Some(item.to_owned())));
    }
    Ok(entries)
}

fn remove_registered(
    job: Arc<Job>,
    registry: &std::sync::Mutex<HashMap<String, Arc<Job>>>,
    id: &str,
) -> ApiResult<StatusCode> {
    let _guard = job.access.lock().unwrap();
    if !registry
        .lock()
        .unwrap()
        .get(id)
        .is_some_and(|current| Arc::ptr_eq(current, &job))
    {
        return Err(ApiError::new(404, "job_not_found", "job not found"));
    }
    if job.data.lock().unwrap().status == "running" {
        return Err(ApiError::new(409, "job_running", "job is still running"));
    }
    markitai_core::output::check_path(&job.folder, false).map_err(ApiError::internal)?;
    std::fs::remove_dir_all(&job.folder).map_err(ApiError::internal)?;
    registry.lock().unwrap().remove(id);
    Ok(StatusCode::NO_CONTENT)
}

struct PublicationLock(std::fs::File);
impl Drop for PublicationLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[cfg(test)]
mod deletion_tests {
    use super::*;

    #[test]
    fn stale_job_reference_returns_not_found_and_cannot_delete_a_replacement() {
        let temporary = tempfile::tempdir().unwrap();
        let folder = temporary.path().join("job");
        std::fs::create_dir(&folder).unwrap();
        let data = JobData {
            id: "job".into(),
            created_at: now(),
            finished_at: Some(now()),
            status: "done".into(),
            persistence_error: None,
            options: json!({}),
            items: Vec::new(),
            size: 0,
            bases: HashMap::new(),
            assets: HashMap::new(),
            item_options: HashMap::new(),
            transactions: Vec::new(),
            label: None,
            owner: None,
        };
        let first = Arc::new(Job::new(folder.clone(), data.clone()));
        let stale = first.clone();
        let registry = std::sync::Mutex::new(HashMap::from([("job".into(), first.clone())]));
        assert!(matches!(
            remove_registered(first, &registry, "job"),
            Ok(StatusCode::NO_CONTENT)
        ));
        assert_eq!(
            remove_registered(stale.clone(), &registry, "job")
                .unwrap_err()
                .status,
            StatusCode::NOT_FOUND
        );
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("keep"), b"replacement job").unwrap();
        registry
            .lock()
            .unwrap()
            .insert("job".into(), Arc::new(Job::new(folder.clone(), data)));
        assert_eq!(
            remove_registered(stale, &registry, "job")
                .unwrap_err()
                .status,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            std::fs::read(folder.join("keep")).unwrap(),
            b"replacement job"
        );
    }
}

#[cfg(test)]
mod error_code_tests {
    use super::*;
    use axum::{
        Router,
        body::{Body, to_bytes},
        http::Request as HttpRequest,
        routing::{get, post},
    };
    use std::collections::HashSet;
    use std::sync::{Mutex, atomic::AtomicBool};
    use tokio::sync::{Semaphore, watch};
    use tower::ServiceExt;

    fn service(root: &std::path::Path) -> (Arc<State>, Router) {
        create_private_dir(root).unwrap();
        let (shutdown, _) = watch::channel(false);
        let cfg = markitai_core::config::normalize(
            &json!({"llm":{"enabled":false},"cache":{"enabled":false},"log":{"dir":null}}),
        )
        .unwrap();
        let state = Arc::new(State {
            settings: super::super::settings::Store::new(
                cfg,
                super::super::SettingsSource {
                    path: root.join("config.json"),
                    origin: "default".into(),
                    overrides: None,
                },
            )
            .unwrap(),
            root: root.into(),
            jobs: Mutex::new(HashMap::new()),
            file_slots: Arc::new(Semaphore::new(1)),
            url_slots: Arc::new(Semaphore::new(1)),
            closing: AtomicBool::new(false),
            browser_installing: AtomicBool::new(false),
            persistence_failed: AtomicBool::new(false),
            shutdown,
            tasks: Mutex::new(Vec::new()),
            token: std::sync::RwLock::new(None),
            token_rotation: tokio::sync::Mutex::new(()),
            token_generation: watch::channel(0).0,
            token_from_environment: false,
            admin_token_path: None,
            supervised: false,
            address: Default::default(),
            allowed_hosts: HashSet::new(),
            tickets: Default::default(),
            previews: Default::default(),
            access: super::super::access::Access::load(root.join("access.json")).unwrap(),
            users: super::super::settings::Users::new(root.join("user-models")),
            update: Default::default(),
            clips: super::super::clips::ClipInbox::ephemeral(),
            auth_failures: Default::default(),
        });
        let router = Router::new()
            .route("/api/jobs", post(create))
            .route("/api/jobs/{job_id}", get(snapshot).patch(rename))
            .route("/api/history", get(history))
            .route(
                "/api/jobs/{job_id}/items/{item_id}",
                axum::routing::delete(super::super::rerun::delete),
            )
            .route(
                "/api/history/archive",
                get(super::super::files::history_archive),
            )
            .route("/api/jobs/{job_id}/cancel", post(stop))
            .route(
                "/api/jobs/{job_id}/items/{item_id}/retry",
                post(super::super::rerun::retry),
            )
            .route(
                "/api/jobs/{job_id}/items/{item_id}/attempts",
                post(super::super::rerun::record_attempt),
            )
            .route(
                "/api/jobs/{job_id}/items/{item_id}/result",
                get(super::super::files::result),
            )
            .route(
                "/api/jobs/{job_id}/items/{item_id}/original",
                get(super::super::original::descriptor),
            )
            .route(
                "/api/jobs/{job_id}/items/{item_id}/original/capture",
                post(super::super::original::capture_url),
            )
            .fallback(missing)
            .with_state(state.clone());
        (state, router)
    }
    // Job creation gets a multipart body with the named files; other routes an empty one.
    async fn call(router: &Router, method: &str, path: &str, files: &[&str]) -> (u16, Value) {
        let mut request = HttpRequest::builder().method(method).uri(path);
        let mut body = String::new();
        if path == "/api/jobs" {
            for name in files {
                body.push_str(&format!("--edge\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\nsample\r\n"));
            }
            body.push_str("--edge--\r\n");
            request = request.header("content-type", "multipart/form-data; boundary=edge");
        }
        let request = request.body(Body::from(body)).unwrap();
        let response = router.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }
    // Any body and content type, for requests the service must refuse in its own words.
    async fn send(
        router: &Router,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: String,
    ) -> (u16, Value) {
        let mut request = HttpRequest::builder().method(method).uri(path);
        if let Some(content_type) = content_type {
            request = request.header("content-type", content_type);
        }
        let response = router
            .clone()
            .oneshot(request.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }
    fn job_form(file: &str, options: &str) -> String {
        format!(
            "--edge\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{file}\"\r\n\r\nsample\r\n--edge\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{options}\r\n--edge--\r\n"
        )
    }
    async fn settled(router: &Router, id: &str) -> Value {
        for _ in 0..2000 {
            let (status, value) = call(router, "GET", &format!("/api/jobs/{id}"), &[]).await;
            assert_eq!(status, 200);
            if value["status"] != "running" {
                return value;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("job {id} did not finish");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failed_items_carry_the_core_code_and_retries_keep_it() {
        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());
        let (status, created) = call(&router, "POST", "/api/jobs", &["notes.xyz"]).await;
        assert_eq!(status, 201, "{created}");
        let id = created["job_id"].as_str().unwrap().to_owned();
        let done = settled(&router, &id).await;
        let item = &done["items"][0];
        assert_eq!(item["status"], "error");
        assert_eq!(item["error_code"], "unsupported", "{item}");
        assert!(
            item["error"]
                .as_str()
                .unwrap()
                .starts_with("Unsupported file format")
        );
        // While the retry waits for the only slot, the old failure no longer describes it.
        let slot = state.file_slots.clone().acquire_owned().await.unwrap();
        let retry = format!("/api/jobs/{id}/items/i1/retry");
        let (status, _) = call(&router, "POST", &retry, &[]).await;
        assert_eq!(status, 202);
        let (_, queued) = call(&router, "GET", &format!("/api/jobs/{id}"), &[]).await;
        assert_eq!(queued["items"][0]["status"], "queued");
        assert!(queued["items"][0].get("error_code").is_none(), "{queued}");
        assert!(queued["items"][0]["error"].is_null());
        drop(slot);
        let retried = settled(&router, &id).await;
        assert_eq!(retried["items"][0]["operation"], "retry");
        assert_eq!(retried["items"][0]["error_code"], "unsupported");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn jobs_and_items_tell_what_they_converted_with() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());
        let (status, created) = send(
            &router,
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            job_form(
                "notes.txt",
                r#"{"preset":"minimal","no_cache":true,"format":"json","page_markers":true}"#,
            ),
        )
        .await;
        assert_eq!(status, 201, "{created}");
        let id = created["job_id"].as_str().unwrap().to_owned();
        let done = settled(&router, &id).await;
        // The service's own configuration turns its cache off.
        let expected = json!({"cache.enabled":false,"cache.no_cache":true,"output.format":"json","output.page_markers":true});
        assert_eq!(done["settings"], expected, "{done}");
        assert_eq!(done["items"][0]["settings"], expected);
        assert!(done["options"].get("settings").is_none());
        // A retry with other options records what it ran with, for that item.
        let (status, _) = send(
            &router,
            "POST",
            &format!("/api/jobs/{id}/items/i1/retry"),
            Some("application/json"),
            r#"{"options":{"preset":"minimal","profile":"obsidian"}}"#.into(),
        )
        .await;
        assert_eq!(status, 202);
        let retried = settled(&router, &id).await;
        assert_eq!(
            retried["items"][0]["settings"],
            json!({"cache.enabled":false,"output.profile":"obsidian"})
        );
        // The job still tells what its submission ran with.
        assert_eq!(retried["settings"], expected, "{retried}");
        assert_eq!(retried["options"], done["options"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retry_url_item_with_captured_html_succeeds_in_place_and_rejects_file_or_enhance() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());

        let send_trusted = |method: &str, path: &str, ct: Option<&str>, body: String| {
            let router = router.clone();
            let mut req = HttpRequest::builder().method(method).uri(path);
            if let Some(ct) = ct {
                req = req.header("content-type", ct);
            }
            let mut req = req.body(Body::from(body)).unwrap();
            req.extensions_mut()
                .insert(crate::server::security::Trusted(true));
            async move {
                let response = router.oneshot(req).await.unwrap();
                let status = response.status().as_u16();
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                (
                    status,
                    serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                )
            }
        };

        // Untrusted requests cannot submit captured_html (403 remote_url_forbidden).
        let (status, created_file) = send_trusted(
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            job_form("notes.txt", r#"{"preset":"minimal"}"#),
        )
        .await;
        assert_eq!(status, 201, "{created_file}");
        let file_job = created_file["job_id"].as_str().unwrap().to_owned();
        let _ = settled(&router, &file_job).await;
        let (untrusted_status, _) = send(
            &router,
            "POST",
            &format!("/api/jobs/{file_job}/items/i1/retry"),
            Some("application/json"),
            r#"{"captured_html":"<html><body>hi</body></html>"}"#.into(),
        )
        .await;
        assert_eq!(untrusted_status, 403);

        // Trusted requests still reject captured_html on file items and on operation="enhance".
        let (bad_file, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{file_job}/items/i1/retry"),
            Some("application/json"),
            r#"{"captured_html":"<html><body>hi</body></html>"}"#.into(),
        )
        .await;
        assert_eq!(bad_file, 422);
        let (bad_enhance, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{file_job}/items/i1/retry"),
            Some("application/json"),
            r#"{"operation":"enhance","captured_html":"<html><body>hi</body></html>"}"#.into(),
        )
        .await;
        assert_eq!(bad_enhance, 422);

        // Submit a two-URL batch that fails, then retry BOTH items in-place with captured_html
        // to ensure per-item staged filenames never collide inside a shared batch.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = listener.local_addr().unwrap().port();
        drop(listener);
        let dead_url_1 = format!("http://127.0.0.1:{dead_port}/article-one");
        let dead_url_2 = format!("http://127.0.0.1:{dead_port}/article-two");
        let form = format!(
            "--edge\r\nContent-Disposition: form-data; name=\"urls\"\r\n\r\n[\"{dead_url_1}\",\"{dead_url_2}\"]\r\n--edge\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"preset\":\"minimal\",\"no_cache\":true}}\r\n--edge--\r\n"
        );
        let (status, created_url) = send_trusted(
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            form,
        )
        .await;
        assert_eq!(status, 201, "{created_url}");
        let url_job = created_url["job_id"].as_str().unwrap().to_owned();
        let failed = settled(&router, &url_job).await;
        assert_eq!(failed["items"][0]["status"], "error", "{failed}");
        assert_eq!(failed["items"][1]["status"], "error", "{failed}");

        for (item_id, url, heading, body_text) in [
            (
                "i1",
                &dead_url_1,
                "Recovered Heading One",
                "First article recovered cleanly from the built-in browser.",
            ),
            (
                "i2",
                &dead_url_2,
                "Recovered Heading Two",
                "Second article recovered cleanly without filename collision.",
            ),
        ] {
            let captured = format!(
                "<!-- saved from url=({:04}){url} -->\n<!doctype html><html><head><base href=\"{url}\"><title>{heading}</title><script>window.__AUTH='secret-token-xyz';</script></head><body><form><input type=\"hidden\" name=\"csrf\" value=\"csrf-secret-123\"><textarea name=\"note\">private-draft</textarea></form><article><h1>{heading}</h1><p>{body_text}</p></article></body></html>",
                url.len()
            );
            let retry_payload = serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": captured
            }))
            .unwrap();
            let (retry_status, _) = send_trusted(
                "POST",
                &format!("/api/jobs/{url_job}/items/{item_id}/retry"),
                Some("application/json"),
                retry_payload,
            )
            .await;
            assert_eq!(retry_status, 202);
            let recovered = settled(&router, &url_job).await;
            let idx = if item_id == "i1" { 0 } else { 1 };
            assert_eq!(recovered["items"][idx]["status"], "done", "{recovered}");
            assert_eq!(recovered["items"][idx]["kind"], "url");
            assert_eq!(recovered["items"][idx]["name"], *url);
            let (result_status, result) = call(
                &router,
                "GET",
                &format!("/api/jobs/{url_job}/items/{item_id}/result"),
                &[],
            )
            .await;
            assert_eq!(result_status, 200, "{result}");
            let md = result["markdown"].as_str().unwrap_or("");
            assert!(md.contains(heading), "{md}");
            assert!(md.contains(body_text), "{md}");
            let (orig_status, orig) = call(
                &router,
                "GET",
                &format!("/api/jobs/{url_job}/items/{item_id}/original"),
                &[],
            )
            .await;
            assert_eq!(orig_status, 200, "{orig}");
            assert_eq!(orig["kind"], "html", "{orig}");
            // P1-06: Saved Compare snapshot must strip scripts and sensitive form values.
            let snap_path = temp
                .path()
                .join(&url_job)
                .join("snapshots")
                .join(format!("{item_id}.html"));
            let snap_html = std::fs::read_to_string(&snap_path).unwrap();
            assert!(!snap_html.contains("secret-token-xyz"), "{snap_html}");
            assert!(!snap_html.contains("csrf-secret-123"), "{snap_html}");
            assert!(!snap_html.contains("private-draft"), "{snap_html}");
            assert!(snap_html.contains(heading), "{snap_html}");
        }

        // P1-02: screenshot_only cannot be combined with captured_html (422).
        let (bad_shot, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{url_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "screenshot_only": true },
                "captured_html": "<html><body><p>Hello</p></body></html>"
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(bad_shot, 422);

        // P1-05 (R15): Retrying an item with fewer assets atomically removes stale exclusive assets.
        let stale_rel = ".markitai/assets/stale-old-image.png";
        let stale_path = temp.path().join(&url_job).join("out").join(stale_rel);
        std::fs::create_dir_all(stale_path.parent().unwrap()).unwrap();
        std::fs::write(&stale_path, b"stale-bytes").unwrap();
        {
            let job = _state.jobs.lock().unwrap().get(&url_job).unwrap().clone();
            let mut data = job.data.lock().unwrap();
            data.assets
                .entry("i1".into())
                .or_default()
                .push(stale_rel.into());
        }
        let (clean_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{url_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": "<html><body><article><h1>Updated Without Images</h1><p>Fresh text.</p></article></body></html>"
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(clean_status, 202);
        let _ = settled(&router, &url_job).await;
        assert!(
            !stale_path.exists(),
            "stale exclusive asset must be removed from out/ on retry"
        );

        // P1-03 (R14): >10 MiB captured_html converts successfully and marks Compare original
        // `too_large` so on-demand `/original/capture` never performs an unauthenticated live fetch.
        let padding = "x".repeat(10 * 1024 * 1024 + 4096);
        let huge_html = format!(
            "<!doctype html><html><body><article><h1>Large Captured Page</h1><p>Readable summary.</p><div hidden>{padding}</div></article></body></html>"
        );
        let (huge_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{url_job}/items/i2/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": huge_html
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(huge_status, 202);
        let huge_done = settled(&router, &url_job).await;
        assert_eq!(huge_done["items"][1]["status"], "done", "{huge_done}");
        let (orig2_status, orig2) = call(
            &router,
            "GET",
            &format!("/api/jobs/{url_job}/items/i2/original"),
            &[],
        )
        .await;
        assert_eq!(orig2_status, 200, "{orig2}");
        assert_eq!(orig2["kind"], "none", "{orig2}");
        assert_eq!(orig2["reason"], "too_large", "{orig2}");
        let (cap_status, cap_desc) = send_trusted(
            "POST",
            &format!("/api/jobs/{url_job}/items/i2/original/capture"),
            None,
            String::new(),
        )
        .await;
        assert_eq!(cap_status, 200, "{cap_desc}");
        assert_eq!(cap_desc["reason"], "too_large", "{cap_desc}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn server_items_record_fetch_strategy_and_chain_across_convert_and_captured_retries() {
        use std::io::{Read, Write};

        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());

        let send_trusted = |method: &str, path: &str, ct: Option<&str>, body: String| {
            let router = router.clone();
            let mut req = HttpRequest::builder().method(method).uri(path);
            if let Some(ct) = ct {
                req = req.header("content-type", ct);
            }
            let mut req = req.body(Body::from(body)).unwrap();
            req.extensions_mut()
                .insert(crate::server::security::Trusted(true));
            async move {
                let response = router.oneshot(req).await.unwrap();
                let status = response.status().as_u16();
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                (
                    status,
                    serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                )
            }
        };

        // 1. Local file item omits both fetch_strategy and fetch_chain.
        let (status, created_file) = send_trusted(
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            job_form("notes.txt", r#"{"preset":"minimal"}"#),
        )
        .await;
        assert_eq!(status, 201, "{created_file}");
        let file_done = settled(&router, created_file["job_id"].as_str().unwrap()).await;
        assert_eq!(file_done["items"][0]["status"], "done");
        assert!(file_done["items"][0].get("fetch_strategy").is_none());
        assert!(file_done["items"][0].get("fetch_chain").is_none());
        assert!(file_done["items"][0].get("fetch_attempts").is_none());

        // 2. Live 127.0.0.1 HTTP URL succeeds with static strategy, ["static"] chain, and ok attempt.
        let ok_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let ok_port = ok_listener.local_addr().unwrap().port();
        let ok_server = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = ok_listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let body = "<!doctype html><html><head><title>Local Article</title></head><body><article><h1>Local Article</h1><p>This article has enough static body text for markitai extraction.</p></article></body></html>";
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        let ok_url = format!("http://127.0.0.1:{ok_port}/article");
        let ok_form = format!(
            "--edge\r\nContent-Disposition: form-data; name=\"urls\"\r\n\r\n[\"{ok_url}\"]\r\n--edge\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"preset\":\"minimal\",\"no_cache\":true}}\r\n--edge--\r\n"
        );
        let (status, created_ok) = send_trusted(
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            ok_form,
        )
        .await;
        assert_eq!(status, 201, "{created_ok}");
        let ok_job = created_ok["job_id"].as_str().unwrap().to_owned();
        let ok_done = settled(&router, &ok_job).await;
        ok_server.join().unwrap();
        assert_eq!(ok_done["items"][0]["status"], "done", "{ok_done}");
        assert_eq!(ok_done["items"][0]["fetch_strategy"], "static");
        assert_eq!(ok_done["items"][0]["fetch_chain"], json!(["static"]));
        assert_eq!(
            ok_done["items"][0]["fetch_attempts"],
            json!([{"strategy": "static", "outcome": "ok"}])
        );

        // Retrying a previously done URL with a failing live retry restores prior strategy+chain+attempts.
        let (retry_fail_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{ok_job}/items/i1/retry"),
            Some("application/json"),
            r#"{"operation":"retry","options":{"preset":"minimal","no_cache":true,"strategy":"static"}}"#.into(),
        )
        .await;
        assert_eq!(retry_fail_status, 202);
        let restored = settled(&router, &ok_job).await;
        assert_eq!(restored["items"][0]["status"], "done", "{restored}");
        assert!(restored["items"][0]["rerun_failure"].is_object());
        assert_eq!(restored["items"][0]["fetch_strategy"], "static");
        assert_eq!(restored["items"][0]["fetch_chain"], json!(["static"]));
        assert_eq!(
            restored["items"][0]["fetch_attempts"],
            json!([{"strategy": "static", "outcome": "ok"}])
        );

        // 3. Failed URL records fetch_chain + fetch_attempts without fetch_strategy, then
        //    captured_html preserves prior failure reasons and appends "builtin_browser" without duplicating.
        let dead_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = dead_listener.local_addr().unwrap().port();
        drop(dead_listener);
        let dead_url = format!("http://127.0.0.1:{dead_port}/blocked");
        let dead_form = format!(
            "--edge\r\nContent-Disposition: form-data; name=\"urls\"\r\n\r\n[\"{dead_url}\"]\r\n--edge\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"preset\":\"minimal\",\"no_cache\":true}}\r\n--edge--\r\n"
        );
        let (status, created_dead) = send_trusted(
            "POST",
            "/api/jobs",
            Some("multipart/form-data; boundary=edge"),
            dead_form,
        )
        .await;
        assert_eq!(status, 201, "{created_dead}");
        let dead_job = created_dead["job_id"].as_str().unwrap().to_owned();
        let failed_snap = settled(&router, &dead_job).await;
        assert_eq!(failed_snap["items"][0]["status"], "error", "{failed_snap}");
        assert!(failed_snap["items"][0].get("fetch_strategy").is_none());
        assert_eq!(failed_snap["items"][0]["fetch_chain"], json!(["static"]));
        let failed_attempts = failed_snap["items"][0]["fetch_attempts"]
            .as_array()
            .unwrap();
        assert_eq!(failed_attempts.len(), 1);
        assert_eq!(failed_attempts[0]["strategy"], "static");
        assert_eq!(failed_attempts[0]["outcome"], "failed");
        let static_fail_reason = failed_attempts[0]["reason"].as_str().unwrap().to_owned();
        assert!(!static_fail_reason.is_empty());

        // Failed captured_html retry on a failed URL preserves static reason and appends failed builtin_browser.
        let (empty_retry_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{dead_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": "<html><body></body></html>"
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(empty_retry_status, 202);
        let failed_again = settled(&router, &dead_job).await;
        assert_eq!(
            failed_again["items"][0]["status"], "error",
            "{failed_again}"
        );
        assert!(failed_again["items"][0].get("fetch_strategy").is_none());
        assert_eq!(
            failed_again["items"][0]["fetch_chain"],
            json!(["static", "builtin_browser"])
        );
        let again_attempts = failed_again["items"][0]["fetch_attempts"]
            .as_array()
            .unwrap();
        assert_eq!(again_attempts.len(), 2);
        assert_eq!(again_attempts[0]["strategy"], "static");
        assert_eq!(again_attempts[0]["outcome"], "failed");
        assert_eq!(again_attempts[0]["reason"], static_fail_reason);
        assert_eq!(again_attempts[1]["strategy"], "builtin_browser");
        assert_eq!(again_attempts[1]["outcome"], "failed");
        assert!(
            again_attempts[1]["reason"]
                .as_str()
                .is_some_and(|r| !r.is_empty())
        );

        // Succeeding captured_html retry after an earlier failed captured_html retry does NOT
        // double-append "builtin_browser", and preserves the prior static failure reason.
        let good_html = "<!doctype html><html><body><article><h1>Recovered</h1><p>Full article body captured by the built-in browser.</p></article></body></html>";
        let (ok_retry_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{dead_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": good_html
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(ok_retry_status, 202);
        let recovered = settled(&router, &dead_job).await;
        assert_eq!(recovered["items"][0]["status"], "done", "{recovered}");
        assert_eq!(recovered["items"][0]["fetch_strategy"], "builtin_browser");
        assert_eq!(
            recovered["items"][0]["fetch_chain"],
            json!(["static", "builtin_browser"])
        );
        assert_eq!(
            recovered["items"][0]["fetch_attempts"],
            json!([
                {"strategy": "static", "outcome": "failed", "reason": static_fail_reason},
                {"strategy": "builtin_browser", "outcome": "ok"}
            ])
        );

        // Retrying an already-done URL with captured_html starts a fresh [builtin_browser(ok)] trace.
        let (fresh_retry_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{dead_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": good_html
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(fresh_retry_status, 202);
        let fresh = settled(&router, &dead_job).await;
        assert_eq!(fresh["items"][0]["status"], "done", "{fresh}");
        assert_eq!(fresh["items"][0]["fetch_strategy"], "builtin_browser");
        assert_eq!(fresh["items"][0]["fetch_chain"], json!(["builtin_browser"]));
        assert_eq!(
            fresh["items"][0]["fetch_attempts"],
            json!([{"strategy": "builtin_browser", "outcome": "ok"}])
        );

        // Multi-hop failed URL with recorded per-step failure reasons preserves both reasons before builtin_browser.
        {
            let job = state.jobs.lock().unwrap().get(&dead_job).unwrap().clone();
            let mut data = job.data.lock().unwrap();
            data.items[0].status = "error".into();
            data.items[0].fetch_strategy = None;
            data.items[0].fetch_chain = vec!["static".into(), "playwright".into()];
            data.items[0].fetch_attempts = vec![
                markitai_core::FetchAttempt::failed(
                    "static",
                    Some("Page requires JavaScript rendering (empty shell)".into()),
                ),
                markitai_core::FetchAttempt::failed(
                    "playwright",
                    Some("HTTP 403: the site refused access".into()),
                ),
            ];
        }
        let (chain_retry_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{dead_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": good_html
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(chain_retry_status, 202);
        let multi = settled(&router, &dead_job).await;
        assert_eq!(multi["items"][0]["status"], "done", "{multi}");
        assert_eq!(multi["items"][0]["fetch_strategy"], "builtin_browser");
        assert_eq!(
            multi["items"][0]["fetch_chain"],
            json!(["static", "playwright", "builtin_browser"])
        );
        assert_eq!(
            multi["items"][0]["fetch_attempts"],
            json!([
                {
                    "strategy": "static",
                    "outcome": "failed",
                    "reason": "Page requires JavaScript rendering (empty shell)"
                },
                {
                    "strategy": "playwright",
                    "outcome": "failed",
                    "reason": "HTTP 403: the site refused access"
                },
                {
                    "strategy": "builtin_browser",
                    "outcome": "ok"
                }
            ])
        );

        // Legacy failed URL with fetch_chain only (no fetch_attempts) synthesizes prior failed
        // attempts and attaches summarized prior error to the last failed step before builtin_browser.
        {
            let job = state.jobs.lock().unwrap().get(&dead_job).unwrap().clone();
            let mut data = job.data.lock().unwrap();
            data.items[0].status = "error".into();
            data.items[0].error = Some(
                "HTTP 403 for https://example.test/blocked?token=secret: the site refused access"
                    .into(),
            );
            data.items[0].fetch_strategy = None;
            data.items[0].fetch_chain = vec!["static".into(), "playwright".into()];
            data.items[0].fetch_attempts.clear();
        }
        let (legacy_retry_status, _) = send_trusted(
            "POST",
            &format!("/api/jobs/{dead_job}/items/i1/retry"),
            Some("application/json"),
            serde_json::to_string(&json!({
                "operation": "retry",
                "options": { "preset": "minimal", "no_cache": true },
                "captured_html": good_html
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(legacy_retry_status, 202);
        let legacy_recovered = settled(&router, &dead_job).await;
        assert_eq!(
            legacy_recovered["items"][0]["status"], "done",
            "{legacy_recovered}"
        );
        assert_eq!(
            legacy_recovered["items"][0]["fetch_strategy"],
            "builtin_browser"
        );
        assert_eq!(
            legacy_recovered["items"][0]["fetch_chain"],
            json!(["static", "playwright", "builtin_browser"])
        );
        assert_eq!(
            legacy_recovered["items"][0]["fetch_attempts"],
            json!([
                {"strategy": "static", "outcome": "failed"},
                {
                    "strategy": "playwright",
                    "outcome": "failed",
                    "reason": "HTTP 403: the site refused access"
                },
                {"strategy": "builtin_browser", "outcome": "ok"}
            ])
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn record_attempt_validates_persists_emits_sse_and_replaces_idempotently() {
        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());

        let send = |trusted: bool, path: &str, body: String| {
            let router = router.clone();
            let mut req = HttpRequest::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap();
            req.extensions_mut()
                .insert(crate::server::security::Trusted(trusted));
            async move {
                let response = router.oneshot(req).await.unwrap();
                let status = response.status().as_u16();
                let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                (
                    status,
                    serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                )
            }
        };

        // Submit a file item and a failing URL item (dead local port on 127.0.0.1).
        let (file_status, created_file) = {
            let req = HttpRequest::builder()
                .method("POST")
                .uri("/api/jobs")
                .header("content-type", "multipart/form-data; boundary=edge")
                .body(Body::from(job_form("notes.txt", r#"{"preset":"minimal"}"#)))
                .unwrap();
            let mut req = req;
            req.extensions_mut()
                .insert(crate::server::security::Trusted(true));
            let response = router.clone().oneshot(req).await.unwrap();
            let status = response.status().as_u16();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap())
        };
        assert_eq!(file_status, 201);
        let file_job = created_file["job_id"].as_str().unwrap().to_owned();
        let _ = settled(&router, &file_job).await;

        let dead_port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let dead_url = format!("http://127.0.0.1:{dead_port}/blocked");
        let (url_status, created_url) = {
            let body = format!(
                "--edge\r\nContent-Disposition: form-data; name=\"urls\"\r\n\r\n{}\r\n--edge\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{{\"preset\":\"minimal\",\"no_cache\":true}}\r\n--edge--\r\n",
                json!([dead_url])
            );
            let mut req = HttpRequest::builder()
                .method("POST")
                .uri("/api/jobs")
                .header("content-type", "multipart/form-data; boundary=edge")
                .body(Body::from(body))
                .unwrap();
            req.extensions_mut()
                .insert(crate::server::security::Trusted(true));
            let response = router.clone().oneshot(req).await.unwrap();
            let status = response.status().as_u16();
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap())
        };
        assert_eq!(url_status, 201);
        let url_job = created_url["job_id"].as_str().unwrap().to_owned();
        let initial = settled(&router, &url_job).await;
        let initial_item = initial["items"][0].clone();
        assert_eq!(initial_item["status"], "error", "{initial}");
        let finished_at = initial_item["finished_at"].as_str().unwrap().to_owned();
        let initial_error = initial_item["error"].clone();
        let initial_error_code = initial_item["error_code"].clone();
        let path = format!("/api/jobs/{url_job}/items/i1/attempts");

        // Subscribe to SSE broadcast channel to verify ("item", ...) emission.
        let mut events_rx = state
            .jobs
            .lock()
            .unwrap()
            .get(&url_job)
            .unwrap()
            .events
            .subscribe();

        // Untrusted caller -> 403 remote_url_forbidden.
        let (st, err) = send(
            false,
            &path,
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!(
            (st, err["reason"].as_str()),
            (403, Some("remote_url_forbidden"))
        );

        // Unknown job / item -> 404.
        let (st, err) = send(
            true,
            "/api/jobs/000000000000/items/i1/attempts",
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!((st, err["reason"].as_str()), (404, Some("job_not_found")));
        let (st, err) = send(
            true,
            &format!("/api/jobs/{url_job}/items/i99/attempts"),
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!((st, err["reason"].as_str()), (404, Some("item_not_found")));

        // File item -> 422 invalid_attempt_body.
        let (st, err) = send(
            true,
            &format!("/api/jobs/{file_job}/items/i1/attempts"),
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!(
            (st, err["reason"].as_str()),
            (422, Some("invalid_attempt_body"))
        );

        // Validation errors -> 422 invalid_attempt_body.
        for bad in [
            "not-json".to_owned(),
            "[]".to_owned(),
            json!({"strategy":"playwright","outcome":"failed","code":"timeout"}).to_string(),
            json!({"strategy":"builtin_browser","outcome":"ok","code":"timeout"}).to_string(),
            json!({"strategy":"builtin_browser","outcome":"cancelled","code":"cancelled"}).to_string(),
            json!({"strategy":"builtin_browser","outcome":"failed","code":"invalid_url"}).to_string(),
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout","reason":"client text"}).to_string(),
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout","expected_finished_at":123}).to_string(),
        ] {
            let (st, err) = send(true, &path, bad.clone()).await;
            assert_eq!(
                (st, err["reason"].as_str()),
                (422, Some("invalid_attempt_body")),
                "{bad}"
            );
        }

        // Oversized body (>16 KiB) -> 413 request_too_large.
        let huge = json!({
            "strategy": "builtin_browser",
            "outcome": "failed",
            "code": "timeout",
            "expected_finished_at": "x".repeat(17 * 1024)
        })
        .to_string();
        let (st, err) = send(true, &path, huge).await;
        assert_eq!(
            (st, err["reason"].as_str()),
            (413, Some("request_too_large"))
        );

        // Stale expected_finished_at -> 409 stale_revision.
        let (st, err) = send(
            true,
            &path,
            json!({
                "strategy": "builtin_browser",
                "outcome": "failed",
                "code": "timeout",
                "expected_finished_at": "2020-01-01T00:00:00.000Z"
            })
            .to_string(),
        )
        .await;
        assert_eq!((st, err["reason"].as_str()), (409, Some("stale_revision")));

        // Every closed-enum code maps to its canonical server-owned reason and replaces idempotently.
        let expected_codes = [
            (
                "verification_required",
                "Verification required in built-in browser",
            ),
            (
                "navigation_failed",
                "Built-in browser could not load the page",
            ),
            ("timeout", "Built-in browser timed out"),
            ("cancelled", "Built-in browser capture cancelled"),
            ("empty", "Built-in browser returned no extractable content"),
            ("too_large", "Page exceeded the 50 MiB capture limit"),
            (
                "probe_failed",
                "Built-in browser could not inspect the page",
            ),
            (
                "extract_failed",
                "Built-in browser could not extract the page",
            ),
        ];
        for (code, expected_reason) in expected_codes {
            let (st, body) = send(
                true,
                &path,
                json!({
                    "strategy": "builtin_browser",
                    "outcome": "failed",
                    "code": code,
                    "expected_finished_at": finished_at
                })
                .to_string(),
            )
            .await;
            assert_eq!(st, 200, "{code}: {body}");
            assert_eq!(body["status"], "error");
            assert_eq!(body["error"], initial_error);
            assert_eq!(body["error_code"], initial_error_code);
            assert_eq!(body["finished_at"], json!(finished_at));
            assert!(body["output"].is_null());
            assert!(body["options"].is_object());
            let attempts = body["fetch_attempts"].as_array().unwrap();
            let last = attempts.last().unwrap();
            assert_eq!(
                last,
                &json!({
                    "strategy": "builtin_browser",
                    "outcome": "failed",
                    "code": code,
                    "reason": expected_reason
                })
            );
            // Trailing builtin_browser is replaced rather than duplicated across repeats.
            let bb_count = attempts
                .iter()
                .filter(|a| a["strategy"] == "builtin_browser")
                .count();
            assert_eq!(bb_count, 1, "{attempts:?}");
            assert_eq!(
                body["fetch_chain"].as_array().unwrap().last().unwrap(),
                "builtin_browser"
            );
            let (kind, ev) = events_rx.try_recv().expect("SSE item event emitted");
            assert_eq!(kind, "item");
            assert_eq!(
                ev["fetch_attempts"].as_array().unwrap().last().unwrap()["code"],
                code
            );
        }

        // Verify meta.json on disk stays FORMAT = 2 and has the persisted attempt.
        let meta_path = temp.path().join(&url_job).join("meta.json");
        let meta: Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        assert_eq!(meta["version"], 2);
        assert_eq!(
            meta["items"][0]["fetch_attempts"]
                .as_array()
                .unwrap()
                .last()
                .unwrap(),
            &json!({
                "strategy": "builtin_browser",
                "outcome": "failed",
                "code": "extract_failed",
                "reason": "Built-in browser could not extract the page"
            })
        );

        // persistence_error -> 409 persistence_failed; closing -> 503 shutting_down.
        {
            let job = state.jobs.lock().unwrap().get(&url_job).unwrap().clone();
            job.data.lock().unwrap().persistence_error = Some("disk fault".into());
        }
        let (st, err) = send(
            true,
            &path,
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!(
            (st, err["reason"].as_str()),
            (409, Some("persistence_failed"))
        );
        {
            let job = state.jobs.lock().unwrap().get(&url_job).unwrap().clone();
            job.data.lock().unwrap().persistence_error = None;
        }
        state.closing.store(true, Ordering::SeqCst);
        let (st, err) = send(
            true,
            &path,
            json!({"strategy":"builtin_browser","outcome":"failed","code":"timeout"}).to_string(),
        )
        .await;
        assert_eq!((st, err["reason"].as_str()), (503, Some("shutting_down")));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stopped_and_shutdown_items_are_told_apart_by_code() {
        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());
        // Holding the only file slot keeps the items waiting.
        let slot = state.file_slots.clone().acquire_owned().await.unwrap();
        let (_, created) = call(&router, "POST", "/api/jobs", &["a.txt", "b.txt"]).await;
        let id = created["job_id"].as_str().unwrap().to_owned();
        let cancel = format!("/api/jobs/{id}/cancel");
        let (status, reply) = call(&router, "POST", &cancel, &[]).await;
        assert_eq!((status, reply["stopping"].as_u64()), (202, Some(2)));
        drop(slot);
        let stopped = settled(&router, &id).await;
        for item in stopped["items"].as_array().unwrap() {
            assert_eq!(item["error_code"], "cancelled", "{item}");
            assert_eq!(item["error"], "cancelled (stopped by request)");
        }
        let (status, reply) = call(&router, "POST", &cancel, &[]).await;
        assert_eq!(
            (status, reply["reason"].as_str()),
            (409, Some("job_not_running"))
        );

        let slot = state.file_slots.clone().acquire_owned().await.unwrap();
        let (_, created) = call(&router, "POST", "/api/jobs", &["c.txt"]).await;
        let id = created["job_id"].as_str().unwrap().to_owned();
        state.closing.store(true, Ordering::SeqCst);
        state.shutdown.send_replace(true);
        drop(slot);
        let closed = settled(&router, &id).await;
        assert_eq!(closed["items"][0]["error_code"], "shutdown");
        assert_eq!(closed["items"][0]["error"], "cancelled (server shutdown)");
        let (status, reply) = call(&router, "POST", "/api/jobs", &["d.txt"]).await;
        assert_eq!(
            (status, reply["reason"].as_str()),
            (503, Some("shutting_down"))
        );
    }

    #[tokio::test]
    async fn malformed_requests_are_refused_in_the_services_own_words() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());
        const FORM: &str = "multipart/form-data; boundary=edge";
        let leaks = |value: &Value| {
            let text = value["detail"].as_str().unwrap_or_default().to_owned();
            for framework in ["boundary", "`", "line 1", "column", "expected", "serde"] {
                assert!(!text.contains(framework), "{framework} in {text}");
            }
            text
        };
        // Not a multipart body at all, and a multipart header without a boundary.
        for (content_type, body) in [
            (Some("application/json"), r#"{"urls":[]}"#),
            (Some("multipart/form-data"), "x"),
            (Some("text/plain"), "files"),
        ] {
            let (status, value) =
                send(&router, "POST", "/api/jobs", content_type, body.into()).await;
            assert_eq!(
                (status, value["reason"].as_str()),
                (400, Some("invalid_multipart")),
                "{value}"
            );
            assert!(leaks(&value).contains("multipart/form-data"));
            assert_eq!(value["code"], "bad_request");
        }
        // No body and no content type is an empty job, as for an empty form.
        let (status, value) = send(&router, "POST", "/api/jobs", None, String::new()).await;
        assert_eq!(
            (status, value["reason"].as_str()),
            (422, Some("empty_job")),
            "{value}"
        );
        // Options are named, never quoted from the parser.
        for (options, expected) in [
            (
                r#"{"bogus":true}"#,
                "unknown option 'bogus'; supported options: ",
            ),
            (r#"{"llm":"yes"}"#, "option 'llm' must be true or false"),
            ("{broken", "options must be a JSON object"),
            (
                r#"{"profile":"zz"}"#,
                "option 'profile' must be one of: rag, obsidian, okf",
            ),
        ] {
            let (status, value) = send(
                &router,
                "POST",
                "/api/jobs",
                Some(FORM),
                job_form("a.txt", options),
            )
            .await;
            assert_eq!(
                (status, value["reason"].as_str()),
                (422, Some("invalid_options")),
                "{options}: {value}"
            );
            assert!(leaks(&value).starts_with(expected), "{value}");
        }
        // The rejected uploads left nothing behind.
        let (_, jobs) = send(
            &router,
            "GET",
            "/api/jobs/000000000000",
            None,
            String::new(),
        )
        .await;
        assert_eq!(jobs["reason"], "job_not_found");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retry_bodies_are_validated_by_field_name() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());
        let (status, created) = call(&router, "POST", "/api/jobs", &["notes.xyz"]).await;
        assert_eq!(status, 201, "{created}");
        let id = created["job_id"].as_str().unwrap().to_owned();
        settled(&router, &id).await;
        let retry = format!("/api/jobs/{id}/items/i1/retry");
        for (body, reason, expected) in [
            (
                r#"{"bogus":1}"#,
                "invalid_retry_body",
                "unknown field 'bogus' in the retry body; supported fields: operation, options",
            ),
            (
                r#"{"operation":"fly"}"#,
                "invalid_retry_body",
                "operation must be 'retry' or 'enhance'",
            ),
            (
                "[1]",
                "invalid_retry_body",
                "retry body must be a JSON object",
            ),
            (
                "{oops",
                "invalid_retry_body",
                "retry body must be a JSON object",
            ),
            (
                r#"{"options":{"llm":1}}"#,
                "invalid_options",
                "option 'llm' must be true or false",
            ),
            (
                r#"{"options":{"nope":1}}"#,
                "invalid_options",
                "unknown option 'nope'; supported options: ",
            ),
        ] {
            let (status, value) = send(
                &router,
                "POST",
                &retry,
                Some("application/json"),
                body.into(),
            )
            .await;
            assert_eq!(
                (status, value["reason"].as_str()),
                (422, Some(reason)),
                "{body}: {value}"
            );
            assert!(
                value["detail"].as_str().unwrap().starts_with(expected),
                "{value}"
            );
            assert!(!value["detail"].as_str().unwrap().contains("line 1"));
        }
        // A well-formed body and the JSON null body are still accepted.
        for body in [r#"{"operation":"retry","options":{"llm":false}}"#, "null"] {
            let (status, value) = send(
                &router,
                "POST",
                &retry,
                Some("application/json"),
                body.into(),
            )
            .await;
            assert_eq!(status, 202, "{body}: {value}");
            settled(&router, &id).await;
        }
    }

    #[tokio::test]
    async fn request_errors_name_their_reason() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());
        for (method, path, status, code, reason) in [
            (
                "GET",
                "/api/jobs/000000000000",
                404,
                "not_found",
                "job_not_found",
            ),
            ("POST", "/api/jobs", 422, "invalid_request", "empty_job"),
            ("GET", "/api/elsewhere", 404, "not_found", "route_not_found"),
        ] {
            let (actual, value) = call(&router, method, path, &[]).await;
            assert_eq!(actual, status, "{path}: {value}");
            assert_eq!(value["code"], code, "{path}");
            assert_eq!(value["reason"], reason, "{path}");
            assert!(value["detail"].is_string(), "{path}");
        }
    }

    #[tokio::test]
    async fn history_is_newest_first_across_time_zones() {
        let temp = tempfile::tempdir().unwrap();
        let (_state, router) = service(temp.path());
        // A CLI history records local time with its offset, the server UTC.
        // Recent times: history expires seven days after a job finished.
        let base = chrono::Utc::now() - chrono::Duration::days(1);
        let at = |minutes: i64, hours: i32| {
            (base + chrono::Duration::minutes(minutes))
                .with_timezone(&chrono::FixedOffset::east_opt(hours * 3600).unwrap())
                .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
        };
        for (id, created) in [
            ("00000000000a", at(0, 8)),
            ("00000000000b", at(30, 0)),
            ("00000000000c", at(150, -5)),
        ] {
            let folder = temp.path().join(id);
            create_private_dir(&folder.join("out")).unwrap();
            std::fs::write(folder.join("out/notes.md"), id).unwrap();
            let item = json!({"item_id":"1","name":"notes.txt","kind":"url","status":"done",
                "output":"notes.md","output_name":"notes.md"});
            std::fs::write(
                folder.join("meta.json"),
                json!({"job_id":id,"created_at":created,"finished_at":created,
                    "status":"done","options":{"origin":"cli"},"items":[item]})
                .to_string(),
            )
            .unwrap();
        }
        let (status, entries) = call(&router, "GET", "/api/history", &[]).await;
        assert_eq!(status, 200, "{entries}");
        let order: Vec<_> = entries
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["job_id"].as_str().unwrap())
            .collect();
        // Newest instant first; text order would put the +08:00 job first.
        assert_eq!(order, ["00000000000c", "00000000000b", "00000000000a"]);
        // The archive names same-named jobs oldest first.
        let response = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/api/history/archive")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
        let mut folders = Vec::new();
        for index in 0..archive.len() {
            let mut file = archive.by_index(index).unwrap();
            let mut text = String::new();
            std::io::Read::read_to_string(&mut file, &mut text).unwrap();
            folders.push((file.name().unwrap().into_owned(), text));
        }
        folders.sort();
        assert_eq!(
            folders,
            [
                ("notes (2)/notes.md".to_owned(), "00000000000b".to_owned()),
                ("notes (3)/notes.md".to_owned(), "00000000000c".to_owned()),
                ("notes/notes.md".to_owned(), "00000000000a".to_owned()),
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn slow_item_deletion_does_not_stall_job_reads() {
        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());
        let id = "0123456789ab";
        let folder = temp.path().join(id);
        create_private_dir(&folder.join("out/assets")).unwrap();
        for name in ["a", "b"] {
            std::fs::write(folder.join(format!("out/{name}.md")), name).unwrap();
        }
        std::fs::write(folder.join("out/assets/images.json"), r#"{"images":[]}"#).unwrap();
        let item = |id: &str, name: &str| {
            json!({"item_id":id,"name":format!("https://example.test/{name}"),"kind":"url",
                "status":"done","output":format!("{name}.md"),"output_name":format!("{name}.md")})
        };
        std::fs::write(
            folder.join("meta.json"),
            json!({"job_id":id,"created_at":now(),"finished_at":now(),
                "status":"done","version":2,"options":{},"items":[item("1","a"),item("2","b")],
                "native_bases":{"1":"a","2":"b"}})
            .to_string(),
        )
        .unwrap();
        let (status, _) = call(&router, "GET", "/api/history", &[]).await;
        assert_eq!(status, 200);
        let job = state.jobs.lock().unwrap()[id].clone();
        // Another writer holds the image index lock, so the deletion waits on it.
        let staged = tempfile::tempdir().unwrap();
        let held =
            super::super::sidecar::prune(staged.path(), &folder.join("out"), &HashSet::new())
                .unwrap();
        assert_eq!(held.len(), 1);
        let deleting = tokio::spawn({
            let router = router.clone();
            async move { call(&router, "DELETE", &format!("/api/jobs/{id}/items/1"), &[]).await }
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while job.access.try_lock().is_ok() {
            assert!(
                std::time::Instant::now() < deadline,
                "deletion never started"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(job.access.try_lock().is_err(), "deletion is still waiting");
        assert!(job.data.try_lock().is_ok());
        let started = std::time::Instant::now();
        let (status, snapshot) = call(&router, "GET", &format!("/api/jobs/{id}"), &[]).await;
        assert_eq!(status, 200);
        assert_eq!(snapshot["items"].as_array().unwrap().len(), 2);
        let (status, _) = call(&router, "GET", "/api/history", &[]).await;
        assert_eq!(status, 200);
        // A read waiting for the deletion would wait until `held` goes; the bound
        // leaves room for a slow, loaded machine.
        assert!(started.elapsed() < Duration::from_secs(10));
        drop(held);
        let (status, _) = deleting.await.unwrap();
        assert_eq!(status, 204);
        let (_, snapshot) = call(&router, "GET", &format!("/api/jobs/{id}"), &[]).await;
        assert_eq!(snapshot["items"].as_array().unwrap().len(), 1);
        assert!(!folder.join("out/a.md").exists());
        assert!(folder.join("out/b.md").exists());
    }

    #[tokio::test]
    async fn untrusted_urls_part_rejected_immediately_and_url_lists_capped() {
        let temp = tempfile::tempdir().unwrap();
        let (state, _router) = service(temp.path());
        // Build a router WITHOUT Trusted(true) to simulate an untrusted caller.
        let untrusted = Router::new()
            .route("/api/jobs", post(create))
            .with_state(state.clone());
        let boundary = "b-urls-test";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"list.urls\"\r\n\r\nhttps://example.test/a\n\r\n--{boundary}--\r\n"
        );
        let request = HttpRequest::builder()
            .method("POST")
            .uri("/api/jobs")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap();
        let response = untrusted.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let payload: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(payload["reason"], "remote_url_forbidden");

        // Trusted caller uploading a `.urls` list with > MAX_ITEMS entries is rejected with 422.
        let trusted = Router::new()
            .route("/api/jobs", post(create))
            .layer(axum::middleware::from_fn(
                |mut req: Request, next: axum::middleware::Next| async move {
                    req.extensions_mut().insert(Trusted(true));
                    next.run(req).await
                },
            ))
            .with_state(state);
        let mut urls_body = String::new();
        for i in 0..=MAX_ITEMS {
            urls_body.push_str(&format!("https://example.test/{i}\n"));
        }
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"big.urls\"\r\n\r\n{urls_body}\r\n--{boundary}--\r\n"
        );
        let request = HttpRequest::builder()
            .method("POST")
            .uri("/api/jobs")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap();
        let response = trusted.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let payload: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(payload["reason"], "too_many_items");
    }

    #[tokio::test]
    async fn stalled_body_times_out_and_cancels_on_shutdown() {
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        // Never-ending body hits idle timeout.
        let stalled = Body::from_stream(stream::pending::<Result<axum::body::Bytes, Infallible>>());
        let err = read_body_with_timeout(
            stalled,
            1024,
            &mut shutdown_rx,
            Duration::from_millis(30),
            "too_large",
            "too large",
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::REQUEST_TIMEOUT);
        assert_eq!(err.reason, "invalid_multipart");

        // Shutdown interrupts a stalled body immediately.
        let stalled = Body::from_stream(stream::pending::<Result<axum::body::Bytes, Infallible>>());
        let waiter = tokio::spawn(async move {
            read_body_with_timeout(
                stalled,
                1024,
                &mut shutdown_rx,
                Duration::from_secs(60),
                "too_large",
                "too large",
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        shutdown_tx.send_replace(true);
        let err = waiter.await.unwrap().unwrap_err();
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.reason, "shutting_down");
    }

    #[tokio::test]
    async fn sse_events_rejects_stream_when_token_rotated_between_auth_and_handler() {
        let temp = tempfile::tempdir().unwrap();
        let (state, _router) = service(temp.path());
        let id = "0123456789cd";
        let job = Arc::new(Job::new(
            temp.path().join(id),
            JobData {
                id: id.into(),
                created_at: now(),
                finished_at: None,
                status: "running".into(),
                persistence_error: None,
                options: json!({}),
                items: vec![Item::new(1, "a.txt".into(), "file", None)],
                size: 0,
                bases: HashMap::new(),
                assets: HashMap::new(),
                item_options: HashMap::new(),
                transactions: Vec::new(),
                label: None,
                owner: None,
            },
        ));
        state.jobs.lock().unwrap().insert(id.into(), job);
        // Simulate auth middleware subscribing BEFORE token rotation.
        let pre_auth_gen = state.token_generation.subscribe();
        // Token is rotated/revoked before `events()` runs.
        state.token_generation.send_replace(1);
        let router = Router::new()
            .route("/api/jobs/{job_id}/events", get(events))
            .with_state(state);
        let mut request = HttpRequest::builder()
            .uri(format!("/api/jobs/{id}/events"))
            .body(Body::empty())
            .unwrap();
        request
            .extensions_mut()
            .insert(TokenGeneration(pre_auth_gen));
        let response = router.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn document_endpoint_rejects_oversized_document_with_413() {
        let temp = tempfile::tempdir().unwrap();
        let (state, _router) = service(temp.path());
        let id = "0123456789ef";
        let folder = temp.path().join(id);
        let docs_dir = folder.join("documents");
        create_private_dir(&docs_dir).unwrap();
        let mut item = Item::new(1, "big.txt".into(), "file", None);
        item.status = "done".into();
        let doc_path = docs_dir.join(format!("{}.json", item.item_id));
        let file = std::fs::File::create(&doc_path).unwrap();
        file.set_len(64 * 1024 * 1024 + 1).unwrap();
        let job = Arc::new(Job::new(
            folder,
            JobData {
                id: id.into(),
                created_at: now(),
                finished_at: Some(now()),
                status: "done".into(),
                persistence_error: None,
                options: json!({}),
                items: vec![item.clone()],
                size: 0,
                bases: HashMap::new(),
                assets: HashMap::new(),
                item_options: HashMap::new(),
                transactions: Vec::new(),
                label: None,
                owner: None,
            },
        ));
        state.jobs.lock().unwrap().insert(id.into(), job);
        let router = Router::new()
            .route(
                "/api/jobs/{job_id}/items/{item_id}/document",
                get(super::super::documents::document),
            )
            .with_state(state);
        let response = router
            .oneshot(
                HttpRequest::builder()
                    .uri(format!("/api/jobs/{id}/items/{}/document", item.item_id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let payload: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(payload["reason"], "result_too_large");
    }

    #[tokio::test]
    async fn patch_job_label_renames_persists_clears_and_validates() {
        let temp = tempfile::tempdir().unwrap();
        let (state, router) = service(temp.path());
        let id = "0123456789ee";
        let folder = temp.path().join(id);
        std::fs::create_dir_all(&folder).unwrap();
        let data = JobData {
            id: id.into(),
            created_at: now(),
            finished_at: Some(now()),
            status: "done".into(),
            persistence_error: None,
            options: json!({}),
            items: vec![
                Item::new(1, "https://example.com/a".into(), "url", None),
                Item::new(2, "https://example.com/b".into(), "url", None),
            ],
            size: 0,
            bases: HashMap::new(),
            assets: HashMap::new(),
            item_options: HashMap::new(),
            transactions: Vec::new(),
            label: None,
            owner: None,
        };
        store::persist(&folder, &data).unwrap();
        state
            .jobs
            .lock()
            .unwrap()
            .insert(id.into(), Arc::new(Job::new(folder.clone(), data)));

        // Rename to a valid trimmed label
        let res = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("PATCH")
                    .uri(format!("/api/jobs/{id}"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"label":"  12站回归测试  "}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["label"], "12站回归测试");
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(folder.join("meta.json")).unwrap())
                .unwrap();
        assert_eq!(saved["label"], "12站回归测试");

        // Clear via empty string
        let res = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("PATCH")
                    .uri(format!("/api/jobs/{id}"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"label":"   "}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 65536).await.unwrap()).unwrap();
        assert!(body["label"].is_null());

        // Reject control characters (422 invalid_label)
        let res = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("PATCH")
                    .uri(format!("/api/jobs/{id}"))
                    .header("content-type", "application/json")
                    .body(Body::from("{\"label\":\"bad\\nname\"}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["reason"], "invalid_label");

        // Reject unknown fields (422 invalid_json)
        let res = router
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("PATCH")
                    .uri(format!("/api/jobs/{id}"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"label":"ok","extra":1}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["reason"], "invalid_json");

        // Reject non-JSON content-type (422 json_required)
        let res = router
            .oneshot(
                HttpRequest::builder()
                    .method("PATCH")
                    .uri(format!("/api/jobs/{id}"))
                    .header("content-type", "text/plain")
                    .body(Body::from(r#"{"label":"ok"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["reason"], "json_required");
    }
}
