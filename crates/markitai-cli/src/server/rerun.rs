use super::{
    State, files, http,
    jobs::{self, Job},
    security::Trusted,
    store, transaction,
    types::{
        ApiError, ApiResult, FetchAttempt, Item, JobOptions, RerunFailure,
        RerunOperation as Operation, now,
    },
};
use crate::diagnostics::AttemptDiagnostics;
use axum::{
    Json,
    extract::{Path, Request, State as ExtractState},
    http::StatusCode,
};
use markitai_core::output::create_private_dir;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{self, Read},
    path::Path as FsPath,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// Strategy identifier recorded when a URL item is retried in-place from
/// browser-captured HTML (`captured_html`).
const BUILTIN_BROWSER_STRATEGY: &str = "builtin_browser";

/// Prior failed attempts to preserve before a `captured_html` retry on a failed
/// URL item. Falls back to synthesizing failed attempts from legacy `fetch_chain`
/// (attaching concise `prior.error` to the final failed entry) when `fetch_attempts`
/// was not recorded.
fn prior_failed_attempts(prior: &Item) -> Vec<FetchAttempt> {
    if prior.status != "error" {
        return Vec::new();
    }
    if !prior.fetch_attempts.is_empty() {
        return prior.fetch_attempts.clone();
    }
    if prior.fetch_chain.is_empty() {
        return Vec::new();
    }
    let last_index = prior.fetch_chain.len() - 1;
    let last_reason = prior
        .error
        .as_deref()
        .map(markitai_core::summarize_attempt_reason)
        .filter(|reason| !reason.is_empty());
    prior
        .fetch_chain
        .iter()
        .enumerate()
        .map(|(index, strategy)| {
            FetchAttempt::failed(
                strategy.clone(),
                if index == last_index {
                    last_reason.clone()
                } else {
                    None
                },
            )
        })
        .collect()
}

/// Ordered attempt trace for an in-place `captured_html` retry: preserves prior
/// failed steps when failing over from an errored URL item and appends (or
/// replaces a trailing) `builtin_browser` step without double-appending; starts
/// fresh with `[builtin_browser]` when retrying an already-completed URL item.
fn captured_html_attempts(prior: &Item, final_attempt: FetchAttempt) -> Vec<FetchAttempt> {
    let mut attempts = prior_failed_attempts(prior);
    if attempts
        .last()
        .is_some_and(|last| last.strategy == BUILTIN_BROWSER_STRATEGY)
    {
        *attempts.last_mut().unwrap() = final_attempt;
    } else {
        attempts.push(final_attempt);
    }
    attempts
}

/// Largest browser-captured HTML accepted on a URL item's in-place retry (50 MiB).
const MAX_CAPTURED_HTML_BYTES: usize = 50 * 1024 * 1024;
/// Maximum JSON wire payload accepted for trusted retries so a heavily JSON-escaped
/// 50 MiB HTML string never spuriously fails with 413 before decoding.
const MAX_CAPTURED_JSON_BODY_BYTES: usize = MAX_CAPTURED_HTML_BYTES * 2;
/// Process-wide cumulative RAM budget for queued browser-captured HTML retries (256 MiB).
const MAX_QUEUED_CAPTURED_HTML_BYTES: usize = 256 * 1024 * 1024;
/// Largest captured HTML kept as a Compare snapshot (matches `PageCapture::html` limit).
const MAX_SNAPSHOT_HTML_BYTES: usize = 10 * 1024 * 1024;

static QUEUED_CAPTURED_HTML_BYTES: AtomicUsize = AtomicUsize::new(0);

/// RAII reservation against `QUEUED_CAPTURED_HTML_BYTES`; always releases on drop
/// whether the queued retry completes, fails, is cancelled, or shuts down.
struct CapturedHtmlBudget {
    bytes: usize,
}

impl CapturedHtmlBudget {
    fn reserve(bytes: usize) -> Result<Self, ApiError> {
        let mut current = QUEUED_CAPTURED_HTML_BYTES.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(bytes);
            if next > MAX_QUEUED_CAPTURED_HTML_BYTES {
                return Err(ApiError::new(
                    503,
                    "render_busy",
                    "too many captured HTML retries are queued; retry shortly",
                ));
            }
            match QUEUED_CAPTURED_HTML_BYTES.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(Self { bytes }),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for CapturedHtmlBudget {
    fn drop(&mut self) {
        if self.bytes > 0 {
            QUEUED_CAPTURED_HTML_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

/// Strip executable `<script>...</script>` blocks and form field values (`<input value=...>`
/// / `<textarea>...</textarea>`) from the persisted Compare snapshot copy so embedded auth
/// tokens, CSRF nonces, or inline JS state are not written to disk or exported in `.zip`
/// archives (Compare iframes already run with scripts disabled via CSP sandbox).
fn sanitize_snapshot_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'<' {
            let rest = &html[i..];
            if starts_with_tag_ci(rest, "<script") {
                if let Some(end) = find_closing_tag_ci(rest, "</script") {
                    i += end;
                    continue;
                }
            } else if starts_with_tag_ci(rest, "<textarea") {
                if let Some(open_end) = find_tag_end(rest) {
                    out.push_str(&rest[..open_end]);
                    if let Some(close_rel) = find_closing_tag_ci(&rest[open_end..], "</textarea") {
                        out.push_str("</textarea>");
                        i += open_end + close_rel;
                        continue;
                    }
                    i += open_end;
                    continue;
                }
            } else if starts_with_tag_ci(rest, "<input")
                && let Some(tag_end) = find_tag_end(rest)
            {
                let stripped = strip_value_attribute(&rest[..tag_end]);
                out.push_str(&stripped);
                i += tag_end;
                continue;
            }
        }
        let next = html[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&html[i..i + next]);
        i += next;
    }
    out
}

fn starts_with_tag_ci(s: &str, prefix: &str) -> bool {
    if s.len() < prefix.len()
        || !s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
    {
        return false;
    }
    matches!(
        s.as_bytes().get(prefix.len()).copied(),
        None | Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')
    )
}

fn find_tag_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    for (idx, &b) in bytes.iter().enumerate() {
        match quote {
            Some(q) if b == q => quote = None,
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(idx + 1),
            _ => {}
        }
    }
    None
}

fn find_closing_tag_ci(s: &str, close_prefix: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let plen = close_prefix.len();
    let mut pos = 0usize;
    while pos + plen <= bytes.len() {
        if bytes[pos] == b'<' && starts_with_tag_ci(&s[pos..], close_prefix) {
            if let Some(rel_end) = s[pos..].find('>') {
                return Some(pos + rel_end + 1);
            }
            return Some(bytes.len());
        }
        pos += 1;
    }
    None
}

fn strip_value_attribute(tag: &str) -> String {
    let bytes = tag.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        if i > 0
            && bytes[i - 1].is_ascii_whitespace()
            && i + 5 <= len
            && bytes[i..i + 5].eq_ignore_ascii_case(b"value")
        {
            let mut j = i + 5;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < len && bytes[j] == b'=' {
                j += 1;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let q = bytes[j];
                    j += 1;
                    while j < len && bytes[j] != q {
                        j += 1;
                    }
                    if j < len {
                        j += 1;
                    }
                } else {
                    while j < len
                        && !bytes[j].is_ascii_whitespace()
                        && bytes[j] != b'>'
                        && bytes[j] != b'/'
                    {
                        j += 1;
                    }
                }
                i = j;
                continue;
            }
        }
        let next = tag[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&tag[i..i + next]);
        i += next;
    }
    out
}

#[derive(Default)]
struct RetryBody {
    options: Option<JobOptions>,
    operation: Operation,
    captured_html: Option<String>,
}
fn invalid_body(detail: impl Into<String>) -> ApiError {
    ApiError::new(422, "invalid_retry_body", detail)
}
impl RetryBody {
    /// Read the optional JSON body. Problems are named in the service's own words;
    /// a parser's position-in-text message is never passed on.
    fn parse(bytes: &[u8]) -> ApiResult<Self> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|_| invalid_body("retry body must be a JSON object"))?;
        let map = match value {
            Value::Null => return Ok(Self::default()),
            Value::Object(map) => map,
            _ => return Err(invalid_body("retry body must be a JSON object")),
        };
        if let Some(unknown) = map
            .keys()
            .find(|key| !["operation", "options", "captured_html"].contains(&key.as_str()))
        {
            let shown: String = unknown.chars().take(48).collect();
            return Err(invalid_body(format!(
                "unknown field '{shown}' in the retry body; supported fields: operation, options, captured_html"
            )));
        }
        let operation = match map.get("operation") {
            None | Some(Value::Null) => Operation::Retry,
            Some(Value::String(name)) if name == "retry" => Operation::Retry,
            Some(Value::String(name)) if name == "enhance" => Operation::Enhance,
            Some(_) => return Err(invalid_body("operation must be 'retry' or 'enhance'")),
        };
        let options = match map.get("options") {
            None | Some(Value::Null) => None,
            Some(options) => Some(JobOptions::from_value(options.clone())?),
        };
        let captured_html = match map.get("captured_html") {
            None | Some(Value::Null) => None,
            Some(Value::String(html)) => {
                if html.trim().is_empty() {
                    return Err(invalid_body("captured_html must not be empty"));
                }
                if html.len() > MAX_CAPTURED_HTML_BYTES {
                    return Err(ApiError::new(
                        413,
                        "request_too_large",
                        "captured_html exceeds the 50 MiB limit",
                    ));
                }
                Some(html.clone())
            }
            Some(_) => return Err(invalid_body("captured_html must be a string")),
        };
        if captured_html.is_some() && operation != Operation::Retry {
            return Err(invalid_body(
                "captured_html is only supported for 'retry', not 'enhance'",
            ));
        }
        Ok(Self {
            options,
            operation,
            captured_html,
        })
    }
}
impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Retry => "retry",
            Self::Enhance => "enhance",
        }
    }
    fn diagnostic_operation(self) -> crate::diagnostics::Operation {
        match self {
            Self::Retry => crate::diagnostics::Operation::Retry,
            Self::Enhance => crate::diagnostics::Operation::Enhance,
        }
    }
}
pub(super) struct Work {
    index: usize,
    prior: Item,
    prior_options: Value,
    cfg: Value,
    base: String,
    operation: Operation,
    runtime: Arc<markitai_core::LlmRuntime>,
    explicit: Option<String>,
    captured_html: Option<String>,
    _captured_budget: Option<CapturedHtmlBudget>,
}

pub(super) async fn retry(
    ExtractState(state): ExtractState<Arc<State>>,
    Path((id, item_id)): Path<(String, String)>,
    request: Request,
) -> ApiResult<(StatusCode, Json<Value>)> {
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
    let admin = request.extensions().get::<super::security::Principal>()
        == Some(&super::security::Principal::Admin);
    let mut shutdown = state.shutdown.subscribe();
    let max_body = if trusted {
        MAX_CAPTURED_JSON_BODY_BYTES
    } else {
        1024 * 1024
    };
    let bytes = http::read_body_bounded(
        request.into_body(),
        max_body,
        &mut shutdown,
        "request_too_large",
        "retry body exceeds limit",
    )
    .await?;
    let body = RetryBody::parse(&bytes)?;
    if body.captured_html.is_some() && !trusted {
        return Err(ApiError::new(
            403,
            "remote_url_forbidden",
            "captured HTML retry requires loopback or token authentication",
        ));
    }
    let captured_budget = match &body.captured_html {
        Some(html) => Some(CapturedHtmlBudget::reserve(html.len())?),
        None => None,
    };
    let job = http::registered(&state, &id).await?;
    // Run retry admission and drainer execution atomically inside a tracked
    // server task so dropping the HTTP request future can never leave
    // `retry_draining == true` or `job.active >= 1` without a drainer.
    let (tx, rx) = tokio::sync::oneshot::channel();
    let task_state = state.clone();
    let task_job = job.clone();
    let task = crate::task::spawn(async move {
        let admission_state = task_state.clone();
        let admission_job = task_job.clone();
        let admitted = crate::task::blocking(move || {
            let job = admission_job;
            let state = admission_state;
            let _access = job.access.lock().unwrap();
            if state.closing.load(Ordering::SeqCst) {
                return Err(ApiError::new(
                    503,
                    "shutting_down",
                    "server is shutting down",
                ));
            }
            if !state
                .jobs
                .lock()
                .unwrap()
                .get(&id)
                .is_some_and(|known| Arc::ptr_eq(known, &job))
            {
                return Err(ApiError::new(404, "job_not_found", "job not found"));
            }
            let mut data = job.data.lock().unwrap();
            if data.persistence_error.is_some() {
                return Err(ApiError::new(
                    409,
                    "persistence_failed",
                    "job persistence failed; restart to recover before retrying",
                ));
            }
            let index = data
                .items
                .iter()
                .position(|i| i.item_id == item_id)
                .ok_or_else(|| ApiError::new(404, "item_not_found", "item not found"))?;
            let prior = data.items[index].clone();
            // Restoring a prior successful result must restore its repeat selections too.
            let mut prior_options = data
                .item_options
                .get(&item_id)
                .unwrap_or(&data.options)
                .clone();
            if let Some(fields) = prior_options.as_object_mut() {
                fields.remove("remote_processing");
            }
            if prior.skip_reason.as_deref() == Some("pending_batch") {
                return Err(ApiError::new(
                    409,
                    "batch_pending",
                    "provider batch enhancement is pending; collect that batch before retrying or enhancing this item",
                ));
            }
            if !["done", "error"].contains(&prior.status.as_str())
                || job.retry_pending.lock().unwrap().contains(&item_id)
            {
                return Err(ApiError::new(
                    409,
                    "item_busy",
                    "item has not reached a terminal state yet; retry when done",
                ));
            }
            if !prior.retryable {
                return Err(ApiError::new(
                    409,
                    "not_retryable",
                    "file items recorded from a CLI run cannot be retried or enhanced here; run the markitai CLI on the file again",
                ));
            }
            if prior.kind == "file" {
                if body.captured_html.is_some() {
                    return Err(invalid_body(
                        "captured_html is only supported for URL items",
                    ));
                }
                store::safe_file(&job.folder.join("uploads"), &prior.name).map_err(|_| {
                    ApiError::new(
                        404,
                        "upload_missing",
                        "original upload is no longer on disk",
                    )
                })?;
            } else if prior.kind == "url" {
                if !trusted {
                    return Err(ApiError::new(
                        403,
                        "remote_url_forbidden",
                        "URL conversion requires loopback or token authentication; safe remote URL fetching is not yet available",
                    ));
                }
                if prior.address.is_none() && prior.address_withheld {
                    return Err(ApiError::new(
                        409,
                        "no_source",
                        "the URL carried credentials, which are not kept after the server restarts; submit the URL again",
                    ));
                }
                let parsed = url::Url::parse(prior.source_address())
                    .map_err(|_| ApiError::new(422, "invalid_url", "invalid URL"))?;
                if !["http", "https"].contains(&parsed.scheme()) || parsed.host_str().is_none() {
                    return Err(ApiError::new(
                        422,
                        "unsupported_url_scheme",
                        "URLs must use http or https",
                    ));
                }
            } else {
                return Err(ApiError::new(
                    409,
                    "no_source",
                    "item has no supported original source",
                ));
            }
            let explicit_options = body.options.is_some();
            let mut opts = match body.options {
                Some(opts) => opts,
                None => {
                    let saved = data.item_options.get(&item_id).unwrap_or(&data.options);
                    let mut known = serde_json::to_value(JobOptions::default()).unwrap();
                    if let Some(fields) = saved.as_object() {
                        for (key, value) in fields {
                            if let Some(target) = known.get_mut(key) {
                                *target = value.clone();
                            }
                        }
                    }
                    serde_json::from_value(known).map_err(|_| {
                        ApiError::new(422, "invalid_options", "saved item options are invalid")
                    })?
                }
            };
            // Older histories may contain a previous confirmation; never reuse it.
            if !explicit_options {
                opts.remote_processing = None;
            }
            // "enhance" asks for the model: an item converted without one (preset minimal,
            // "llm": false) is exactly the one to enhance, unless this request turns it off.
            if body.operation == Operation::Enhance {
                if explicit_options && opts.llm == Some(false) {
                    return Err(ApiError::new(
                        409,
                        "llm_unavailable",
                        "LLM enhancement needs the LLM, which these options turn off (\"llm\": false)",
                    ));
                }
                opts.llm = Some(true);
            }
            if body.captured_html.is_some() && opts.screenshot_only == Some(true) {
                return Err(invalid_body(
                    "captured_html cannot be combined with screenshot_only",
                ));
            }
            let configuration = state.conversion_config(job.owner.as_deref());
            // Checked by the job's owner: an admin's retry of a user's job keeps its rules.
            let mut cfg =
                opts.config_for_request(&configuration, trusted && admin, job.owner.is_some())?;
            // Options inherited from the item are the caller's earlier choice and keep the
            // core's failure policy; a request that names model processing now needs a model now.
            if explicit_options && body.operation == Operation::Retry {
                opts.require_model(&configuration, &cfg)?;
            }
            if body.operation == Operation::Enhance
                && (cfg["llm"]["enabled"] != true
                    || !super::settings::llm_capabilities(&cfg).routable)
            {
                return Err(ApiError::new(
                    409,
                    "llm_unavailable",
                    "LLM enhancement is unavailable; enable a routable LLM first",
                ));
            }
            let base = files::exclusive_item_base(&data, &prior)?;
            let runtime = job
                .runtime
                .get_or_init(|| {
                    Arc::new(
                        markitai_core::LlmRuntime::new(
                            cfg["llm"]["concurrency"].as_u64().unwrap_or(10).max(1) as usize,
                        )
                        .expect("validated LLM concurrency"),
                    )
                })
                .clone();
            cfg["output"]["on_conflict"] = json!("overwrite");
            cfg["output"]["filename"] = json!(format!("{base}.md"));
            if body.operation == Operation::Retry {
                let inherited = data.options.clone();
                let ids = data
                    .items
                    .iter()
                    .map(|i| i.item_id.clone())
                    .collect::<Vec<_>>();
                for id in ids {
                    data.item_options
                        .entry(id)
                        .or_insert_with(|| inherited.clone());
                }
                // The retry is this item's: the job keeps telling what the submission asked for.
                let mut options = opts.saved();
                options["settings"] = json!(crate::job_settings::of(&cfg));
                data.item_options.insert(item_id.clone(), options);
            } else {
                // Enhance keeps the item's repeat selections; what it ran with is told apart.
                let mut options = data
                    .item_options
                    .get(&item_id)
                    .unwrap_or(&data.options)
                    .clone();
                if let Some(fields) = options.as_object_mut() {
                    fields.insert("settings".into(), json!(crate::job_settings::of(&cfg)));
                }
                data.item_options.insert(item_id.clone(), options);
            }
            data.bases.insert(item_id.clone(), base.clone());
            let job_id = data.id.clone();
            let item = &mut data.items[index];
            item.status = "queued".into();
            item.error = None;
            item.error_code = None;
            item.output = None;
            item.duration_ms = None;
            item.finished_at = None;
            item.cost_usd = None;
            item.pricing = None;
            item.diagnostics = None;
            item.rerun_failure = None;
            item.llm_enhanced = false;
            item.operation = body.operation.name().into();
            item.skipped = false;
            item.skip_reason = None;
            item.set_warnings(Vec::new());
            item.models.clear();
            item.page_sources.clear();
            item.fetch_strategy = None;
            item.fetch_chain.clear();
            item.fetch_attempts.clear();
            item.remote_processing = opts
                .remote_disclosure()
                .or_else(|| prior.remote_processing.clone());
            let created = json!({"job_id":job_id,"items":[item.created()]});
            let payload = json!(item);
            data.status = "running".into();
            data.finished_at = None;
            data.persistence_error = None;
            job.active.fetch_add(1, Ordering::SeqCst);
            job.retry_pending.lock().unwrap().insert(item_id);
            let _ = job.events.send(("item", payload));
            let _ = job.events.send(("job", data.progress()));
            let mut queue = job.retry_queue.lock().unwrap();
            queue.push_back(Work {
                index,
                prior,
                prior_options,
                cfg,
                base,
                operation: body.operation,
                runtime,
                explicit: opts.strategy,
                captured_html: body.captured_html,
                _captured_budget: captured_budget,
            });
            let drain = !job.retry_draining.swap(true, Ordering::SeqCst);
            Ok((created, drain))
        })
        .await
        .map_err(ApiError::internal);
        let drain = match admitted {
            Ok(Ok((created, drain))) => {
                let _ = tx.send(Ok(created));
                drop(admission);
                drain
            }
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
        if drain {
            loop {
                let work = {
                    let mut queue = task_job.retry_queue.lock().unwrap();
                    let work = queue.pop_front();
                    if work.is_none() {
                        task_job.retry_draining.store(false, Ordering::SeqCst);
                    }
                    work
                };
                let Some(work) = work else { break };
                run(task_state.clone(), task_job.clone(), work).await;
                jobs::complete(&task_state, task_job.clone()).await;
            }
        }
    });
    state.tasks.lock().unwrap().push(task);
    let created = rx
        .await
        .map_err(|_| ApiError::internal("retry admission task ended unexpectedly"))??;
    Ok((StatusCode::ACCEPTED, Json(created)))
}

fn equal_files(left: &FsPath, right: &FsPath) -> io::Result<bool> {
    let mut a = fs::File::open(left)?;
    let mut b = fs::File::open(right)?;
    if a.metadata()?.len() != b.metadata()?.len() {
        return Ok(false);
    }
    let mut x = [0u8; 65536];
    let mut y = [0u8; 65536];
    loop {
        let n = a.read(&mut x)?;
        if n == 0 {
            return Ok(true);
        }
        b.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
    }
}

async fn run(state: Arc<State>, job: Arc<Job>, work: Work) {
    let slots = if work.prior.kind == "url" {
        state.url_slots.clone()
    } else {
        state.file_slots.clone()
    };
    let mut closing = state.shutdown.subscribe();
    let permit = if state.closing.load(Ordering::SeqCst) {
        None
    } else {
        tokio::select! {biased;_=closing.changed()=>None,permit=slots.acquire_owned()=>permit.ok()}
    };
    if permit.is_none() || state.closing.load(Ordering::SeqCst) {
        failed(
            &job,
            work.index,
            &work.prior,
            &work.prior_options,
            RerunFailure::new(
                work.operation,
                "shutdown",
                "cancelled (server shutdown)".into(),
            ),
            0,
            None,
            Vec::new(),
        );
        return;
    }
    {
        let mut data = job.data.lock().unwrap();
        data.items[work.index].status = "running".into();
        let _ = job.events.send(("item", json!(data.items[work.index])));
    }
    let worker = job.clone();
    let fallback = (
        work.index,
        work.prior.clone(),
        work.operation,
        work.prior_options.clone(),
    );
    // Read before the job moves into the blocking task.
    let public_only = job.owner.is_some();
    let result = crate::task::blocking(move || {
        let _permit = permit;
        let started = Instant::now();
        let mut attempt_usage = markitai_core::ConversionUsage::default();
        let mut attempt_fetch_attempts: Vec<FetchAttempt> = Vec::new();
        let result = (|| -> ApiResult<()> {
            let stage = transaction::stage(&worker.folder).map_err(ApiError::internal)?;
            let out = stage.path().join("out");
            create_private_dir(&out).map_err(ApiError::internal)?;
            let source = if work.prior.kind == "url" {
                work.prior.source_address().to_owned()
            } else {
                store::safe_file(&worker.folder.join("uploads"), &work.prior.name)?
                    .to_string_lossy()
                    .into_owned()
            };
            let browser_runtime = markitai_core::BrowserRuntime::new(1)
                .map_err(ApiError::internal)?
                .keeping_compare_screenshots();
            let explicit = work.explicit.as_deref();
            let explicit_remote_consent = work
                .cfg
                .pointer("/fetch/_remote_consent_explicit")
                .and_then(Value::as_bool);
            let options = markitai_core::ConvertOptions {
                output_dir: Some(out.clone()),
                config: Some(work.cfg.clone()),
                ..Default::default()
            };
            let context = markitai_core::ConvertContext {
                explicit_fetch_strategy: explicit,
                llm_runtime: Some(&work.runtime),
                browser_runtime: Some(&browser_runtime),
                // A rerun publishes into its job folder.
                stdout_assets: None,
                // A user token's URL rerun stays on public addresses too,
                // and uses no remote service.
                public_only,
                remote_services_refused: public_only,
                explicit_remote_consent,
            };
            // A URL's newly kept page, its screenshots' blocks and compare
            // screenshots replace the old ones with the result, when the
            // attempt kept any.
            let kept =
                work.prior.kind == "url" && super::snapshots::names(&work.prior.item_id).is_some();
            let staged = stage.path().join("snapshots");
            let attempt = if let Some(captured_html) = &work.captured_html {
                let captured_path = stage.path().join(format!("{}.html", work.base));
                fs::write(&captured_path, captured_html.as_bytes()).map_err(ApiError::internal)?;
                let captured_source = captured_path.to_string_lossy().into_owned();
                let attempt = markitai_core::convert_with_context_detailed(
                    &captured_source,
                    options,
                    context,
                );
                // Remove raw captured HTML immediately so it never lingers in transaction stage.
                let _ = fs::remove_file(&captured_path);
                if kept && attempt.is_ok() {
                    create_private_dir(&staged).map_err(ApiError::internal)?;
                    let mut capture = markitai_core::page_capture::PageCapture::default();
                    let html_too_large = captured_html.len() > MAX_SNAPSHOT_HTML_BYTES;
                    if !html_too_large {
                        let sanitized = sanitize_snapshot_html(captured_html);
                        if sanitized.len() <= MAX_SNAPSHOT_HTML_BYTES {
                            capture.html = Some(sanitized);
                        }
                    }
                    capture.page = Some(markitai_core::page_capture::page_quality(
                        work.prior.source_address(),
                        captured_html,
                    ));
                    let screenshots = attempt
                        .as_ref()
                        .is_ok_and(|result| !result.screenshots.is_empty());
                    super::snapshots::keep_captured(
                        &staged,
                        &work.prior.item_id,
                        &capture,
                        screenshots,
                        html_too_large,
                    );
                }
                attempt
            } else if kept {
                create_private_dir(&staged).map_err(ApiError::internal)?;
                let mut capture = markitai_core::page_capture::PageCapture::default();
                let attempt = markitai_core::convert_with_page_capture(
                    &source,
                    options,
                    context,
                    &mut capture,
                );
                let screenshots = attempt
                    .as_ref()
                    .is_ok_and(|result| !result.screenshots.is_empty());
                super::snapshots::keep(&staged, &work.prior.item_id, &capture, screenshots);
                attempt
            } else {
                markitai_core::convert_with_context_detailed(&source, options, context)
            };
            let converted = match attempt {
                Ok(result) => {
                    // Later checks and file publication can fail after the provider completed.
                    attempt_usage = result.usage.clone();
                    if work.captured_html.is_none() && work.prior.kind == "url" {
                        attempt_fetch_attempts = result.fetch_attempts().to_vec();
                    }
                    result
                }
                Err(failure)
                    if matches!(&failure.error, markitai_core::Error::ImageOnly(_))
                        && work.operation == Operation::Retry =>
                {
                    let mut data = worker.data.lock().unwrap();
                    let item = &mut data.items[work.index];
                    item.status = "done".into();
                    item.skipped = true;
                    item.skip_reason = Some("image_only".into());
                    item.error = Some("skipped (image_only)".into());
                    item.fetch_strategy = None;
                    if work.prior.kind == "url" {
                        let attempts = if work.captured_html.is_some() {
                            captured_html_attempts(
                                &work.prior,
                                FetchAttempt::failed(
                                    BUILTIN_BROWSER_STRATEGY,
                                    Some(markitai_core::summarize_attempt_reason(
                                        &failure.error.to_string(),
                                    )),
                                ),
                            )
                        } else {
                            failure.fetch_attempts
                        };
                        item.fetch_chain = markitai_core::fetch_chain_from_attempts(&attempts);
                        item.fetch_attempts = attempts;
                    } else {
                        item.fetch_chain.clear();
                        item.fetch_attempts.clear();
                    }
                    item.diagnostics = AttemptDiagnostics::completed(
                        work.operation.diagnostic_operation(),
                        failure.usage,
                    );
                    item.duration_ms =
                        Some(started.elapsed().as_millis().min(u64::MAX as u128) as u64);
                    item.finished_at = Some(now());
                    worker
                        .retry_pending
                        .lock()
                        .unwrap()
                        .remove(&work.prior.item_id);
                    let _ = worker.events.send(("item", json!(item)));
                    let _ = worker.events.send(("job", data.progress()));
                    return Ok(());
                }
                Err(failure) => {
                    attempt_usage = failure.usage;
                    if work.captured_html.is_none() && work.prior.kind == "url" {
                        attempt_fetch_attempts = failure.fetch_attempts;
                    }
                    return Err(ApiError::new(
                        500,
                        failure.error.code(),
                        failure.error.to_string(),
                    ));
                }
            };
            if work.operation == Operation::Enhance
                && (converted.llm_output_path.is_none() || converted.skip_reason.is_some())
            {
                return Err(ApiError::new(
                    500,
                    "enhancement_failed",
                    "LLM enhancement did not produce an enhanced result",
                ));
            }
            let relative = |path: &FsPath| store::relpath(path, &out);
            let selected = converted
                .llm_output_path
                .as_deref()
                .or(converted.output_path.as_deref())
                .and_then(relative);
            if selected.is_none() {
                return Err(ApiError::new(
                    500,
                    "no_output",
                    "conversion produced no output",
                ));
            }
            let document = super::documents::render(
                &work.prior.name,
                &converted,
                &out,
                Some(started.elapsed().as_secs_f64()),
            );
            let mut beside = None;
            let mut unwritten = None;
            if super::documents::wanted(&work.cfg, &converted) {
                match super::documents::write_beside(&out, &work.base, &document) {
                    Ok(name) => beside = Some(name),
                    Err(error) => unwritten = Some(super::documents::unwritten(error)),
                }
            }
            let mut replacements = store::files(&out)
                .map_err(ApiError::internal)?
                .into_iter()
                .map(|(name, path)| (format!("out/{name}"), path))
                .collect::<Vec<_>>();
            // File work runs under the job's access lock only. Admission,
            // finalization and deletion take it too; conversions still running
            // change only their own rows, so the data lock is taken briefly.
            let _access = worker.access.lock().unwrap();
            let snapshot = worker.data.lock().unwrap().clone();
            let _sidecar_locks = super::sidecar::prepare(&out, &worker.folder.join("out"))
                .map_err(ApiError::internal)?;
            replacements.retain(|(name, _)| files::public_member(name));
            let mut shared = HashSet::new();
            for sibling in snapshot
                .items
                .iter()
                .filter(|i| i.item_id != work.prior.item_id)
            {
                shared.extend(files::owned_files(&worker.folder, &snapshot, sibling)?);
            }
            let mut retained = Vec::new();
            for (name, path) in replacements.drain(..) {
                let raw = name.strip_prefix("out/").unwrap();
                if shared.contains(raw) {
                    let existing = store::safe_file(&worker.folder.join("out"), raw)?;
                    if !equal_files(&existing, &path).map_err(ApiError::internal)? {
                        return Err(ApiError::new(
                            409,
                            "output_conflict",
                            "retry would replace another item's artifact",
                        ));
                    }
                } else {
                    retained.push((name, path));
                }
            }
            let mut removal_set = HashSet::new();
            let mut removals = Vec::new();
            let mut push_removal = |rel_from_job: String| {
                if removal_set.insert(rel_from_job.clone()) {
                    removals.push(rel_from_job);
                }
            };
            let stale = format!("{}.llm.md", work.base);
            if converted.llm_output_path.is_none()
                && !shared.contains(&stale)
                && store::safe_file(&worker.folder.join("out"), &stale).is_ok()
            {
                push_removal(format!("out/{stale}"));
            }
            // A result published without its document JSON drops the old one.
            let stale = super::documents::beside_name(&work.base);
            if beside.is_none()
                && !shared.contains(&stale)
                && store::safe_file(&worker.folder.join("out"), &stale).is_ok()
            {
                push_removal(format!("out/{stale}"));
            }
            // Remove any prior item-exclusive outputs/assets/screenshots no longer produced
            // by the new attempt so stale files cannot linger in `out/` or leak into `.zip`.
            let prior_owned = files::owned_files(&worker.folder, &snapshot, &work.prior)?;
            let mut new_owned: HashSet<String> = retained
                .iter()
                .filter_map(|(name, _)| name.strip_prefix("out/").map(str::to_owned))
                .collect();
            for p in converted
                .output_path
                .iter()
                .chain(converted.llm_output_path.iter())
                .chain(converted.assets.iter())
                .chain(converted.screenshots.iter())
            {
                if let Some(rel) = relative(p) {
                    new_owned.insert(rel);
                }
            }
            if let Some(b) = &beside {
                new_owned.insert(b.clone());
            }
            for old in prior_owned {
                if !new_owned.contains(&old)
                    && !shared.contains(&old)
                    && store::safe_file(&worker.folder.join("out"), &old).is_ok()
                {
                    push_removal(format!("out/{old}"));
                }
            }
            if kept {
                // What the new attempt kept replaces the old files; an old
                // file it did not keep again goes (a page not converted from
                // HTML here, fewer compare screenshots). An attempt that
                // loaded no page (a fetch-cache hit, a remote reader) kept
                // nothing, and the old files stay: the cache is on by default.
                let fresh = super::snapshots::files(stage.path(), &work.prior.item_id);
                if !fresh.is_empty() {
                    for name in super::snapshots::files(&worker.folder, &work.prior.item_id) {
                        if !fresh.contains(&name) {
                            push_removal(name);
                        }
                    }
                }
                for name in fresh {
                    let path = stage.path().join(&name);
                    retained.push((name, path));
                }
            }
            let published = transaction::publish(
                &worker.folder,
                stage,
                worker.sequence.fetch_add(1, Ordering::SeqCst),
                retained,
                removals,
            );
            let mut data = worker.data.lock().unwrap();
            let id = match published {
                Ok(id) => id,
                Err(error) => {
                    if transaction::requires_recovery(&error) {
                        data.persistence_error = Some(
                            "output rollback failed; restart to recover the previous result".into(),
                        );
                    }
                    return Err(ApiError::internal(error));
                }
            };
            data.transactions.push(id);
            if kept {
                super::snapshots::prune(&worker.folder, &work.prior.item_id);
            }
            super::snapshots::keep_ocr(&worker.folder, &work.prior.item_id, converted.ocr_layout());
            super::snapshots::keep_figures(
                &worker.folder,
                &work.prior.item_id,
                converted.pdf_figures(),
            );
            super::documents::keep(&worker.folder, &work.prior.item_id, &document);
            let assets = beside
                .into_iter()
                .chain(
                    converted
                        .assets
                        .iter()
                        .chain(&converted.screenshots)
                        .filter_map(|p| relative(p)),
                )
                .collect();
            data.assets.insert(work.prior.item_id.clone(), assets);
            let converted_strategy = converted.fetch_strategy().map(str::to_owned);
            let converted_attempts = converted.fetch_attempts().to_vec();
            let item = &mut data.items[work.index];
            item.status = "done".into();
            item.output = selected;
            item.llm_enhanced = converted.llm_output_path.is_some();
            item.duration_ms = Some(started.elapsed().as_millis().min(u64::MAX as u128) as u64);
            item.finished_at = Some(now());
            item.cost_usd = Some(converted.usage.cost_usd);
            item.pricing = crate::pricing::Pricing::from_usage(&converted.usage);
            item.models = super::types::models(item.llm_enhanced, &converted.usage);
            item.diagnostics = AttemptDiagnostics::completed(
                work.operation.diagnostic_operation(),
                converted.usage,
            );
            item.skipped = converted.skip_reason.is_some();
            item.skip_reason = converted.skip_reason;
            item.error = item.skip_reason.as_ref().map(|v| format!("skipped ({v})"));
            item.error_code = None;
            item.rerun_failure = None;
            let mut warnings = converted.warnings;
            warnings.extend(unwritten);
            item.set_warnings(warnings);
            item.page_sources = converted.page_sources;
            if work.prior.kind == "url" {
                if work.captured_html.is_some() {
                    let attempts = captured_html_attempts(
                        &work.prior,
                        FetchAttempt::ok(BUILTIN_BROWSER_STRATEGY),
                    );
                    item.fetch_strategy = Some(BUILTIN_BROWSER_STRATEGY.into());
                    item.fetch_chain = markitai_core::fetch_chain_from_attempts(&attempts);
                    item.fetch_attempts = attempts;
                } else {
                    item.fetch_strategy = converted_strategy;
                    item.fetch_chain =
                        markitai_core::fetch_chain_from_attempts(&converted_attempts);
                    item.fetch_attempts = converted_attempts;
                }
            } else {
                item.fetch_strategy = None;
                item.fetch_chain.clear();
                item.fetch_attempts.clear();
            }
            worker
                .retry_pending
                .lock()
                .unwrap()
                .remove(&work.prior.item_id);
            let _ = worker.events.send(("item", json!(item)));
            let _ = worker.events.send(("job", data.progress()));
            Ok(())
        })();
        if let Err(error) = result {
            let failure_attempts = if work.captured_html.is_some() && work.prior.kind == "url" {
                captured_html_attempts(
                    &work.prior,
                    FetchAttempt::failed(
                        BUILTIN_BROWSER_STRATEGY,
                        Some(markitai_core::summarize_attempt_reason(&error.detail)),
                    ),
                )
            } else {
                attempt_fetch_attempts
            };
            let diagnostics = AttemptDiagnostics::failed(
                work.operation.diagnostic_operation(),
                error.detail.clone(),
                attempt_usage,
            );
            failed(
                &worker,
                work.index,
                &work.prior,
                &work.prior_options,
                RerunFailure::new(work.operation, error.reason, error.detail),
                started.elapsed().as_millis().min(u64::MAX as u128) as u64,
                diagnostics,
                failure_attempts,
            );
        }
    })
    .await;
    if result.is_err() {
        failed(
            &job,
            fallback.0,
            &fallback.1,
            &fallback.3,
            RerunFailure::new(
                fallback.2,
                "internal_error",
                "internal retry worker failure".into(),
            ),
            0,
            None,
            Vec::new(),
        );
    }
}
#[allow(clippy::too_many_arguments)]
fn failed(
    job: &Job,
    index: usize,
    prior: &Item,
    prior_options: &Value,
    failure: RerunFailure,
    duration: u64,
    diagnostics: Option<AttemptDiagnostics>,
    fetch_attempts: Vec<FetchAttempt>,
) {
    let mut data = job.data.lock().unwrap();
    let restore = data.persistence_error.is_none()
        && prior.status == "done"
        && prior.output.is_some()
        && !prior.skipped;
    if restore {
        // Do not revert job-wide options: another item's accepted retry may have
        // changed them since this work was queued. Each item's saved copy wins.
        data.item_options
            .insert(prior.item_id.clone(), prior_options.clone());
    }
    let item = &mut data.items[index];
    if restore {
        let remote_processing = item
            .remote_processing
            .clone()
            .or_else(|| prior.remote_processing.clone());
        *item = prior.clone();
        item.remote_processing = remote_processing;
        item.rerun_failure = Some(failure);
    } else {
        item.status = "error".into();
        item.error = Some(failure.error);
        item.error_code = Some(failure.error_code);
        item.rerun_failure = None;
        item.fetch_strategy = None;
        if prior.kind == "url" {
            item.fetch_chain = markitai_core::fetch_chain_from_attempts(&fetch_attempts);
            item.fetch_attempts = fetch_attempts;
        } else {
            item.fetch_chain.clear();
            item.fetch_attempts.clear();
        }
        item.finished_at = Some(now());
        item.duration_ms = Some(duration);
    }
    // Output rollback must not resurrect a previous attempt's observation.
    item.diagnostics = diagnostics;
    job.retry_pending.lock().unwrap().remove(&prior.item_id);
    let _ = job.events.send(("item", json!(item)));
    let _ = job.events.send(("job", data.progress()));
}

/// Maximum JSON body accepted by `POST /api/jobs/{job_id}/items/{item_id}/attempts` (16 KiB).
const MAX_ATTEMPT_BODY_BYTES: usize = 16 * 1024;

fn invalid_attempt_body(detail: impl Into<String>) -> ApiError {
    ApiError::new(422, "invalid_attempt_body", detail)
}

fn builtin_browser_attempt_spec(code: &str) -> Option<(&'static str, &'static str)> {
    match code {
        "verification_required" => Some((
            "verification_required",
            "Verification required in built-in browser",
        )),
        "navigation_failed" => Some((
            "navigation_failed",
            "Built-in browser could not load the page",
        )),
        "timeout" => Some(("timeout", "Built-in browser timed out")),
        "cancelled" => Some(("cancelled", "Built-in browser capture cancelled")),
        "empty" => Some(("empty", "Built-in browser returned no extractable content")),
        "too_large" => Some(("too_large", "Page exceeded the 50 MiB capture limit")),
        "probe_failed" => Some((
            "probe_failed",
            "Built-in browser could not inspect the page",
        )),
        "extract_failed" => Some((
            "extract_failed",
            "Built-in browser could not extract the page",
        )),
        _ => None,
    }
}

struct AttemptBody {
    code: &'static str,
    reason: &'static str,
    expected_finished_at: Option<String>,
}

impl AttemptBody {
    fn parse(bytes: &[u8]) -> ApiResult<Self> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|_| invalid_attempt_body("attempt body must be a JSON object"))?;
        let Some(map) = value.as_object() else {
            return Err(invalid_attempt_body("attempt body must be a JSON object"));
        };
        if let Some(unknown) = map.keys().find(|key| {
            !["strategy", "outcome", "code", "expected_finished_at"].contains(&key.as_str())
        }) {
            let shown: String = unknown.chars().take(48).collect();
            return Err(invalid_attempt_body(format!(
                "unknown field '{shown}' in attempt body; supported fields: strategy, outcome, code, expected_finished_at"
            )));
        }
        match map.get("strategy").and_then(Value::as_str) {
            Some(BUILTIN_BROWSER_STRATEGY) => {}
            _ => {
                return Err(invalid_attempt_body("strategy must be 'builtin_browser'"));
            }
        }
        match map.get("outcome").and_then(Value::as_str) {
            Some("failed") => {}
            _ => return Err(invalid_attempt_body("outcome must be 'failed'")),
        }
        let Some((code, reason)) = map
            .get("code")
            .and_then(Value::as_str)
            .and_then(builtin_browser_attempt_spec)
        else {
            return Err(invalid_attempt_body(
                "code must be one of: verification_required, navigation_failed, timeout, cancelled, empty, too_large, probe_failed, extract_failed",
            ));
        };
        let expected_finished_at = match map.get("expected_finished_at") {
            None | Some(Value::Null) => None,
            Some(Value::String(value)) => Some(value.clone()),
            Some(_) => {
                return Err(invalid_attempt_body(
                    "expected_finished_at must be a string or null",
                ));
            }
        };
        Ok(Self {
            code,
            reason,
            expected_finished_at,
        })
    }
}

/// `POST /api/jobs/{job_id}/items/{item_id}/attempts`: record a failed
/// built-in browser attempt on a failed URL item without changing its status,
/// error, or `finished_at`. Persists into `meta.json` (`FORMAT = 2`) and emits
/// an `item` SSE update.
pub(super) async fn record_attempt(
    ExtractState(state): ExtractState<Arc<State>>,
    Path((id, item_id)): Path<(String, String)>,
    request: Request,
) -> ApiResult<Json<Value>> {
    if state.closing.load(Ordering::SeqCst) {
        return Err(ApiError::new(
            503,
            "shutting_down",
            "server is shutting down",
        ));
    }
    let trusted = request.extensions().get::<Trusted>().is_some_and(|v| v.0);
    if !trusted {
        return Err(ApiError::new(
            403,
            "remote_url_forbidden",
            "recording fetch attempts requires loopback or token authentication",
        ));
    }
    let mut shutdown = state.shutdown.subscribe();
    let bytes = http::read_body_bounded(
        request.into_body(),
        MAX_ATTEMPT_BODY_BYTES,
        &mut shutdown,
        "request_too_large",
        "attempt body exceeds 16 KiB limit",
    )
    .await?;
    let body = AttemptBody::parse(&bytes)?;
    let job = http::registered(&state, &id).await?;
    let task_state = state.clone();
    let payload = crate::task::blocking(move || -> ApiResult<Value> {
        let _access = job.access.lock().unwrap();
        if task_state.closing.load(Ordering::SeqCst) {
            return Err(ApiError::new(
                503,
                "shutting_down",
                "server is shutting down",
            ));
        }
        if !task_state
            .jobs
            .lock()
            .unwrap()
            .get(&id)
            .is_some_and(|known| Arc::ptr_eq(known, &job))
        {
            return Err(ApiError::new(404, "job_not_found", "job not found"));
        }
        let mut data = job.data.lock().unwrap();
        if data.persistence_error.is_some() {
            return Err(ApiError::new(
                409,
                "persistence_failed",
                "job persistence failed; restart to recover before recording fetch attempts",
            ));
        }
        let index = data
            .items
            .iter()
            .position(|i| i.item_id == item_id)
            .ok_or_else(|| ApiError::new(404, "item_not_found", "item not found"))?;
        let prior = &data.items[index];
        if prior.kind != "url" {
            return Err(invalid_attempt_body(
                "fetch attempts can only be recorded for URL items",
            ));
        }
        if prior.status != "error" || job.retry_pending.lock().unwrap().contains(&item_id) {
            return Err(ApiError::new(
                409,
                "item_busy",
                "fetch attempts can only be recorded for an idle failed URL item",
            ));
        }
        if let Some(expected) = &body.expected_finished_at
            && prior.finished_at.as_deref() != Some(expected.as_str())
        {
            return Err(ApiError::new(
                409,
                "stale_revision",
                "item changed since this capture started",
            ));
        }
        let next_attempts = captured_html_attempts(
            prior,
            FetchAttempt::failed_with_code(
                BUILTIN_BROWSER_STRATEGY,
                body.code,
                Some(body.reason.to_owned()),
            ),
        );
        let next_chain = markitai_core::fetch_chain_from_attempts(&next_attempts);
        let mut persisted = data.clone();
        persisted.items[index].fetch_attempts = next_attempts.clone();
        persisted.items[index].fetch_chain = next_chain.clone();
        match store::persist(&job.folder, &persisted) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                task_state.jobs.lock().unwrap().remove(&id);
                return Err(ApiError::new(404, "job_not_found", "job not found"));
            }
            Err(error) => {
                return Err(ApiError::new(
                    500,
                    "persistence_failed",
                    format!("could not save job metadata: {error}"),
                ));
            }
        }
        data.items[index].fetch_attempts = next_attempts;
        data.items[index].fetch_chain = next_chain;
        let raw_item = json!(&data.items[index]);
        let payload = data.with_item_options(raw_item.clone());
        drop(data);
        let _ = job.events.send(("item", raw_item));
        Ok(payload)
    })
    .await
    .map_err(ApiError::internal)??;
    Ok(Json(payload))
}

pub(super) async fn delete(
    ExtractState(state): ExtractState<Arc<State>>,
    Path((id, item_id)): Path<(String, String)>,
) -> ApiResult<StatusCode> {
    delete_item(state, id, item_id).await
}

/// `DELETE /api/jobs/{job_id}/items/{item_id}`'s work; deleting a job's last
/// item deletes the job. The guard has checked the caller may see the job.
pub(super) async fn delete_item(
    state: Arc<State>,
    id: String,
    item_id: String,
) -> ApiResult<StatusCode> {
    let job = http::registered(&state, &id).await?;
    crate::task::blocking(move || {
        let _access = job.access.lock().unwrap();
        if !state
            .jobs
            .lock()
            .unwrap()
            .get(&id)
            .is_some_and(|known| Arc::ptr_eq(known, &job))
        {
            return Err(ApiError::new(404, "job_not_found", "job not found"));
        }
        // An idle job changes only under its access lock, held here. Work on a
        // copy so readers of the data lock are not stalled by the file work.
        let mut data = job.data.lock().unwrap().clone();
        let index = data
            .items
            .iter()
            .position(|i| i.item_id == item_id)
            .ok_or_else(|| ApiError::new(404, "item_not_found", "item not found"))?;
        if data.status == "running"
            || job.active.load(Ordering::SeqCst) > 0
            || !["done", "error"].contains(&data.items[index].status.as_str())
        {
            return Err(ApiError::new(
                409,
                "job_running",
                "job is still running; retry when done",
            ));
        }
        files::exclusive_item_base(&data, &data.items[index])?;
        if data.items.len() == 1 {
            markitai_core::output::check_path(&job.folder, false).map_err(ApiError::internal)?;
            fs::remove_dir_all(&job.folder).map_err(ApiError::internal)?;
            state.jobs.lock().unwrap().remove(&id);
            return Ok(StatusCode::NO_CONTENT);
        }
        let selected = data.items[index].clone();
        let mut owned = files::owned_files(&job.folder, &data, &selected)?;
        for sibling in data.items.iter().filter(|i| i.item_id != item_id) {
            for name in files::owned_files(&job.folder, &data, sibling)? {
                owned.remove(&name);
            }
        }
        let mut removals = owned.iter().map(|n| format!("out/{n}")).collect::<Vec<_>>();
        if selected.kind == "file"
            && !data
                .items
                .iter()
                .any(|i| i.item_id != item_id && i.kind == "file" && i.name == selected.name)
            && store::safe_file(&job.folder.join("uploads"), &selected.name).is_ok()
        {
            removals.push(format!("uploads/{}", selected.name));
        }
        // The reference caches a job archive here; it would keep the deleted item.
        if store::safe_file(&job.folder, "archive.zip").is_ok() {
            removals.push("archive.zip".into());
        }
        // Its kept page, page qualities, block boxes and compare screenshots.
        removals.extend(super::snapshots::files(&job.folder, &item_id));
        let prior = data.clone();
        let stage = transaction::stage(&job.folder).map_err(ApiError::internal)?;
        let staged = stage.path().join("out");
        create_private_dir(&staged).map_err(ApiError::internal)?;
        let _sidecar_locks = super::sidecar::prune(&staged, &job.folder.join("out"), &owned)
            .map_err(ApiError::internal)?;
        let replacements = store::files(&staged)
            .map_err(ApiError::internal)?
            .into_iter()
            .map(|(name, path)| (format!("out/{name}"), path))
            .collect();
        let transaction = transaction::publish(
            &job.folder,
            stage,
            job.sequence.fetch_add(1, Ordering::SeqCst),
            replacements,
            removals,
        )
        .map_err(ApiError::internal)?;
        data.transactions.push(transaction);
        data.items.remove(index);
        data.bases.remove(&item_id);
        data.assets.remove(&item_id);
        data.item_options.remove(&item_id);
        let saved = store::measure(&job.folder).and_then(|size| {
            data.size = size;
            store::persist(&job.folder, &data)
        });
        if let Err(error) = saved {
            let transaction = data.transactions.last().unwrap().clone();
            if let Err(error) = transaction::abort(&job.folder, &transaction) {
                data.status = "error".into();
                data.persistence_error =
                    Some("item deletion rollback failed; restart to recover".into());
                *job.data.lock().unwrap() = data;
                state.persistence_failed.store(true, Ordering::SeqCst);
                return Err(ApiError::internal(error));
            }
            // persist may have renamed metadata before directory fsync failed.
            // Put the matching old row back along with its restored bytes.
            store::persist(&job.folder, &prior).map_err(ApiError::internal)?;
            return Err(ApiError::internal(error));
        }
        transaction::committed(&job.folder, &mut data);
        super::documents::forget(&job.folder, &item_id);
        super::snapshots::prune(&job.folder, &item_id);
        let progress = data.progress();
        *job.data.lock().unwrap() = data;
        let _ = job.events.send(("job", progress));
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(ApiError::internal)?
}
