use super::{
    State, files, http,
    jobs::{self, Job},
    security::Trusted,
    store, transaction,
    types::{
        ApiError, ApiResult, Item, JobOptions, RerunFailure, RerunOperation as Operation, now,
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
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

/// Largest browser-captured HTML accepted on a URL item's in-place retry (50 MiB).
const MAX_CAPTURED_HTML_BYTES: usize = 50 * 1024 * 1024;
/// Largest captured HTML kept as a Compare snapshot (matches `PageCapture::html` limit).
const MAX_SNAPSHOT_HTML_BYTES: usize = 10 * 1024 * 1024;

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
        MAX_CAPTURED_HTML_BYTES + 2 * 1024 * 1024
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
                if kept && attempt.is_ok() {
                    create_private_dir(&staged).map_err(ApiError::internal)?;
                    let mut capture = markitai_core::page_capture::PageCapture::default();
                    if captured_html.len() <= MAX_SNAPSHOT_HTML_BYTES {
                        capture.html = Some(captured_html.clone());
                    }
                    capture.page = Some(markitai_core::page_capture::page_quality(
                        work.prior.source_address(),
                        captured_html,
                    ));
                    let screenshots = attempt
                        .as_ref()
                        .is_ok_and(|result| !result.screenshots.is_empty());
                    super::snapshots::keep(&staged, &work.prior.item_id, &capture, screenshots);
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
            let stale = format!("{}.llm.md", work.base);
            let mut removals = if converted.llm_output_path.is_none()
                && !shared.contains(&stale)
                && store::safe_file(&worker.folder.join("out"), &stale).is_ok()
            {
                vec![format!("out/{stale}")]
            } else {
                Vec::new()
            };
            // A result published without its document JSON drops the old one.
            let stale = super::documents::beside_name(&work.base);
            if beside.is_none()
                && !shared.contains(&stale)
                && store::safe_file(&worker.folder.join("out"), &stale).is_ok()
            {
                removals.push(format!("out/{stale}"));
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
                            removals.push(name);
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
        );
    }
}
fn failed(
    job: &Job,
    index: usize,
    prior: &Item,
    prior_options: &Value,
    failure: RerunFailure,
    duration: u64,
    diagnostics: Option<AttemptDiagnostics>,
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
        item.finished_at = Some(now());
        item.duration_ms = Some(duration);
    }
    // Output rollback must not resurrect a previous attempt's observation.
    item.diagnostics = diagnostics;
    job.retry_pending.lock().unwrap().remove(&prior.item_id);
    let _ = job.events.send(("item", json!(item)));
    let _ = job.events.send(("job", data.progress()));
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
