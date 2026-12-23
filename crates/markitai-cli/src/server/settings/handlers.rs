use super::{ApiResult, invalid, model, store::Mutation};
use crate::server::State;
use axum::{
    Json, Router,
    extract::{Path, Query, State as ExtractState, rejection::JsonRejection},
    http::StatusCode,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::{Arc, atomic::Ordering};

api_routes! {
    get "/api/settings/llm" => view;
    get "/api/settings/llm/providers" => providers;
    get "/api/settings/llm/providers/{id}/credentials" => credentials;
    post "/api/settings/llm/models" => add;
    put "/api/settings/llm/models/{id}" => update_legacy;
    delete "/api/settings/llm/models/{id}" => delete_legacy;
    post "/api/settings/llm/deployments/batch" => batch;
    patch "/api/settings/llm/deployments/{id}" => update;
    delete "/api/settings/llm/deployments/{id}" => delete;
    patch "/api/settings/llm/providers/{id}" => update_provider;
    delete "/api/settings/llm/providers/{id}" => delete_provider;
    post "/api/settings/llm/config/open" => open;
    get "/api/settings/config" => config_view;
    put "/api/settings/config" => config_replace;
    get "/api/settings/browser" => browser_view;
    post "/api/settings/browser/install" => browser_install;
    post "/api/settings/browser/open-app-management" => browser_open_app_management;
    post "/api/settings/browser/open-full-disk-access" => browser_open_full_disk_access;
}

pub(in crate::server) fn routes() -> Router<Arc<State>> {
    api_routes().layer(axum::extract::DefaultBodyLimit::max(1024 * 1024))
}
fn body(value: Result<Json<Value>, JsonRejection>) -> ApiResult<Value> {
    value
        .map(|Json(v)| v)
        .map_err(|_| invalid("invalid settings JSON body"))
}
async fn view(ExtractState(state): ExtractState<Arc<State>>) -> Json<Value> {
    Json(state.settings.view())
}
#[derive(Deserialize, Default)]
struct Refresh {
    #[serde(default)]
    refresh: bool,
}
async fn providers(
    ExtractState(state): ExtractState<Arc<State>>,
    Query(query): Query<Refresh>,
) -> Json<Value> {
    // `refresh` is still validated for compatibility; the list is computed on
    // every request, so its value is not used.
    let _ = query.refresh;
    Json(state.settings.providers())
}
async fn credentials(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    state.settings.credentials(&id).map(Json)
}
async fn mutate(state: Arc<State>, command: Mutation) -> ApiResult<Json<Value>> {
    crate::task::blocking(move || state.settings.mutate(command))
        .await
        .map_err(|_| super::failure())?
        .map(Json)
}
async fn add(
    ExtractState(state): ExtractState<Arc<State>>,
    value: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    mutate(state, Mutation::Add(body(value)?)).await
}
async fn batch(
    ExtractState(state): ExtractState<Arc<State>>,
    value: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    mutate(state, Mutation::Batch(body(value)?)).await
}
async fn update_legacy(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
    value: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    mutate(
        state,
        Mutation::Update {
            key,
            body: body(value)?,
            legacy: true,
            share: None,
        },
    )
    .await
}
async fn update(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
    value: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    let mut body = body(value)?;
    // Whether users' conversions may use this model: the admin's own setting,
    // kept as `model_info.share` in the configuration file.
    let share = match body
        .as_object_mut()
        .and_then(|fields| fields.remove("share"))
    {
        None => None,
        Some(Value::String(value)) if value == "shared" => Some(true),
        Some(Value::String(value)) if value == "private" => Some(false),
        Some(_) => return Err(invalid("share must be \"private\" or \"shared\"")),
    };
    mutate(
        state,
        Mutation::Update {
            key,
            body,
            legacy: false,
            share,
        },
    )
    .await
}
async fn delete_legacy(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
) -> ApiResult<Json<Value>> {
    mutate(
        state,
        Mutation::Delete {
            key,
            revision: None,
            legacy: true,
        },
    )
    .await
}
#[derive(Deserialize)]
struct Revision {
    expected_revision: String,
}
async fn delete(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
    query: Result<Query<Revision>, axum::extract::rejection::QueryRejection>,
) -> ApiResult<Json<Value>> {
    let revision = query
        .map_err(|_| invalid("expected_revision is required"))?
        .0
        .expected_revision;
    mutate(
        state,
        Mutation::Delete {
            key,
            revision: Some(revision),
            legacy: false,
        },
    )
    .await
}
async fn update_provider(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
    value: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    let body = body(value)?;
    let revision = model::string(&body, "expected_revision", true, true)?.unwrap();
    mutate(
        state,
        Mutation::Provider {
            key,
            body: Some(body),
            revision,
        },
    )
    .await
}
async fn delete_provider(
    ExtractState(state): ExtractState<Arc<State>>,
    Path(key): Path<String>,
    query: Result<Query<Revision>, axum::extract::rejection::QueryRejection>,
) -> ApiResult<Json<Value>> {
    let revision = query
        .map_err(|_| invalid("expected_revision is required"))?
        .0
        .expected_revision;
    mutate(
        state,
        Mutation::Provider {
            key,
            body: None,
            revision,
        },
    )
    .await
}
async fn open(ExtractState(state): ExtractState<Arc<State>>) -> ApiResult<StatusCode> {
    crate::task::blocking(move || {
        let path = state.settings.config_path()?;
        crate::server::open_config(&path).map_err(|_| {
            super::ApiError::new(
                500,
                "settings_io_failed",
                "Could not open the configuration file",
            )
        })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(|_| super::failure())?
}

/// `text` at most.
const MAX_CONFIG_TEXT: usize = 1024 * 1024;
/// A `PUT /api/settings/config` body at most.
const MAX_CONFIG_BODY: usize = 3 * 512 * 1024;

fn too_large() -> super::ApiError {
    super::ApiError::new(
        413,
        "config_too_large",
        "the configuration text exceeds 1 MiB",
    )
}

/// `GET /api/settings/config`: the configuration file, secrets masked.
async fn config_view(ExtractState(state): ExtractState<Arc<State>>) -> ApiResult<Json<Value>> {
    crate::task::blocking(move || state.settings.config_view())
        .await
        .map_err(|_| super::failure())?
        .map(Json)
}

/// `PUT /api/settings/config` with `{expected_revision, text}`.
async fn config_replace(
    ExtractState(state): ExtractState<Arc<State>>,
    request: axum::extract::Request,
) -> ApiResult<Json<Value>> {
    let (expected, text) = config_body(request).await?;
    let state_for_write = Arc::clone(&state);
    let view =
        crate::task::blocking(move || state_for_write.settings.replace_config(&expected, &text))
            .await
            .map_err(|_| super::failure())??;
    let cfg = state.settings.snapshot();
    if state.update.refresh_automatic(&cfg) {
        crate::server::update::start_checks(&state, &cfg);
    }
    Ok(Json(view))
}

fn is_local_browser_client(request: &axum::extract::Request) -> bool {
    request
        .extensions()
        .get::<crate::server::security::Trusted>()
        .is_some_and(|v| v.0)
        && crate::server::update::is_direct_loopback(request)
}

fn browser_status_json(state: &State, local_loopback: bool) -> Value {
    let cfg = state.settings.snapshot();
    let status = markitai_core::browser_status(&cfg);
    let mut value = serde_json::to_value(status).unwrap_or_else(|_| json!({}));
    if let Some(map) = value.as_object_mut() {
        map.insert("platform".into(), json!(std::env::consts::OS));
        map.insert(
            "installing".into(),
            json!(state.browser_installing.load(Ordering::Acquire)),
        );
        map.insert(
            "can_open_app_management".into(),
            json!(cfg!(target_os = "macos") && local_loopback),
        );
        map.insert(
            "can_open_full_disk_access".into(),
            json!(cfg!(target_os = "macos") && local_loopback),
        );
    }
    value
}

struct BrowserInstallGuard(Arc<State>);
impl Drop for BrowserInstallGuard {
    fn drop(&mut self) {
        self.0.browser_installing.store(false, Ordering::Release);
    }
}

/// `GET /api/settings/browser`: resolved browser engine status and macOS `.app` candidates.
async fn browser_view(
    ExtractState(state): ExtractState<Arc<State>>,
    request: axum::extract::Request,
) -> ApiResult<Json<Value>> {
    let local_loopback = is_local_browser_client(&request);
    crate::task::blocking(move || browser_status_json(&state, local_loopback))
        .await
        .map_err(|_| super::failure())
        .map(Json)
}

/// `POST /api/settings/browser/install`: download and verify official Chrome Headless Shell.
async fn browser_install(
    ExtractState(state): ExtractState<Arc<State>>,
    request: axum::extract::Request,
) -> ApiResult<Json<Value>> {
    let local_loopback = is_local_browser_client(&request);
    if state
        .browser_installing
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(super::ApiError::new(
            409,
            "browser_install_in_progress",
            "Browser installation is already in progress",
        ));
    }
    let guard = BrowserInstallGuard(Arc::clone(&state));
    let result = crate::task::blocking(move || {
        markitai_core::install_managed_browser().map_err(|error| {
            super::ApiError::new(500, "browser_install_failed", error.to_string())
        })?;
        // Clear `browser_installing` before building the status response so
        // API consumers receive `installing: false` on success.
        drop(guard);
        Ok::<Value, super::ApiError>(browser_status_json(&state, local_loopback))
    })
    .await
    .map_err(|_| super::failure())?;
    result.map(Json)
}

/// `POST /api/settings/browser/open-app-management`: open macOS Privacy & Security → App Management.
async fn browser_open_app_management(request: axum::extract::Request) -> ApiResult<StatusCode> {
    if !is_local_browser_client(&request) {
        return Err(super::ApiError::new(
            403,
            "client_not_trusted",
            "Opening system settings requires a local loopback connection",
        ));
    }
    if !cfg!(target_os = "macos") {
        return Err(super::ApiError::new(
            400,
            "unsupported_platform",
            "macOS App Management settings are only available on macOS",
        ));
    }
    crate::task::blocking(move || {
        crate::server::open_app_management_settings().map_err(|_| {
            super::ApiError::new(
                500,
                "settings_io_failed",
                "Could not open macOS App Management settings",
            )
        })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(|_| super::failure())?
}

/// `POST /api/settings/browser/open-full-disk-access`: open macOS Privacy & Security → Full Disk Access.
async fn browser_open_full_disk_access(request: axum::extract::Request) -> ApiResult<StatusCode> {
    if !is_local_browser_client(&request) {
        return Err(super::ApiError::new(
            403,
            "client_not_trusted",
            "Opening system settings requires a local loopback connection",
        ));
    }
    if !cfg!(target_os = "macos") {
        return Err(super::ApiError::new(
            400,
            "unsupported_platform",
            "macOS Full Disk Access settings are only available on macOS",
        ));
    }
    crate::task::blocking(move || {
        crate::server::open_full_disk_access_settings().map_err(|_| {
            super::ApiError::new(
                500,
                "settings_io_failed",
                "Could not open macOS Full Disk Access settings",
            )
        })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(|_| super::failure())?
}

/// The `{expected_revision, text}` body of a config PUT (the admin's and a
/// user's), within the size limits.
pub(super) async fn config_body(request: axum::extract::Request) -> ApiResult<(String, String)> {
    let json = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"));
    let bytes = axum::body::to_bytes(request.into_body(), MAX_CONFIG_BODY)
        .await
        .map_err(|_| too_large())?;
    let shape = || invalid("send a JSON body {\"expected_revision\": string, \"text\": string}");
    if !json {
        return Err(shape());
    }
    let body: Value = serde_json::from_slice(&bytes).map_err(|_| shape())?;
    let fields = body
        .as_object()
        .filter(|fields| {
            fields.len() == 2
                && fields
                    .keys()
                    .all(|key| key == "expected_revision" || key == "text")
        })
        .ok_or_else(shape)?;
    let (Some(expected), Some(text)) = (
        fields["expected_revision"].as_str(),
        fields["text"].as_str(),
    ) else {
        return Err(shape());
    };
    if text.len() > MAX_CONFIG_TEXT {
        return Err(too_large());
    }
    Ok((expected.to_owned(), text.to_owned()))
}
