use super::{
    ApiError, ApiResult, SettingsSource, editor, failure, identity, invalid, missing, model, views,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
};

pub(super) struct Data {
    pub cfg: Arc<Value>,
    pub models: Vec<Value>,
    pub providers: Vec<Value>,
    pub detected: Vec<Value>,
    pub revision: String,
}
pub(in crate::server) struct Store {
    pub source: SettingsSource,
    inner: Mutex<Data>,
    read_only: bool,
}
pub(super) enum Mutation {
    Add(Value),
    Batch(Value),
    Update {
        key: String,
        body: Value,
        legacy: bool,
        /// `share` of the admin's PATCH: `Some(true)` shares the model with
        /// users' conversions, `Some(false)` makes it private again.
        share: Option<bool>,
    },
    Delete {
        key: String,
        revision: Option<String>,
        legacy: bool,
    },
    Provider {
        key: String,
        body: Option<Value>,
        revision: String,
    },
}
impl Store {
    pub fn new(base: Value, source: SettingsSource) -> ApiResult<Self> {
        let raw_bytes = read(&source.path)?;
        Self::from_raw(base, source, raw_bytes)
    }

    pub fn from_raw(
        base: Value,
        mut source: SettingsSource,
        raw_bytes: Option<Vec<u8>>,
    ) -> ApiResult<Self> {
        if !source.path.is_absolute() {
            source.path = std::env::current_dir()
                .map_err(|_| failure())?
                .join(&source.path);
        }
        let raw = parse(raw_bytes.as_deref())?;
        let models = list(&raw, "model_list")
            .unwrap_or_else(|| list(&base, "model_list").unwrap_or_default());
        let providers =
            list(&raw, "providers").unwrap_or_else(|| list(&base, "providers").unwrap_or_default());
        let read_only = source.overrides.as_ref().is_some_and(|v| {
            v.pointer("/llm/model_list").is_some() || v.pointer("/llm/providers").is_some()
        });
        let mut written = raw.clone();
        if source.origin == PROJECT {
            markitai_core::config::seal_project_models(&mut written);
        }
        if let Some(overrides) = source.overrides.clone() {
            markitai_core::config::merge(&mut written, overrides);
        }
        let explicitly_always = written
            .pointer("/fetch/remote_consent")
            .and_then(Value::as_str)
            == Some("always");
        let detected = Vec::new();
        let mut cfg = if read_only {
            base
        } else {
            runtime(
                &base,
                &models,
                &providers,
                &detected,
                source.origin == PROJECT,
            )?
        };
        markitai_core::set_snapshot_explicit_remote_consent(&mut cfg, explicitly_always);
        let revision = identity::revision(&models, &providers);
        Ok(Self {
            source,
            inner: Mutex::new(Data {
                cfg: Arc::new(cfg),
                models,
                providers,
                detected,
                revision,
            }),
            read_only,
        })
    }
    pub fn snapshot(&self) -> Arc<Value> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cfg
            .clone()
    }
    pub fn view(&self) -> Value {
        views::payload(
            &self.inner.lock().unwrap_or_else(|e| e.into_inner()),
            &self.source,
        )
    }
    pub fn providers(&self) -> Value {
        views::providers(&self.inner.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn credentials(&self, id: &str) -> ApiResult<Value> {
        credentials(&self.inner.lock().unwrap_or_else(|e| e.into_inner()), id)
    }
    pub fn resolve_discovery(&self, body: &Value) -> ApiResult<Value> {
        resolve_discovery(&self.inner.lock().unwrap_or_else(|e| e.into_inner()), body)
    }
    pub fn resolve_probe(&self, body: &Value) -> ApiResult<Value> {
        resolve_probe(&self.inner.lock().unwrap_or_else(|e| e.into_inner()), body)
    }
    /// `f` of the current saved models and providers.
    pub(super) fn with_data<R>(&self, f: impl FnOnce(&Data) -> R) -> R {
        f(&self.inner.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn config_path(&self) -> ApiResult<std::path::PathBuf> {
        if read(&self.source.path)?.is_none() {
            return Err(ApiError::new(
                404,
                "config_missing",
                "config file does not exist yet; save a model to create it",
            ));
        }
        Ok(self.source.path.clone())
    }
    /// The configuration file for the Edit config page, secrets masked.
    pub(super) fn config_view(&self) -> ApiResult<Value> {
        let _data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = read(&self.source.path)?;
        Ok(editor::view(
            &views::display_path(&self.source),
            &self.source.origin,
            bytes.as_deref(),
            self.read_only,
        ))
    }
    /// Replace the configuration file with `text` (masked values kept in
    /// place are put back), if the file is still at `expected`; the models
    /// and providers apply at once, the rest at the next start.
    pub(super) fn replace_config(&self, expected: &str, text: &str) -> ApiResult<Value> {
        if self.read_only {
            return Err(read_only());
        }
        let refused = |detail: String| ApiError::new(422, "invalid_config", detail);
        let mut data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let original = read(&self.source.path)?;
        let current = editor::revision(original.as_deref());
        if expected != current {
            return Err(ApiError::structured(
                409,
                "stale_revision",
                json!({"code":"stale_revision","current_revision":current}),
            ));
        }
        let parsed: Value = editor::parse(text).map_err(refused)?;
        if !parsed.is_object() {
            return Err(refused("the configuration must be a JSON object".into()));
        }
        // The current file's text when it is a JSON object; `None` otherwise:
        // then there is nothing to put back.
        let current_text = match &original {
            None => None,
            Some(bytes) => std::str::from_utf8(bytes)
                .ok()
                .filter(|text| editor::parse(text).is_ok_and(|value| value.is_object())),
        };
        let old = match &original {
            None => Some(json!({})),
            Some(_) => current_text.and_then(|text| serde_json::from_str::<Value>(text).ok()),
        };
        // Saved exactly as sent, with the kept masked literals put back.
        let saved = editor::unmask(text, current_text).map_err(refused)?;
        let document: Value = serde_json::from_str(&saved).map_err(|_| failure())?;
        // Every weight the text writes is a whole number from 0 to 100; one
        // the file already held for the same entry may stay.
        if let Some(written) = document
            .pointer("/llm/model_list")
            .and_then(Value::as_array)
        {
            let saved_models = old
                .as_ref()
                .and_then(|old| old.pointer("/llm/model_list"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            model::check_weights(written, &saved_models, |index, entry| {
                format!(
                    "/llm/model_list/{index} ({} in {})",
                    entry["litellm_params"]["model"].as_str().unwrap_or("?"),
                    entry["model_name"].as_str().unwrap_or("?")
                )
            })?;
        }
        let mut merged = document.clone();
        if self.source.origin == PROJECT {
            // Apply the exact same project trust boundary as `load_base()`
            // BEFORE merging trusted CLI/env overrides, so saving unrelated
            // settings can never reactivate suppressed `attach` or `executable_path`.
            markitai_core::config::seal_project_models(&mut merged);
        }
        if let Some(overrides) = self.source.overrides.clone() {
            markitai_core::config::merge(&mut merged, overrides);
        }
        let explicitly_always = merged
            .pointer("/fetch/remote_consent")
            .and_then(Value::as_str)
            == Some("always");
        let base = markitai_core::config::normalize(&merged)
            .map_err(|error| refused(error.to_string()))?;
        // As `Store::new` reads a file.
        let models = list(&document, "model_list")
            .unwrap_or_else(|| list(&base, "model_list").unwrap_or_default());
        let providers = list(&document, "providers")
            .unwrap_or_else(|| list(&base, "providers").unwrap_or_default());
        let detected = Vec::new();
        let mut next = build(
            &data.cfg,
            &models,
            &providers,
            &detected,
            self.source.origin == PROJECT,
        )
        .map_err(refused)?;
        for (section, key) in [
            ("history", "retention_days"),
            ("update", "check"),
            ("fetch", "remote_consent"),
            ("llm", "on_failure"),
            ("llm", "max_cost_per_document_usd"),
            ("security", "pdf_sanitize"),
        ] {
            if let Some(value) = base.pointer(&format!("/{section}/{key}")).cloned() {
                if !next[section].is_object() {
                    next[section] = json!({});
                }
                next[section][key] = value;
            }
        }
        markitai_core::set_snapshot_explicit_remote_consent(&mut next, explicitly_always);
        for key in ["executable_path", "attach"] {
            if let Some(value) = base.pointer(&format!("/fetch/playwright/{key}")).cloned() {
                if !next["fetch"].is_object() {
                    next["fetch"] = json!({});
                }
                if !next["fetch"]["playwright"].is_object() {
                    next["fetch"]["playwright"] = json!({});
                }
                next["fetch"]["playwright"][key] = value;
            }
        }
        let bytes = saved.into_bytes();
        let durable = save_bytes(&self.source.path, &bytes, original.as_deref())?;
        data.cfg = Arc::new(next);
        data.revision = identity::revision(&models, &providers);
        data.models = models;
        data.providers = providers;
        data.detected = detected;
        if !durable {
            return Err(durability_unknown());
        }
        let mut view = editor::view(
            &views::display_path(&self.source),
            &self.source.origin,
            Some(&bytes),
            self.read_only,
        );
        view["restart_required"] = json!(editor::restart_required(old.as_ref(), &document));
        Ok(view)
    }
    pub(super) fn mutate(&self, command: Mutation) -> ApiResult<Value> {
        if self.read_only {
            return Err(read_only());
        }
        let mut data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let original = read(&self.source.path)?;
        let mut raw = parse(original.as_deref())?;
        let mut models = list(&raw, "model_list").unwrap_or_else(|| data.models.clone());
        let mut providers = list(&raw, "providers").unwrap_or_else(|| data.providers.clone());
        apply(&mut models, &mut providers, command)?;
        let next = runtime(
            &data.cfg,
            &models,
            &providers,
            &data.detected,
            self.source.origin == PROJECT,
        )?;
        if !raw["llm"].is_object() {
            raw["llm"] = json!({});
        }
        let include_providers = !providers.is_empty()
            || raw["llm"].get("providers").is_some()
            || !data.providers.is_empty();
        raw["llm"]["model_list"] = json!(models);
        if include_providers {
            raw["llm"]["providers"] = json!(providers);
        }
        let durable = save(&self.source.path, &raw, original.as_deref())?;
        data.cfg = Arc::new(next);
        data.revision = identity::revision(&models, &providers);
        data.models = models;
        data.providers = providers;
        if !durable {
            return Err(durability_unknown());
        }
        Ok(views::payload(&data, &self.source))
    }
    /// Change the configuration file's JSON with `change` under the settings
    /// lock (the convert defaults: `change` checks the caller's revision against
    /// the running configuration first), then the running configuration with
    /// `runtime`, so conversions that omit an option follow the new defaults.
    pub(in crate::server) fn edit_defaults(
        &self,
        change: impl FnOnce(&Value, &mut Value) -> ApiResult<()>,
        runtime: impl FnOnce(&mut Value),
    ) -> ApiResult<Arc<Value>> {
        let mut data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let original = read(&self.source.path)?;
        let mut raw = parse(original.as_deref())?;
        change(&data.cfg, &mut raw)?;
        let durable = save(&self.source.path, &raw, original.as_deref())?;
        let mut cfg = (*data.cfg).clone();
        runtime(&mut cfg);
        data.cfg = Arc::new(cfg);
        if !durable {
            return Err(durability_unknown());
        }
        Ok(data.cfg.clone())
    }
}
/// Check `command`'s revision against these lists, give every model an
/// identity (except on the legacy routes) and apply the change to them: the
/// settings' and each user's own models (`users`) are changed alike.
pub(super) fn apply(
    models: &mut Vec<Value>,
    providers: &mut Vec<Value>,
    command: Mutation,
) -> ApiResult<()> {
    let current = identity::revision(models, providers);
    apply_at(models, providers, command, current)
}
/// [`apply`] against the lists' revision `current` (a user's includes its
/// shared-model weights).
pub(super) fn apply_at(
    models: &mut Vec<Value>,
    providers: &mut Vec<Value>,
    command: Mutation,
    current: String,
) -> ApiResult<()> {
    let (expected, backfill) = match &command {
        Mutation::Add(v) => (model::string(v, "expected_revision", false, false)?, false),
        Mutation::Batch(v) => (
            Some(model::string(v, "expected_revision", true, true)?.unwrap()),
            true,
        ),
        Mutation::Update { body, legacy, .. } => (
            model::string(body, "expected_revision", !*legacy, !*legacy)?,
            !*legacy,
        ),
        Mutation::Delete {
            revision, legacy, ..
        } => (revision.clone(), !*legacy),
        Mutation::Provider { revision, .. } => (Some(revision.clone()), true),
    };
    if let Some(expected) = expected
        && expected != current
    {
        return Err(ApiError::structured(
            409,
            "stale_revision",
            json!({"code":"stale_revision","current_revision":current}),
        ));
    }
    let credentials = models.clone();
    let mapping = if backfill {
        identity::backfill(models)
    } else {
        HashMap::new()
    };
    match command {
        Mutation::Add(body) => model::create(&body, models, providers, &credentials)?,
        Mutation::Batch(body) => batch(&body, models, providers, &credentials, &mapping)?,
        Mutation::Update {
            key,
            body,
            legacy,
            share,
        } => {
            let index = if legacy {
                model::legacy(models, &key)?
            } else {
                model::find(models, &key, &mapping)?
            };
            model::update(&mut models[index], &body, providers)?;
            if let Some(shared) = share {
                set_share(&mut models[index], shared);
            }
        }
        Mutation::Delete { key, legacy, .. } => {
            let index = if legacy {
                model::legacy(models, &key)?
            } else {
                model::find(models, &key, &mapping)?
            };
            model::remove(models, providers, index);
        }
        Mutation::Provider { key, body, .. } => {
            model::mutate_provider(models, providers, &key, &mapping, body.as_ref())?
        }
    }
    Ok(())
}
/// The most saved models one batch may remove.
const BATCH_REMOVE_MAX: usize = 1000;
/// `POST …/deployments/batch`: `{expected_revision, deployments?, remove?}`
/// adds `deployments` and removes the saved models whose ids `remove` lists,
/// all or nothing. Every id (to remove, or an addition's
/// `credential_deployment_id`) names a model of the list the revision
/// identifies (`credentials`, before this change), so neither the order nor
/// the identities a write assigns matter: removing the model a provider card
/// stands for and adding another through that card is one valid change.
fn batch(
    body: &Value,
    models: &mut Vec<Value>,
    providers: &mut Vec<Value>,
    credentials: &[Value],
    mapping: &HashMap<String, String>,
) -> ApiResult<()> {
    model::object(body, &["expected_revision", "deployments", "remove"])?;
    let entries = match body.get("deployments") {
        None => &[][..],
        Some(value) => value
            .as_array()
            .filter(|v| v.len() <= 50)
            .ok_or_else(|| invalid("deployments must contain at most 50 entries"))?,
    };
    let remove = match body.get("remove") {
        None => &[][..],
        Some(value) => value
            .as_array()
            .filter(|v| v.len() <= BATCH_REMOVE_MAX)
            .ok_or_else(|| invalid("remove must list at most 1000 deployment ids"))?,
    };
    if entries.is_empty() && remove.is_empty() {
        return Err(invalid(
            "deployments must contain 1 to 50 entries, or remove at least one deployment id",
        ));
    }
    let mut indices = Vec::with_capacity(remove.len());
    for id in remove {
        let id = id
            .as_str()
            .filter(|id| !id.trim().is_empty())
            .ok_or_else(|| invalid("remove must list deployment ids"))?;
        let index = model::find(models, id, mapping)?;
        if indices.contains(&index) {
            return Err(invalid("remove lists one deployment twice"));
        }
        indices.push(index);
    }
    // From the last place to the first, so each index still names its entry.
    indices.sort_unstable_by(|a, b| b.cmp(a));
    for index in indices {
        model::remove(models, providers, index);
    }
    for entry in entries {
        model::create(entry, models, providers, credentials)?;
    }
    Ok(())
}
/// Share a saved model with users' conversions, or make it private again.
fn set_share(entry: &mut Value, shared: bool) {
    if !entry["model_info"].is_object() {
        entry["model_info"] = json!({});
    }
    let info = entry["model_info"].as_object_mut().unwrap();
    if shared {
        info.insert("share".into(), json!("shared"));
    } else {
        info.remove("share");
    }
}
/// The editable fields of the saved connection `id`, the key only masked.
pub(super) fn credentials(data: &Data, id: &str) -> ApiResult<Value> {
    let connection = connection(data, id, None)?;
    let mut key = connection["api_key"].clone();
    // The keyless placeholder is no key, and its connection never uses
    // the environment's.
    let placeholder = key.as_str() == Some(model::NO_KEY);
    if placeholder || key.as_str() == Some("") {
        key = Value::Null;
    }
    // A connection without a stored key may still be served by the
    // environment (a process variable or a dotenv file); say so instead of
    // reporting the key as missing.
    let mut detected = Value::Null;
    if !placeholder
        && key.is_null()
        && connection["use_environment_credentials"].as_bool() != Some(false)
    {
        let env = markitai_core::config::environment();
        if let Some(variable) = markitai_core::provider_management::environment_key_variable(
            connection["provider"].as_str().unwrap_or_default(),
            &env,
        ) {
            key = json!(format!("env:{variable}"));
            detected = json!("environment");
        }
    }
    // A stored key is never returned, only its masked form; an update
    // without `api_key` keeps it. The address keeps its text but not its
    // userinfo or secret parameters; sent back unchanged, it keeps the
    // stored one.
    let masked = key.as_str().map(model::masked_key);
    let base = connection["api_base"]
        .as_str()
        .map(markitai_core::output::masked_url);
    Ok(
        json!({"api_key":masked,"api_key_masked":masked,"api_key_source":detected,"api_base":base,"api_base_placeholder":markitai_core::provider_management::provider_default_base(connection["provider"].as_str().unwrap_or_default())}),
    )
}
/// A discovery request resolved over these saved connections.
pub(super) fn resolve_discovery(data: &Data, body: &Value) -> ApiResult<Value> {
    model::object(
        body,
        &[
            "provider",
            "provider_id",
            "deployment_id",
            "api_key",
            "api_base",
            "refresh",
        ],
    )?;
    let provider = model::string(body, "provider", true, true)?.unwrap();
    let provider_id = model::string(body, "provider_id", false, false)?;
    let deployment_id = model::string(body, "deployment_id", false, false)?;
    let saved = if provider_id.is_some() || deployment_id.is_some() {
        connection(
            data,
            provider_id.as_deref().unwrap_or(""),
            deployment_id.as_deref(),
        )
        .ok()
    } else {
        None
    };
    let body = &model::unchanged_base(
        body,
        saved.as_ref().and_then(|saved| saved["api_base"].as_str()),
    );
    let key = model::client_field(body, "api_key")?;
    let base = model::client_field(body, "api_base")?;
    let refresh = match body.get("refresh") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| invalid("refresh must be boolean"))?,
    };
    if provider_id.is_some() && deployment_id.is_some() {
        return Err(invalid("send one credential reference"));
    }
    let fallback = if provider_id.is_some() || deployment_id.is_some() {
        connection(
            data,
            provider_id.as_deref().unwrap_or(""),
            deployment_id.as_deref(),
        )?
    } else {
        json!({})
    };
    let provider = provider.to_ascii_lowercase();
    let supplied_key = body.get("api_key").is_some();
    let resolved_base = if body.get("api_base").is_some() {
        base.map(Value::String).unwrap_or(Value::Null)
    } else {
        fallback["api_base"].clone()
    };
    if let Some(old_provider) = fallback["provider"].as_str() {
        model::check_reuse(
            old_provider,
            &provider,
            fallback["api_base"].as_str(),
            resolved_base.as_str(),
            supplied_key,
        )?;
    }
    let allow_environment = !supplied_key
        && if fallback["provider"].is_string() {
            fallback["use_environment_credentials"].as_bool() != Some(false)
        } else {
            body.get("api_base").is_none()
        };
    let resolved_key = if supplied_key {
        key.map(Value::String).unwrap_or(Value::Null)
    } else {
        fallback["api_key"].clone()
    };
    Ok(
        json!({"provider":provider,"api_key":resolved_key,"api_base":resolved_base,"refresh":refresh,"use_environment_credentials":allow_environment || model::local(&provider)}),
    )
}
/// A connection test resolved over these saved models.
pub(super) fn resolve_probe(data: &Data, body: &Value) -> ApiResult<Value> {
    model::object(
        body,
        &[
            "deployment_id",
            "model_name",
            "model",
            "api_key",
            "api_base",
        ],
    )?;
    let id = model::string(body, "deployment_id", false, true)?;
    let group = model::string(body, "model_name", false, true)?;
    let name = model::string(body, "model", false, true)?;
    let key = model::client_field(body, "api_key")?;
    let base = model::client_field(body, "api_base")?;
    if [&id, &group, &name]
        .iter()
        .any(|v| v.as_deref() == Some(""))
    {
        return Err(invalid("model references cannot be blank"));
    }
    if id.is_some() || group.is_some() {
        if id.is_some() && group.is_some() || name.is_some() || key.is_some() || base.is_some() {
            return Err(invalid(
                "stored reference cannot be combined with other probe fields",
            ));
        }
        let entry = if let Some(id) = id {
            data.models
                .iter()
                .enumerate()
                .chain(data.detected.iter().enumerate())
                .find(|(index, entry)| identity::id(entry, *index) == id)
                .map(|(_, entry)| entry)
                .ok_or_else(|| invalid("deployment not found"))?
        } else {
            let name = group.unwrap();
            let index = model::legacy(&data.models, &name).map_err(|error| {
                if error.status.as_u16() == 404 {
                    invalid("model_name not found")
                } else {
                    error
                }
            })?;
            &data.models[index]
        };
        return Ok(probe_params(entry, &data.providers));
    }
    let name = name.ok_or_else(|| invalid("deployment_id, model_name or model is required"))?;
    // An address the caller names; a stored one is the owner's.
    model::refuse_ambient_login_address(&name, base.as_deref())?;
    let provider = name
        .split_once('/')
        .map_or("openai", |(provider, _)| provider);
    let supplied_key = body.get("api_key").is_some();
    let mut result = json!({"model":name,"api_key":key,"api_base":base,"use_environment_credentials":!supplied_key && body.get("api_base").is_none() || model::local(provider)});
    if !supplied_key && !model::local(provider) {
        let candidates: Vec<Value> = data
            .models
            .iter()
            .chain(&data.detected)
            .filter(|entry| entry["litellm_params"]["model"] == name)
            .map(|entry| probe_params(entry, &data.providers))
            .collect();
        let selected = if body.get("api_base").is_some() {
            let selected = candidates
                .iter()
                .find(|params| model::same_base(params["api_base"].as_str(), base.as_deref()));
            if selected.is_none() && !candidates.is_empty() {
                return Err(invalid(
                    "saved model credentials cannot be used with another endpoint",
                ));
            }
            selected
        } else {
            candidates.first()
        };
        if let Some(params) = selected {
            result["api_key"] = params["api_key"].clone();
            result["use_environment_credentials"] = params["use_environment_credentials"].clone();
            // Send the original configured endpoint, never a request-controlled alias.
            result["api_base"] = params["api_base"].clone();
            return Ok(result);
        }
    }
    // A draft at an address the caller names is tested as it would be
    // saved: without a key, with the placeholder (never the server's own).
    if result["use_environment_credentials"] == false {
        result["api_key"] = model::keyless(
            result["api_key"].clone(),
            &result["api_base"],
            provider,
            false,
        );
    }
    Ok(result)
}
fn read_only() -> ApiError {
    ApiError::new(
        409,
        "settings_read_only",
        "Session model/provider overrides are active; edit the selected configuration file and restart without those overrides",
    )
}
fn durability_unknown() -> ApiError {
    ApiError::new(
        500,
        "settings_durability_unknown",
        "Configuration was written and activated, but directory durability could not be confirmed; reload settings before another change",
    )
}
/// Single immutable startup read of a service's configuration so base,
/// written consent and store initialization derive from identical file bytes.
pub(crate) struct StartupSnapshot {
    pub cfg: Value,
    pub written: Value,
    pub raw_bytes: Option<Vec<u8>>,
}

pub(in crate::server) fn load_startup(source: &SettingsSource) -> ApiResult<StartupSnapshot> {
    let raw_bytes = read(&source.path)?;
    let mut written = parse(raw_bytes.as_deref())?;
    if source.origin == PROJECT {
        for note in markitai_core::config::seal_project_models(&mut written) {
            eprintln!("{note}");
        }
    }
    if let Some(overrides) = source.overrides.clone() {
        markitai_core::config::merge(&mut written, overrides);
    }
    let cfg = markitai_core::config::normalize(&written)
        .map_err(|_| invalid("invalid service configuration"))?;
    Ok(StartupSnapshot {
        cfg,
        written,
        raw_bytes,
    })
}

#[cfg(test)]
pub(in crate::server) fn load_base(source: &SettingsSource) -> ApiResult<Value> {
    Ok(load_startup(source)?.cfg)
}
fn list(value: &Value, key: &str) -> Option<Vec<Value>> {
    value.get("llm")?.get(key)?.as_array().cloned()
}
/// The origin of a `./markitai.json` found in the working directory.
const PROJECT: &str = "project";

fn runtime(
    base: &Value,
    models: &[Value],
    providers: &[Value],
    detected: &[Value],
    project: bool,
) -> ApiResult<Value> {
    build(base, models, providers, detected, project)
        .map_err(|_| invalid("invalid model/provider configuration"))
}
/// `base` with these models and providers in effect; else why not. A
/// `project` configuration (found in the working directory) keeps its models
/// at their own address off the environment's keys.
fn build(
    base: &Value,
    models: &[Value],
    providers: &[Value],
    detected: &[Value],
    project: bool,
) -> Result<Value, String> {
    let mut cfg = base.clone();
    let mut seen = std::collections::HashSet::new();
    let mut effective = Vec::new();
    for entry in models.iter().chain(detected) {
        let key = (
            entry["litellm_params"]["model"].clone().to_string(),
            entry["litellm_params"]["api_base"].clone().to_string(),
            entry["model_name"].clone().to_string(),
        );
        if seen.insert(key) {
            effective.push(entry.clone());
        }
    }
    cfg["llm"]["model_list"] = json!(effective);
    cfg["llm"]["providers"] = json!(providers);
    if project {
        // Seal only LLM model/provider entries here: `base` already had its
        // project browser fields sealed in `load_base`/`replace_config` before
        // trusted CLI/env overrides were merged.
        markitai_core::config::seal_project_llm_models(&mut cfg);
    }
    let mut normalized =
        markitai_core::config::normalize(&cfg).map_err(|error| error.to_string())?;
    markitai_core::preserve_snapshot_explicit_remote_consent(base, &mut normalized);
    Ok(normalized)
}
fn connection(data: &Data, id: &str, deployment: Option<&str>) -> ApiResult<Value> {
    if id.starts_with("env:") {
        return model::environment_connection(id);
    }
    if let Some(deployment) = deployment {
        model::find(&data.models, deployment, &HashMap::new())?;
    }
    if let Some(saved) = data.providers.iter().find(|p| p["id"] == id) {
        return Ok(saved.clone());
    }
    let id = if let Some(id) = id.strip_prefix("legacy:") {
        id
    } else if let Some(id) = deployment {
        id
    } else {
        return Err(missing());
    };
    let entry = &data.models[model::find(&data.models, id, &HashMap::new())?];
    let params = probe_params(entry, &data.providers);
    Ok(
        json!({"provider":model::connection_provider(entry, &data.providers),"api_key":params["api_key"],"api_base":params["api_base"],"use_environment_credentials":params["use_environment_credentials"]}),
    )
}
fn probe_params(entry: &Value, providers: &[Value]) -> Value {
    let params = model::params(entry, providers);
    json!({"model":params["model"],"api_key":params["api_key"],"api_base":params["api_base"],"use_environment_credentials":params["use_environment_credentials"].as_bool() != Some(false)})
}

fn parse(bytes: Option<&[u8]>) -> ApiResult<Value> {
    let value: Value = if let Some(bytes) = bytes {
        serde_json::from_slice(bytes).map_err(|_| failure())?
    } else {
        json!({})
    };
    if !value.is_object() {
        return Err(failure());
    }
    Ok(value)
}
fn read(path: &Path) -> ApiResult<Option<Vec<u8>>> {
    markitai_core::config::read_file(path).map_err(|_| failure())
}
fn save(path: &Path, value: &Value, original: Option<&[u8]>) -> ApiResult<bool> {
    save_with_sync(
        path,
        value,
        original,
        markitai_core::platform::sync_directory,
    )
}
fn save_bytes(path: &Path, bytes: &[u8], original: Option<&[u8]>) -> ApiResult<bool> {
    save_bytes_with_sync(
        path,
        bytes,
        original,
        markitai_core::platform::sync_directory,
    )
}
fn save_with_sync(
    path: &Path,
    value: &Value,
    original: Option<&[u8]>,
    sync: impl FnOnce(&Path) -> std::io::Result<()>,
) -> ApiResult<bool> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|_| failure())?;
    bytes.push(b'\n');
    save_bytes_with_sync(path, &bytes, original, sync)
}
/// Replace the file at `path` with `bytes` if it still holds `original`;
/// whether the directory is known to be durable.
fn save_bytes_with_sync(
    path: &Path,
    bytes: &[u8],
    original: Option<&[u8]>,
    sync: impl FnOnce(&Path) -> std::io::Result<()>,
) -> ApiResult<bool> {
    let staged = markitai_core::config::stage_file(path, bytes).map_err(|error| {
        if error.kind() == std::io::ErrorKind::FileTooLarge {
            ApiError::new(422, "config_too_large", "configuration exceeds 8 MiB limit")
        } else {
            failure()
        }
    })?;
    let directory = staged.directory().to_owned();
    let lock_name = format!(
        ".{}.lock",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("markitai.json")
    );
    let lock_path = directory.join(lock_name);
    markitai_core::output::check_path(&lock_path, false).map_err(|_| failure())?;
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
    let lock = markitai_core::platform::open_no_follow(&lock_options, &lock_path)
        .map_err(|_| failure())?;
    lock.lock().map_err(|_| failure())?;
    if read(path)?.as_deref() != original {
        let _ = lock.unlock();
        return Err(ApiError::new(
            409,
            "config_changed",
            "Configuration changed during save; reload settings",
        ));
    }
    staged.publish().map_err(|_| {
        let _ = lock.unlock();
        failure()
    })?;
    let _ = lock.unlock();
    // The rename has committed. A later sync failure cannot truthfully roll back memory.
    Ok(sync(&directory).is_ok())
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
