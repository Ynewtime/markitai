mod asset_store;
mod browser;
mod browser_install;
mod browser_runtime;
pub mod build_info;
mod cache_store;
pub mod config;
pub mod console;
pub mod conversion_cache;
pub mod document_json;
mod fetch;
pub mod fetch_cache;
pub mod formats;
mod image_enrichment;
mod images;
mod llm;
pub mod llm_cache;
mod llm_runtime;
mod markdown;
pub mod notices;
mod ocr;
mod office_media;
mod office_render;
mod opc;
pub mod output;
#[doc(hidden)]
pub mod output_name;
mod output_profiles;
pub mod page_capture;
mod pdf_budget;
mod pdf_media;
mod pdf_raster;
#[doc(hidden)]
pub mod platform;
mod preparation;
pub mod preview;
mod pricing;
mod private_install;
mod process_groups;
mod proxy;
mod public_net;
#[doc(hidden)]
pub mod sort;
mod titles;
pub mod url_list;
#[doc(hidden)]
pub use preparation::{
    PreparedConversion, prepare_with_normalized_config, prepare_with_publication,
};
#[doc(hidden)]
pub mod provider_batch;
pub mod provider_management;
#[doc(hidden)]
pub use rusqlite;
pub mod spa_domains;
mod store_retry;
pub mod subscription;
#[cfg(target_os = "macos")]
mod system_frameworks;
#[cfg(all(test, unix))]
mod test_scripts;
mod trust;
mod types;
mod word_count;

pub use browser_runtime::BrowserRuntime;
pub use document_json::{DocumentJson, DocumentJsonContext, document_json};
pub use fetch::cloudflare::cloudflare_capabilities;
/// Remote-fallback consent a host installs once per process (the CLI does;
/// without it `auto` never sends a URL to a remote service).
pub use fetch::consent::{
    ConsentRequest, RemoteFallback, RemoteNotice, preserve_snapshot_explicit_remote_consent,
    set_remote_fallback, set_snapshot_explicit_remote_consent,
};
pub use fetch::summarize_attempt_reason;
pub use images::is_image_extension;
pub use llm_runtime::LlmRuntime;

/// A blocking HTTP client builder that trusts what every markitai client
/// trusts (the built-in roots and the system's, see `trust.rs`) and goes
/// through the proxy decision of runtime downloads (`proxy::http_api`). The
/// CLI's update check and `markitai update` use it.
#[doc(hidden)]
pub fn http_client_builder() -> Result<reqwest::blocking::ClientBuilder> {
    proxy::http_api(trust::client_builder())
}
/// Whether `found` is a `major.minor` format number above `current` (also
/// `major.minor`): a record a newer markitai wrote, which this build refuses
/// and leaves as it is rather than reading it as damaged.
#[doc(hidden)]
pub fn newer_format(found: &str, current: &str) -> bool {
    fn number(text: &str) -> Option<(u64, u64)> {
        let (major, minor) = text.split_once('.')?;
        let part = |part: &str| {
            (!part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
                .then(|| part.parse().ok())
                .flatten()
        };
        Some((part(major)?, part(minor)?))
    }
    number(found)
        .zip(number(current))
        .is_some_and(|(found, current)| found > current)
}

/// Cached logical parallelism for worker pools inside this process.
///
/// Calling `std::thread::available_parallelism()` repeatedly executes
/// `sched_getaffinity` and reads `/proc/self/cgroup` on Linux on every call.
pub(crate) fn available_parallelism() -> usize {
    static PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARALLELISM
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get))
}

/// Lowercase hexadecimal spelling of digest bytes, as `{:x}` rendered them
/// before `sha2` 0.11 (whose output arrays do not implement `LowerHex`).
#[doc(hidden)]
pub fn hex(bytes: impl AsRef<[u8]>) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let bytes = bytes.as_ref();
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    text
}
pub use browser::{BrowserStatus, DetectedBrowserApp, DetectedLiveBrowser};
/// Kill every external runtime process group this library started (Chromium,
/// LibreOffice, official subscription runtimes). Async-signal-safe, for a host
/// that is about to terminate; caller-held browser sessions are untouched.
pub use process_groups::terminate_all as terminate_child_process_groups;
pub use types::*;
/// Available optional local capabilities; probing never launches a backend.
pub fn browser_available() -> bool {
    browser::available()
}

/// Whether a local browser is available for the given configuration (honoring
/// `fetch.playwright.executable_path` and `MARKITAI_BROWSER_EXECUTABLE`).
pub fn browser_available_for(config: &Value) -> bool {
    browser::available_for(config)
}

/// Inspect active browser resolution, managed headless-shell status, and
/// macOS `.app` bundle opt-in candidates without launching any browser.
pub fn browser_status(config: &Value) -> BrowserStatus {
    browser::status(config)
}

pub fn local_ocr_available() -> bool {
    ocr::available()
}

pub use ocr::{LocalOcrModel, LocalOcrModelState, lang_spelling as ocr_lang_spelling};
#[cfg(target_os = "macos")]
pub use ocr::{serve_vision_reader, start_vision_reader};

/// The model files the portable OCR engine needs for the configuration's
/// `ocr.lang`, each with whether it is installed; `None` when this process
/// reads with another engine. Probing never downloads or creates files.
pub fn local_ocr_models(config: &Value) -> Result<Option<Vec<LocalOcrModel>>> {
    ocr::portable_models(config)
}

/// The portable OCR engine this process reads with: `qppocr` (tract takes
/// over for Korean lines, a processor qppocr cannot use and images it fails
/// on) or `tract`. Nothing is loaded.
pub fn local_ocr_engine() -> &'static str {
    ocr::portable_engine()
}

/// Load the portable OCR engine's models for the configuration's `ocr.lang`
/// and prepare them for a PDF page, as the first OCR job of this process
/// would otherwise do while it waits (about a third of a second on a fast
/// machine). They stay loaded for the life of the process. Never downloads;
/// `false` when a model is not installed or this process reads with another
/// engine.
pub fn warm_local_ocr(config: &Value) -> bool {
    ocr::warm(config)
}

/// Explicitly download the missing files [`local_ocr_models`] lists from
/// their official sources (RapidOCR's ModelScope mirror of PaddleOCR's
/// models; PaddlePaddle's Hugging Face repository for the qppocr engine's
/// classifier), each verified by size and SHA-256, into the private Markitai
/// home; returns the files installed.
pub fn install_local_ocr_models(config: &Value) -> Result<Vec<PathBuf>> {
    ocr::install_portable_models(config)
}

/// Whether this process is an x86_64 build translated by Rosetta on Apple
/// silicon, where Vision text recognition fails even though the API is present.
pub fn rosetta_translated() -> bool {
    #[cfg(target_os = "macos")]
    return system_frameworks::translated();
    #[cfg(not(target_os = "macos"))]
    false
}

/// Every build has a PDF page renderer (CoreGraphics on macOS, hayro
/// elsewhere), so Office rendering needs only LibreOffice.
pub fn office_render_available() -> bool {
    office_render::available()
}

/// Launch and close an isolated browser session; no document or provider request is made.
/// The largest local input file, and the largest fetched response body.
pub(crate) const MAX_INPUT_BYTES: u64 = 500 * 1024 * 1024;

/// The browser startup failure [`browser_diagnostic`] reports when Chromium
/// refuses to run as root, a fixed text that names no path or output.
pub const BROWSER_ROOT_SANDBOX_REFUSED: &str = browser::ROOT_SANDBOX_REFUSED;
/// The failure [`browser_diagnostic`] reports when Chromium did not start in
/// a minute nor in half a minute more: installed, but slow to start.
pub const BROWSER_SLOW_TO_START: &str = browser::SLOW_TO_START;

/// A successful launch is remembered in `MARKITAI_HOME` for seven days, for
/// the same browser executable and markitai, and stands for a new one.
pub fn browser_diagnostic() -> Result<Option<PathBuf>> {
    browser::diagnostic()
}

/// Configuration-aware browser diagnostic (honors `fetch.playwright.executable_path`).
pub fn browser_diagnostic_for(config: &Value) -> Result<Option<PathBuf>> {
    browser::diagnostic_for(config)
}

/// Whether [`browser_diagnostic`] only asked this browser for its version
/// instead of launching it (a browser inside a macOS application bundle).
pub fn browser_diagnostic_leaves_app_untouched(executable: &Path) -> bool {
    browser::diagnostic_leaves_app_untouched(executable)
}

/// Explicitly install and validate the official headless browser in Markitai's private home.
pub fn install_browser() -> Result<PathBuf> {
    browser_install::install()
}

/// Explicitly install and validate the official headless browser in Markitai's
/// private home regardless of configured executable overrides.
pub fn install_managed_browser() -> Result<PathBuf> {
    browser_install::install_managed()
}

/// Check that the optional Office executable starts within a bounded deadline.
pub fn office_diagnostic() -> Result<Option<PathBuf>> {
    office_render::diagnostic()
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The warning of a conversion that requested model processing and kept only
/// its base output because no model answered (see
/// [`ConversionOutput::no_model_succeeded`]). Clients may match it exactly.
const NO_MODEL_SUCCEEDED: &str =
    "No model succeeded for this document; only the base Markdown was kept.";

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Report local model configuration without contacting a provider or exposing keys.
pub fn llm_capabilities(config: &Value) -> LlmCapabilities {
    llm::capabilities(config, &config::environment())
}

/// API keys the configured models need and do not have, checked without
/// sending anything.
pub mod llm_keys {
    pub use crate::llm::keys::{
        MissingKey, dotenv_file, left_out_message, mark_reported, no_usable_model_message,
        set_command,
    };

    /// The models a conversion would leave out because a key they need is
    /// not set, and whether any model is left.
    pub fn check(config: &serde_json::Value) -> (Vec<MissingKey>, bool) {
        crate::llm::key_check(config, &crate::config::environment())
    }

    /// [`check`] against the given environment.
    pub fn check_with(
        config: &serde_json::Value,
        env: &std::collections::HashMap<String, String>,
    ) -> (Vec<MissingKey>, bool) {
        crate::llm::key_check(config, env)
    }
}

/// Return the native router's eligible vision model identities without a network probe.
pub fn llm_vision_models(config: &Value) -> Vec<String> {
    llm::vision_models(config, &config::environment())
}

pub fn convert(source: &str, options: ConvertOptions) -> Result<ConversionOutput> {
    convert_with_context(source, options, ConvertContext::default())
}

/// Convert while retaining recorded model usage if a later stage fails.
pub fn convert_detailed(source: &str, options: ConvertOptions) -> DetailedResult<ConversionOutput> {
    convert_with_context_detailed(source, options, ConvertContext::default())
}

/// Shares native run resources without adding fields to binding requests.
#[doc(hidden)]
pub fn convert_with_context(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
) -> Result<ConversionOutput> {
    convert_with_publication(source, options, context, None)
}

/// Detailed conversion with the same caller-owned runtime and routing context.
#[doc(hidden)]
pub fn convert_with_context_detailed(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
) -> DetailedResult<ConversionOutput> {
    convert_with_publication_detailed(source, options, context, None)
}

/// Native callers may supply an already acquired document publication claim.
/// Existing conversion and serialized adapter entrypoints remain independent.
#[doc(hidden)]
pub fn convert_with_publication(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
    publication: Option<&dyn output::Publication>,
) -> Result<ConversionOutput> {
    convert_with_publication_detailed(source, options, context, publication)
        .map_err(|failure| failure.error)
}

/// Retain recorded usage for failures, including final output publication errors.
#[doc(hidden)]
pub fn convert_with_publication_detailed(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
    publication: Option<&dyn output::Publication>,
) -> DetailedResult<ConversionOutput> {
    convert_scoped(source, options, None, context, publication, None)
}

#[doc(hidden)]
pub fn convert_with_normalized_config_detailed(
    source: &str,
    output_dir: Option<PathBuf>,
    normalized_config: &Value,
    reserved_stem: Option<&str>,
    context: ConvertContext<'_>,
    publication: Option<&dyn output::Publication>,
) -> DetailedResult<ConversionOutput> {
    convert_scoped(
        source,
        ConvertOptions {
            output_dir,
            ..Default::default()
        },
        Some((normalized_config, reserved_stem)),
        context,
        publication,
        None,
    )
}

/// [`convert_with_context_detailed`] that also keeps, at `html_snapshot`, the
/// HTML a URL's page content was converted from in this process by the static
/// or browser fetch (at most 10 MiB), for showing the page beside its
/// Markdown. Nothing is written for a file, a PDF, a remote service's
/// Markdown or a page-cache hit; a snapshot that cannot be written is skipped.
#[doc(hidden)]
pub fn convert_with_html_snapshot(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
    html_snapshot: &Path,
) -> DetailedResult<ConversionOutput> {
    let mut capture = page_capture::PageCapture::default();
    let result = convert_scoped(source, options, None, context, None, Some(&mut capture));
    if let Some(html) = &capture.html {
        keep_html(html_snapshot, html);
    }
    result
}

/// [`convert_with_context_detailed`] that also fills `capture` with what a
/// URL's page load left for showing the page beside its Markdown: the HTML
/// its content was converted from (or the DOM of the browser that took its
/// screenshots), how usable that page and the screenshots were, the page's
/// block boxes, and compare screenshots when the context's browser runtime
/// keeps them ([`BrowserRuntime::keeping_compare_screenshots`]). It is
/// filled as soon as the page is loaded, so it holds the page even when a
/// later stage fails; nothing is written anywhere.
#[doc(hidden)]
pub fn convert_with_page_capture(
    source: &str,
    options: ConvertOptions,
    context: ConvertContext<'_>,
    capture: &mut page_capture::PageCapture,
) -> DetailedResult<ConversionOutput> {
    convert_scoped(source, options, None, context, None, Some(capture))
}

/// Fetch a URL's original snapshot for the workbench's Compare view (its HTML
/// page, browser compare screenshots + block boxes, or raw PDF bytes when the
/// URL serves a PDF) without running PDF text extraction, OCR, LLM or writing
/// any conversion outputs.
#[doc(hidden)]
pub fn capture_url_original(
    url: &str,
    normalized_config: &Value,
    context: ConvertContext<'_>,
) -> Result<page_capture::PageCapture> {
    let fetched = fetch::fetch_for_capture(
        url,
        normalized_config,
        context.explicit_fetch_strategy,
        context.browser_runtime,
        context.public_only,
        context.remote_services_refused,
    )?;
    let mut capture = page_capture::PageCapture::default();
    match fetched.content {
        fetch::FetchContent::Document(_) => {
            if let Some(pdf) = fetched.pdf {
                capture.pdf = Some(pdf);
            }
            if let Some(html) = fetched.html {
                let page_url = fetched.html_url.as_deref().unwrap_or(url);
                capture.page = Some(page_capture::page_quality(page_url, &html));
                capture.html = Some(html);
            }
            if let Some(view) = fetched.view {
                capture.screenshot = Some(view.quality);
                capture.blocks = view.blocks;
                capture.compare_shots = view.compare;
            }
        }
        fetch::FetchContent::Pdf(downloaded) => {
            if downloaded.bytes.len() > page_capture::MAX_CAPTURED_PDF_BYTES {
                return Err(Error::Conversion(format!(
                    "captured PDF exceeds {} MiB preview limit",
                    page_capture::MAX_CAPTURED_PDF_BYTES / (1024 * 1024)
                )));
            }
            capture.pdf = Some(downloaded.bytes);
        }
    }
    Ok(capture)
}

fn convert_scoped(
    source: &str,
    options: ConvertOptions,
    pre_normalized: Option<(&Value, Option<&str>)>,
    context: ConvertContext<'_>,
    publication: Option<&dyn output::Publication>,
    capture: Option<&mut page_capture::PageCapture>,
) -> DetailedResult<ConversionOutput> {
    let mut scope = None;
    let mut fetch_attempts = Vec::new();
    let result = convert_inner(
        source,
        options,
        pre_normalized,
        context,
        publication,
        &mut scope,
        &mut fetch_attempts,
        None,
        capture,
    );
    result.map_err(|error| ConversionFailure {
        error,
        usage: scope
            .as_ref()
            .map(llm::DocumentScope::usage)
            .unwrap_or_default(),
        fetch_attempts,
    })
}

#[allow(clippy::too_many_arguments)]
fn convert_inner(
    source: &str,
    options: ConvertOptions,
    pre_normalized: Option<(&Value, Option<&str>)>,
    context: ConvertContext<'_>,
    publication: Option<&dyn output::Publication>,
    document_scope: &mut Option<llm::DocumentScope>,
    fetch_attempts: &mut Vec<FetchAttempt>,
    mut prepared: Option<&mut output::PreparedOutput>,
    capture: Option<&mut page_capture::PageCapture>,
) -> Result<ConversionOutput> {
    let start = Instant::now();
    if source.trim().is_empty() {
        return Err(Error::InvalidInput("Input cannot be empty".into()));
    }
    let mut cfg = if let Some(value) = options.config {
        if !value.is_object() {
            return Err(Error::Config("config must be an object".into()));
        }
        config::normalize(&value)?
    } else if let Some((normalized, reserved_stem)) = pre_normalized {
        let mut cfg = normalized.clone();
        if let Some(stem) = reserved_stem {
            cfg["output"]["reserved_stem"] = json!(stem);
            if cfg["output"]["filename"].is_string() {
                cfg["output"]["filename"] = json!(format!("{stem}.md"));
            }
        }
        cfg
    } else {
        config::load(None, None)?
    };
    if let Some(explicit) = context.explicit_remote_consent {
        cfg["fetch"]["_remote_consent_explicit"] = json!(explicit);
    }
    for (path, value) in [
        ("/llm/enabled", options.llm),
        ("/ocr/enabled", options.ocr),
        ("/screenshot/enabled", options.screenshot),
        ("/image/alt_enabled", options.alt),
        ("/image/desc_enabled", options.desc),
    ] {
        if let Some(value) = value {
            *cfg.pointer_mut(path)
                .ok_or_else(|| Error::Config(format!("Invalid config at {path}")))? =
                Value::Bool(value);
        }
    }
    if let Some(profile) = options.profile {
        if !matches!(profile.as_str(), "rag" | "obsidian" | "okf") {
            return Err(Error::Config(format!("Invalid output profile: {profile}")));
        }
        cfg["output"]["profile"] = json!(profile);
    }
    let is_url = is_url(source);
    if source.contains("://") && !is_url {
        return Err(Error::InvalidInput(
            "Only HTTP and HTTPS URLs are supported".into(),
        ));
    }
    let input_path = config::expand_home(Path::new(source));
    let image_input = !is_url
        && input_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(is_image_extension);
    let output_dir = options.output_dir.map(|path| config::expand_home(&path));
    // Only a document that would otherwise publish nothing uses the store.
    let stdout_assets = context.stdout_assets.filter(|_| output_dir.is_none());
    let name_extension = input_path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    // A document saved under another type's extension (a PDF named .docx, a
    // Word file named .pdf) is read as what its content says it is.
    let real_extension = if is_url || image_input {
        None
    } else {
        formats::real_extension(&input_path, &name_extension)
    };
    let document_extension = real_extension.unwrap_or(&name_extension);
    let mut pdf_input = !is_url && document_extension == "pdf";
    let mut pdf_media_requested = pdf_input
        && (config::enabled(&cfg, "/ocr/enabled") || config::enabled(&cfg, "/screenshot/enabled"));
    let office_kind = if is_url {
        None
    } else {
        office_render::kind(document_extension)
    };
    let vlm_disabled =
        if config::enabled(&cfg, "/ocr/enabled") && config::enabled(&cfg, "/llm/enabled") {
            config::environment()
                .get("MARKITAI_NO_VLM_OCR")
                .is_some_and(|value| config::env_opt_out(value))
        } else {
            false
        };
    // An Office document's pages are rendered for screenshots, and with OCR
    // only for a vision model: as in Python markitai, `--ocr` adds no local
    // OCR of pages that show the document's own text.
    let office_vlm_ocr = config::enabled(&cfg, "/ocr/enabled")
        && config::enabled(&cfg, "/llm/enabled")
        && !vlm_disabled;
    let office_media_wanted =
        office_kind.is_some() && (office_vlm_ocr || config::enabled(&cfg, "/screenshot/enabled"));
    // Page screenshots and vision OCR render the document through LibreOffice.
    // Without it the document's own text is converted and the missing page
    // capture is one warning, so a preset such as `rich`, or OCR over a folder,
    // still converts its Office files. Only `screenshot_only`, where the
    // screenshots are the whole requested output, keeps failing.
    // Numbers capture is unsupported with or without LibreOffice: its own error
    // says so, and no installation would change it.
    let office_numbers = input_path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("numbers"));
    let office_ocr_without_renderer =
        office_media_wanted && !office_numbers && !office_render_available();
    let mut office_media_requested = office_media_wanted && !office_ocr_without_renderer;
    let mut input_file_len = None;
    if !is_url {
        let path = &input_path;
        output::check_user_path(path, config::enabled(&cfg, "/output/allow_symlinks"))?;
        let meta = std::fs::metadata(path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                Error::NotFound(source.into())
            } else {
                Error::Io(error)
            }
        })?;
        let numbers_package = meta.is_dir() && formats::is_numbers_package_path(path);
        if meta.is_dir() && !numbers_package {
            return Err(Error::IsDirectory(source.into()));
        }
        if !meta.is_file() && !numbers_package {
            return Err(Error::InvalidInput(format!(
                "Input is not a file: {source}"
            )));
        }
        if meta.is_file() && meta.len() > MAX_INPUT_BYTES {
            return Err(Error::InvalidInput(
                "Input exceeds the 500 MiB limit".into(),
            ));
        }
        if meta.is_file() {
            input_file_len = Some(meta.len());
            formats::check_not_empty(path, &name_extension)?;
        }
    }
    if let Some(real) = real_extension
        && office_media_requested
    {
        return Err(Error::InvalidInput(format!(
            "The content is not a .{name_extension} file; rename it to .{real} to capture its pages"
        )));
    }
    if office_ocr_without_renderer
        && config::enabled(&cfg, "/screenshot/enabled")
        && config::enabled(&cfg, "/screenshot/screenshot_only")
    {
        return Err(Error::Unsupported(format!(
            "Office screenshots require an installed LibreOffice (soffice on PATH) and the native PDF page renderer, and --screenshot-only publishes nothing else. {}, or drop --screenshot-only to convert the document's text",
            install_libreoffice()
        )));
    }
    // `-b cloudflare` (fetch.cloudflare.convert_enabled): Workers AI converts
    // the formats it reads into text. OCR and screenshots need the native
    // reader's pages, so such a file keeps the native path, with a warning.
    let cloudflare_extension = if image_input {
        name_extension.as_str()
    } else {
        document_extension
    };
    let cloudflare_wanted =
        !is_url && fetch::cloudflare::converts(&cfg, &input_path, cloudflare_extension);
    if cloudflare_wanted && context.remote_services_refused {
        // serve refuses the backend for a user token; this guards any other
        // way it could be chosen.
        return Err(Error::InvalidInput(
            "The Cloudflare backend is not available to a user token's conversion: it never sends its files to remote services. Choose the native backend.".into(),
        ));
    }
    let cloudflare_backend = cloudflare_wanted
        && !config::enabled(&cfg, "/ocr/enabled")
        && !config::enabled(&cfg, "/screenshot/enabled");
    let image_input = image_input && !cloudflare_backend;
    if image_input
        && !config::enabled(&cfg, "/llm/enabled")
        && !config::enabled(&cfg, "/ocr/enabled")
    {
        // A file that is not an image at all is an error, not a skip. The
        // words name no binding's syntax: every one calls the options llm and ocr.
        formats::check_image(&input_path, &name_extension)?;
        return Err(Error::ImageOnly(format!(
            "{} is an image file with no text to extract. Enable LLM or OCR for content extraction.",
            input_path.file_name().unwrap_or_default().to_string_lossy()
        )));
    }
    let name = if is_url {
        output::url_name(source)
    } else {
        input_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    if let Some(dir) = &output_dir
        && match publication {
            Some(publication) => publication.skip_existing(),
            None => output::should_skip(dir, &name, &cfg)?,
        }
    {
        return Ok(ConversionOutput {
            source: source.into(),
            skip_reason: Some("exists".into()),
            duration: start.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }
    *document_scope = config::enabled(&cfg, "/llm/enabled").then(|| llm::DocumentScope::new(&cfg));
    let mut vision = Vec::new();
    let mut screenshots = Vec::new();
    let mut fetch_cache_hit = false;
    let mut pdf_has_reliable_text = true;
    let local_ocr = image_input
        && config::enabled(&cfg, "/ocr/enabled")
        && (!config::enabled(&cfg, "/llm/enabled") || vlm_disabled);
    let mut original_attachments = std::collections::HashSet::new();
    let has_asset_dest = output_dir.is_some() || stdout_assets.is_some();
    let pre_asset_stage = (matches!(document_extension, "html" | "htm" | "xhtml")
        && has_asset_dest)
        || image_enrichment::enabled(source, &cfg);
    let local_cache_eligible = !is_url
        && !cloudflare_backend
        && !image_input
        && !office_media_requested
        && !config::enabled(&cfg, "/ocr/enabled")
        && conversion_cache::enabled(&cfg, source)
        && input_file_len.is_some_and(|len| {
            conversion_cache::worth_caching(document_extension, len, pdf_media_requested)
        });
    let mut cached_pdf_bytes: Option<Vec<u8>> = None;
    let local_cache_key = if local_cache_eligible {
        let sha = if pdf_media_requested || document_extension == "pdf" {
            let bytes = std::fs::read(&input_path)?;
            let sha = conversion_cache::sha256_bytes(&bytes);
            cached_pdf_bytes = Some(bytes);
            Some(sha)
        } else {
            conversion_cache::sha256_file(&input_path)
        };
        sha.map(|input_sha256| {
            conversion_cache::compute_key(&conversion_cache::KeyInputs {
                stage: if pre_asset_stage {
                    "pre-assets"
                } else {
                    "post-assets"
                },
                input_sha256: &input_sha256,
                name_extension: &name_extension,
                document_extension,
                file_name: pdf_media_requested.then_some(name.as_str()),
                has_output_dir: output_dir.is_some(),
                has_asset_dest,
                pdf_media_requested,
                office_ocr_without_renderer,
                cloudflare_wanted_unmet: cloudflare_wanted && !cloudflare_backend,
                cfg: &cfg,
            })
        })
    } else {
        None
    };
    let mut local_cache_hit = false;
    let mut cached_screenshots_published = false;
    let mut doc = if let Some(cached) = local_cache_key
        .as_deref()
        .and_then(|key| conversion_cache::get(&cfg, key))
    {
        local_cache_hit = true;
        original_attachments = cached.original_attachments;
        pdf_has_reliable_text = cached.pdf_has_reliable_text;
        screenshots = cached.screenshots;
        let mut document = cached.doc;
        if cached.had_source {
            document.metadata.insert(
                "source".into(),
                input_path.to_string_lossy().as_ref().into(),
            );
        }
        if let Some(dir) = output_dir.as_deref()
            && !screenshots.is_empty()
            && (pdf_input || office_media_requested)
        {
            let before_names: Vec<String> = screenshots.iter().map(|s| s.name.clone()).collect();
            output::publish_page_screenshots(dir, &mut screenshots, &cfg)?;
            let renames: Vec<(String, String)> = before_names
                .into_iter()
                .zip(screenshots.iter())
                .filter_map(|(old, shot)| (old != shot.name).then(|| (old, shot.name.clone())))
                .collect();
            if !renames.is_empty() {
                document.markdown = output::relink_screenshots(&document.markdown, &renames);
            }
            cached_screenshots_published = true;
        }
        document
    } else if cloudflare_backend {
        fetch::cloudflare::convert_file(&input_path, cloudflare_extension, &cfg)?
    } else if image_input {
        let retain_image_bytes = has_asset_dest || image_enrichment::enabled(source, &cfg);
        let (document, images) =
            images::extract_with_mode(&input_path, &cfg, local_ocr, retain_image_bytes)?;
        vision = images;
        document
    } else if is_url {
        let fetched = fetch::fetch_with_runtime_traced(
            source,
            &cfg,
            context.explicit_fetch_strategy,
            output_dir.is_some(),
            context.browser_runtime,
            context.public_only,
            context.remote_services_refused,
            fetch_attempts,
        )?;
        fetch_cache_hit = fetched.cache_hit;
        original_attachments = fetched.original_attachments;
        screenshots = fetched.screenshots;
        match fetched.content {
            fetch::FetchContent::Document(document) => {
                if let Some(capture) = capture {
                    if let Some(pdf) = fetched.pdf {
                        capture.pdf = Some(pdf);
                    }
                    if let Some(html) = fetched.html {
                        let url = fetched.html_url.as_deref().unwrap_or(source);
                        capture.page = Some(page_capture::page_quality(url, &html));
                        capture.html = Some(html);
                    }
                    if let Some(view) = fetched.view {
                        capture.screenshot = Some(view.quality);
                        capture.blocks = view.blocks;
                        capture.compare_shots = view.compare;
                    }
                }
                document
            }
            fetch::FetchContent::Pdf(downloaded) => {
                pdf_input = true;
                pdf_media_requested = config::enabled(&cfg, "/ocr/enabled")
                    || config::enabled(&cfg, "/screenshot/enabled");
                let extracted = if pdf_media_requested {
                    let mut media_cfg = cfg.clone();
                    if config::enabled(&cfg, "/llm/pure") {
                        // URL pure mode also wins over screenshot_only during
                        // PDF vision-budget checks and opt-out diagnostics.
                        media_cfg["screenshot"]["screenshot_only"] = false.into();
                    }
                    prepare_pdf_media(
                        &downloaded.bytes,
                        &name,
                        output_dir.as_deref(),
                        &media_cfg,
                        vlm_disabled,
                    )
                    .map(|(document, captured, reliable)| (document, Some((captured, reliable))))
                } else {
                    // Config-only screenshot_only does not turn on PDF capture.
                    formats::extract_pdf_with_config(&downloaded.bytes, &cfg)
                        .map(|document| (document, None))
                }
                .map_err(|error| formats::pdf_response_error(&downloaded.bytes, error));
                if let Some(capture) = capture
                    && downloaded.bytes.len() <= page_capture::MAX_CAPTURED_PDF_BYTES
                {
                    capture.pdf = Some(downloaded.bytes);
                }
                let (mut document, media_result) = extracted?;
                if let Some((captured, reliable)) = media_result {
                    screenshots = captured;
                    pdf_has_reliable_text = reliable;
                }
                document.warnings.extend(downloaded.warnings);
                document.metadata.insert("format".into(), "PDF".into());
                document
                    .metadata
                    .insert("fetch_strategy".into(), downloaded.strategy.into());
                if downloaded.final_url != source {
                    document.metadata.insert(
                        "source_url".into(),
                        output::redact_url(&downloaded.final_url).into(),
                    );
                }
                document
            }
        }
    } else if pdf_media_requested {
        let pdf_bytes = match cached_pdf_bytes.take() {
            Some(bytes) => bytes,
            None => std::fs::read(&input_path)?,
        };
        let (mut document, captured, reliable) =
            prepare_pdf_media(&pdf_bytes, &name, output_dir.as_deref(), &cfg, vlm_disabled)
                .map_err(formats::explain_damage)?;
        pdf_has_reliable_text = reliable;
        screenshots = captured;
        document.metadata.insert(
            "source".into(),
            input_path.to_string_lossy().as_ref().into(),
        );
        document.metadata.insert("format".into(), "PDF".into());
        document
    } else if document_extension == "pdf" {
        let pdf_bytes = match cached_pdf_bytes.take() {
            Some(bytes) => bytes,
            None => std::fs::read(&input_path)?,
        };
        let mut document =
            formats::extract_pdf_with_config(&pdf_bytes, &cfg).map_err(formats::explain_damage)?;
        document.metadata.insert(
            "source".into(),
            input_path.to_string_lossy().as_ref().into(),
        );
        document.metadata.insert("format".into(), "PDF".into());
        document
    } else {
        let (document, originals) =
            formats::extract_as_with_attachments(&input_path, document_extension).map_err(
                |error| {
                    // A package name on other content says what the file is.
                    formats::not_a_package(&input_path, document_extension)
                        .unwrap_or_else(|| formats::explain_damage(error))
                },
            )?;
        original_attachments = originals;
        document
    };
    if !local_cache_hit {
        if let Some(real) = real_extension {
            doc.warnings
                .push(formats::retyped_warning(&name_extension, real));
        }
        if cloudflare_wanted && !cloudflare_backend {
            doc.warnings.push("The Cloudflare backend was not used for this file: OCR and screenshots need the native reader's pages, so it was converted natively.".into());
        }
        if office_ocr_without_renderer {
            // The page renderer is built in; LibreOffice alone decides this, so
            // the notice names only it, with this system's install command.
            let install = install_libreoffice();
            let warning = match (config::enabled(&cfg, "/screenshot/enabled"), office_vlm_ocr) {
                (true, true) => format!(
                    "Page screenshots and OCR of Office pages need LibreOffice (soffice on PATH); the document's own text was converted without them. {install}, or pass --no-screenshot and --no-ocr to skip them."
                ),
                (true, false) => format!(
                    "Page screenshots of Office documents need LibreOffice (soffice on PATH); the document's own text was converted without them. {install}, or pass --no-screenshot to skip them."
                ),
                _ => format!(
                    "OCR of Office pages needs LibreOffice (soffice on PATH); the document's own text was converted without page OCR. {install}, or pass --no-ocr to skip it."
                ),
            };
            doc.warnings.push(warning);
        }
    }
    if office_media_requested {
        match office_media::prepare(
            &mut doc,
            &input_path,
            office_kind.expect("Office media requires a known format"),
            output::resolved_stem(&name, &cfg)?,
            output_dir.as_deref(),
            &cfg,
            vlm_disabled,
        ) {
            Ok((captured, reliable)) => {
                screenshots = captured;
                pdf_has_reliable_text = reliable;
            }
            // A request that cannot be met as written (invalid input or
            // configuration, a capability the format does not have, as for
            // Numbers) is the caller's to fix.
            Err(error @ (Error::InvalidInput(_) | Error::Config(_) | Error::Unsupported(_))) => {
                return Err(error);
            }
            // Rendering the pages is an addition to the document's own text:
            // when it fails, the text is kept and one notice says what is
            // missing.
            Err(error) => {
                doc.warnings.push(page_rendering_failed(&error, &cfg));
                office_media_requested = false;
                pdf_has_reliable_text = !doc.markdown.trim().is_empty();
            }
        }
    }
    let format = doc
        .metadata
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("");
    if format == "PDF" {
        pdf_input = true;
        if is_url {
            formats::link_figure_captions(&mut doc.markdown, source);
        }
        if config::enabled(&cfg, "/ocr/enabled") && !pdf_media_requested {
            return Err(Error::Unsupported(
                "PDF OCR is not implemented in this development build".into(),
            ));
        }
    }
    if format == "PDF" && !pdf_media_requested && config::enabled(&cfg, "/screenshot/enabled") {
        return Err(Error::Unsupported(
            "Document screenshots are not implemented in this development build".into(),
        ));
    }
    let screenshot_only = is_url
        && !pdf_input
        && config::enabled(&cfg, "/screenshot/screenshot_only")
        && !(config::enabled(&cfg, "/llm/enabled") && config::enabled(&cfg, "/llm/pure"));
    if !local_cache_hit
        && pre_asset_stage
        && let Some(key) = local_cache_key.as_deref()
    {
        conversion_cache::put(
            &cfg,
            key,
            &doc,
            &screenshots,
            pdf_has_reliable_text,
            Some(&original_attachments),
        );
    }
    let skip_asset_pass = local_cache_hit && !pre_asset_stage;
    if !screenshot_only && !skip_asset_pass {
        // Inline data images become owned assets wherever assets are kept.
        image_enrichment::prepare(
            &mut doc,
            source,
            &cfg,
            output_dir.is_some() || stdout_assets.is_some(),
        )?;
    }
    let retain_asset_bytes = output_dir.is_some()
        || stdout_assets.is_some()
        || image_enrichment::enabled(source, &cfg)
        || (!local_cache_hit && !pre_asset_stage && local_cache_key.is_some());
    if !image_input && !skip_asset_pass {
        if original_attachments.is_empty() {
            images::prepare_assets_with_mode(&mut doc, &cfg, retain_asset_bytes);
        } else {
            images::prepare_mail_assets_with_mode(
                &mut doc,
                &cfg,
                &original_attachments,
                retain_asset_bytes,
            );
        }
    }
    if !local_cache_hit
        && !pre_asset_stage
        && let Some(key) = local_cache_key.as_deref()
    {
        conversion_cache::put(&cfg, key, &doc, &screenshots, pdf_has_reliable_text, None);
    }
    let fetch_strategy = if is_url {
        doc.metadata
            .get("fetch_strategy")
            .and_then(Value::as_str)
            .map(str::to_owned)
    } else {
        None
    };
    if screenshot_only && !config::enabled(&cfg, "/llm/enabled") && output_dir.is_none() {
        return Err(Error::InvalidInput(
            "Screenshot-only conversion without LLM requires output_dir to retain captured images"
                .into(),
        ));
    }
    if screenshot_only && screenshots.is_empty() {
        return Err(Error::Fetch(
            "Screenshot-only conversion captured no screenshots".into(),
        ));
    }
    if screenshot_only {
        doc.markdown.clear();
        doc.assets.clear();
    }
    let mut result = output::prepare(source, &name, &mut doc, &cfg);
    result.fetch_cache_hit = fetch_cache_hit;
    result.fetch_strategy = fetch_strategy;
    if is_url {
        result.fetch_chain = fetch_chain_from_attempts(fetch_attempts);
        result.fetch_attempts = fetch_attempts.clone();
    }
    // `--text-only`: an image's or a PDF's recognised text is all that is
    // written (`output/text_only.rs`), so a PDF's pictures are not analysed.
    let text_only = config::enabled(&cfg, "/output/text_only") && (image_input || pdf_input);
    if text_only && !image_input {
        cfg["image"]["alt_enabled"] = json!(false);
        cfg["image"]["desc_enabled"] = json!(false);
    }
    let image_title = doc
        .metadata
        .get("title")
        .and_then(Value::as_str)
        .filter(|_| image_input)
        .map(str::to_owned);
    let standalone_analysis = image_input && image_enrichment::enabled(source, &cfg);
    if config::enabled(&cfg, "/llm/enabled") {
        result.base_frontmatter = Some(result.frontmatter.clone());
    }
    // Without a caller runtime, one runtime bounds this document's concurrent
    // requests by `llm.concurrency`.
    let local_runtime;
    let llm_runtime = match context.llm_runtime {
        Some(runtime) => Some(runtime),
        None if config::enabled(&cfg, "/llm/enabled") => {
            let concurrency = cfg
                .pointer("/llm/concurrency")
                .and_then(Value::as_u64)
                .unwrap_or(10);
            local_runtime = LlmRuntime::new(
                usize::try_from(concurrency)
                    .map_err(|_| Error::Config("LLM concurrency is too large".into()))?,
            )?;
            Some(&local_runtime)
        }
        None => None,
    };
    // Image prompts read the base Markdown, so a document's images are
    // analysed while its text is enhanced, under the same request budget.
    // The scan pictures of scanned pages the model reads from the page images
    // are not analysed as pictures: the transcription is their content.
    let scan_assets = if pdf_input
        && !screenshots.is_empty()
        && !config::enabled(&cfg, "/llm/pure")
        && config::enabled(&cfg, "/llm/enabled")
    {
        image_enrichment::scan_assets(&doc.markdown, &unread_pdf_pages(&doc))
    } else {
        std::collections::HashSet::new()
    };
    let pending_analysis = llm_runtime.filter(|_| !image_input).and_then(|runtime| {
        image_enrichment::start(&doc, &result.markdown, source, &cfg, runtime, &scan_assets)
    });
    // Whether a model answered for this file (fresh, shared or cached), and
    // the failed step's warning that the no-answer summary may restate.
    let mut model_answered = false;
    let mut failed_step = None;
    if config::enabled(&cfg, "/llm/enabled") && !standalone_analysis {
        let source_context = if is_url {
            output::redact_url(source)
        } else {
            name.clone()
        };
        let pure = config::enabled(&cfg, "/llm/pure");
        let pdf_screenshot_only = (pdf_input || office_media_requested)
            && !(is_url && pure)
            && !screenshots.is_empty()
            && config::enabled(&cfg, "/screenshot/screenshot_only");
        let send_pdf_images =
            (pdf_input || office_media_requested) && (!pure || pdf_screenshot_only);
        let input = if pdf_screenshot_only {
            ""
        } else if pure {
            &doc.markdown
        } else {
            &result.markdown
        };
        // Pure answers are never cached; their warnings reach the document scope.
        let without_cache = |(markdown, usage)| llm::Enhancement {
            markdown,
            usage,
            cache_hit: false,
            warnings: Vec::new(),
            metadata: None,
        };
        // Scanned pages the model is to read from the page images it is sent.
        let unread_pages = if pdf_input && send_pdf_images && !pure {
            unread_pdf_pages(&doc)
        } else {
            Vec::new()
        };
        let enhanced = if (is_url && !pure || send_pdf_images) && !screenshots.is_empty() {
            let image_refs: Vec<_> = screenshots
                .iter()
                .map(|shot| screenshot_mime(&shot.bytes).map(|mime| (mime, shot.bytes.as_slice())))
                .collect::<Result<_>>()?;
            if pure {
                llm::enhance_images_with_source_and_runtime(
                    input,
                    &source_context,
                    &image_refs,
                    &cfg,
                    llm_runtime,
                )
                .map(without_cache)
            } else {
                let frames = image_refs
                    .iter()
                    .enumerate()
                    .map(|(index, (mime, bytes))| llm::VisionFrame {
                        number: index + 1,
                        mime,
                        bytes,
                    })
                    .collect::<Vec<_>>();
                let kind = if pdf_input || office_media_requested {
                    llm::VisionKind::PagedDocument
                } else {
                    llm::VisionKind::WebCapture
                };
                let enhanced = llm::process_vision_with_runtime(
                    llm::VisionRequest {
                        markdown: input,
                        source_label: &source_context,
                        cache_context: source,
                        kind,
                        frames: &frames,
                        unread_pages: &unread_pages,
                        screenshot_only: screenshot_only || pdf_screenshot_only,
                    },
                    &cfg,
                    llm_runtime,
                );
                // A rendered web page still has an independently extracted body.
                // Reuse the same document accounting context for a typed text fallback.
                match enhanced {
                    Err(failure)
                        if is_url
                            && !pdf_input
                            && !screenshot_only
                            && !doc.markdown.trim().is_empty()
                            && failure.allow_text_fallback =>
                    {
                        result.warnings.push("Rendered-page enhancement failed; attempting structured text processing with the remaining document budget.".into());
                        llm::process_document_with_runtime(
                            input,
                            &source_context,
                            source,
                            doc.metadata.get("content_profile").and_then(Value::as_str)
                                == Some("social_post"),
                            &cfg,
                            llm_runtime,
                        )
                    }
                    outcome => outcome.map_err(|failure| failure.error),
                }
            }
        } else if !vision.is_empty() {
            let images = vision
                .iter()
                .map(|image| (image.mime, image.bytes.as_slice()))
                .collect::<Vec<_>>();
            if pure {
                llm::enhance_images_with_source_and_runtime(
                    input,
                    &source_context,
                    &images,
                    &cfg,
                    llm_runtime,
                )
                .map(without_cache)
            } else {
                let frames = images
                    .iter()
                    .enumerate()
                    .map(|(index, (mime, bytes))| llm::VisionFrame {
                        number: index + 1,
                        mime,
                        bytes,
                    })
                    .collect::<Vec<_>>();
                llm::process_vision_with_runtime(
                    llm::VisionRequest {
                        markdown: input,
                        source_label: &source_context,
                        cache_context: source,
                        kind: llm::VisionKind::PagedDocument,
                        frames: &frames,
                        unread_pages: &[],
                        screenshot_only: pdf_screenshot_only,
                    },
                    &cfg,
                    llm_runtime,
                )
                .map_err(|failure| failure.error)
            }
        } else if !pure {
            llm::process_document_with_runtime(
                input,
                &source_context,
                source,
                doc.metadata.get("content_profile").and_then(Value::as_str) == Some("social_post"),
                &cfg,
                llm_runtime,
            )
        } else {
            llm::enhance_with_source_and_runtime(input, &source_context, &cfg, llm_runtime)
                .map(without_cache)
        };
        match enhanced {
            Ok(enhancement) => {
                model_answered = true;
                let markdown = enhancement.markdown;
                result.llm_cache_hit = enhancement.cache_hit;
                result.warnings.extend(enhancement.warnings);
                let (meta, body) = if enhancement.metadata.is_some() {
                    // Typed metadata is separate from the document body. Source
                    // YAML inside cleaned_markdown remains source content.
                    (serde_json::Map::new(), markdown.as_str())
                } else {
                    output::split_frontmatter(&markdown)
                };
                if pure {
                    let prefix_len = markdown.len() - body.len();
                    result.pure_llm_prefix =
                        (prefix_len > 0).then(|| markdown[..prefix_len].to_owned());
                    result.frontmatter = meta;
                } else if let Some(metadata) = enhancement.metadata {
                    // The model's summary; a document's own description (an
                    // EPUB's) stays when the model gives none.
                    if !metadata.description.is_empty()
                        || !result.frontmatter.contains_key("description")
                    {
                        result
                            .frontmatter
                            .insert("description".into(), json!(metadata.description));
                    }
                    result
                        .frontmatter
                        .insert("tags".into(), json!(metadata.tags));
                } else {
                    result
                        .frontmatter
                        .extend(meta.into_iter().filter(|(key, _)| {
                            !["title", "source", "markitai_processed"].contains(&key.as_str())
                        }));
                }
                result.llm_markdown = Some(if pure {
                    body.to_owned()
                } else {
                    crate::markdown::normalize(body)
                });
                if send_pdf_images && !screenshots.is_empty() {
                    let enhanced = result.llm_markdown.as_mut().expect("enhanced body is set");
                    // A page whose screenshot comment the answer lacks cannot be
                    // placed in it: the answer's text, if it has any, stands for it.
                    let had_text = has_prose(enhanced);
                    let mut unplaced = Vec::new();
                    let references = screenshots
                        .iter()
                        .enumerate()
                        .map(|(index, screenshot)| {
                            let reference = match office_kind {
                                Some(kind) => {
                                    office_media::reference(kind, index + 1, &screenshot.name)
                                }
                                None => {
                                    formats::pdf_screenshot_reference(index + 1, &screenshot.name)
                                }
                            };
                            (index + 1, reference)
                        })
                        .filter(|(page, reference)| {
                            let missing = !enhanced.contains(reference.as_str());
                            if missing && had_text {
                                unplaced.push(*page);
                            }
                            missing
                        })
                        .map(|(_, reference)| reference)
                        .collect::<Vec<_>>();
                    if !references.is_empty() {
                        enhanced.push_str("\n\n<!-- Page images for reference -->\n");
                        enhanced.push_str(&references.join("\n"));
                    }
                    // The model read the scanned pages: "run with --ocr" would
                    // now be wrong, so it goes, unless it skipped a page: then
                    // the notice stays, as that page is still unread.
                    if !unread_pages.is_empty()
                        && unread_pages_written(enhanced, &unread_pages, &unplaced)
                    {
                        result
                            .warnings
                            .retain(|warning| !formats::is_unrecovered_warning(warning));
                    }
                }
                result.usage = enhancement.usage;
            }
            Err(error) => {
                if matches!(
                    error,
                    Error::NoModelConfigured | Error::MissingApiKey(_) | Error::Unsupported(_)
                ) {
                    return Err(error);
                }
                if output_dir.is_none()
                    && (screenshot_only
                        || (pdf_media_requested || office_media_requested)
                            && !pdf_has_reliable_text)
                {
                    // A failed visual-only memory request has no base text or
                    // persistent screenshots that could make fallback useful.
                    return Err(error);
                }
                if cfg["llm"]["on_failure"] == "fail" {
                    if text_only {
                        output::text_only::apply(&mut result, image_title.as_deref());
                    }
                    output::apply_profiles(&mut result, &cfg);
                    if let Some(dir) = &output_dir {
                        output::write_document_mode(
                            dir,
                            &name,
                            &mut result,
                            if text_only { &[] } else { &doc.assets },
                            if (pdf_input || office_media_requested) && !local_cache_hit {
                                output::Screenshots::PublishedPages(&screenshots)
                            } else {
                                output::Screenshots::New(&screenshots)
                            },
                            &cfg,
                            output::WritePolicy {
                                publication,
                                prepared: prepared.as_deref_mut(),
                            },
                        )?;
                    }
                    return Err(error);
                }
                if !screenshot_only {
                    failed_step =
                        Some((result.warnings.len(), "LLM enhancement", error.to_string()));
                }
                // What happened, in the error's words, and that nothing the
                // conversion made was lost.
                let reason = error.to_string();
                let reason = reason.trim_end_matches('.');
                result.warnings.push(if screenshot_only {
                    format!(
                        "LLM enhancement failed: {reason}; the captured screenshots are kept."
                    )
                } else {
                    format!(
                        "LLM enhancement failed: {reason}; the converted Markdown is kept as it was."
                    )
                });
            }
        }
    }
    match image_enrichment::analyze(
        &doc,
        &mut result,
        source,
        image_input,
        &cfg,
        llm_runtime,
        image_enrichment::Analysis {
            pending: pending_analysis,
            skip: &scan_assets,
        },
    ) {
        Ok(answered) => model_answered |= answered,
        Err(error) => {
            if matches!(
                error,
                Error::NoModelConfigured | Error::MissingApiKey(_) | Error::Unsupported(_)
            ) || output_dir.is_none()
            {
                return Err(error);
            }
            if cfg["llm"]["on_failure"] == "fail" {
                if text_only {
                    output::text_only::apply(&mut result, image_title.as_deref());
                }
                output::apply_profiles(&mut result, &cfg);
                if let Some(dir) = &output_dir {
                    output::write_document_mode(
                        dir,
                        &name,
                        &mut result,
                        if text_only { &[] } else { &doc.assets },
                        if (pdf_input || office_media_requested) && !local_cache_hit {
                            output::Screenshots::PublishedPages(&screenshots)
                        } else {
                            output::Screenshots::New(&screenshots)
                        },
                        &cfg,
                        output::WritePolicy {
                            publication,
                            prepared: prepared.as_deref_mut(),
                        },
                    )?;
                }
                return Err(error);
            }
            failed_step = Some((result.warnings.len(), "Image analysis", error.to_string()));
            result.warnings.push(format!(
                "Image analysis failed; base Markdown and assets retained: {error}"
            ));
        }
    }
    if let Some(scope) = document_scope.as_ref() {
        result.usage = scope.usage();
        for warning in scope.take_warnings() {
            if !result.warnings.contains(&warning) {
                result.warnings.push(warning);
            }
        }
        if result.usage.requests > 0 || !result.usage.by_model.is_empty() {
            result.llm_cache_hit = false;
            if !result.usage.cost_complete()
                && result.usage.has_unpriced_non_subscription()
                && let Some(warning) = result.usage.unpriced_warning()
            {
                result.warnings.push(warning);
            }
        }
    }
    if config::enabled(&cfg, "/llm/enabled") && !model_answered && result.llm_markdown.is_none() {
        result.no_model_succeeded = true;
        // A screenshot-only page keeps its captures, not base Markdown; its
        // warning already says so.
        if !screenshot_only {
            let at = match failed_step {
                Some((index, step, error)) => {
                    result.warnings[index] = format!("{step} failed: {error}");
                    index + 1
                }
                None => result.warnings.len(),
            };
            result.warnings.insert(at, NO_MODEL_SUCCEEDED.into());
        }
    }
    // Nothing links a picture of a text-only document: none is published.
    let assets: &[Asset] = if text_only { &[] } else { &doc.assets };
    if text_only {
        output::text_only::apply(&mut result, image_title.as_deref());
    }
    if let Some(store) = stdout_assets {
        // Before profiles: persisted images become `file://` links, which
        // the visible-asset and wikilink profiles leave as they are.
        output::stdout_assets::persist(store, &mut result, assets, &screenshots, &cfg);
    }
    output::apply_profiles(&mut result, &cfg);
    if let Some(dir) = output_dir {
        output::write_document_mode(
            &dir,
            &name,
            &mut result,
            assets,
            if ((pdf_input || office_media_requested) && !local_cache_hit)
                || cached_screenshots_published
            {
                output::Screenshots::PublishedPages(&screenshots)
            } else {
                output::Screenshots::New(&screenshots)
            },
            &cfg,
            output::WritePolicy {
                publication,
                prepared,
            },
        )?;
    }
    result.duration = start.elapsed().as_secs_f64();
    Ok(result)
}

/// How to install LibreOffice on this system, for the Office page notices.
fn install_libreoffice() -> &'static str {
    if cfg!(target_os = "macos") {
        "Install LibreOffice (brew install --cask libreoffice)"
    } else if cfg!(windows) {
        "Install LibreOffice (winget install --id TheDocumentFoundation.LibreOffice --exact)"
    } else {
        "Install LibreOffice with your distribution's package manager"
    }
}

fn prepare_pdf_media(
    bytes: &[u8],
    name: &str,
    output_dir: Option<&Path>,
    cfg: &Value,
    vlm_disabled: bool,
) -> Result<(Document, Vec<Asset>, bool)> {
    let prefix = output::resolved_stem(name, cfg)?;
    let mut prepared = pdf_media::prepare(bytes, prefix, cfg, vlm_disabled)?;
    let reliable = prepared.has_reliable_text;
    // Freeze capture names before page references or model inputs are assembled.
    if let Some(dir) = output_dir {
        output::publish_page_screenshots(dir, &mut prepared.screenshots, cfg)?;
    }
    let (document, screenshots) = prepared.finish()?;
    Ok((document, screenshots, reliable))
}

/// Write a page snapshot privately and atomically; a failure only means the
/// page is not kept.
fn keep_html(path: &Path, html: &str) {
    use std::io::Write;
    let written = path.parent().ok_or(()).and_then(|parent| {
        let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|_| ())?;
        file.write_all(html.as_bytes()).map_err(|_| ())?;
        file.persist(path).map(drop).map_err(|_| ())
    });
    if written.is_err() {
        let _ = std::fs::remove_file(path);
    }
}

pub fn is_url(source: &str) -> bool {
    source
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("http://"))
        || source
            .get(..8)
            .is_some_and(|s| s.eq_ignore_ascii_case("https://"))
}

/// Shared native adapter protocol. Errors are values; no host stdout is used.
pub fn convert_json(request: &str) -> String {
    convert_json_as(request, ConversionFailure::code)
}

/// [`convert_json`] with `code` naming a failure's error code: the native
/// apps' core tells an image without text apart from other failures.
#[doc(hidden)]
pub fn convert_json_as(request: &str, code: impl Fn(&ConversionFailure) -> &'static str) -> String {
    let result = serde_json::from_str::<Request>(request)
        .map_err(|error| ConversionFailure::from(Error::from(error)))
        .and_then(|r| {
            if let Some(dir) = r.options.output_dir.as_deref() {
                validate_json_output_directory(dir)?;
            }
            convert_detailed(&r.source, r.options)
        })
        .and_then(json_output_value);
    match result {
        Ok(result) => json!({"ok":true,"result":result}).to_string(),
        Err(failure) => {
            let mut error = json!({"code":code(&failure),"message":failure.to_string()});
            if failure.usage.requests > 0
                || failure.usage.input_tokens > 0
                || failure.usage.output_tokens > 0
                || !failure.usage.by_model.is_empty()
            {
                error["usage"] = json!(failure.usage);
            }
            json!({"ok":false,"error":error}).to_string()
        }
    }
}

/// The [`convert_json`] response for a conversion that panicked: the shared
/// failure envelope with the code `internal_error`, which the Python, Node.js
/// and Go wrappers map to their conversion error like any other code.
pub fn internal_error_json() -> String {
    internal_error_as("Native conversion failed unexpectedly")
}

fn internal_error_as(message: &str) -> String {
    json!({"ok":false,"error":{"code":"internal_error","message":message}}).to_string()
}

/// The Python binding's configuration call, answered with [`convert_json`]'s
/// envelope: the `model` section normalized from the `overrides` object (or,
/// with `schema`, the configuration contract) as the result, or a failure
/// with its code; a panic is the `internal_error` failure, so the wrapper
/// raises it as it raises a conversion's.
pub fn config_json_caught(overrides: &str, model: &str, schema: bool) -> String {
    config_answer(|| {
        if schema {
            return Ok(config::schema().clone());
        }
        let overrides: Value = serde_json::from_str(overrides)?;
        if !overrides.is_object() {
            return Err(Error::Config("config must be an object".into()));
        }
        config::normalize_model(model, &overrides)
    })
}

fn config_answer(call: impl FnOnce() -> Result<Value>) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match call() {
        Ok(result) => json!({"ok":true,"result":result}).to_string(),
        Err(error) => json!({"ok":false,"error":{"code":error.code(),"message":error.to_string()}})
            .to_string(),
    }))
    .unwrap_or_else(|_| internal_error_as("Native configuration failed unexpectedly"))
}

/// [`convert_json`] for a language binding: a panic is answered with
/// [`internal_error_json`] instead of unwinding into the host.
pub fn convert_json_caught(request: &str) -> String {
    caught(|| convert_json(request))
}

fn caught(convert: impl FnOnce() -> String) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(convert))
        .unwrap_or_else(|_| internal_error_json())
}

// JSON paths must be representable before conversion can publish files or incur
// usage. Native Rust callers may still use arbitrary platform paths.
fn validate_json_output_directory(path: &Path) -> Result<()> {
    let path = std::path::absolute(config::expand_home(path))?;
    let check_unicode = |path: &Path| {
        path.to_str().map(|_| ()).ok_or_else(|| {
            Error::InvalidInput("JSON output directories must resolve to UTF-8 paths".into())
        })
    };
    check_unicode(&path)?;
    // A trusted UTF-8 directory alias can resolve to a non-UTF-8 physical
    // parent. New descendants do not yet exist; inspect only their ancestors.
    for ancestor in path.ancestors() {
        match crate::platform::canonicalize(ancestor) {
            Ok(physical) => return check_unicode(&physical),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn json_output_value(result: ConversionOutput) -> DetailedResult<Value> {
    serde_json::to_value(&result).map_err(|_| ConversionFailure {
        error: Error::Conversion(
            "Conversion completed but its result could not be encoded as JSON; output files already written are retained".into(),
        ),
        usage: result.usage,
        fetch_attempts: result.fetch_attempts,
    })
}

/// The one notice for an Office document whose pages could not be rendered:
/// its own text was converted, without what the pages would have added.
fn page_rendering_failed(error: &Error, cfg: &Value) -> String {
    let reason = error.to_string();
    let without = match (
        config::enabled(cfg, "/screenshot/enabled"),
        config::enabled(cfg, "/ocr/enabled"),
    ) {
        (true, true) => "page screenshots and OCR",
        (true, false) => "page screenshots",
        _ => "page OCR",
    };
    format!(
        "Rendering this document's pages failed ({}); its own text was converted without {without}.",
        reason.trim_end_matches('.')
    )
}

/// The pages of a PDF whose text no reader recovered.
fn unread_pdf_pages(doc: &Document) -> Vec<usize> {
    doc.metadata
        .get(formats::UNREAD_PAGES)
        .and_then(Value::as_array)
        .map(|pages| {
            pages
                .iter()
                .filter_map(|page| usize::try_from(page.as_u64()?).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Whether the answer has text for every one of the `unread` pages: after
/// each page's screenshot comment (`<!-- ![Page N](…) -->`), up to the next
/// comment or picture, there is text of its own.
fn unread_pages_written(markdown: &str, unread: &[usize], unplaced: &[usize]) -> bool {
    let mut written = std::collections::HashSet::new();
    let mut open = None;
    for line in markdown.lines().map(str::trim) {
        if let Some(page) = line
            .strip_prefix("<!-- ![Page ")
            .and_then(|rest| rest.split_once(']'))
            .and_then(|(number, _)| number.parse::<usize>().ok())
        {
            open = Some(page);
        } else if line.starts_with("<!--") || line.starts_with("![") {
            open = None;
        } else if let Some(page) = open
            && line.chars().any(char::is_alphanumeric)
        {
            written.insert(page);
        }
    }
    unread
        .iter()
        .all(|page| written.contains(page) || unplaced.contains(page))
}

/// Whether Markdown has text of its own, beyond comments and picture
/// references.
fn has_prose(markdown: &str) -> bool {
    markdown
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("<!--") && !line.starts_with("!["))
        .any(|line| line.chars().any(char::is_alphanumeric))
}

#[cfg(test)]
mod json_output_tests {
    use super::*;

    #[test]
    fn a_failed_page_rendering_is_one_notice_naming_what_is_missing() {
        let error = Error::Conversion("Office page rendering: something broke.".into());
        let both = json!({"screenshot":{"enabled":true},"ocr":{"enabled":true}});
        assert_eq!(
            page_rendering_failed(&error, &both),
            "Rendering this document's pages failed (Office page rendering: something broke); its own text was converted without page screenshots and OCR."
        );
        let shots = json!({"screenshot":{"enabled":true},"ocr":{"enabled":false}});
        assert!(page_rendering_failed(&error, &shots).ends_with("without page screenshots."));
        let ocr = json!({"screenshot":{"enabled":false},"ocr":{"enabled":true}});
        assert!(page_rendering_failed(&error, &ocr).ends_with("without page OCR."));
    }

    #[test]
    fn the_scan_notice_stays_while_an_unread_page_has_no_text_of_its_own() {
        let both = "<!-- ![Page 1](a.jpg) -->\n\nText of one.\n\n<!-- Page number: 2 -->\n\n<!-- ![Image on page 2](x.jpg) -->\n\n<!-- ![Page 2](b.jpg) -->\n\nText of two.\n";
        assert!(unread_pages_written(both, &[1, 2], &[]));
        let skipped = "<!-- ![Page 1](a.jpg) -->\n\nText of one.\n\n<!-- ![Page 2](b.jpg) -->\n\n<!-- Page images for reference -->\n";
        assert!(unread_pages_written(skipped, &[1], &[]));
        assert!(!unread_pages_written(skipped, &[1, 2], &[]));
        // A page whose comment the answer lacked stands for the answer's text.
        assert!(unread_pages_written(skipped, &[1, 2], &[2]));
        assert!(!unread_pages_written("", &[1], &[]));
    }

    #[test]
    fn a_panic_is_the_shared_internal_error_envelope() {
        assert_eq!(caught(|| "answer".into()), "answer");
        let response = caught(|| std::panic::resume_unwind(Box::new("boom")));
        let response: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"]["code"], "internal_error");
        assert_eq!(
            response["error"]["message"],
            "Native conversion failed unexpectedly"
        );
    }

    #[test]
    fn the_configuration_call_answers_with_the_shared_envelope() {
        let answer = |text: String| -> Value { serde_json::from_str(&text).expect("an envelope") };
        let panicked = answer(config_answer(|| {
            std::panic::resume_unwind(Box::new("boom"))
        }));
        assert_eq!(
            panicked,
            json!({"ok":false,"error":{"code":"internal_error",
                "message":"Native configuration failed unexpectedly"}})
        );
        let normalized = answer(config_json_caught(
            r#"{"llm":{"concurrency":"7"}}"#,
            "MarkitaiConfig",
            false,
        ));
        assert_eq!(normalized["ok"], true);
        assert_eq!(normalized["result"]["llm"]["concurrency"], 7);
        let schema = answer(config_json_caught("not json", "MarkitaiConfig", true));
        assert_eq!(&schema["result"], config::schema());
        for (overrides, model, code) in [
            ("not json", "MarkitaiConfig", "invalid_json"),
            ("[]", "MarkitaiConfig", "config_error"),
            ("{}", "NoSuchModel", "config_error"),
        ] {
            let failed = answer(config_json_caught(overrides, model, false));
            assert_eq!(failed["ok"], false);
            assert_eq!(failed["error"]["code"], code, "{overrides} {model}");
        }
    }

    #[test]
    fn output_preflight_accepts_new_utf8_directories_without_creating_them() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("新目录/nested");
        validate_json_output_directory(&output).unwrap();
        assert!(!output.exists());
    }

    #[cfg(unix)]
    #[test]
    fn output_preflight_accepts_utf8_directory_aliases() {
        let root = tempfile::tempdir().unwrap();
        let physical = root.path().join("physical");
        std::fs::create_dir(&physical).unwrap();
        let alias = root.path().join("alias");
        std::os::unix::fs::symlink(&physical, &alias).unwrap();
        validate_json_output_directory(&alias.join("new/nested")).unwrap();
        assert!(!physical.join("new").exists());
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_paths_fail_preflight_and_serialization_preserves_usage() {
        use std::os::unix::ffi::OsStringExt;
        let invalid =
            std::path::PathBuf::from(std::ffi::OsString::from_vec(b"invalid-\xff".to_vec()));
        assert!(matches!(
            validate_json_output_directory(&invalid),
            Err(Error::InvalidInput(_))
        ));
        let result = ConversionOutput {
            output_path: Some(invalid),
            usage: types::ConversionUsage {
                requests: 2,
                input_tokens: 17,
                cost_usd: 0.25,
                ..Default::default()
            },
            ..Default::default()
        };
        let failure = json_output_value(result).unwrap_err();
        assert_eq!(failure.code(), "conversion_error");
        assert!(failure.to_string().contains("already written are retained"));
        assert_eq!(failure.usage.requests, 2);
        assert_eq!(failure.usage.input_tokens, 17);
        assert_eq!(failure.usage.cost_usd, 0.25);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn json_output_alias_to_non_utf8_directory_fails_before_writing() {
        use std::os::unix::ffi::OsStringExt;
        let root = tempfile::tempdir().unwrap();
        let physical = root
            .path()
            .join(std::ffi::OsString::from_vec(b"physical-\xff".to_vec()));
        std::fs::create_dir(&physical).unwrap();
        let alias = root.path().join("alias");
        std::os::unix::fs::symlink(&physical, &alias).unwrap();
        let source = root.path().join("note.txt");
        std::fs::write(&source, "preserve this text").unwrap();
        let response: Value = serde_json::from_str(&convert_json(
            &json!({
                "source": source,
                "options": { "output_dir": alias.join("new"), "llm": false, "ocr": false }
            })
            .to_string(),
        ))
        .unwrap();
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"]["code"], "invalid_input");
        assert!(!physical.join("new").exists());
        assert_eq!(std::fs::read_dir(&physical).unwrap().count(), 0);
    }
}

fn screenshot_mime(bytes: &[u8]) -> Result<&'static str> {
    match image::guess_format(bytes) {
        Ok(image::ImageFormat::Jpeg) => Ok("image/jpeg"),
        Ok(image::ImageFormat::Png) => Ok("image/png"),
        Ok(image::ImageFormat::WebP) => Ok("image/webp"),
        _ => Err(Error::Conversion(
            "Captured page has an unsupported image encoding".into(),
        )),
    }
}

#[cfg(test)]
mod hex_tests {
    #[test]
    fn hex_matches_the_previous_lower_hex_digest_spelling() {
        use sha2::{Digest, Sha256};
        assert_eq!(super::hex([0x00, 0x0f, 0xab, 0xff]), "000fabff");
        assert_eq!(super::hex([]), "");
        // FIPS 180-2 test vector for "abc".
        assert_eq!(
            super::hex(Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
