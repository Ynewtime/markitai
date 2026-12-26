use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Input file not found: {0}")]
    NotFound(String),
    #[error("Input is a directory: {0}")]
    IsDirectory(String),
    #[error("No model configured; set MODEL and a provider API key, or llm.model_list")]
    NoModelConfigured,
    /// No model can be used: the API keys they need are not set. The
    /// message names the variables; the code is `no_model_configured`.
    #[error("{0}")]
    MissingApiKey(String),
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Conversion(String),
    #[error("{0}")]
    ImageOnly(String),
    /// Local OCR could not read an image it was given, or could not use its models.
    /// Its code is `conversion_error`; an app wording its own failures tells it from
    /// a document that cannot be converted.
    #[error("{0}")]
    TextRecognition(String),
    /// Something could not be had over the network: a URL's page, or a model
    /// local OCR downloads (one whose download failed, or that is not
    /// installed). Its code is `fetch_error`.
    #[error("{0}")]
    Fetch(String),
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "not_found",
            Self::IsDirectory(_) => "is_directory",
            Self::NoModelConfigured | Self::MissingApiKey(_) => "no_model_configured",
            Self::InvalidInput(_) => "invalid_input",
            Self::Unsupported(_) => "unsupported",
            Self::Conversion(_) | Self::ImageOnly(_) | Self::TextRecognition(_) => {
                "conversion_error"
            }
            Self::Fetch(_) => "fetch_error",
            Self::Config(_) => "config_error",
            Self::Io(_) => "io_error",
            Self::Json(_) => "invalid_json",
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One fetch strategy step attempted for a URL, with its outcome (`"ok"` or
/// `"failed"`), optional structured machine-readable `code`, and a concise,
/// sanitized single-line reason on failure/fallback.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchAttempt {
    pub strategy: String,
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl FetchAttempt {
    pub fn ok(strategy: impl Into<String>) -> Self {
        Self {
            strategy: strategy.into(),
            outcome: "ok".into(),
            code: None,
            reason: None,
        }
    }

    pub fn ok_with_code(strategy: impl Into<String>, code: impl Into<String>) -> Self {
        let code = code.into();
        Self {
            strategy: strategy.into(),
            outcome: "ok".into(),
            code: (!code.trim().is_empty()).then_some(code),
            reason: None,
        }
    }

    pub fn failed(strategy: impl Into<String>, reason: Option<String>) -> Self {
        Self {
            strategy: strategy.into(),
            outcome: "failed".into(),
            code: None,
            reason: reason.filter(|r| !r.trim().is_empty()),
        }
    }

    pub fn failed_with_code(
        strategy: impl Into<String>,
        code: impl Into<String>,
        reason: Option<String>,
    ) -> Self {
        let code = code.into();
        Self {
            strategy: strategy.into(),
            outcome: "failed".into(),
            code: (!code.trim().is_empty()).then_some(code),
            reason: reason.filter(|r| !r.trim().is_empty()),
        }
    }
}

/// Derive the flat `fetch_chain` strategy list consistently from `fetch_attempts`.
pub fn fetch_chain_from_attempts(attempts: &[FetchAttempt]) -> Vec<String> {
    attempts
        .iter()
        .map(|attempt| attempt.strategy.clone())
        .collect()
}

/// A failed conversion's existing error category and already recorded model usage.
/// Costs remain subject to the same pricing limitations as successful results.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct ConversionFailure {
    #[source]
    pub error: Error,
    pub usage: ConversionUsage,
    /// Ordered fetch strategy attempts with per-step outcomes and concise failure reasons;
    /// empty for non-URLs.
    pub fetch_attempts: Vec<FetchAttempt>,
}

impl From<Error> for ConversionFailure {
    fn from(error: Error) -> Self {
        Self {
            error,
            usage: ConversionUsage::default(),
            fetch_attempts: Vec::new(),
        }
    }
}

impl ConversionFailure {
    pub fn code(&self) -> &'static str {
        self.error.code()
    }

    /// Ordered fetch strategies attempted for a URL before failure, derived
    /// consistently from `fetch_attempts`; empty for non-URLs.
    pub fn fetch_chain(&self) -> Vec<String> {
        fetch_chain_from_attempts(&self.fetch_attempts)
    }
}

pub type DetailedResult<T> = std::result::Result<T, ConversionFailure>;

#[derive(Clone, Debug, Serialize)]
pub struct LlmCapabilities {
    pub configured: bool,
    pub routable: bool,
    pub effective: bool,
    pub models: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConvertOptions {
    pub output_dir: Option<PathBuf>,
    pub config: Option<Value>,
    pub llm: Option<bool>,
    pub ocr: Option<bool>,
    pub screenshot: Option<bool>,
    pub alt: Option<bool>,
    pub desc: Option<bool>,
    pub profile: Option<String>,
}

/// Native run context that is not part of the host JSON protocol.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ConvertContext<'a> {
    pub explicit_fetch_strategy: Option<&'a str>,
    pub llm_runtime: Option<&'a crate::LlmRuntime>,
    pub browser_runtime: Option<&'a crate::BrowserRuntime>,
    /// Store for the images of a conversion without an output directory (the
    /// CLI's stdout mode): referenced images are saved there under content
    /// hashes and the Markdown links to them with `file://` URIs. Ignored when
    /// an output directory is given; library callers leave it unset.
    pub stdout_assets: Option<&'a std::path::Path>,
    /// Whether a URL fetch may reach only public addresses: set for a serve
    /// job a user token owns (or an untrusted caller submits), so its URL, the
    /// hops it follows and the pictures it links to never reach the server's
    /// own machine or network. Library and CLI callers leave it unset.
    pub public_only: bool,
    /// Whether the conversion may use no remote service: set for a serve job
    /// a user token owns, so its URLs and files never go to defuddle.md, Jina
    /// Reader or Cloudflare, whether chosen as the strategy or backend
    /// (refused) or reached as a fallback of `auto` (skipped, and said when the
    /// local strategies did not get the page), whatever
    /// `fetch.remote_consent` says. Library and CLI callers leave it unset.
    pub remote_services_refused: bool,
    /// Whether `fetch.remote_consent` was explicitly written by the user in a
    /// trusted personal/explicit config snapshot. Preserved across
    /// `config::normalize()` when `ConvertOptions::config` is supplied by
    /// hosts such as `markitai serve`.
    pub explicit_remote_consent: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub source: String,
    #[serde(default)]
    pub options: ConvertOptions,
}

#[derive(Debug, Default)]
pub struct Document {
    pub markdown: String,
    pub metadata: Map<String, Value>,
    pub assets: Vec<Asset>,
    pub warnings: Vec<String>,
}

#[derive(Debug)]
pub struct Asset {
    pub name: String,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ConversionUsage {
    pub cost_usd: f64,
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub by_model: Map<String, Value>,
}

impl ConversionUsage {
    /// Whether every observed request has a recorded reviewed tariff quote.
    /// Legacy records with requests but no completeness metadata remain unknown.
    pub fn cost_complete(&self) -> bool {
        if self.by_model.values().any(|row| {
            row.get("incomplete_request_observations")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
        }) {
            return false;
        }
        if self.requests == 0 {
            return true;
        }
        let priced = self.by_model.values().try_fold(0u64, |total, row| {
            let requests = row.get("requests")?.as_u64()?;
            let priced = row.get("priced_requests")?.as_u64()?;
            let unpriced = row.get("unpriced_requests")?.as_u64()?;
            (priced == requests
                && unpriced == 0
                && row.get("cost_status")?.as_str()? == "complete")
                .then_some(())?;
            total.checked_add(priced)
        });
        priced == Some(self.requests)
    }

    /// Whether an official subscription runtime (Claude, ChatGPT, Copilot)
    /// served any observed request; its rows carry no dollar quote.
    pub fn subscription_observed(&self) -> bool {
        self.by_model.keys().any(|key| subscription_row(key))
    }

    /// Whether requests served by priced-API models lack a complete tariff
    /// quote. Subscription rows are covered by the subscription warning.
    pub fn has_unpriced_non_subscription(&self) -> bool {
        self.by_model.iter().any(|(key, row)| {
            !subscription_row(key)
                && (row
                    .get("incomplete_request_observations")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    > 0
                    || row
                        .get("unpriced_requests")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        > 0
                    || row.get("cost_status").and_then(Value::as_str) != Some("complete"))
        })
    }

    /// The rows that keep the cost incomplete, as `(model, requests, reason)`,
    /// for priced-API models only. The map iterates in key order, so the
    /// resulting warning is stable for one usage record.
    pub fn unpriced_breakdown(&self) -> Vec<(String, u64, UnpricedReason)> {
        let mut rows = Vec::new();
        for (model, row) in &self.by_model {
            if subscription_row(model)
                || row.get("cost_status").and_then(Value::as_str) == Some("complete")
            {
                continue;
            }
            let count = |key: &str| row.get(key).and_then(Value::as_u64).unwrap_or(0);
            // A timed-out request is an incomplete observation of its own cause.
            let timed_out = count("timed_out_requests");
            let unreported = count("incomplete_request_observations").saturating_sub(timed_out);
            let unpriced = count("unpriced_requests");
            if timed_out > 0 {
                rows.push((model.clone(), timed_out, UnpricedReason::TimedOut));
            }
            if unreported > 0 {
                rows.push((model.clone(), unreported, UnpricedReason::NoCounts));
            }
            if unpriced > 0 {
                let why = row
                    .get("unpriced_reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                rows.push((model.clone(), unpriced, UnpricedReason::NoTariff(why)));
            }
            if timed_out == 0 && unreported == 0 && unpriced == 0 {
                // Observations without counts, without a quote and without a
                // status still name a model the reader has to know about.
                rows.push((
                    model.clone(),
                    count("requests").max(1),
                    UnpricedReason::NoTariff(None),
                ));
            }
        }
        rows
    }

    /// The warning naming what could not be priced, or `None` when the cost is
    /// complete or only subscription rows lack a quote (those carry their own
    /// notice). Naming the model and the reason is what lets a reader act:
    /// "some requests" never says which price is missing.
    pub fn unpriced_warning(&self) -> Option<String> {
        let rows = self.unpriced_breakdown();
        if rows.is_empty() {
            return None;
        }
        // Three named models are enough to act on; the rest are counted.
        const NAMED: usize = 3;
        let mut parts: Vec<String> = rows
            .iter()
            .take(NAMED)
            .map(|(model, requests, reason)| {
                let count = if *requests == 1 {
                    "1 request".to_owned()
                } else {
                    format!("{requests} requests")
                };
                match reason {
                    UnpricedReason::NoTariff(why) => {
                        let verb = if *requests == 1 { "has" } else { "have" };
                        match why {
                            Some(why) => {
                                format!("{count} to {model} {verb} no reviewed price ({why})")
                            }
                            None => format!("{count} to {model} {verb} no reviewed price"),
                        }
                    }
                    UnpricedReason::NoCounts => {
                        format!("{count} to {model} reported no usage counts")
                    }
                    UnpricedReason::TimedOut => format!("{count} to {model} timed out"),
                }
            })
            .collect();
        if rows.len() > NAMED {
            parts.push(format!("{} more models", rows.len() - NAMED));
        }
        let mut text = format!(
            "Cost is incomplete: {}. cost_usd is the known priced subtotal; the complete cost is unknown.",
            parts.join("; ")
        );
        // What the reader can do depends on why the price is missing.
        let mut advice: Vec<&str> = Vec::new();
        for (_, _, reason) in rows.iter().take(NAMED) {
            let hint = match reason {
                UnpricedReason::NoCounts => {
                    "The provider or its proxy did not return token counts, so nothing can be priced."
                }
                UnpricedReason::TimedOut => {
                    "A request that timed out is sent once more; the provider may still have completed and billed it without reporting its usage."
                }
                UnpricedReason::NoTariff(Some(why)) if why.starts_with("endpoint ") => {
                    "Prices are known only for the provider's own API address: remove a custom api_base (a proxy or relay) to have the cost counted."
                }
                UnpricedReason::NoTariff(Some(why)) if why.starts_with("model ") => {
                    "The model is not in the bundled price list: use a listed model, or update markitai if a newer release lists it."
                }
                UnpricedReason::NoTariff(Some(why)) if why.starts_with("response model ") => {
                    "The provider answered with a different model than requested: pin an exact model name in litellm_params.model."
                }
                UnpricedReason::NoTariff(Some(why)) if why.starts_with("provider ") => {
                    "Only OpenAI, Anthropic, Gemini, DeepSeek and OpenRouter requests are priced."
                }
                _ => continue,
            };
            if !advice.contains(&hint) {
                advice.push(hint);
            }
        }
        for hint in advice {
            text.push(' ');
            text.push_str(hint);
        }
        Some(text)
    }
}

/// Why an observed request has no complete price.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnpricedReason {
    /// The request was observed with counts, but no reviewed tariff covers it;
    /// the row says why when it recorded the reason.
    NoTariff(Option<String>),
    /// The provider reported no usage counts for the request.
    NoCounts,
    /// The request reached the provider but no answer arrived within the
    /// timeout: it may have been completed and billed without a usage report.
    TimedOut,
}

/// Usage rows of official subscription runtimes are keyed by these prefixes.
fn subscription_row(key: &str) -> bool {
    [
        "claude-agent/",
        "chatgpt/",
        "copilot/",
        "cursor-agent/",
        "agy/",
    ]
    .iter()
    .any(|prefix| key.starts_with(prefix))
}

/// Where one PDF page's text came from, as Python markitai records it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PageSource {
    /// The page number, from 1.
    pub page: usize,
    /// `text` (the text layer), `ocr`, or `mixed` (the text layer with its
    /// pictures OCR'd, or a vision model reading the page image beside it).
    pub source: String,
    /// A short English note: `text layer trusted`, `no text layer`,
    /// `text layer failed the script check: …`, `OCR forced by --ocr …`.
    pub reason: String,
}

impl PageSource {
    /// The entries of `value` of the written shape (a page from 1, a known
    /// source, a reason); others are dropped.
    pub fn list_from(value: &Value) -> Vec<Self> {
        value
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| serde_json::from_value::<Self>(entry.clone()).ok())
                    .filter(|entry| {
                        entry.page > 0 && matches!(entry.source.as_str(), "text" | "ocr" | "mixed")
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ConversionOutput {
    pub source: String,
    pub markdown: String,
    pub llm_markdown: Option<String>,
    pub frontmatter: Map<String, Value>,
    pub output_path: Option<PathBuf>,
    pub llm_output_path: Option<PathBuf>,
    pub assets: Vec<PathBuf>,
    pub screenshots: Vec<PathBuf>,
    pub images: Vec<Value>,
    pub usage: ConversionUsage,
    pub skip_reason: Option<String>,
    pub duration: f64,
    pub warnings: Vec<String>,
    /// For a PDF, where each page's text came from; empty otherwise.
    #[serde(default)]
    pub page_sources: Vec<PageSource>,
    /// For a PDF that local OCR read, where its recognized lines and the
    /// pictures cut out of it are on each OCR'd page: `{"version": 1,
    /// "pages": [{"page", "width", "height", "lines": [{"text", "bbox"}],
    /// "images": [{"bbox"}]}]}`, boxes `[x0, y0, x1, y1]` in PDF points from
    /// the page's top-left corner. Not serialized: the workbench keeps it.
    #[serde(skip)]
    pub(crate) ocr_layout: Option<Value>,
    /// For a PDF, where the vector charts kept as pictures are on each page
    /// with one: `{"version": 1, "pages": [{"page", "images": [{"bbox"}]}]}`,
    /// boxes as in `ocr_layout`, in the order the page's Markdown places
    /// them. Not serialized: the workbench keeps it.
    #[serde(skip)]
    pub(crate) pdf_figures: Option<Value>,
    /// Original YAML bytes retained for writing pure input without reformatting.
    #[serde(skip)]
    pub(crate) pure_prefix: Option<String>,
    #[serde(skip)]
    pub(crate) pure_llm_prefix: Option<String>,
    #[serde(skip)]
    pub(crate) base_frontmatter: Option<Map<String, Value>>,
    /// Base text before output-only filtering, retained for chained enhancement.
    #[serde(skip)]
    pub(crate) enhancement_source: Option<String>,
    /// The final body with its page and slide markers, when the output
    /// leaves them out: the document JSON's pages.
    #[serde(skip)]
    pub(crate) paged_markdown: Option<String>,
    /// `--text-only` reduced the bodies to their text: written without front
    /// matter.
    #[serde(skip)]
    pub(crate) text_only: bool,
    #[serde(skip)]
    pub(crate) llm_cache_hit: bool,
    #[serde(skip)]
    pub(crate) fetch_cache_hit: bool,
    #[serde(skip)]
    pub(crate) fetch_strategy: Option<String>,
    #[serde(skip)]
    pub(crate) fetch_chain: Vec<String>,
    #[serde(skip)]
    pub(crate) fetch_attempts: Vec<FetchAttempt>,
    #[serde(skip)]
    pub(crate) no_model_succeeded: bool,
}

impl ConversionOutput {
    /// Text for subsequent enhancement, before output-only page/slide-marker removal.
    /// Serialized results and published files always use the selected output form.
    pub fn enhancement_source(&self) -> &str {
        self.enhancement_source.as_deref().unwrap_or(&self.markdown)
    }

    /// Where an OCR'd PDF's recognized lines and cut out pictures are, page
    /// by page (see the field); `None` when local OCR read no page.
    pub fn ocr_layout(&self) -> Option<&Value> {
        self.ocr_layout.as_ref()
    }

    /// Where a PDF's vector charts kept as pictures are, page by page (see
    /// the field); `None` when it kept none.
    pub fn pdf_figures(&self) -> Option<&Value> {
        self.pdf_figures.as_ref()
    }

    /// Whether this conversion reused an existing document enhancement.
    /// Host JSON remains compatible; the CLI has separate cache-status fields.
    pub fn llm_cache_hit(&self) -> bool {
        self.llm_cache_hit
    }

    /// Whether model processing was requested and no model answered for this
    /// conversion: no fresh, shared or cached enhancement and no image
    /// analysis. Only the base output was kept, never an enhanced file.
    pub fn no_model_succeeded(&self) -> bool {
        self.no_model_succeeded
    }

    /// Whether a fetched page was reused directly or after HTTP validation.
    pub fn fetch_cache_hit(&self) -> bool {
        self.fetch_cache_hit
    }

    /// The strategy actually used to fetch a URL, including pure output mode.
    pub fn fetch_strategy(&self) -> Option<&str> {
        self.fetch_strategy.as_deref().or_else(|| {
            self.frontmatter
                .get("fetch_strategy")
                .and_then(Value::as_str)
        })
    }

    /// Ordered fetch strategies attempted for a URL; empty for non-URLs.
    pub fn fetch_chain(&self) -> &[String] {
        &self.fetch_chain
    }

    /// Ordered fetch strategy attempts with outcomes and failure reasons for a URL;
    /// empty for non-URLs.
    pub fn fetch_attempts(&self) -> &[FetchAttempt] {
        &self.fetch_attempts
    }
}
