// Shapes of the `markitai serve` HTTP API as this workbench reads them (docs/serve.md).
// Field names are checked against the Rust serializers by tests/serve_web.rs.

export type ItemKind = "file" | "url";
export type ItemStatus = "queued" | "running" | "done" | "error";
/** `error` is the service's explicit persistence failure (`persistence_error`). */
export type JobStatus = "running" | "done" | "error";
export type Preset = "minimal" | "standard" | "rich";
export type OutputProfile = "rag" | "obsidian" | "okf";
export type FetchStrategy = "auto" | "static" | "playwright" | "defuddle" | "jina" | "cloudflare";
export type ConversionBackend = "native" | "cloudflare";

/** The request options; null leaves the server configuration in charge. */
export type DocumentFormat = "markdown" | "json";

export interface JobOptions {
  /** Authorization is for this request only; never restore it from history. */
  remote_processing?: "cloudflare" | null;
  preset: string | null;
  llm: boolean | null;
  ocr: boolean | null;
  profile: OutputProfile | null;
  alt: boolean | null;
  desc: boolean | null;
  screenshot: boolean | null;
  screenshot_only: boolean | null;
  pure: boolean | null;
  /** Rust backends with `features.text_only`: images and PDFs as their recognised text only. */
  text_only?: boolean | null;
  /** v1.20 (`features.document_json`): "json" also writes `<base>.json` into the result (`-f json`). */
  format?: DocumentFormat | null;
  /** v1.20 (`features.ocr_lang`): `ocr.lang` for local OCR, one of `ocr_languages`. */
  ocr_lang?: string | null;
  /** v1.20 (`features.ocr_all_pages`): OCR every PDF page (`ocr.per_page_routing: false`). */
  ocr_all_pages?: boolean | null;
  /** v1.20 (`features.page_markers`): keep page and slide number comments (`--page-markers`). */
  page_markers?: boolean | null;
  no_cache: boolean | null;
  no_compress: boolean | null;
  strategy: FetchStrategy | null;
  backend: ConversionBackend | null;
}

/** v1.22: what a job or item converted with: configuration values that shape a result, by dotted key
 * (`image.format`, `cache.no_cache`, `llm.enabled`), where they differ from markitai's defaults. */
export type JobSettings = Record<string, string | number | boolean | null>;

export interface CreatedItem {
  item_id: string;
  name: string;
  kind: ItemKind;
}

export interface CreateJobResponse {
  job_id: string;
  items: CreatedItem[];
}

/** Request coverage of a model cost subtotal. */
export interface Pricing {
  priced_requests: number;
  unpriced_requests: number;
  cost_status: "complete" | "partial" | "unknown";
  incomplete_request_observations?: number;
  pricing_snapshots?: string[];
}

export interface ModelUsageRow {
  requests?: number;
  input_tokens?: number;
  output_tokens?: number;
  cost_usd?: number;
  priced_requests?: number;
  unpriced_requests?: number;
  cost_status?: string;
  incomplete_request_observations?: number;
}

export interface AttemptUsage {
  cost_usd?: number;
  requests?: number;
  input_tokens?: number;
  output_tokens?: number;
  by_model?: Record<string, ModelUsageRow>;
}

export interface AttemptDiagnostics {
  last_attempt?: {
    operation: "convert" | "retry" | "enhance";
    status: "done" | "error";
    error: string | null;
    usage?: AttemptUsage;
  };
}

/** One item, as in `event: item` and inside snapshots. */
export interface RerunFailure {
  operation: "retry" | "enhance";
  error_code: string;
  error: string;
  failed_at: string;
}

export type BuiltinBrowserAttemptCode =
  | "verification_required"
  | "navigation_failed"
  | "timeout"
  | "cancelled"
  | "empty"
  | "too_large"
  | "probe_failed"
  | "extract_failed";

export interface FetchAttemptReportRequest {
  strategy: "builtin_browser";
  outcome: "failed";
  code: BuiltinBrowserAttemptCode;
  expected_finished_at?: string | null;
}

export interface FetchAttemptPayload {
  strategy: string;
  outcome: "ok" | "failed";
  code?: string | null;
  reason?: string | null;
}

export interface ItemPayload {
  /** This item's saved selections, without permission for another request. Older servers omit it. */
  options?: JobOptions;
  /** v1.22: what this item's latest run converted with; null or missing when it was not recorded. */
  settings?: JobSettings | null;
  remote_processing?: RemoteProcessing | null;
  item_id: string;
  name: string;
  kind: ItemKind;
  status: ItemStatus;
  error: string | null;
  /** Stable cause of a failed item (core conversion code or service cause). */
  error_code?: string;
  output: string | null;
  output_name: string | null;
  duration_ms: number | null;
  finished_at: string | null;
  cost_usd: number | null;
  pricing?: Pricing;
  diagnostics?: AttemptDiagnostics;
  /** Latest failed rerun; the successful output represented by this row was kept. */
  rerun_failure?: RerunFailure;
  llm_enhanced: boolean;
  operation: "convert" | "retry" | "enhance";
  skipped: boolean;
  skip_reason: string | null;
  retryable: boolean;
  warnings: string[];
  /** v1.26: each warning's stable code and the subjects it names, in the order of `warnings`. */
  notices?: ItemNotice[];
  /** Model names that produced the retained result. */
  models?: string[];
  /** Bytes of the uploaded original; null for URLs or when unknown. */
  source_size?: number | null;
  /** Final executed fetch strategy for a URL item; omitted for non-URLs, failures, or older servers. */
  fetch_strategy?: string | null;
  /** Ordered list of attempted fetch strategies for a URL item (present on both success and failure when recorded). */
  fetch_chain?: string[];
  /** Ordered per-step fetch attempts with concise failure/fallback reasons for a URL item. */
  fetch_attempts?: FetchAttemptPayload[];
  /** A PDF's pages, each with where its text came from; empty otherwise. Older servers omit it. */
  page_sources?: PageSource[];
}

/** Where one PDF page's text came from: the text layer, OCR, or both. */
export interface PageSource {
  page: number;
  source: "text" | "ocr" | "mixed";
  /** A short note, such as `text layer trusted` or `no text layer`. */
  reason: string;
}

/** `event: job`. */
export interface JobProgress {
  status: JobStatus;
  done: number;
  failed: number;
  total: number;
}

/** `event: snapshot` and `GET /api/jobs/{id}`. */
export interface JobSnapshot extends JobProgress {
  job_id: string;
  created_at: string;
  finished_at: string | null;
  options: Record<string, unknown>;
  /** v1.22: what the job converted with. */
  settings?: JobSettings | null;
  items: ItemPayload[];
  persistence_error?: string;
  /** What the submission is called in the list, if it was named. */
  label?: string | null;
}

export interface Artifact {
  relpath: string;
  size: number;
}

export interface ItemResult {
  name: string;
  variant: "llm" | "base";
  markdown: string;
  artifacts: Artifact[];
  /** `markdown` was cut to the requested `max_bytes`. */
  truncated?: boolean;
  /** Size of the whole selected Markdown. */
  markdown_bytes?: number;
  /** v1.23: lines of the whole selected Markdown, also for an excerpt. */
  markdown_lines?: number;
}

export interface PresetFeatures {
  llm: boolean;
  ocr: boolean;
  alt: boolean;
  desc: boolean;
  screenshot: boolean;
}

export interface CloudflareCapability {
  configured: boolean;
  available: boolean;
  reason: null | "not_configured" | "invalid_configuration" | "disabled_by_policy" | "client_not_trusted";
  browser_rendering: boolean;
  file_conversion: boolean;
  file_extensions: string[];
}

/** Any accepted attempt requested Cloudflare; this does not prove execution. */
export interface RemoteProcessing {
  provider: "cloudflare";
  requested: true;
  execution: "unknown";
  external_charges: "not_included";
  notice?: string;
}

export interface Capabilities {
  remote_services?: { cloudflare: CloudflareCapability };
  version: string;
  llm: {
    configured?: boolean;
    routable: boolean;
    effective?: boolean;
    models?: string[];
  };
  presets: string[];
  preset_options: Record<string, PresetFeatures>;
  extras: { browser: boolean; svg: boolean };
  limits: { max_job_items: number; history_retention_days?: number | null };
  implementation?: "rust" | "python";
  docs_url?: string;
  /** This backend's source repository, for the sidebar's link. */
  source_url?: string;
  features?: Features;
  /** v1.13: who is asking. Absent = an older backend, where one token does everything (admin). */
  access?: { role: "admin" | "user"; label?: string; auth_required?: boolean };
  /** v1.16: which build answers, for the sidebar's version line. */
  build?: BuildInfo;
  /** v1.20 (`features.ocr_lang`): the `ocr_lang` values, the automatic default ("en") first. */
  ocr_languages?: string[];
  /** v1.20 (`features.ocr_lang`): the server's configured `ocr.lang`, what a job without `ocr_lang` reads with. */
  ocr_lang?: string;
  /** v1.24, only for the admin of a server that listens on loopback: a newer release and the update's state. */
  update?: UpdateSummary;
  /** v1.29: started by another app (`markitai serve --supervised`) that holds the token and updates the server;
   * the workbench shows no Access token. Absent (Python markitai, older Rust) = false. */
  supervised?: boolean;
}

/** v1.24: where an update stands. */
export type UpdateState = "idle" | "downloading" | "verifying" | "waiting" | "installing" | "restarting" | "failed";

/** v1.24: `Capabilities.update`, the summary of `GET /api/update`. */
export interface UpdateSummary {
  current: string | null;
  latest: string | null;
  newer: boolean;
  can_apply: boolean;
  method: string;
  state: UpdateState;
  checked_at: string | null;
  retry_at: string | null;
  checking: boolean;
}

/** v1.24: why an update failed (also one the last start undid), and whether files were put back. */
export interface UpdateError {
  code: string;
  reason: string;
  rolled_back: boolean;
  version?: string;
}

/** v1.24: `GET /api/update`. */
export interface UpdateStatus {
  state: UpdateState;
  current: string | null;
  latest: string | null;
  newer: boolean;
  notes_url: string | null;
  lead: string | null;
  /** From RELEASE-NOTES.zh.md; shown instead of `lead` in Chinese. */
  lead_zh: string | null;
  method: string;
  command: string | null;
  can_apply: boolean;
  target: string | null;
  progress: { done: number; total: number | null } | null;
  waiting_jobs: number;
  error: UpdateError | null;
  updated_from: string | null;
  by: "web" | "cli" | null;
  checked_at: string | null;
  retry_at: string | null;
  checking: boolean;
}

export interface UpdateCheckResponse {
  fresh: true;
  checked_at: string | null;
  update: UpdateStatus;
}

/** v1.16: the backend's build: its version, the commit it was built from and when. */
export interface BuildInfo {
  version: string;
  /** Short commit hash; null when unknown (a source archive). */
  commit: string | null;
  /** RFC 3339; null when unknown. */
  built_at: string | null;
  /** Built from a tree with uncommitted changes. */
  dirty?: boolean;
}

/** What a backend implements beyond the base job API; absent or false hides it. */
export interface Features {
  cancel: boolean;
  download_tickets: boolean;
  url_lists: boolean;
  history_items: boolean;
  original: boolean;
  result_excerpt: boolean;
  job_labels: boolean;
  /** v1.33: PATCH /api/jobs/{id} sets or clears a submission's display label. */
  job_rename?: boolean;
  /** v1.6: GET /api/jobs/{id}/items/{item}/assets/{relpath} serves the item's own images inline. */
  item_assets?: boolean;
  /** v1.11: GET /api/jobs/{id}/items/{item}/archive zips one item's files and its original. */
  item_archive?: boolean;
  /** v1.11: POST /api/access-token/regenerate replaces the server's access token. */
  token_regenerate?: boolean;
  /** v1.13: /api/access-tokens (user tokens an admin creates and revokes). */
  user_tokens?: boolean;
  /** v1.13: GET/PUT /api/settings/config (the admin's config.json editor). */
  config_edit?: boolean;
  /** v1.13: POST /api/history/delete (several conversions in one request). */
  batch_delete?: boolean;
  /** v1.15: /api/me/models (a user token's own models) and `share` on the admin's models. */
  user_models?: boolean;
  /** v1.16: GET/PUT /api/me/config (a user token's own models file as text). */
  user_config?: boolean;
  /** v1.17: GET /api/jobs/{id}/items/{item}/original/outline (a PDF's own bookmarks). */
  pdf_outline?: boolean;
  /** v1.19: GET /api/jobs/{job_id}/items/{item_id}/document (the item's document JSON; the item menu's JSON entry); v1.20: also `format` in job options and convert defaults. */
  document_json?: boolean;
  /** v1.19: `text_only` in job options (Markdown without picture references, the Text only option). */
  text_only?: boolean;
  /** v1.20: `ocr_lang` in job options and convert defaults; `ocr_languages` and `ocr_lang` in the capabilities. */
  ocr_lang?: boolean;
  /** v1.20: `ocr_all_pages` in job options and convert defaults. */
  ocr_all_pages?: boolean;
  /** v1.20: `page_markers` in job options and convert defaults. */
  page_markers?: boolean;
  /** v1.17: GET/PUT /api/convert-defaults, the composer's defaults (the server's, a user's own). */
  convert_defaults?: boolean;
  /** POST /api/jobs/{id}/items/{item_id}/original/capture: on-demand URL snapshot capture for Compare. */
  original_capture?: boolean;
  /** v1.32: GET /api/settings/browser, POST /api/settings/browser/install, POST /api/settings/browser/open-app-management, and optional POST /api/settings/browser/open-full-disk-access. */
  browser_settings?: boolean;
  /** v1.34: GET /api/clips/key, POST /api/clips, GET /api/clips/events, POST /api/clips/{clip_id}/claim. */
  clip_inbox?: boolean;
  /** POST /api/jobs/{job_id}/items/{item_id}/retry accepts optional `captured_html` to retry a URL item in-place. */
  captured_html_retry?: boolean;
  /** POST /api/jobs/{job_id}/items/{item_id}/attempts persists failed/timed-out/cancelled built-in browser attempts. */
  fetch_attempt_report?: boolean;
}

export interface DetectedBrowserApp {
  name: string;
  app_path: string;
  executable_path: string;
}

export interface DetectedLiveBrowser {
  name: string;
  port: number;
  user_data_dir: string;
}

export type BrowserAttachMode = "off" | "fallback" | "always";

/** v1.34: Bookmarklet clip payload delivered via `/api/clips/events` or `/api/clips/{id}/claim`. */
export interface ClipPayload {
  id: string;
  url: string;
  title: string;
  html: string;
}

/** v1.32: `GET /api/settings/browser` and `POST /api/settings/browser/install`. */
export interface BrowserSettingsStatus {
  platform: string;
  available: boolean;
  source: "env" | "config" | "managed" | "system" | "none";
  executable: string | null;
  configured_path: string | null;
  configured_source: "env" | "config" | null;
  managed_installed: boolean;
  managed_path: string | null;
  is_app_bundle: boolean;
  app_management_required: boolean;
  app_management_status?: "granted" | "denied" | "unknown" | "not_applicable";
  app_management_host?: string | null;
  can_install_managed: boolean;
  can_open_app_management: boolean;
  can_open_full_disk_access?: boolean;
  installing: boolean;
  detected_apps: DetectedBrowserApp[];
  live_browsers?: DetectedLiveBrowser[];
  attach_permission_blocked?: string[];
  attach_port_open?: boolean;
  attach_mode?: BrowserAttachMode;
  problem: string | null;
}

/** v1.13: a user token as the admin's list shows it; `token` only in the answer that created it. */
export interface UserToken {
  id: string;
  label: string;
  hint: string;
  created_at: string;
  last_used_at: string | null;
  token?: string;
  /** v1.15: how many models of its own this user has saved (never their keys). */
  model_count?: number;
}

/** v1.13: `POST /api/history/delete`. */
export interface BatchDeleteResult {
  deleted: number;
  failed: number;
  results: { job_id: string; item_id: string | null; ok: boolean; reason?: string; detail?: string }[];
}

/** v1.13: `GET`/`PUT /api/settings/config`. */
export interface ConfigDocument {
  /** v1.16: null for a user's own models document (`/api/me/config`), which is not a file of the server's. */
  path: string | null;
  origin: string;
  exists: boolean;
  revision: string;
  text: string | null;
  masked: number;
  problem: string | null;
  read_only: boolean;
  /** PUT only: something outside the model list changed, read when the server starts. */
  restart_required?: boolean;
}

/** v1.11: `POST /api/access-token/regenerate`. */
export interface RegeneratedToken {
  token: string;
  /** The address other devices on the network open, with the new token; null when the server is not on the network. */
  network_url: string | null;
  /** The new token survives a restart of the server. */
  persistent: boolean;
  /** The variable that sets the token when the server starts (it comes back then), or null. */
  startup_variable: string | null;
}

/** One entry of `GET /api/history`, newest first. */
export interface HistoryEntry {
  remote_processing?: RemoteProcessing | null;
  job_id: string;
  created_at: string;
  finished_at: string | null;
  status: JobStatus;
  total: number;
  done: number;
  failed: number;
  skipped: number;
  llm_enhanced: number;
  cost_usd: number | null;
  pricing?: Pricing;
  names_preview: string[];
  kinds_preview: ItemKind[];
  duration_ms: number | null;
  size_bytes: number;
  origin: "web" | "cli";
  retryable: boolean;
  label?: string | null;
  /** With `?include=items`. */
  options?: JobOptions;
  /** With `?include=items` (v1.22). */
  settings?: JobSettings | null;
  /** With `?include=items`. */
  items?: ItemPayload[];
}

export type ReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | "ultra";
export type DefaultSource = "local_config" | "runtime_default";

export interface Deployment {
  deployment_id: string;
  routing_group: string;
  model: string;
  weight: number;
  reasoning_effort?: ReasoningEffort | null;
  api_key_configured: boolean;
  api_base_configured: boolean;
  api_base: string | null;
  persisted: boolean;
  /** v1.15: an admin's saved model: whether users' conversions may use it. Absent on detected rows and users' own. */
  share?: ModelShare;
}

/** v1.15: an admin's saved model is private (default) or shared with every user's conversions. */
export type ModelShare = "private" | "shared";

export interface SettingsView {
  configured: boolean;
  routable: boolean;
  source: "config" | "detected" | "none";
  config_path: string;
  config_origin: string;
  revision: string;
  deployments: Deployment[];
  detected: Deployment[];
  /** Round 18: the batch route also takes `remove` (saved ids), so a page saves additions and removals as one change. */
  batch_remove?: boolean;
}

/** v1.15: `GET /api/me/models`, a user token's own models and the ones the admin shares. */
export interface UserModelsView {
  configured: boolean;
  routable: boolean;
  source: "user";
  config_path: null;
  config_origin: "user";
  revision: string;
  deployments: Deployment[];
  detected: Deployment[];
  shared: SharedModel[];
  limit: number;
  /** Round 18: as `SettingsView.batch_remove`. */
  batch_remove?: boolean;
}

/** v1.15: a model the admin shares: what it is, never its key or address. */
export interface SharedModel {
  id: string;
  model: string;
  provider: string;
  /** This user's weight for it (v1.16: the user's own when set, else the admin's); 0 = off for this user. */
  weight: number;
  /** v1.16: the admin's weight, which `weight` follows until the user sets another. Absent = an older backend:
   * the user can neither weigh nor test shared models. */
  default_weight?: number;
}

export interface ProviderCard {
  id: string;
  provider_id?: string;
  deployment_id?: string;
  provider: string;
  label: string;
  kind: string;
  status: string;
  source: string;
  /** Display metadata only; never echo this server reference as an API key. */
  credential?: string;
  api_key_configured?: boolean;
  api_base_configured?: boolean;
  api_base?: string | null;
  model_count?: number;
  supports_discovery: boolean;
  /** The provider's documented endpoint; null when every server has its own. */
  default_base?: string | null;
  /** The environment variable read for the key. */
  key_variable?: string | null;
  /** No key needs to be entered: a local server, a subscription runtime, or a
   * cloud that reads its own credentials. */
  key_optional?: boolean;
  /** The picker group (`common`, `subscriptions`, `makers`, `clouds`,
   * `inference`, `gateways`, `local`); a server without one (Python 1.3.0)
   * leaves it out and the picker infers Common from the provider names. */
  group?: string;
  /** Key of a vendored brand mark; null for a monogram. */
  icon?: string | null;
  /** Further model prefixes routed the same way and other searched names. */
  aliases?: string[];
  /** v1.25: the endpoints of a provider whose keys work only in the region or plan that
   * issued them, the default first. Model discovery without an address tries a key at
   * each in turn; absent elsewhere (and from an older backend). */
  regions?: string[];
  /** v1.27: the documented addresses to offer for the address, labelled: the regions in the order of
   * `regions`, then plan endpoints (`plan: "coding"`, never tried with a key). Absent for a provider
   * with one address or none, and from older backends: offer `regions` or `default_base` then. */
  endpoints?: ProviderEndpoint[];
  /** Supported reasoning effort levels for this provider; explicit `[]` means none supported. */
  reasoning_efforts?: string[];
}

/** v1.27: one documented address of a provider. */
export interface ProviderEndpoint {
  base: string;
  /** An area code (`global`, `china`, `beijing`, `singapore`, `us_virginia`, `hong_kong`) or a site shown as written (`kimi.com`). */
  region: string;
  /** A subscription plan's endpoint (`coding`). */
  plan?: string;
}

export interface ProviderCredentials {
  /** The saved key masked (`sk…7890`), or an `env:NAME` reference; never the key. Display only. */
  api_key_masked?: string | null;
  /** The same display value under its older name. */
  api_key?: string | null;
  /** "environment" when the key was found in the environment rather than the configuration. */
  api_key_source?: string | null;
  api_base: string | null;
  api_base_placeholder: string | null;
}

export interface ModelCandidate {
  model: string;
  label: string;
  supports_vision: boolean;
  /** Supported reasoning effort levels for this specific model; explicit `[]` means none supported. */
  reasoning_efforts?: string[];
}

export interface DiscoveryResult {
  provider: string;
  status: "ok" | "partial" | "unavailable";
  source?: string;
  authoritative?: boolean;
  cached?: boolean;
  stale?: boolean;
  models: ModelCandidate[];
  detail?: string;
  /** v1.11: why an unavailable list failed, with the test's categories (v1.10); a subscription runtime
   * (Rust, v1.18) says `runtime_missing`, `runtime_unsupported`, `not_signed_in` or `runtime_failed` with `runtime` and `next_step`. */
  reason?: string;
  key_variable?: string;
  /** v1.18, a subscription runtime that gave no list: which one, the release the adapter speaks, and the release installed when known. */
  runtime?: { name: string; required: string; installed?: string };
  /** v1.18: what to run on the machine the server runs on. */
  next_step?: { kind: "install" | "sign_in"; command: string };
  /** v1.21: the provider's other region that listed the models after its default endpoint refused the key (Moonshot, Kimi Code). */
  api_base?: string;
  /** v1.21, with `key_rejected`: the endpoints that refused the key, in the order tried. */
  endpoints?: string[];
  /** Two-tier resolved default model for subscription providers (Tier 1 local CLI config, else Tier 2 runtime flagship). */
  default_model?: string | null;
  /** Two-tier resolved default reasoning effort, when configured locally or reported by the runtime. */
  default_effort?: ReasoningEffort | null;
  /** Where `default_model` / `default_effort` came from (`local_config` or `runtime_default`). */
  default_source?: DefaultSource | null;
  /** Provider/response-level supported reasoning effort levels; explicit `[]` means none supported. */
  reasoning_efforts?: string[];
}

export interface ProbeResult {
  ok: boolean;
  detail: string;
  /** Why a test failed (v1.10): no_key, key_rejected, model_not_found, rate_limited, network, timeout, provider_error. */
  reason?: string;
  /** The key variable not set on the server (with `no_key`). */
  key_variable?: string;
}

export interface NewDeployment {
  model_name: string;
  model: string;
  weight: number;
  reasoning_effort?: ReasoningEffort | null;
  provider?: string;
  api_key?: string;
  api_base?: string;
  /** Saved connection ID, or an environment card reference such as env:openai. */
  credential_provider_id?: string;
  credential_deployment_id?: string;
}

/** `GET /api/jobs/{job_id}/items/{item_id}/original`. */
export interface OriginalDescriptor {
  /** What the UI can show:
   *  "pdf"         uploaded PDF; page images and a text layer
   *  "image"       uploaded raster image; one page image
   *  "html"        an HTML document (uploaded .html/.htm/.xhtml, or a URL item's fetched page snapshot)
   *  "text"        plain text (uploaded .md/.markdown/.txt/.csv/.tsv/.json/.xml/.yaml/.yml/.log)
   *  "screenshots" no renderable original, but the conversion saved page screenshots (Office files, web pages)
   *  "none"        nothing to show; see `reason` */
  kind: "pdf" | "image" | "html" | "text" | "screenshots" | "none";
  name: string;                 // upload name or URL
  media_type: string | null;    // of the stored original bytes
  size: number | null;          // bytes of the stored original
  /** API path for downloading the stored original bytes (also allowed as a ticket path); null when none is kept. */
  download: string | null;
  /** v1.11, html only: API path of the kept page for a sandboxed frame (opened through a ticket). */
  view?: string | null;
  /** Page boxes, in order. pdf: points (1/72 in) of the visible page box after rotation; image, screenshots:
   *  pixels. At most 2000 entries (the first pages); `page_count` is the total. Empty for text/none, and for
   *  html unless a URL item also saved page screenshots (v1.11: then those, served as pages). */
  pages: { width: number; height: number }[];
  page_count: number;           // pdf: total pages; image: 1; screenshots: number of images; else 0
  /** pdf only: GET .../pages/{n}/text answers. */
  text_layer: boolean;
  /** Set when kind is "none" (and MAY explain a fallback):
   *  "not_kept"          no original stored: a CLI-recorded job, a URL page that was not kept as HTML
   *                      (for example Jina/Cloudflare/Defuddle results or a page-cache hit), or an upload removed
   *  "unsupported_format" the format has no browser view (docx, pptx, xlsx, epub, eml, msg, ipynb, …) and no
   *                      screenshots were saved; the UI offers "Download original"
   *  "too_large"         the stored original exceeds the backend's preview limit (UI still offers the download)
   *  "render_unavailable" this backend build cannot render the format */
  reason: string | null;
  /** v1.14, URL items: how usable each kept view was when it was captured (absent: not known, shown as usable). */
  capture?: { page: CaptureQuality | null; screenshot: CaptureQuality | null } | null;
  /** v1.14: API path of GET …/original/blocks when the screenshots have their page's block boxes; else null. */
  blocks?: string | null;
}

/** v1.14: what a kept page or its screenshot showed when it was captured. */
export interface CaptureQuality {
  /** "ok" content; "empty" blank or only a request for JavaScript; "challenge" a verification, captcha or login page. */
  state: "ok" | "empty" | "challenge";
  /** Characters of visible text, white space runs counted as one (at most 1 000 000). */
  text_length: number;
  /** The document's title, trimmed, at most 200 characters; null when it has none. */
  title: string | null;
  /** Why it is not "ok", as the backend's classifier names it ("challenge", "verification", "login", "javascript", "blank"); null when ok. */
  reason: string | null;
}

/** v1.14 GET …/original/blocks: the page's blocks where the screenshots show them. The screenshots (the
 * descriptor's `pages`, in order) are the page cut top to bottom; a screenshot `w` pixels wide shows
 * `w / width` pixels per CSS pixel. */
export interface ShotBlocks {
  version: 1;
  /** CSS pixels of the area the screenshots cover. */
  width: number;
  height: number;
  /** Document order, at most 5000; bbox [x0, y0, x1, y1] in CSS pixels from the page's top-left corner. */
  blocks: { tag: string; text: string; src?: string; bbox: [number, number, number, number] }[];
}

/** v1.17 `GET /api/jobs/{job_id}/items/{item_id}/original/outline`: a PDF's bookmarks in outline order (a parent
 * before its children); titles on one line, at most 300 characters; at most 2000 entries; `items` empty without one. */
export interface PdfOutline {
  items: { title: string; page: number; level: number }[];
  /** More entries exist than are listed. */
  truncated: boolean;
}

/** `GET /api/jobs/{job_id}/items/{item_id}/original/pages/{n}/text`. */
export interface PageText {
  page: number;
  width: number;   // points, same box as the descriptor's pages[n-1]
  height: number;
  /** "text": the PDF's text layer; "ocr": the lines local OCR read from the page during the conversion (one
   *  per recognized line, a table's cells apart, in the order its Markdown reads them), with `images` the
   *  pictures it cut out of the page in the order the Markdown places them. Absent from older servers. */
  source?: "text" | "ocr";
  /** Reading-order lines; bbox = [x0, y0, x1, y1] in points from the page's TOP-left corner, y growing down. */
  lines: { text: string; bbox: [number, number, number, number] }[];
  /** Where the page's pictures are drawn, same frame, in drawing order, then the vector charts the conversion kept
   *  as pictures (`![Chart on page N]`) in the order its Markdown places them (absent from servers that do not
   *  report them). */
  images?: { bbox: [number, number, number, number] }[];
}

/** v1.17: the conversion options the composer starts from (`/api/convert-defaults`). Cloudflare is
 * never a default (it needs a confirmation in each request), so there is no `backend`. */
export interface ConvertDefaults {
  llm: boolean;
  ocr: boolean;
  alt: boolean;
  desc: boolean;
  screenshot: boolean;
  screenshot_only: boolean;
  pure: boolean;
  no_cache: boolean;
  no_compress: boolean;
  profile: OutputProfile | null;
  strategy: Exclude<FetchStrategy, "cloudflare">;
  /** v1.20, each present only with its feature (`document_json`, `ocr_lang`, `ocr_all_pages`, `page_markers`). */
  format?: DocumentFormat;
  ocr_lang?: string;
  ocr_all_pages?: boolean;
  page_markers?: boolean;
}

export interface ConvertDefaultsView {
  /** What this caller's composer starts from: its own (a user's) over the server's. */
  defaults: ConvertDefaults;
  /** The server's: `config.json` over the built-in defaults. */
  server: ConvertDefaults;
  /** A user's own, or null (the admin; a user that follows the server's). */
  own: Partial<ConvertDefaults> | null;
  origin: "server" | "user";
  /** Where a save goes: the server's `config.json` (admin) or the user's own settings. */
  scope: "server" | "user";
  can_save: boolean;
  revision: string;
}

/** v1.26: a warning's stable code (`other` when no family claims it) and the pages, images or sheets it names. */
export interface ItemNotice {
  code: string;
  items?: string[];
}
