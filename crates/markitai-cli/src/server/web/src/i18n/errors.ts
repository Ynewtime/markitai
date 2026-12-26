// Service messages in the interface language. The service answers in English;
// a stable code (an API error's `reason`, then its status `code`; an item's
// `error_code`) or a recognizable message shape picks the localized text, and
// every result keeps the service's own wording as `detail` for diagnosis.
// A message that matches nothing is shown as written.
import type { Locale } from "./locale.ts";
import {
  canRelayManuallyCause,
  classifyFailure,
  formatRecoveryHint,
  isSiteRefusalCause,
  looksLikeRawEnglish,
  type ClassifiedFailure,
  type RecoveryEnv,
} from "../lib/failure-cause.ts";

export const en = {
  errBadRequest: "The service could not accept this request.",
  errForbidden: "The service refused this request.",
  errNotFound: "The service could not find what was requested.",
  errConflict: "This request conflicts with the current state. Refresh and try again.",
  errBusy: "The service is busy. Try again in a moment.",
  errAuthRateLimited: "Too many failed sign-in attempts. Wait a minute and try again.",
  errTokenPersistenceFailed: "Could not save the regenerated access token to disk; the previous token remains active.",
  errUnavailable: "The service is temporarily unavailable. Try again shortly.",
  errInternal: "The service hit an internal error. Try again; if it keeps happening, check the server log.",
  errTryAgain: "The service could not create the job this time. Submit it again.",
  errShuttingDown: "The service is shutting down and cannot accept new work.",
  errUpdating: "The server is updating. New conversions start once it has restarted.",
  errUpdateForbidden: "Updating the server needs the admin token on this computer.",
  errVersionChanged: "A newer release was found meanwhile. Reload and try again.",
  errUpdateRunning: "An update is already running.",
  errUpdateUnavailable: "This installation is updated with its own command.",
  errNotCancellable: "The update is installing and can no longer be cancelled.",
  errControlForbidden: "This route is for markitai update on the server's computer.",
  errHostNotAllowed:
    "The service does not accept this address. Open it through localhost, an IP address, or a name allowed with --allowed-host.",
  errOriginNotAllowed: "The service refused a request coming from another site.",
  errSettingsForbidden: "Settings need the admin token (or this computer, when the server runs without a token).",
  errTokenDisabled: "Access tokens are off on this server (it was started with --no-auth), so there are none to create or regenerate.",
  errTokenLimit: "This server already has the most user tokens it keeps (50). Revoke one first.",
  errUserTokenRequired: "These are a user token's own models. The admin's models are under Settings → Models with the admin token.",
  errServerCredentials: "This provider would sign in with the server's own account. Add a model with your own API key.",
  errKeyOrAddress: "A model needs your own API key, or the address of a server that takes none.",
  errServerAddress: "That address is the server's own machine, which belongs to the admin. Use another address.",
  errModelLimit: "You have 50 models already. Delete one first.",
  errTokenNotFound: "That token no longer exists. It may have been revoked already.",
  errInvalidConfig: "The server cannot use this configuration.",
  errRequestTooLarge: "This upload is larger than the service accepts in one request.",
  errFileTooLarge: "A file is larger than the 100 MiB upload limit.",
  errTooManyItems: "This job has more files and URLs than the service accepts.",
  errInvalidUrlList: "That URL list could not be read. Use one URL per line, or a JSON array of URLs.",
  errEmptyUrlList: "That URL list holds no usable http:// or https:// URL.",
  errUrlListTooLarge: "That URL list is larger than the service accepts (1 MiB).",
  errInvalidOutputName: "A name in that URL list is not a plain filename. Remove any folder path from it.",
  errInvalidUrl: "One of the web addresses is not valid.",
  errUrlScheme: "Only http:// and https:// addresses can be converted.",
  errRemoteUrl: "Web pages can be converted only on this computer or with the access token. Files can still be uploaded.",
  errInvalidOptions: "The service did not accept these conversion options.",
  errInvalidDefaults: "The service did not accept these choices as defaults.",
  errRemoteProcessingForbidden: "This connection cannot request Cloudflare processing. Open the service with its access token.",
  errRemoteConfirmation: "Confirm the Cloudflare scope again before sending this request.",
  errRemoteDisabled: "The server’s policy disables remote processing. Choose the native reader or contact the administrator.",
  errCloudflareUnavailable: "Cloudflare is not ready on this server. Check the server’s Cloudflare configuration.",
  errInvalidRequest: "The service could not read this request.",
  errJobNotFound: "This job no longer exists. It may have been deleted.",
  errItemNotFound: "This item is no longer part of the job.",
  errJobRunning: "Wait until the job has finished, then try again.",
  errResultUnavailable: "This result is not available. Retry the item to create it again.",
  errResultTooLarge: "This result is too large to show here. Download the .zip to get it.",
  errFileNotFound: "This file is no longer on the server.",
  errArchiveTooLarge: "The archive would contain too many files. Download the results separately.",
  errHistoryEmpty: "There are no saved jobs to download yet.",
  errDownloadTicket: "The download link expired or was already used. Start the download again.",
  errTooManyTickets: "Too many downloads are being started at once. Wait a minute and try again.",
  errOutputConflict: "This item's output files overlap another item's, so the service left them unchanged.",
  errPersistenceFailed: "This job could not be saved. Restart the service to recover it before retrying.",
  errBatchPending: "A provider batch for this item is still pending. Collect it before retrying or enhancing.",
  errItemBusy: "This item is still being converted. Retry it when it has finished.",
  errNotRetryable: "Items recorded by the command line cannot be retried here. Run markitai on the file again.",
  errNoSource: "This item has no original file or address to convert again.",
  errUploadMissing: "The original upload is no longer on the server. Upload the file again.",
  errLlmUnavailable: "LLM processing needs a working model. Add one in Settings first.",
  errProviderBusy: "Too many model requests are running. Try again in a moment.",
  errProviderRequest: "The provider settings or environment variable reference are not valid.",
  errProviderUnavailable: "The provider request could not complete. Check the endpoint, API key and network.",
  errDiscoveryTimeout: "Model discovery timed out.",
  errSettingsInvalid: "The service did not accept this settings change.",
  errKeylessMove: "A connection with a key cannot drop it while moving to another address. Add a new connection for that server instead.",
  errCloudLoginAddress:
    "{label} models would send this server's own {credential} to any address they are given, so here they can only use {label}'s own endpoint. Set another address in the config file.",
  credGoogle: "Google credentials",
  errInvalidLabel: "The submission name is not valid. Use up to 120 characters on one line.",
  errOriginalUnavailable: "The server no longer keeps the original of this item.",
  errOriginalPageMissing: "This page of the original does not exist.",
  errOriginalUnsupported: "This link does not serve a previewable web page or PDF.",
  errRenderFailed: "This page of the original could not be drawn.",
  errRenderBusy: "The server is drawing other pages. Try again in a moment.",
  errSettingsMissing: "This saved setting no longer exists. Refresh and try again.",
  errInvalidWeight: "A routing weight is a whole number from 0 to 100 (0 turns the model off).",
  errSettingsIo: "The configuration file could not be read or saved.",
  errConfigMissing: "There is no configuration file yet. Save a model to create it.",
  errSettingsReadOnly:
    "Settings are read-only because the service was started with model or provider overrides. Edit the configuration file and restart without them.",
  errStaleRevision: "Settings were changed in another window.",
  errConfigChanged: "The configuration file changed while saving. Reload settings and try again.",
  errAmbiguousModel: "More than one model uses this routing name. Edit the configuration file to make it unique.",
  errSettingsDurability:
    "The configuration was saved, but the service could not confirm it is safely on disk. Reload settings before another change.",
  errConfigTooLarge: "The configuration would exceed the 8 MiB limit.",
  errNoModel: "No model is configured. Add one in Settings, or set MODEL and a provider API key.",
  errBrowserMissing: "A local browser is required for this page. Install Chrome Headless Shell in Settings → Config, or select a local browser app and authorize it.",
  errLiveBrowserMissing:
    "No running local browser with remote debugging enabled was found. Open chrome://inspect/#remote-debugging in Chrome or Edge, enable remote debugging, then retry.",
  errLiveBrowserPermission:
    "Permission was denied when inspecting the local browser's DevToolsActivePort. On macOS, grant Markitai Full Disk Access in System Settings → Privacy & Security; on Linux/Windows, check profile directory permissions, then retry.",
  errLiveBrowserRejected:
    "Could not attach to the running browser. Click Allow in Chrome's remote debugging prompt and verify chrome://inspect/#remote-debugging is enabled.",
  errBrowserInstallInProgress: "Chrome Headless Shell is already being installed.",
  errBrowserInstallFailed: "Could not install Chrome Headless Shell. Check your network or proxy and try again.",
  errUnsupportedPlatform: "This action is only supported on macOS.",
  errClientNotTrusted: "This action is only allowed from a local loopback connection.",
  errClipKeyInvalid: "Bookmarklet key is missing or outdated. Re-copy the bookmarklet from Settings → Config.",
  errClipNotFound: "That captured page was already claimed or has expired. Click the bookmarklet again.",
  errInvalidClip: "Captured page payload is empty, invalid, or exceeds the 50 MiB limit.",
  errOcrUnavailable: "Local OCR is not available on this system.",
  errOcrVisionSelection:
    "This setting selects macOS Vision, which requires macOS 11 or later. Unset MARKITAI_OCR_BACKEND or choose paddle, then restart the service.",
  errOcrBackendSetting: "Set MARKITAI_OCR_BACKEND to vision or paddle, or unset it, then restart the service.",
  errOcrModelMissing:
    "A local OCR model is missing. Run markitai doctor --fix on the service computer with network access, or follow the original error's verified manual-download instructions, then retry.",
  errOcrModelCorrupt:
    "A local OCR model is damaged. Run markitai doctor --fix on the service computer with network access to verify and replace it, then retry. Ordinary OCR leaves it unchanged.",
  errOcrModelPath:
    "The local OCR installation path is unsafe or changed during the operation. Run markitai doctor on the service computer and check the named path's ownership, permissions and links. Resolve the path issue before retrying; automatic repair does not fix unsafe paths.",
  errOcrModelDownload:
    "A local OCR model could not be downloaded. Check the service computer's network and proxy, then run markitai doctor --fix or follow the original error's verified manual-download instructions.",
  errOcrModelPreparation:
    "Local OCR model preparation failed. Run markitai doctor on the service computer and inspect the original error before retrying.",
  errOcrFailed: "Text recognition (OCR) failed. Retry, and check the details if it happens again.",
  errOcrLanguage:
    "The OCR language set for this conversion is not available on the service computer. Choose another language in the conversion options, or change ocr.lang in the configuration and restart the service, then convert again.",
  errUnsupported: "This conversion is not supported here.",
  errFetch: "Could not fetch this page.",
  errConversion: "The document could not be converted. Check that the original file opens correctly, then review the error details.",
  errOutOfMemory: "There was not enough memory to convert this file. Close other apps or try a smaller file, then retry.",
  errInvalidInput: "The input was not accepted.",
  errConfig: "The service configuration does not allow this conversion.",
  errIo: "The service could not read or write a file.",
  errSourceMissing: "The source file could not be found.",
  errEnhanceNoResult: "LLM enhancement did not produce an enhanced version.",
  errNoOutput: "The conversion produced no output.",
  errTimeout: "The conversion took too long and was stopped.",
  errFetchTimeout: "Fetching this page took too long.",
  errModelFailed: "The model could not complete this document.",
  errUnreachable: "Could not connect to this website. Check the address and the server's network access.",
  errFetchPolicy: "Remote fetching is turned off in the service configuration.",
  errNoContent: "The page had no content that could be extracted.",
  errTooLarge: "The input is larger than a supported limit ({limit}).",
  errPageNotFound: "The page was not found (HTTP {status}).",
  errPageDenied: "The website refused access (HTTP {status}).",
  errPageVerification: "The website showed a verification or CAPTCHA page instead of the content.",
  errPageLogin: "The website requires signing in to view this page.",
  errPageCloudflare: "Blocked by the website's Cloudflare bot check (HTTP {status}).",
  errPageCloudflareNoStatus: "Blocked by the website's Cloudflare bot check.",
  errPageAntiBotHttp: "The website blocked automated access (HTTP {status}).",
  errPageAntiBot: "The website blocked automated access.",
  errPageJsRequired: "This page requires JavaScript to display its content.",
  errPageReaderRefused: "The remote reader service could not fetch this page.",
  errPageReaderRefusedHttp: "The remote reader service could not fetch this page (HTTP {status}).",
  errPageRate: "The website is limiting requests (HTTP {status}). Try again later.",
  errPageServer: "The website had a server error (HTTP {status}).",
  errPageHttp: "The website answered HTTP {status}.",
  errModelTimeout: "The model did not respond in time.",
  errModelNotFound:
    "The model or its endpoint was not found (HTTP {status}). Check the model identifier and base URL.",
  errModelDenied: "The provider rejected the credentials (HTTP {status}). Check the API key.",
  errModelRate: "The provider is limiting requests (HTTP {status}). Try again later.",
  errModelServer: "The provider had a server error (HTTP {status}).",
  errModelHttp: "The provider answered HTTP {status}.",
  errModelRegion:
    "The provider does not offer this model in your region (HTTP {status}). Choose another provider or model.",
  errModelQuota: "The provider account has no remaining quota or needs billing set up (HTTP {status}).",
  errModelUnavailable: "The provider does not offer this model (HTTP {status}). Check the model identifier.",
  errHistoryNotSaved:
    "This job could not be saved to history. Its finished files stay available until the service stops.",
  errRollback: "Restoring the previous result failed. Restart the service to recover it.",
  needToken: "Not authorized · reload the page with the access token link",
  needInput: "Choose at least one file or enter a URL.",
  nothingToStop: "Nothing is waiting any more; the remaining items are already converting.",
  itemStopped: "Stopped before conversion · retry to convert it",
  itemShutdown: "Cancelled because the service stopped · retry to convert it",
  unsupportedFormat: "This file type is not supported: {format}.",
  probeOk: "{model} responded.",
  probeUnreachable: "Could not reach the model endpoint.",
  probeConfig: "The credentials or endpoint settings are invalid or missing.",
  probeUnsupported: "This provider is not supported by the built-in runtime.",
  probeFailed: "The connection test failed.",
  probeBadResponse: "The model endpoint returned a response that could not be read.",
  discoveryNeedsBase: "Enter an API base URL first.",
  discoveryNoRuntime: "This provider needs a sign-in or local runtime that is not available here.",
  discoveryFailed: "Model discovery failed. Check the endpoint, credentials and provider availability.",
  discoveryStaleShown: "Refresh failed; showing the models found earlier.",
  discoveryAzure: "Azure lists regional base models; routing still needs a deployment name.",
  discoveryPaged: "The provider has more models; only the first page is shown.",
  discoveryOfficial: "Models reported by the signed-in official {name} runtime.",
  discoveryOfficialMissing: "The official {name} runtime or its sign-in is not available.",
};

export type MessageKey = keyof typeof en;


/** English is built in; other languages register theirs when their pack loads (see index.ts). */
export const MESSAGES: Record<Locale, Partial<Record<MessageKey, string>>> = { en, zh: {}, ja: {} };

export function registerMessages(locale: Locale, table: Record<MessageKey, string>): void {
  MESSAGES[locale] = table;
}

/** The English table, for tests and packs. */
export const MESSAGES_EN: Record<MessageKey, string> = en;

type Values = Record<string, string | number>;

export function fill(text: string, values?: Values): string {
  if (!values) return text;
  return text.replace(/\{(\w+)\}/g, (match, name: string) => (name in values ? String(values[name]) : match));
}

export function message(locale: Locale, key: MessageKey, values?: Values): string {
  return fill(MESSAGES[locale][key] ?? en[key], values);
}

/** Localized text plus the service's own wording when the text replaced it. */
export interface Described {
  text: string;
  detail: string;
}

const API_REASONS: Record<string, MessageKey> = {
  internal_error: "errInternal",
  shutting_down: "errShuttingDown",
  updating: "errUpdating",
  update_forbidden: "errUpdateForbidden",
  version_changed: "errVersionChanged",
  update_running: "errUpdateRunning",
  update_unavailable: "errUpdateUnavailable",
  not_cancellable: "errNotCancellable",
  control_forbidden: "errControlForbidden",
  token_required: "needToken",
  job_id_collision: "errTryAgain",
  host_not_allowed: "errHostNotAllowed",
  origin_not_allowed: "errOriginNotAllowed",
  settings_forbidden: "errSettingsForbidden",
  token_disabled: "errTokenDisabled",
  token_limit: "errTokenLimit",
  user_token_required: "errUserTokenRequired",
  server_credentials: "errServerCredentials",
  key_or_address_required: "errKeyOrAddress",
  server_address: "errServerAddress",
  model_limit: "errModelLimit",
  token_not_found: "errTokenNotFound",
  invalid_config: "errInvalidConfig",
  invalid_delete_request: "errInvalidRequest",
  request_too_large: "errRequestTooLarge",
  form_field_too_large: "errRequestTooLarge",
  file_too_large: "errFileTooLarge",
  too_many_items: "errTooManyItems",
  invalid_url: "errInvalidUrl",
  unsupported_url_scheme: "errUrlScheme",
  remote_url_forbidden: "errRemoteUrl",
  empty_job: "needInput",
  invalid_options: "errInvalidOptions",
  invalid_convert_defaults: "errInvalidDefaults",
  remote_processing_forbidden: "errRemoteProcessingForbidden",
  remote_processing_confirmation_required: "errRemoteConfirmation",
  remote_processing_disabled: "errRemoteDisabled",
  cloudflare_unavailable: "errCloudflareUnavailable",
  unknown_preset: "errInvalidOptions",
  invalid_multipart: "errInvalidRequest",
  invalid_urls: "errInvalidRequest",
  invalid_url_list: "errInvalidUrlList",
  empty_url_list: "errEmptyUrlList",
  url_list_too_large: "errUrlListTooLarge",
  invalid_output_name: "errInvalidOutputName",
  invalid_retry_body: "errInvalidRequest",
  invalid_attempt_body: "errInvalidRequest",
  json_required: "errInvalidRequest",
  invalid_json: "errInvalidRequest",
  job_not_found: "errJobNotFound",
  item_not_found: "errItemNotFound",
  job_running: "errJobRunning",
  job_not_running: "nothingToStop",
  nothing_to_stop: "nothingToStop",
  result_unavailable: "errResultUnavailable",
  result_too_large: "errResultTooLarge",
  file_not_found: "errFileNotFound",
  archive_too_large: "errArchiveTooLarge",
  history_empty: "errHistoryEmpty",
  ticket_invalid: "errDownloadTicket",
  invalid_ticket_path: "errInvalidRequest",
  too_many_tickets: "errTooManyTickets",
  output_identity_conflict: "errOutputConflict",
  output_conflict: "errOutputConflict",
  enhancement_failed: "errEnhanceNoResult",
  no_output: "errNoOutput",
  persistence_failed: "errPersistenceFailed",
  batch_pending: "errBatchPending",
  item_busy: "errItemBusy",
  not_retryable: "errNotRetryable",
  no_source: "errNoSource",
  upload_missing: "errUploadMissing",
  llm_unavailable: "errLlmUnavailable",
  invalid_label: "errInvalidLabel",
  invalid_max_bytes: "errInvalidRequest",
  original_unavailable: "errOriginalUnavailable",
  unsupported_format: "errOriginalUnsupported",
  page_not_found: "errOriginalPageMissing",
  render_failed: "errRenderFailed",
  invalid_page_request: "errInvalidRequest",
  render_busy: "errRenderBusy",
  provider_busy: "errProviderBusy",
  invalid_provider_request: "errProviderRequest",
  provider_unavailable: "errProviderUnavailable",
  discovery_timeout: "errDiscoveryTimeout",
  invalid_settings_request: "errSettingsInvalid",
  settings_entry_missing: "errSettingsMissing",
  invalid_weight: "errInvalidWeight",
  settings_io_failed: "errSettingsIo",
  config_missing: "errConfigMissing",
  settings_read_only: "errSettingsReadOnly",
  stale_revision: "errStaleRevision",
  config_changed: "errConfigChanged",
  ambiguous_legacy_model_name: "errAmbiguousModel",
  settings_durability_unknown: "errSettingsDurability",
  config_too_large: "errConfigTooLarge",
  browser_install_in_progress: "errBrowserInstallInProgress",
  browser_install_failed: "errBrowserInstallFailed",
  unsupported_platform: "errUnsupportedPlatform",
  client_not_trusted: "errClientNotTrusted",
  clip_key_invalid: "errClipKeyInvalid",
  clip_not_found: "errClipNotFound",
  invalid_clip: "errInvalidClip",
  auth_rate_limited: "errAuthRateLimited",
  token_persistence_failed: "errTokenPersistenceFailed",
};

/** The credential a cloud-login refusal names: a token variable as it is, the Google login in words. */
const CREDENTIALS: Record<string, MessageKey> = { "Google credentials": "credGoogle" };

/** Chinese and Japanese set Latin words apart with a space, but not their own words. */
const spaced = (locale: Locale, text: string): string =>
  locale === "en" ? text : `${/^[A-Za-z0-9]/.test(text) ? " " : ""}${text}${/[A-Za-z0-9_]$/.test(text) ? " " : ""}`;

/** Refusals told apart by their exact English detail (contract v1.7, v1.9). */
const DETAIL_SHAPES: [RegExp, (match: RegExpExecArray, locale: Locale) => [MessageKey, Values?]][] = [
  [/^a connection with a key cannot become one without a key at another address/, () => ["errKeylessMove"]],
  [
    /^api_base: (.+?) models send the server's own (.+?) to any address, so here they can only use \1's own endpoint; set another address in the config file$/,
    ([, label, credential], locale) => [
      "errCloudLoginAddress",
      { label, credential: spaced(locale, CREDENTIALS[credential] ? message(locale, CREDENTIALS[credential]) : credential) },
    ],
  ],
];

const API_CODES: Record<string, MessageKey> = {
  bad_request: "errBadRequest",
  unauthorized: "needToken",
  forbidden: "errForbidden",
  not_found: "errNotFound",
  method_not_allowed: "errBadRequest",
  conflict: "errConflict",
  payload_too_large: "errRequestTooLarge",
  invalid_request: "errInvalidRequest",
  rate_limited: "errBusy",
  unavailable: "errUnavailable",
  server_error: "errInternal",
};

/** Core conversion codes (as in the bindings' envelope) and the service's own item causes. */
const ITEM_CODES: Record<string, MessageKey> = {
  no_model_configured: "errNoModel",
  unsupported: "errUnsupported",
  fetch_error: "errFetch",
  fetch_failed: "errFetch",
  conversion_error: "errConversion",
  invalid_input: "errInvalidInput",
  is_directory: "errInvalidInput",
  invalid_json: "errInvalidInput",
  config_error: "errConfig",
  io_error: "errIo",
  not_found: "errSourceMissing",
  file_not_found: "errSourceMissing",
  upload_missing: "errUploadMissing",
  internal_error: "errInternal",
  enhancement_failed: "errEnhanceNoResult",
  no_output: "errNoOutput",
  output_conflict: "errOutputConflict",
  output_identity_conflict: "errOutputConflict",
};

const HTTP_FAMILY = ["NotFound", "Denied", "Rate", "Server", "Http"] as const;
function httpKey(prefix: "errPage" | "errModel", status: string): MessageKey {
  const code = Number(status);
  const family =
    code === 404 || code === 410
      ? "NotFound"
      : code === 401 || code === 403
        ? "Denied"
        : code === 429
          ? "Rate"
          : code >= 500
            ? "Server"
            : "Http";
  return `${prefix}${family}` as MessageKey;
}

/** The fixed causes the core appends to a model's HTTP refusal. */
const MODEL_REASONS: Record<string, MessageKey> = {
  "the model is not available in this region": "errModelRegion",
  "the account's quota or billing does not allow this request": "errModelQuota",
  "the model is unavailable": "errModelUnavailable",
};

type Shape = [RegExp, (match: RegExpExecArray, kind?: string) => [MessageKey, Values?]];
const modelHttp = (match: RegExpExecArray): [MessageKey, Values] => [
  MODEL_REASONS[match[2] ?? ""] ?? httpKey("errModel", match[1] ?? ""),
  { status: match[1] ?? "" },
];

// Model installation/network failures can be retried after the prerequisite is fixed.
// Share the exact shapes with localization so retryability cannot drift from the message.
const OCR_MODEL_MISSING = /^Local OCR needs the model [\s\S]+, which is not installed: /;
const OCR_MODEL_DOWNLOAD = /^Local OCR download of [\s\S]+ failed \(/;
const BROWSER_MISSING =
  /^(?:The page needs JavaScript, and no local browser|No local browser \(Chrome or Chromium\) was found|Chromium is not installed|MARKITAI_BROWSER_EXECUTABLE is [\s\S]+not an executable file|fetch\.playwright\.executable_path is [\s\S]+not an executable file)/;
// In this server's words and in Python markitai's.
const OCR_LANGUAGE = /^(?:ocr\.lang is not |Conversion failed: OCRLanguageError: )/;

/** Local OCR that cannot run as it is set up: each names its own way out, which a retry alone is not. */
const OCR_SETUP_SHAPES: Shape[] = [
  [
    /^MARKITAI_OCR_BACKEND=vision selects macOS Vision, which needs macOS 11 or later; unset it or choose paddle$/,
    () => ["errOcrVisionSelection"],
  ],
  [/^MARKITAI_OCR_BACKEND must be vision or paddle$/, () => ["errOcrBackendSetting"]],
  [OCR_LANGUAGE, () => ["errOcrLanguage"]],
  [OCR_MODEL_MISSING, () => ["errOcrModelMissing"]],
  [OCR_MODEL_DOWNLOAD, () => ["errOcrModelDownload"]],
  [
    /^Local OCR models: [\s\S]*; run `markitai doctor --fix` to replace this damaged managed model; ordinary OCR will not overwrite it$/,
    () => ["errOcrModelCorrupt"],
  ],
  [
    /^Local OCR models: [\s\S]*(?:installation (?:directory (?:disappeared|changed or is unsafe|is a link, junction or special file|changed while opening)|file (?:disappeared|changed while it was held|is a link, junction or special file|must be private, owned by this user and have one hard link)|lock (?:disappeared|was replaced|changed while opening))|managed home must be owned by this user and not writable by others|managed installation directory must be owned by this user and private|installation paths must not contain parent components|installation path is outside its managed root|unsafe model path)$/,
    () => ["errOcrModelPath"],
  ],
  [/^Local OCR models: /, () => ["errOcrModelPreparation"]],
  [/^Local OCR (?:requires|of multi-page)|^PDF OCR is not implemented/, () => ["errOcrUnavailable"]],
];

// A reading that failed. An image the core turns down as given (damaged, or over a
// limit) opens the same way, but that is the file's failure, not one of reading its
// text, so those go on to the shapes and codes after this one.
const OCR_READING_FAILED =
  /^Local OCR: (?!image input is empty or exceeds |cannot identify image encoding$|cannot decode (?:TIFF )?image$|cannot decode image pixels$|decoded image exceeds |cannot read image orientation$|RGB image byte length |cannot prepare bounded OCR image$)/;

/** First match wins: specific non-fetch shapes (models, OCR, file limits) precede unified fetch classification. */
const ITEM_SHAPES: Shape[] = [
  [/^No model configured\b/, () => ["errNoModel"]],
  ...OCR_SETUP_SHAPES,
  [OCR_READING_FAILED, () => ["errOcrFailed"]],
  // A scanned page's failure quotes its cause, whatever the reader said.
  [
    /^PDF page media: local OCR failed on page \d+: ([\s\S]*)$/,
    ([, cause]) => picked(cause ?? "", OCR_SETUP_SHAPES) ?? ["errOcrFailed"],
  ],
  // Python markitai, verbatim. It keeps the OCRError of a scanned page, and of a single
  // image whose cause reads longer than it; a damaged image can arrive that way too. A
  // shorter cause arrives alone: the engine's own says so, and others no shape can tell
  // from another failure.
  [/^Conversion failed: --ocr requires the optional OCR backend/, () => ["errOcrUnavailable"]],
  [/^Conversion failed: \w*MemoryError\b/, () => ["errOutOfMemory"]],
  [/^Conversion failed: OCRError: OCR failed (?!for [\s\S]*: image file is truncated$)/, () => ["errOcrFailed"]],
  [/^Conversion failed: \w+: \[ONNXRuntimeError\]/, () => ["errOcrFailed"]],
  // The core may name the provider's error type after the status and ends a
  // request failure with the deployment that failed.
  [/^LLM returned HTTP (\d{3})\b(?: \([^()]*\))?(?:: (.+?))?(?: \(deployment [^()]*\))?$/, modelHttp],
  [/^LLM request timed out/, () => ["errModelTimeout"]],
  [/^LLM request failed\b/, () => ["probeUnreachable"]],
  [/^LLM enhancement did not produce/, () => ["errEnhanceNoResult"]],
  [
    /^(?:LLM (?:returned|response|output|document response|per-document|dollar budget)|Cannot read LLM response)/,
    () => ["errModelFailed"],
  ],
  [/^file exceeds upload limit/, () => ["errFileTooLarge"]],
  [/exceeds (?:the )?(\d+(?:\.\d+)? ?[KMG]iB)/, (match) => ["errTooLarge", { limit: match[1] ?? "" }]],
];

function causeMessageKey(cause: ClassifiedFailure, kind?: string): [MessageKey, Values?] {
  switch (cause.kind) {
    case "cloudflare":
      return cause.status ? ["errPageCloudflare", { status: cause.status }] : ["errPageCloudflareNoStatus"];
    case "verification":
      return ["errPageVerification"];
    case "login":
      return ["errPageLogin"];
    case "denied":
      return ["errPageDenied", { status: cause.status ?? "403" }];
    case "anti_bot":
      return cause.status ? ["errPageAntiBotHttp", { status: cause.status }] : ["errPageAntiBot"];
    case "rate_limit":
      return ["errPageRate", { status: cause.status ?? "429" }];
    case "not_found":
      return ["errPageNotFound", { status: cause.status ?? "404" }];
    case "gone":
      return ["errPageNotFound", { status: cause.status ?? "410" }];
    case "server_error":
      return ["errPageServer", { status: cause.status ?? "500" }];
    case "http_error":
      return [httpKey("errPage", cause.status ?? "400"), { status: cause.status ?? "" }];
    case "js_required":
      return ["errPageJsRequired"];
    case "browser_unavailable":
      return ["errBrowserMissing"];
    case "live_browser_missing":
      return ["errLiveBrowserMissing"];
    case "live_browser_permission":
      return ["errLiveBrowserPermission"];
    case "live_browser_rejected":
      return ["errLiveBrowserRejected"];
    case "reader_refused":
      return cause.status ? ["errPageReaderRefusedHttp", { status: cause.status }] : ["errPageReaderRefused"];
    case "timeout":
      return [kind === "url" ? "errFetchTimeout" : "errTimeout"];
    case "network":
    case "navigation_failed":
      return ["errUnreachable"];
    case "no_content":
      return ["errNoContent"];
    case "fetch_policy":
      return ["errFetchPolicy"];
    case "too_large":
      return ["errTooLarge", { limit: cause.limit ?? "50 MiB" }];
    case "cancelled":
      return ["itemStopped"];
    case "partial_text":
    case "probe_failed":
    case "extract_failed":
    case "fetch_generic":
      return ["errFetch"];
  }
}

/** Provider probe and discovery details, which the core words as fixed phrases. */
const NOTE_SHAPES: Shape[] = [
  [/^Model connection test timed out$/, () => ["errModelTimeout"]],
  // The core may add the cause, or the provider's error type or code.
  [/^Model connection request failed\b/, () => ["probeUnreachable"]],
  [/^Model connection returned HTTP (\d{3})\b(?: \([^()]*\))?(?:: (.+))?$/, modelHttp],
  [/^Model credentials or endpoint configuration are invalid or unavailable$/, () => ["probeConfig"]],
  [/^This model provider is not supported by the native runtime$/, () => ["probeUnsupported"]],
  [/^(?:Model connection test failed|Cannot create model connection client)$/, () => ["probeFailed"]],
  [
    /^(?:Model connection response |Cannot read model connection response|Model connection returned an invalid completion)/,
    () => ["probeBadResponse"],
  ],
  [/^An API endpoint is required$/, () => ["discoveryNeedsBase"]],
  [/^This provider requires an unavailable OAuth or local runtime integration$/, () => ["discoveryNoRuntime"]],
  [/^Too many model discovery requests are active$/, () => ["errProviderBusy"]],
  [/^Model discovery (?:wait )?timed out$/, () => ["errDiscoveryTimeout"]],
  [/^Model discovery (?:did not complete|failed\b)/, () => ["discoveryFailed"]],
  [/^Refresh failed; showing previously discovered models$/, () => ["discoveryStaleShown"]],
  [/^Azure lists regional base models/, () => ["discoveryAzure"]],
  [/^The provider has more models; only its bounded first page is shown$/, () => ["discoveryPaged"]],
  [/^Models reported by the authenticated official (\w+) runtime$/, (match) => ["discoveryOfficial", { name: match[1] ?? "" }]],
  [
    /^Official (\w+) runtime or (?:subscription )?authentication is unavailable$/,
    (match) => ["discoveryOfficialMissing", { name: match[1] ?? "" }],
  ],
  [/^([\s\S]+) responded$/, (match) => ["probeOk", { model: match[1] ?? "" }]],
];

const PERSISTENCE: Record<string, MessageKey> = {
  "history could not be persisted; completed artifacts remain available until shutdown": "errHistoryNotSaved",
  "output rollback failed; restart to recover the previous result": "errRollback",
  "item deletion rollback failed; restart to recover": "errRollback",
};

function picked(text: string, shapes: Shape[], kind?: string): [MessageKey, Values?] | null {
  for (const [pattern, pick] of shapes) {
    const match = pattern.exec(text);
    if (match) return pick(match, kind);
  }
  return null;
}

function shaped(locale: Locale, text: string, shapes: Shape[], kind?: string): Described | null {
  const found = picked(text, shapes, kind);
  return found && { text: message(locale, found[0], found[1]), detail: text };
}

/** Every key the tables can produce, for the dictionary tests. */
export function producibleKeys(): MessageKey[] {
  const keys = new Set<MessageKey>([
    ...Object.values(API_REASONS),
    ...Object.values(API_CODES),
    ...Object.values(ITEM_CODES),
    ...Object.values(PERSISTENCE),
    ...Object.values(MODEL_REASONS),
    ...Object.values(CREDENTIALS),
  ]);
  for (const prefix of ["errPage", "errModel"] as const) for (const family of HTTP_FAMILY) keys.add(`${prefix}${family}`);
  const probe = ["", "200"] as unknown as RegExpExecArray;
  const detail = ["", "Label", "credential"] as unknown as RegExpExecArray;
  for (const [, pick] of DETAIL_SHAPES) keys.add(pick(detail, "en")[0]);
  for (const shapes of [ITEM_SHAPES, NOTE_SHAPES]) {
    for (const [, pick] of shapes) for (const kind of ["file", "url"]) keys.add(pick(probe, kind)[0]);
  }
  for (const extra of [
    "errBrowserMissing",
    "errLiveBrowserMissing",
    "errLiveBrowserPermission",
    "errLiveBrowserRejected",
    "errPageVerification",
    "errPageLogin",
    "errPageCloudflare",
    "errPageCloudflareNoStatus",
    "errPageAntiBotHttp",
    "errPageAntiBot",
    "errPageJsRequired",
    "errPageReaderRefused",
    "errPageReaderRefusedHttp",
    "errTimeout",
    "errFetchTimeout",
    "errUnreachable",
    "errFetchPolicy",
    "errNoContent",
  ] as const) {
    keys.add(extra);
  }
  return [...keys];
}

/** An API refusal: by `reason`, then structured `detail.code`, then status `code`. */
export function apiErrorText(locale: Locale, body: unknown): Described | null {
  const value = (body ?? {}) as { detail?: unknown; reason?: unknown; code?: unknown };
  const structured =
    value.detail !== null && typeof value.detail === "object" ? String((value.detail as { code?: unknown }).code ?? "") : "";
  const original = typeof value.detail === "string" ? value.detail : structured;
  // A refusal whose reason is generic but whose wording both backends share.
  for (const [pattern, pick] of DETAIL_SHAPES) {
    const match = pattern.exec(original);
    if (match) {
      const [key, values] = pick(match, locale);
      return { text: message(locale, key, values), detail: original };
    }
  }
  const key =
    API_REASONS[typeof value.reason === "string" ? value.reason : ""] ??
    API_REASONS[structured] ??
    API_CODES[typeof value.code === "string" ? value.code : ""];
  if (key) return { text: message(locale, key), detail: original };
  return original ? { text: original, detail: "" } : null;
}

export interface ItemProblem extends Described {
  /** A stop or shutdown: not a fault of the input. */
  hint: boolean;
  /** The folded extension list of an unsupported-format message. */
  formats: string;
  /** Unified classified fetch/URL cause when recognized. */
  cause?: ClassifiedFailure | null;
}

/** A failed item's error, by code or recognizable shape. */
export function itemErrorText(
  locale: Locale,
  item: { error?: string | null; error_code?: string | null; kind?: string },
): ItemProblem {
  const text = typeof item.error === "string" ? item.error : "";
  const code = item.error_code ?? undefined;
  if (code === "cancelled" || text === "cancelled (stopped by request)") {
    return { text: message(locale, "itemStopped"), detail: text, hint: true, formats: "", cause: null };
  }
  if (code === "shutdown" || text === "cancelled (server shutdown)") {
    return { text: message(locale, "itemShutdown"), detail: text, hint: true, formats: "", cause: null };
  }
  const split = text.indexOf(" Supported extensions:");
  const head = split > 0 ? text.slice(0, split) : text;
  const formats = split > 0 ? text.slice(split + 1).replace(/^Supported extensions:\s*/, "").replace(/\.$/, "") : "";
  const unsupported = /^Unsupported file format: (.+)\.$/.exec(head);
  if (unsupported) {
    return { text: message(locale, "unsupportedFormat", { format: unsupported[1] ?? "" }), detail: text, hint: false, formats, cause: null };
  }
  const nonFetch = shaped(locale, head, ITEM_SHAPES, item.kind);
  if (nonFetch) {
    return { ...nonFetch, detail: text, hint: false, formats, cause: null };
  }
  const classified = classifyFailure(head, { code, kind: item.kind });
  if (classified) {
    const [msgKey, values] = causeMessageKey(classified, item.kind);
    return { text: message(locale, msgKey, values), detail: text, hint: false, formats, cause: classified };
  }
  if (code && ITEM_CODES[code]) {
    return { text: message(locale, ITEM_CODES[code]), detail: text, hint: false, formats, cause: null };
  }
  if (locale !== "en" && item.kind === "url" && looksLikeRawEnglish(head)) {
    return { text: message(locale, "errFetch"), detail: text, hint: false, formats, cause: null };
  }
  return { text, detail: "", hint: false, formats, cause: null };
}

export function serviceNote(locale: Locale, text: unknown): Described {
  if (typeof text !== "string" || !text) return { text: "", detail: "" };
  return shaped(locale, text, NOTE_SHAPES) ?? { text, detail: "" };
}

export function persistenceText(locale: Locale, text: string): Described {
  const key = PERSISTENCE[text];
  return key ? { text: message(locale, key), detail: text } : { text, detail: "" };
}

/** Localized cause for an on-demand URL preview capture failure (`POST …/original/capture`).
 * Avoids mapping capture `render_failed` to the PDF page-drawing error message; instead parses
 * the underlying fetch/HTTP/timeout/content-type detail when present. */
export function captureErrorText(
  locale: Locale,
  error: unknown,
  fallback: (err: unknown) => Described,
): { text: string | null; unsupported: boolean } {
  if (!error || typeof error !== "object") return { text: null, unsupported: false };
  const body = (error as { body?: unknown }).body;
  const value = (body && typeof body === "object" ? body : null) as { reason?: unknown; detail?: unknown } | null;
  const reason = typeof value?.reason === "string" ? value.reason : "";
  const rawDetail = typeof value?.detail === "string" ? value.detail.trim() : "";
  if (reason === "unsupported_format" || /^Unsupported URL content type:/i.test(rawDetail)) {
    return { text: message(locale, "errOriginalUnsupported"), unsupported: true };
  }
  if (reason === "render_failed") {
    if (!rawDetail) return { text: null, unsupported: false };
    const parsed = itemErrorText(locale, { error: rawDetail, kind: "url" });
    return { text: parsed.text || rawDetail, unsupported: false };
  }
  const described = fallback(error);
  return { text: described.text || null, unsupported: false };
}

/** The service could not read in the language this conversion asked for. */
export const isOcrLanguageFailure = (error: string | null): boolean => OCR_LANGUAGE.test(error ?? "");

/** Missing local browser (headless shell not installed or explicit path invalid); recoverable in Settings → Config. */
export const isBrowserMissing = (item: { error?: string | null; error_code?: string | null }): boolean =>
  BROWSER_MISSING.test(item.error ?? "") ||
  classifyFailure(item.error, { code: item.error_code })?.kind === "browser_unavailable";

/** The conversion was turned away by a site's login wall, CAPTCHA, Cloudflare, or anti-bot check (eligible for auto-fallback). */
export const isSiteRefusal = (item: { error?: string | null; error_code?: string | null; kind?: string }): boolean =>
  isSiteRefusalCause(classifyFailure(item.error, { code: item.error_code, kind: item.kind }));

/** Eligible for manual "Extract in built-in browser" CTA (site refusals + JS required, browser unavailable, reader refused, empty). */
export const canRelayManually = (item: { error?: string | null; error_code?: string | null; kind?: string }): boolean =>
  canRelayManuallyCause(classifyFailure(item.error, { code: item.error_code, kind: item.kind }));

/** Capability-aware recovery guidance for a failed URL item (keeps Desktop free of archaic "Save as HTML" text). */
export const itemRecoveryHint = (
  locale: Locale,
  item: { error?: string | null; error_code?: string | null; kind?: string },
  env: RecoveryEnv,
): string | null => formatRecoveryHint(locale, classifyFailure(item.error, { code: item.error_code, kind: item.kind }), env);

/** Keep unsupported formats/capabilities blocked; missing models, browsers and downloads are recoverable. */
export const isUnsupported = (item: { error?: string | null; error_code?: string | null }): boolean => {
  const error = item.error ?? "";
  if (/^Unsupported file format:/.test(error)) return true;
  return item.error_code === "unsupported" && !OCR_MODEL_MISSING.test(error) && !OCR_MODEL_DOWNLOAD.test(error) && !isBrowserMissing(item);
};
