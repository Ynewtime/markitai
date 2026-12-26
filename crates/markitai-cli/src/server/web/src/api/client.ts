// Every request to the service goes through here: same origin only, redirects
// refused, Bearer token when one is held, and connectivity reported as window
// events (`markitai:offline`, `markitai:online`, `markitai:unauthorized`).
import { settingsSections, type Section } from "../lib/route.ts";
import { EventStream } from "./events.ts";
import { bearer, serviceURL, tokenRevision } from "./token.ts";
import type {
  ConvertDefaults,
  ConvertDefaultsView,
  BatchDeleteResult,
  BrowserSettingsStatus,
  Capabilities,
  ClipPayload,
  ConfigDocument,
  CreateJobResponse,
  DiscoveryResult,
  FetchAttemptReportRequest,
  RegeneratedToken,
  HistoryEntry,
  ItemPayload,
  ItemResult,
  JobOptions,
  JobSnapshot,
  NewDeployment,
  OriginalDescriptor,
  PageText,
  PdfOutline,
  ProbeResult,
  ProviderCard,
  ProviderCredentials,
  SettingsView,
  ShotBlocks,
  UpdateCheckResponse,
  UpdateStatus,
  UserModelsView,
  UserToken,
} from "./types.ts";

/** A refused request. `reason` (or a settings conflict's `detail.code`) is the
 * stable cause the interface localizes; `detail` keeps the service's wording. */
export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;
  readonly reason: string | null;
  readonly code: string | null;
  readonly detail: string;
  readonly currentRevision: string | null;
  readonly retryAfter: number | null;
  constructor(status: number, body: unknown, retryAfter: number | null = null) {
    const value = (body ?? {}) as { detail?: unknown; reason?: unknown; code?: unknown };
    const structured =
      value.detail !== null && typeof value.detail === "object"
        ? (value.detail as { code?: unknown; current_revision?: unknown })
        : null;
    const detail =
      typeof value.detail === "string"
        ? value.detail
        : typeof structured?.code === "string"
          ? structured.code.replaceAll("_", " ")
          : "";
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    this.reason =
      typeof value.reason === "string" ? value.reason : typeof structured?.code === "string" ? structured.code : null;
    this.code = typeof value.code === "string" ? value.code : null;
    this.detail = detail;
    this.currentRevision = typeof structured?.current_revision === "string" ? structured.current_revision : null;
    this.retryAfter = retryAfter;
  }
}

function parseRetryAfter(raw: string | null | undefined): number | null {
  if (!raw) return null;
  const seconds = Number(raw.trim());
  return Number.isFinite(seconds) && seconds > 0 ? Math.ceil(seconds) : null;
}

/** The service could not be reached (stopped server, dropped network, refused redirect). */
export class NetworkError extends Error {
  constructor() {
    super("network");
    this.name = "NetworkError";
  }
}

/** The service took the whole upload but gave no answer in time (a proxy that holds
 * the request, a stalled server). `seconds` is how long the page waited. */
export class NoAnswerError extends Error {
  readonly seconds: number;
  constructor(seconds: number) {
    super("no-answer");
    this.name = "NoAnswerError";
    this.seconds = seconds;
  }
}

export const isAbort = (error: unknown): boolean =>
  error instanceof DOMException ? error.name === "AbortError" : (error as { name?: string })?.name === "AbortError";

function signal(name: string, detail?: unknown): void {
  if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent(name, { detail }));
}

interface RequestOptions {
  method?: string;
  body?: unknown;
  signal?: AbortSignal;
}

async function send(path: string, options: RequestOptions = {}): Promise<Response> {
  const url = serviceURL(path);
  const headers = new Headers(bearer());
  let body: BodyInit | undefined;
  if (options.body instanceof FormData) body = options.body;
  else if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(options.body);
  }
  let response: Response;
  try {
    response = await fetch(url, {
      method: options.method ?? "GET",
      body,
      headers,
      signal: options.signal,
      credentials: "same-origin",
      redirect: "error",
      cache: "no-store",
    });
  } catch (error) {
    if (isAbort(error)) throw error;
    signal("markitai:offline");
    throw new NetworkError();
  }
  signal("markitai:online");
  if (!response.ok) {
    let value: unknown = null;
    try {
      value = await response.json();
    } catch {
      value = null;
    }
    const retryAfter = parseRetryAfter(response.headers.get("retry-after"));
    const error = new ApiError(response.status, value, retryAfter);
    if (response.status === 401) signal("markitai:unauthorized");
    else if (response.status === 429 && error.reason === "auth_rate_limited") {
      signal("markitai:rate-limited", { retryAfter });
    }
    throw error;
  }
  return response;
}

async function json<T>(path: string, options?: RequestOptions): Promise<T> {
  const response = await send(path, options);
  if (response.status === 204) return null as T;
  return (await response.json()) as T;
}

/** A text body read up to `limit` bytes; larger files fail instead of filling memory. */
export async function fetchText(path: string, limit: number, abort?: AbortSignal): Promise<string> {
  const response = await send(path, { signal: abort });
  const declared = Number(response.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > limit) {
    await response.body?.cancel();
    throw new RangeError("too-large");
  }
  if (!response.body) return "";
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let total = 0;
  let text = "";
  try {
    for (;;) {
      const part = await reader.read();
      if (part.done) break;
      total += part.value.byteLength;
      if (total > limit) {
        await reader.cancel();
        throw new RangeError("too-large");
      }
      text += decoder.decode(part.value, { stream: true });
    }
    return text + decoder.decode();
  } finally {
    reader.releaseLock();
  }
}

/** A download as a Blob, sent with the header token (no token in any URL). */
export async function fetchBlob(path: string): Promise<{ blob: Blob; name: string | null }> {
  const response = await send(path);
  const disposition = response.headers.get("content-disposition") ?? "";
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(disposition)?.[1];
  let name = /filename="?([^";]+)"?/i.exec(disposition)?.[1] ?? null;
  if (encoded !== undefined) {
    try {
      name = decodeURIComponent(encoded);
    } catch {
      name = encoded;
    }
  }
  return { blob: await response.blob(), name };
}

export interface UploadHooks {
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
  /** The browser has sent the whole body; the service still has to answer. */
  onSent?: () => void;
  /** How long (ms) to wait for that answer before failing with `NoAnswerError`. */
  answerTimeout?: number;
  Request?: { new (): XMLHttpRequest };
}

/** The multipart job submission. fetch cannot report upload progress, so this
 * uses XMLHttpRequest with the same token, offline and error rules. XHR follows
 * redirects silently; an answer from another URL is rejected. */
export function upload<T>(path: string, body: FormData, hooks: UploadHooks = {}): Promise<T> {
  const url = serviceURL(path);
  const Request = hooks.Request ?? globalThis.XMLHttpRequest;
  return new Promise((resolve, reject) => {
    const aborted = () => new DOMException("The upload was aborted.", "AbortError");
    if (hooks.signal?.aborted) {
      reject(aborted());
      return;
    }
    const request = new Request();
    const cancel = () => request.abort();
    let silent: ReturnType<typeof setTimeout> | null = null;
    let timedOut = false;
    const settle = (finish: () => void) => {
      hooks.signal?.removeEventListener("abort", cancel);
      if (silent !== null) clearTimeout(silent);
      finish();
    };
    request.open("POST", url.href);
    for (const [name, value] of Object.entries(bearer())) request.setRequestHeader(name, value);
    request.upload.onprogress = (event) => hooks.onProgress?.(event.loaded, event.lengthComputable ? event.total : 0);
    request.upload.onload = (event) => {
      if (event?.lengthComputable) hooks.onProgress?.(event.total, event.total);
      hooks.onSent?.();
      const wait = hooks.answerTimeout;
      if (wait !== undefined && silent === null)
        silent = setTimeout(() => {
          timedOut = true;
          request.abort();
        }, wait);
    };
    request.onabort = () => settle(() => reject(timedOut ? new NoAnswerError(Math.round((hooks.answerTimeout ?? 0) / 1000)) : aborted()));
    request.onerror = () => {
      signal("markitai:offline");
      settle(() => reject(new NetworkError()));
    };
    request.onload = () => {
      if (request.responseURL && request.responseURL !== url.href) {
        settle(() => reject(new NetworkError()));
        return;
      }
      signal("markitai:online");
      let value: unknown = null;
      try {
        value = request.responseText ? JSON.parse(request.responseText) : null;
      } catch {
        value = null;
      }
      if (request.status >= 200 && request.status < 300) {
        settle(() => resolve(value as T));
        return;
      }
      const retryAfter =
        typeof request.getResponseHeader === "function" ? parseRetryAfter(request.getResponseHeader("retry-after")) : null;
      const error = new ApiError(request.status, value, retryAfter);
      if (request.status === 401) signal("markitai:unauthorized");
      else if (request.status === 429 && error.reason === "auth_rate_limited") {
        signal("markitai:rate-limited", { retryAfter });
      }
      settle(() => reject(error));
    };
    hooks.signal?.addEventListener("abort", cancel, { once: true });
    request.send(body);
  });
}

/** Redraw at most once per interval, keep the latest values, never drop completion. */
export function throttle(
  update: (loaded: number, total: number) => void,
  interval = 100,
  now: () => number = () => Date.now(),
): ((loaded: number, total: number) => void) & { cancel(): void } {
  let last = -Infinity;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let latest: [number, number] = [0, 0];
  const flush = () => {
    timer = null;
    last = now();
    update(latest[0], latest[1]);
  };
  const report = (loaded: number, total: number) => {
    latest = [loaded, total];
    const finished = total > 0 && loaded >= total;
    if (finished || now() - last >= interval) {
      if (timer !== null) clearTimeout(timer);
      flush();
      return;
    }
    timer ??= setTimeout(flush, Math.max(0, interval - (now() - last)));
  };
  return Object.assign(report, {
    cancel() {
      if (timer !== null) clearTimeout(timer);
      timer = null;
    },
  });
}

const enc = encodeURIComponent;
export const encodePath = (relpath: string): string => relpath.split("/").map(enc).join("/");
export const filePath = (job: string, relpath: string): string => `/api/jobs/${enc(job)}/files/${encodePath(relpath)}`;
export const eventsPath = (job: string): string => `/api/jobs/${enc(job)}/events`;

/** Whether the service serves an item's own images on their own route (v1.6). */
let itemAssets = false;
export function setItemAssets(supported: boolean): void {
  itemAssets = supported;
}
/** Where an image of an item's result is read: its asset route, else the job's file route. */
export const imagePath = (job: string, item: string, relpath: string): string =>
  itemAssets ? `/api/jobs/${enc(job)}/items/${enc(item)}/assets/${encodePath(relpath)}` : filePath(job, relpath);

/** Whether the service issues download tickets, so large files stream instead of being read as a Blob. */
let tickets = false;
export function setTicketDownloads(supported: boolean): void {
  tickets = supported;
}
export const ticketDownloads = (): boolean => tickets;

/** A single-use URL, valid for one minute, for a download the browser opens
 * itself: the ticket stands in for the token, which never enters a URL. */
export async function downloadTicket(path: string): Promise<string> {
  const { url } = await json<{ url: string }>("/api/download-tickets", { method: "POST", body: { path } });
  const parsed = serviceURL(url);
  if (parsed.pathname !== path || [...parsed.searchParams.keys()].join() !== "ticket") throw new Error("Unexpected ticket URL");
  return parsed.pathname + parsed.search;
}

// A startup read belongs to one endpoint and is consumed exactly once.
// A retry or a refresh always asks the server again.
const initial = new Map<string, Promise<unknown>>();
let primedRevision = -1;
let primedGeneration = 0;

/** Drop any unconsumed startup prefetches (e.g. after navigation or settings writes). */
export function clearPrimed(): void {
  primedGeneration++;
  initial.clear();
}

function prime<T>(path: string): Promise<T> {
  const request = (initial.get(path) as Promise<T> | undefined) ?? json<T>(path);
  initial.set(path, request);
  // A rejection may predate the connectivity and authorization listeners.
  // Let the mounted view retry it with those listeners in place.
  void request.catch(() => {
    if (initial.get(path) === request) initial.delete(path);
  });
  return request;
}

function firstRead<T>(path: string): Promise<T> {
  if (primedRevision !== tokenRevision) initial.clear();
  const request = initial.get(path);
  initial.delete(path);
  return request === undefined ? json<T>(path) : (request as Promise<T>);
}

const CAPS = "/api/capabilities";
const HISTORY = "/api/history?include=items";
const DEFAULTS = "/api/convert-defaults";
export const fetchCapabilities = () => firstRead<Capabilities>(CAPS);
export const fetchConvertDefaults = () => firstRead<ConvertDefaultsView>(DEFAULTS);

/** Start independent reads alongside the locale and route modules. Only an
 * authorized settings view may request its own configuration or models. */
export function primeBoot(section: Section | null = null): Promise<unknown> | undefined {
  if (primedRevision !== tokenRevision) initial.clear();
  primedRevision = tokenRevision;
  const session = tokenRevision;
  const generation = primedGeneration;
  const caps = prime<Capabilities>(CAPS);
  prime<HistoryEntry[]>(HISTORY);
  prime<ConvertDefaultsView>(DEFAULTS);
  if (section === "config" || section === "models") {
    return caps.then(
      (value) => {
        if (session !== tokenRevision || generation !== primedGeneration || !settingsSections(value).includes(section)) return;
        const role = value.access?.role ?? "admin";
        return prime(section === "config" ? CONFIG_PATH[role] : MODELS_BASE[role]);
      },
      () => undefined,
    );
  }
  return section === "appearance" ? undefined : caps;
}

/** null when the service no longer knows the job. */
export async function fetchSnapshot(job: string): Promise<JobSnapshot | null> {
  try {
    return await json<JobSnapshot>(`/api/jobs/${enc(job)}`);
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
}

/** Normalize a job label to at most 120 Unicode code points (matching server validation),
 * replacing control characters with spaces and trimming whitespace without splitting surrogate pairs. */
export function normalizeJobLabel(label: string | null): string | null {
  if (label === null) return null;
  const cleaned = label.replace(/[\u0000-\u001f\u007f]+/g, " ").trim();
  if (!cleaned) return null;
  const chars = Array.from(cleaned);
  return (chars.length > 120 ? chars.slice(0, 120).join("") : cleaned) || null;
}

/** `label` names the submission (a folder or URL list); sent only to backends that keep it. */
export function createJob(files: File[], urls: string[], options: JobOptions, hooks: UploadHooks = {}, label: string | null = null) {
  const body = new FormData();
  for (const file of files) body.append("files", file, file.name);
  body.append("urls", JSON.stringify(urls));
  body.append("options", JSON.stringify(options));
  // Backends refuse a label over 120 Unicode scalar values or with control characters.
  const name = normalizeJobLabel(label);
  if (name) body.append("label", name);
  return upload<CreateJobResponse>("/api/jobs", body, hooks);
}

export const stopJob = (job: string) => json<{ job_id: string; stopping: number }>(`/api/jobs/${enc(job)}/cancel`, { method: "POST" });

/** Set or clear a submission's display label (`PATCH /api/jobs/{id}`). */
export function renameJob(job: string, label: string | null) {
  const cleaned = normalizeJobLabel(label);
  return json<JobSnapshot>(`/api/jobs/${enc(job)}`, { method: "PATCH", body: { label: cleaned } });
}

export function retryItem(
  job: string,
  item: string,
  options?: JobOptions,
  operation: "retry" | "enhance" = "retry",
  capturedHtml?: string,
) {
  const body: Record<string, unknown> = { operation };
  if (options !== undefined) body.options = options;
  if (capturedHtml !== undefined) body.captured_html = capturedHtml;
  return json<CreateJobResponse>(`/api/jobs/${enc(job)}/items/${enc(item)}/retry`, { method: "POST", body });
}

export const recordFetchAttempt = (job: string, item: string, body: FetchAttemptReportRequest) =>
  json<ItemPayload>(`/api/jobs/${enc(job)}/items/${enc(item)}/attempts`, { method: "POST", body });

export const deleteItem = (job: string, item: string) =>
  json<null>(`/api/jobs/${enc(job)}/items/${enc(item)}`, { method: "DELETE" });

/** With `maxBytes`, a backend that supports excerpts sends only the start (`truncated`). */
export const fetchResult = (job: string, item: string, maxBytes?: number) =>
  json<ItemResult>(`/api/jobs/${enc(job)}/items/${enc(item)}/result${maxBytes === undefined ? "" : `?max_bytes=${maxBytes}`}`);

/** `items`: ask for every entry's item list in the same answer. */
export const fetchHistory = (items = false) => {
  if (items) return firstRead<HistoryEntry[]>(HISTORY);
  initial.delete(HISTORY);
  return json<HistoryEntry[]>("/api/history");
};

const itemPath = (job: string, item: string) => `/api/jobs/${enc(job)}/items/${enc(item)}`;
export const fetchOriginal = (job: string, item: string) => json<OriginalDescriptor>(`${itemPath(job, item)}/original`);
export const captureOriginal = (job: string, item: string) =>
  json<OriginalDescriptor>(`${itemPath(job, item)}/original/capture`, { method: "POST" });
/** v1.19: the item's document JSON (`GET …/document`), the file `markitai -f json` writes. */
export const documentPath = (job: string, item: string) => `${itemPath(job, item)}/document`;
export const originalFilePath = (job: string, item: string) => `${itemPath(job, item)}/original/file`;
/** v1.14: the page's block boxes on its screenshots, at the descriptor's `blocks` path. */
export const fetchShotBlocks = (path: string) => json<ShotBlocks>(path);
/** v1.11: one item's files and its original, as a ZIP. */
export const itemArchivePath = (job: string, item: string) => `${itemPath(job, item)}/archive`;
export const originalPagePath = (job: string, item: string, page: number, width: number) =>
  `${itemPath(job, item)}/original/pages/${page}?width=${width}`;
export const fetchPageText = (job: string, item: string, page: number, abort?: AbortSignal) =>
  json<PageText>(`${itemPath(job, item)}/original/pages/${page}/text`, { signal: abort });
/** v1.17: a PDF's own outline (bookmarks). */
export const fetchOriginalOutline = (job: string, item: string) => json<PdfOutline>(`${itemPath(job, item)}/original/outline`);

/** false when it was already gone. */
export async function deleteHistoryJob(job: string): Promise<boolean> {
  try {
    await json<null>(`/api/history/${enc(job)}`, { method: "DELETE" });
    return true;
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return false;
    throw error;
  }
}

/** v1.13: several conversions in one request; each entry succeeds or fails on its own. */
export const batchDelete = (jobs: string[], items: { job_id: string; item_id: string }[]) =>
  json<BatchDeleteResult>("/api/history/delete", { method: "POST", body: { jobs, items } });

export const fetchUserTokens = () => json<{ tokens: UserToken[] }>("/api/access-tokens").then((value) => value.tokens ?? []);
export const createUserToken = (label: string) => json<UserToken>("/api/access-tokens", { method: "POST", body: { label } });
export const revokeUserToken = (id: string) => json<null>(`/api/access-tokens/${enc(id)}`, { method: "DELETE" });
/** The admin's config file (`/api/settings/config`), or v1.16 a user token's own models document (`/api/me/config`). */
export type ConfigScope = "admin" | "user";
const CONFIG_PATH: Record<ConfigScope, string> = { admin: "/api/settings/config", user: "/api/me/config" };
/** `defaults: null` (a user only): follow the server's defaults again. */
export const saveConvertDefaults = (revision: string, defaults: ConvertDefaults | null) => {
  clearPrimed();
  return json<ConvertDefaultsView>("/api/convert-defaults", { method: "PUT", body: { expected_revision: revision, defaults } });
};

export const fetchConfigDocument = (scope: ConfigScope = "admin") => firstRead<ConfigDocument>(CONFIG_PATH[scope]);
export const saveConfigDocument = (revision: string, text: string, scope: ConfigScope = "admin") => {
  clearPrimed();
  return json<ConfigDocument>(CONFIG_PATH[scope], { method: "PUT", body: { expected_revision: revision, text } });
};

/** Whose models a Models page manages: the admin's (`/api/settings/llm`) or, v1.15, a user token's own
 * (`/api/me/models`, the same routes under another prefix; no config file to open). */
export type ModelsScope = "admin" | "user";
export const MODELS_BASE: Record<ModelsScope, string> = { admin: "/api/settings/llm", user: "/api/me/models" };

export function modelsApi(scope: ModelsScope) {
  const base = MODELS_BASE[scope];
  return {
    scope,
    fetchSettings: () => firstRead<SettingsView | UserModelsView>(base),
    fetchProviders: (refresh = false) =>
      json<{ providers: ProviderCard[] }>(`${base}/providers?refresh=${refresh}`).then((value) => value.providers ?? []),
    fetchCredentials: (id: string) => json<ProviderCredentials>(`${base}/providers/${enc(id)}/credentials`),
    discoverModels: (body: Record<string, unknown>) => json<DiscoveryResult>(`${base}/model-discovery`, { method: "POST", body }),
    probeModel: (body: Record<string, unknown>) => json<ProbeResult>(`${base}/test`, { method: "POST", body }),
    /** Round 18: `remove` (saved ids, as this revision names them) goes in the same change; only when the view says `batch_remove`. */
    addDeployments: (revision: string, deployments: NewDeployment[], remove: string[] = []) => {
      clearPrimed();
      return json<SettingsView | UserModelsView>(`${base}/deployments/batch`, {
        method: "POST",
        body: { expected_revision: revision, ...(deployments.length ? { deployments } : {}), ...(remove.length ? { remove } : {}) },
      });
    },
    updateDeployment: (id: string, body: Record<string, unknown>) => {
      clearPrimed();
      return json<SettingsView | UserModelsView>(`${base}/deployments/${enc(id)}`, { method: "PATCH", body });
    },
    deleteDeployment: (id: string, revision: string) => {
      clearPrimed();
      return json<SettingsView | UserModelsView>(`${base}/deployments/${enc(id)}?expected_revision=${enc(revision)}`, { method: "DELETE" });
    },
    updateProvider: (id: string, body: Record<string, unknown>) => {
      clearPrimed();
      return json<SettingsView | UserModelsView>(`${base}/providers/${enc(id)}`, { method: "PATCH", body });
    },
    deleteProvider: (id: string, revision: string) => {
      clearPrimed();
      return json<SettingsView | UserModelsView>(`${base}/providers/${enc(id)}?expected_revision=${enc(revision)}`, { method: "DELETE" });
    },
    /** v1.16, user only: this user's weight for a shared model (null = the admin's again). */
    updateShared: (id: string, revision: string, weight: number | null) => {
      clearPrimed();
      return json<UserModelsView>(`${MODELS_BASE.user}/shared/${enc(id)}`, { method: "PATCH", body: { expected_revision: revision, weight } });
    },
  };
}
export type ModelsApi = ReturnType<typeof modelsApi>;
export const fetchBrowserSettings = () => json<BrowserSettingsStatus>("/api/settings/browser");
export const installManagedBrowser = () => json<BrowserSettingsStatus>("/api/settings/browser/install", { method: "POST" });
export const openAppManagementSettings = () => json<null>("/api/settings/browser/open-app-management", { method: "POST" });
export const openFullDiskAccessSettings = () => json<null>("/api/settings/browser/open-full-disk-access", { method: "POST" });
export const fetchClipKey = () => json<{ key: string }>("/api/clips/key");
export const claimClip = (clipId: string) => json<ClipPayload>(`/api/clips/${enc(clipId)}/claim`, { method: "POST" });
export const openClipStream = () => new EventStream("/api/clips/events");
export const regenerateToken = () => json<RegeneratedToken>("/api/access-token/regenerate", { method: "POST", body: {} });

/** v1.24: the update of a loopback server (admin only). */
export const fetchUpdate = () => json<UpdateStatus>("/api/update");
/** Only the release the server found; another answers 409 `version_changed`. */
export const startUpdate = (version: string) => json<UpdateStatus>("/api/update", { method: "POST", body: { version } });
export const cancelUpdate = () => json<UpdateStatus>("/api/update", { method: "DELETE" });
export const checkUpdate = (signal?: AbortSignal) => json<UpdateCheckResponse>("/api/update/check", { method: "POST", signal });

/** Only a revision conflict keeps a settings draft for review; other 409s are plain errors. */
export const isRevisionConflict = (error: unknown): boolean =>
  error instanceof ApiError &&
  error.status === 409 &&
  (error.reason === null || error.reason === "stale_revision" || error.reason === "config_changed");
