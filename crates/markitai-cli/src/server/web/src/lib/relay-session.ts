// Persistent built-in browser session routing and macOS Chrome profile cookie import bridge.
//
// Privacy boundary:
// - Cookie values NEVER enter JavaScript or Markitai's HTTP server; the native macOS
//   shell decrypts selected cookies directly into Markitai's isolated persistent
//   WKWebsiteDataStore and returns only domain names and counts.
// - Only non-private, non-redacted http(s) URLs whose host matches a user-enabled
//   session domain are routed through the built-in browser session.

import { isDesktopRelayAvailable, postDesktopMessage, sanitizeCaptureUrl } from "./page-capture.ts";

export const RELAY_DOMAINS_KEY = "markitai.relay.domains";
export const OPEN_WEB_PAGE_MODE_KEY = "markitai.open_web_page_mode";
export const RELAY_AUTO_FALLBACK_KEY = "markitai.relay.auto_fallback";

export type OpenWebPageMode = "in_app" | "system";

const MULTIPART_SECOND_LEVEL = new Set(["co", "com", "org", "net", "gov", "edu", "ac", "ne", "or", "go"]);
const MULTITENANT_PUBLIC_SUFFIXES = new Set([
  "github.io",
  "gitlab.io",
  "pages.dev",
  "workers.dev",
  "vercel.app",
  "netlify.app",
  "web.app",
  "firebaseapp.com",
  "herokuapp.com",
  "fly.dev",
  "onrender.com",
  "appspot.com",
  "cloudfront.net",
  "azurewebsites.net",
  "blogspot.com",
  "wordpress.com",
  "tumblr.com",
  "substack.com",
  "notion.site",
  "myshopify.com",
  "githubusercontent.com",
]);

export interface ChromeProfileInfo {
  id: string;
  browserId: string;
  browserName: string;
  profileDir: string;
  profileName: string;
  account: string;
}

export interface ChromeSiteEntry {
  domain: string;
  cookieCount: number;
  hosts: string[];
}

export interface ChromeProfilesResult {
  ok: boolean;
  profiles: ChromeProfileInfo[];
  permissionBlocked: string[];
  errorCode?: string;
}

export const DEFAULT_MAX_IMPORT_DOMAINS = 64;

export interface ChromeSitesResult {
  ok: boolean;
  profileId: string;
  sites: ChromeSiteEntry[];
  /** Native import domain limit reported by the shell (defaults to 64). */
  maxDomains: number;
  errorCode?: string;
}

export interface CookieImportResult {
  ok: boolean;
  importedCount: number;
  skippedCount: number;
  domains: string[];
  maxDomains?: number;
  errorCode?: string;
}

export interface RelayCookieDomain {
  domain: string;
  cookieCount: number;
}

export interface RelayCookiesResult {
  ok: boolean;
  domains: RelayCookieDomain[];
}

export interface SilentCaptureResult {
  ok: boolean;
  url: string;
  title?: string;
  html?: string;
  reason?: string;
}

export type SilentCaptureAction = "retry_html" | "open_verify" | "cancelled" | "capture_failed" | "fallback";

/** Decide how to act on a completed silent built-in browser capture (P7).
 * - Cancelling (or turning off auto-fallback while an auto capture is in flight) ALWAYS returns
 *   `"cancelled"` so it NEVER falls through to a server retry or verify pane.
 * - Non-verification capture errors return `"capture_failed"` so callers can record the failed
 *   `builtin_browser` attempt and surface honest feedback. */
export function decideSilentCaptureAction(
  res: SilentCaptureResult,
  opts: { isAuto: boolean; autoFallbackEnabled: boolean },
): SilentCaptureAction {
  if (res.reason === "cancelled") return "cancelled";
  if (opts.isAuto && !opts.autoFallbackEnabled) return "cancelled";
  if (res.ok && res.html) return "retry_html";
  if (!res.ok && res.reason === "verification_required") return "open_verify";
  if (!res.ok && res.reason && res.reason !== "unavailable") return "capture_failed";
  return "fallback";
}

/** Normalize a hostname or URL to its registrable base domain (mirrors native `mw_cookie_base_domain`). */
export function extractBaseDomain(hostOrUrl: string): string | null {
  const trimmed = hostOrUrl.trim();
  if (!trimmed) return null;
  let host = trimmed;
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      host = new URL(trimmed).hostname;
    } catch {
      return null;
    }
  }
  host = host.toLowerCase().replace(/^\.+/, "").replace(/\.+$/, "");
  if (!host || host.includes("/") || host.includes(" ") || host.includes(":")) return null;
  const parts = host.split(".").filter(Boolean);
  if (parts.length <= 2) return host;
  if (parts.every((part) => /^\d+$/.test(part))) return host;
  const last = parts[parts.length - 1] ?? "";
  const second = parts[parts.length - 2] ?? "";
  const twoLabel = `${second}.${last}`;
  if (parts.length >= 3 && ((last.length === 2 && MULTIPART_SECOND_LEVEL.has(second)) || MULTITENANT_PUBLIC_SUFFIXES.has(twoLabel))) {
    return `${parts[parts.length - 3]}.${twoLabel}`;
  }
  return twoLabel;
}

/** Whether `host` equals `domain` or is a subdomain of `domain`. */
export function hostMatchesDomain(host: string, domain: string): boolean {
  const h = host.toLowerCase().replace(/^\.+/, "").replace(/\.+$/, "");
  const d = domain.toLowerCase().replace(/^\.+/, "").replace(/\.+$/, "");
  if (!h || !d) return false;
  return h === d || h.endsWith(`.${d}`);
}

function isLocalOrPrivateHost(host: string): boolean {
  const h = host.toLowerCase();
  if (h === "localhost" || h === "::1" || h.endsWith(".local") || h.endsWith(".internal") || h.endsWith(".lan") || !h.includes(".")) {
    return true;
  }
  if (/^127\.|^10\.|^192\.168\.|^169\.254\.|^172\.(?:1[6-9]|2\d|3[01])\./.test(h)) return true;
  return false;
}

/** Whether `rawUrl` should reuse the desktop built-in browser's persistent session. */
export function matchesRelayDomain(rawUrl: string, domains: readonly string[]): boolean {
  if (!domains.length || !rawUrl || rawUrl.includes("REDACTED")) return false;
  const clean = sanitizeCaptureUrl(rawUrl);
  if (!clean) return false;
  try {
    const parsed = new URL(clean);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    if (isLocalOrPrivateHost(parsed.hostname)) return false;
    return domains.some((domain) => hostMatchesDomain(parsed.hostname, domain));
  } catch {
    return false;
  }
}

/** Whether a URL conversion item should route through the desktop built-in browser
 * (either because its domain already has a saved session or because direct fetching hit a site refusal).
 * Returns false whenever automatic built-in browser fallback is disabled. */
export function shouldUseBrowserRetry(
  item: { kind: string; name: string; options?: { strategy?: string | null } | null },
  relayDomains: readonly string[],
  siteRefusal: boolean,
  autoFallback = true,
): boolean {
  if (!autoFallback) return false;
  if (item.kind !== "url" || !item.name || item.name.includes("REDACTED")) return false;
  if (item.options?.strategy === "static") return false;
  const clean = sanitizeCaptureUrl(item.name);
  if (!clean) return false;
  try {
    const parsed = new URL(clean);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    if (isLocalOrPrivateHost(parsed.hostname)) return false;
  } catch {
    return false;
  }
  return siteRefusal || matchesRelayDomain(item.name, relayDomains);
}

export function normalizeDomainList(raw: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const entry of raw) {
    const base = extractBaseDomain(entry);
    if (base && !isLocalOrPrivateHost(base) && !seen.has(base)) {
      seen.add(base);
      out.push(base);
    }
  }
  out.sort();
  return out;
}

export function readRelayDomains(): string[] {
  try {
    const raw = localStorage.getItem(RELAY_DOMAINS_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return normalizeDomainList(parsed.filter((item): item is string => typeof item === "string"));
  } catch {
    return [];
  }
}

export function writeRelayDomains(domains: readonly string[]): string[] {
  const next = normalizeDomainList(domains);
  try {
    if (next.length) localStorage.setItem(RELAY_DOMAINS_KEY, JSON.stringify(next));
    else localStorage.removeItem(RELAY_DOMAINS_KEY);
  } catch {
    /* Storage blocked: memory state still reflects the current session. */
  }
  if (isDesktopRelayAvailable()) {
    postDesktopMessage("SetDesktopPref", ["relayDomains", next]);
  }
  return next;
}

export function readOpenWebPageMode(): OpenWebPageMode {
  try {
    const raw = localStorage.getItem(OPEN_WEB_PAGE_MODE_KEY);
    if (raw === "system" || raw === "in_app") return raw;
  } catch {
    /* ignore */
  }
  return "in_app";
}

export function writeOpenWebPageMode(mode: OpenWebPageMode): OpenWebPageMode {
  const clean: OpenWebPageMode = mode === "system" ? "system" : "in_app";
  try {
    localStorage.setItem(OPEN_WEB_PAGE_MODE_KEY, clean);
  } catch {
    /* ignore */
  }
  if (isDesktopRelayAvailable()) {
    postDesktopMessage("SetDesktopPref", ["openWebPageMode", clean]);
  }
  return clean;
}

export function readRelayAutoFallback(): boolean {
  try {
    const raw = localStorage.getItem(RELAY_AUTO_FALLBACK_KEY);
    if (raw === "false" || raw === "0") return false;
    if (raw === "true" || raw === "1") return true;
  } catch {
    /* ignore */
  }
  return true;
}

export function writeRelayAutoFallback(enabled: boolean): boolean {
  const clean = enabled !== false;
  try {
    localStorage.setItem(RELAY_AUTO_FALLBACK_KEY, clean ? "true" : "false");
  } catch {
    /* ignore */
  }
  if (isDesktopRelayAvailable()) {
    postDesktopMessage("SetDesktopPref", ["relayAutoFallback", clean]);
  }
  return clean;
}

export interface DesktopPrefsResult {
  ok: boolean;
  relayDomains: string[];
  openWebPageMode: OpenWebPageMode;
  relayAutoFallback: boolean;
}

/** Load durable desktop preferences persisted in native NSUserDefaults (survives localhost port changes). */
export async function loadDesktopPrefs(): Promise<DesktopPrefsResult> {
  if (!isDesktopRelayAvailable()) {
    return {
      ok: false,
      relayDomains: readRelayDomains(),
      openWebPageMode: readOpenWebPageMode(),
      relayAutoFallback: readRelayAutoFallback(),
    };
  }
  const id = nextRequestId("prefs");
  const raw = await invokeNativeEvent<{
    ok?: unknown;
    relayDomains?: unknown;
    openWebPageMode?: unknown;
    relayAutoFallback?: unknown;
  }>(
    "markitai:desktop-prefs-result",
    "GetDesktopPrefs",
    [],
    id,
    5_000,
    { ok: false },
  );
  if (raw.ok !== true) {
    return {
      ok: false,
      relayDomains: readRelayDomains(),
      openWebPageMode: readOpenWebPageMode(),
      relayAutoFallback: readRelayAutoFallback(),
    };
  }
  const nativeDomains = Array.isArray(raw.relayDomains)
    ? normalizeDomainList(raw.relayDomains.filter((d): d is string => typeof d === "string"))
    : [];
  const merged = normalizeDomainList([...nativeDomains, ...readRelayDomains()]);
  try {
    if (merged.length) localStorage.setItem(RELAY_DOMAINS_KEY, JSON.stringify(merged));
    else localStorage.removeItem(RELAY_DOMAINS_KEY);
  } catch {
    /* ignore */
  }
  const mode: OpenWebPageMode =
    raw.openWebPageMode === "system" || raw.openWebPageMode === "in_app"
      ? raw.openWebPageMode
      : readOpenWebPageMode();
  try {
    localStorage.setItem(OPEN_WEB_PAGE_MODE_KEY, mode);
  } catch {
    /* ignore */
  }
  const autoFallback =
    typeof raw.relayAutoFallback === "boolean" ? raw.relayAutoFallback : readRelayAutoFallback();
  try {
    localStorage.setItem(RELAY_AUTO_FALLBACK_KEY, autoFallback ? "true" : "false");
  } catch {
    /* ignore */
  }
  return { ok: true, relayDomains: merged, openWebPageMode: mode, relayAutoFallback: autoFallback };
}

export function addRelayDomains(toAdd: readonly string[]): string[] {
  return writeRelayDomains([...readRelayDomains(), ...toAdd]);
}

export function removeRelayDomain(domain: string): string[] {
  const target = extractBaseDomain(domain);
  if (!target) return readRelayDomains();
  return writeRelayDomains(readRelayDomains().filter((entry) => entry !== target));
}

let reqSeq = 0;
function nextRequestId(prefix: string): string {
  reqSeq += 1;
  return `${prefix}-${Date.now().toString(36)}-${reqSeq}`;
}

function invokeNativeEvent<T>(
  eventName: string,
  method: string,
  args: unknown[],
  requestId: string,
  timeoutMs: number,
  fallback: T,
): Promise<T> {
  if (!isDesktopRelayAvailable() || typeof window === "undefined") {
    return Promise.resolve(fallback);
  }
  return new Promise<T>((resolve) => {
    let settled = false;
    const finish = (value: T) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      window.removeEventListener(eventName, onEvent);
      resolve(value);
    };
    const onEvent = (event: Event) => {
      const detail = (event as CustomEvent<Record<string, unknown> | null>).detail;
      if (!detail || detail.requestId !== requestId) return;
      finish(detail as unknown as T);
    };
    const timer = window.setTimeout(() => finish(fallback), timeoutMs);
    window.addEventListener(eventName, onEvent);
    if (!postDesktopMessage(method, [requestId, ...args])) {
      finish(fallback);
    }
  });
}

export async function listChromeProfiles(): Promise<ChromeProfilesResult> {
  const id = nextRequestId("prof");
  const raw = await invokeNativeEvent<Partial<ChromeProfilesResult>>(
    "markitai:cookie-import-result",
    "ListChromeProfiles",
    [],
    id,
    10_000,
    { ok: false, profiles: [], permissionBlocked: [], errorCode: "timeout" },
  );
  return {
    ok: raw.ok === true,
    profiles: Array.isArray(raw.profiles) ? raw.profiles : [],
    permissionBlocked: Array.isArray(raw.permissionBlocked) ? raw.permissionBlocked : [],
    errorCode: typeof raw.errorCode === "string" ? raw.errorCode : undefined,
  };
}

export async function listChromeProfileSites(profileId: string): Promise<ChromeSitesResult> {
  const id = nextRequestId("sites");
  const raw = await invokeNativeEvent<Partial<ChromeSitesResult>>(
    "markitai:cookie-import-result",
    "ListChromeProfileSites",
    [profileId],
    id,
    15_000,
    { ok: false, profileId, sites: [], maxDomains: DEFAULT_MAX_IMPORT_DOMAINS, errorCode: "timeout" },
  );
  const maxDomains =
    typeof raw.maxDomains === "number" && Number.isInteger(raw.maxDomains) && raw.maxDomains > 0
      ? raw.maxDomains
      : DEFAULT_MAX_IMPORT_DOMAINS;
  return {
    ok: raw.ok === true,
    profileId: typeof raw.profileId === "string" ? raw.profileId : profileId,
    sites: Array.isArray(raw.sites) ? raw.sites : [],
    maxDomains,
    errorCode: typeof raw.errorCode === "string" ? raw.errorCode : undefined,
  };
}

export async function importChromeCookies(profileId: string, domains: readonly string[]): Promise<CookieImportResult> {
  const clean = normalizeDomainList(domains);
  const id = nextRequestId("imp");
  // Allow up to 60s so the user has time to approve the macOS Keychain dialog.
  const raw = await invokeNativeEvent<Partial<CookieImportResult>>(
    "markitai:cookie-import-result",
    "ImportChromeCookies",
    [profileId, clean],
    id,
    60_000,
    { ok: false, importedCount: 0, skippedCount: 0, domains: [], errorCode: "timeout" },
  );
  return {
    ok: raw.ok === true,
    importedCount: typeof raw.importedCount === "number" ? raw.importedCount : 0,
    skippedCount: typeof raw.skippedCount === "number" ? raw.skippedCount : 0,
    domains: Array.isArray(raw.domains) ? raw.domains.filter((d): d is string => typeof d === "string") : [],
    maxDomains:
      typeof raw.maxDomains === "number" && Number.isInteger(raw.maxDomains) && raw.maxDomains > 0
        ? raw.maxDomains
        : undefined,
    errorCode: typeof raw.errorCode === "string" ? raw.errorCode : undefined,
  };
}

export async function listRelaySessionCookies(): Promise<RelayCookiesResult> {
  const id = nextRequestId("rc");
  const raw = await invokeNativeEvent<Partial<RelayCookiesResult>>(
    "markitai:cookie-import-result",
    "ListRelayCookies",
    [],
    id,
    8_000,
    { ok: false, domains: [] },
  );
  return {
    ok: raw.ok === true,
    domains: Array.isArray(raw.domains) ? raw.domains : [],
  };
}

export async function clearRelaySessionCookies(domain: string): Promise<boolean> {
  const id = nextRequestId("clr");
  const raw = await invokeNativeEvent<{ ok?: boolean }>(
    "markitai:cookie-import-result",
    "ClearRelayCookies",
    [domain],
    id,
    8_000,
    { ok: false },
  );
  return raw.ok === true;
}

export async function silentRelayCapture(rawUrl: string, signal?: AbortSignal): Promise<SilentCaptureResult> {
  const clean = sanitizeCaptureUrl(rawUrl);
  if (!clean) return { ok: false, url: rawUrl, reason: "invalid_url" };
  if (signal?.aborted) return { ok: false, url: clean, reason: "cancelled" };
  if (!isDesktopRelayAvailable() || typeof window === "undefined") {
    return { ok: false, url: clean, reason: "unavailable" };
  }
  const id = nextRequestId("cap");
  const raw = await new Promise<Partial<SilentCaptureResult>>((resolve) => {
    let settled = false;
    const finish = (value: Partial<SilentCaptureResult>, cancelNative: boolean) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      window.removeEventListener("markitai:silent-capture-result", onEvent);
      signal?.removeEventListener("abort", onAbort);
      if (cancelNative) postDesktopMessage("CancelSilentRelayCapture", [id]);
      resolve(value);
    };
    const onEvent = (event: Event) => {
      const detail = (event as CustomEvent<Record<string, unknown> | null>).detail;
      if (!detail || detail.requestId !== id) return;
      finish(detail as Partial<SilentCaptureResult>, false);
    };
    const onAbort = () => finish({ ok: false, url: clean, reason: "cancelled" }, true);
    const timer = window.setTimeout(() => finish({ ok: false, url: clean, reason: "timeout" }, true), 24_000);
    window.addEventListener("markitai:silent-capture-result", onEvent);
    signal?.addEventListener("abort", onAbort, { once: true });
    if (!postDesktopMessage("SilentRelayCapture", [id, clean])) {
      finish({ ok: false, url: clean, reason: "unavailable" }, false);
    }
  });
  return {
    ok: raw.ok === true && typeof raw.html === "string" && raw.html.trim().length > 0,
    url: typeof raw.url === "string" ? raw.url : clean,
    title: typeof raw.title === "string" ? raw.title : "",
    html: typeof raw.html === "string" ? raw.html : undefined,
    reason: typeof raw.reason === "string" ? raw.reason : undefined,
  };
}
