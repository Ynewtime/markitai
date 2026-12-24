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

const MULTIPART_SECOND_LEVEL = new Set(["co", "com", "org", "net", "gov", "edu", "ac", "ne", "or", "go"]);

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

export interface ChromeSitesResult {
  ok: boolean;
  profileId: string;
  sites: ChromeSiteEntry[];
  errorCode?: string;
}

export interface CookieImportResult {
  ok: boolean;
  importedCount: number;
  skippedCount: number;
  domains: string[];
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
  if (parts.length >= 3 && last.length === 2 && MULTIPART_SECOND_LEVEL.has(second)) {
    return `${parts[parts.length - 3]}.${second}.${last}`;
  }
  return `${second}.${last}`;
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
 * (either because its domain already has a saved session or because direct fetching hit a site refusal). */
export function shouldUseBrowserRetry(
  item: { kind: string; name: string; options?: { strategy?: string | null } | null },
  relayDomains: readonly string[],
  siteRefusal: boolean,
): boolean {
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
  return next;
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
    { ok: false, profileId, sites: [], errorCode: "timeout" },
  );
  return {
    ok: raw.ok === true,
    profileId: typeof raw.profileId === "string" ? raw.profileId : profileId,
    sites: Array.isArray(raw.sites) ? raw.sites : [],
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
