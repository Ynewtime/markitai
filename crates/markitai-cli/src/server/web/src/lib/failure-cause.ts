// Single pure URL/fetch failure classifier powering both `i18n/errors.ts` and
// `lib/fetch-strategy.ts` (P4).
//
// Ordering invariants:
// 1. Strip repeated `Fetch failed:` / `Conversion failed:` / `Error:` prefixes case-insensitively.
// 2. Check structured `code` when unambiguous (`partial_text`, `browser_unavailable`,
//    `verification_required`, `navigation_failed`, `timeout`, `cancelled`, `empty`,
//    `too_large`, `probe_failed`, `extract_failed`).
// 3. Check remote reader service failures (`from the <name> service` / `The <name> service`
//    or remote `strategy`) BEFORE Cloudflare / HTTP rules so reader outages never blame the site.
// 4. Classify the leading clause before `; ` first so trailing fallback hints (e.g.
//    `; no local browser available`) never shadow a site refusal.
// 5. Separate `isSiteRefusal` (auto-fallback trigger) from `canRelayManually`
//    (manual built-in browser CTA).
// 6. Never leak raw English as a primary `zh` or `ja` cause label.
import type { Locale } from "../i18n/locale.ts";

export type FailureCauseKind =
  | "cloudflare"
  | "verification"
  | "login"
  | "denied"
  | "anti_bot"
  | "rate_limit"
  | "not_found"
  | "gone"
  | "server_error"
  | "http_error"
  | "js_required"
  | "browser_unavailable"
  | "live_browser_missing"
  | "live_browser_permission"
  | "live_browser_rejected"
  | "reader_refused"
  | "timeout"
  | "network"
  | "no_content"
  | "fetch_policy"
  | "too_large"
  | "cancelled"
  | "partial_text"
  | "probe_failed"
  | "extract_failed"
  | "navigation_failed"
  | "fetch_generic";

export interface ClassifiedFailure {
  kind: FailureCauseKind;
  /** HTTP status code when known (e.g. "403", "429", "502", "5xx"). */
  status: string | null;
  /** Remote reader service name when `kind === "reader_refused"`. */
  service: string | null;
  /** Size limit when `kind === "too_large"` (e.g. "50 MiB"). */
  limit: string | null;
}

export interface ClassifyContext {
  code?: string | null;
  strategy?: string | null;
  kind?: string | null;
}

const REMOTE_STRATEGIES = new Set(["defuddle", "jina", "cloudflare", "vxtwitter"]);
const REMOTE_SERVICE_RE = /\b(?:from\s+the|the)\s+(cloudflare|jina|defuddle|vxtwitter|remote(?:\s+reader)?)\s+service\b/i;

const LIVE_BROWSER_MISSING_RE = /no running local browser with remote debugging enabled was found\b/i;
const LIVE_BROWSER_PERM_RE = /local browser remote-debugging permission denied:|remote-debugging permission denied/i;
const LIVE_BROWSER_REJECTED_RE =
  /live browser connection was rejected|cannot connect to local browser debugging port\b/i;
const BROWSER_UNAVAILABLE_RE =
  /no local (?:headless )?browser|chromium is not installed|browser (?:is )?(?:unavailable|not found|not installed|missing)|failed to launch (?:local )?(?:browser|chrom)|browser launch failed|executable_path is .*not an executable|MARKITAI_BROWSER_EXECUTABLE/i;
const REQUIRES_JS_RE =
  /empty shell|requires javascript|needs javascript|enable javascript|javascript rendering|script-rendered|no text without javascript/i;
const CLOUDFLARE_RE = /cloudflare|cf-mitigated/i;
const VERIFICATION_RE =
  /served a verification page|verification page|verification challenge|html challenge page cannot be extracted|challenge page|\bcaptcha\b|human verification|bot check|anti-bot/i;
const LOGIN_RE =
  /served a login page|login page|login wall|sign[- ]?in required|login required|authentication required|\bHTTP\s+401\b|\b401\s+unauthorized\b/i;
const RATE_LIMIT_RE = /\bHTTP\s+429\b|\b429\s+too many requests\b|rate[- ]?limit|too many requests/i;
const HTTP_STATUS_RE = /\bHTTP\s+(\d{3})\b/i;
const TIMEOUT_RE = /timed out|\btimeout\b|deadline has elapsed/i;
const NETWORK_RE =
  /error sending request|dns error|failed to lookup address|connection refused|connection reset|connection closed|tcp connect error|cannot resolve url hostname|url has no hostname|network error|\btls\b|\bssl\b|certificate|unreachable|broken pipe|\beof\b/i;
const NO_CONTENT_RE = /no extractable content|returned no content|returned empty content/i;
const FETCH_POLICY_RE = /remote fetching is disabled by policy/i;
const AUTOMATED_BLOCK_RE = /open the page in your browser and save it|refuses automated|blocked automated/i;
const TOO_LARGE_RE = /exceeds (?:the )?(\d+(?:\.\d+)? ?[KMG]iB)/i;
const BUILTIN_NAV_RE = /built-in browser could not load/i;
const BUILTIN_PROBE_RE = /built-in browser could not inspect/i;
const BUILTIN_EXTRACT_RE = /built-in browser could not extract/i;
const BUILTIN_CANCEL_RE = /built-in browser capture cancelled/i;

export function stripFailurePrefixes(raw: string): string {
  let cleaned = raw.replace(/\s+/g, " ").trim();
  const prefixRe = /^(?:(?:fetch|conversion)\s+failed|error):\s*/i;
  while (prefixRe.test(cleaned)) {
    cleaned = cleaned.replace(prefixRe, "").trim();
  }
  return cleaned;
}

function classifyByCode(code: string | null | undefined, cleaned: string): ClassifiedFailure | null {
  if (!code) return null;
  const c = code.trim().toLowerCase();
  const limit = TOO_LARGE_RE.exec(cleaned)?.[1] ?? null;
  switch (c) {
    case "partial_text":
      return { kind: "partial_text", status: null, service: null, limit: null };
    case "browser_unavailable":
      return { kind: "browser_unavailable", status: null, service: null, limit: null };
    case "verification_required":
      return { kind: "verification", status: null, service: null, limit: null };
    case "navigation_failed":
      return { kind: "navigation_failed", status: null, service: null, limit: null };
    case "timeout":
      return { kind: "timeout", status: null, service: null, limit: null };
    case "cancelled":
      return { kind: "cancelled", status: null, service: null, limit: null };
    case "empty":
      return { kind: "no_content", status: null, service: null, limit: null };
    case "too_large":
      return { kind: "too_large", status: null, service: null, limit: limit ?? "50 MiB" };
    case "probe_failed":
      return { kind: "probe_failed", status: null, service: null, limit: null };
    case "extract_failed":
      return { kind: "extract_failed", status: null, service: null, limit: null };
    default:
      return null;
  }
}

function classifyClause(clause: string, ctx?: ClassifyContext): ClassifiedFailure | null {
  if (!clause) return null;

  const httpMatch = HTTP_STATUS_RE.exec(clause);
  const statusCode = httpMatch ? httpMatch[1]! : null;
  const statusNum = statusCode ? Number(statusCode) : null;

  // 1. Remote reader service failures checked BEFORE site Cloudflare / HTTP rules.
  const serviceMatch = REMOTE_SERVICE_RE.exec(clause);
  if (serviceMatch) {
    const svc = serviceMatch[1]!.toLowerCase();
    const st = statusCode ?? /\b([45]\d{2})\b/.exec(clause)?.[1] ?? null;
    return { kind: "reader_refused", status: st, service: svc, limit: null };
  }
  const strategy = ctx?.strategy?.trim().toLowerCase() ?? "";
  if (strategy && REMOTE_STRATEGIES.has(strategy)) {
    if (TIMEOUT_RE.test(clause)) return { kind: "timeout", status: null, service: strategy, limit: null };
    if (NETWORK_RE.test(clause)) return { kind: "network", status: null, service: strategy, limit: null };
    if (NO_CONTENT_RE.test(clause)) return { kind: "no_content", status: null, service: strategy, limit: null };
    if (statusCode || RATE_LIMIT_RE.test(clause) || /\bservice\b/i.test(clause)) {
      return { kind: "reader_refused", status: statusCode ?? (RATE_LIMIT_RE.test(clause) ? "429" : null), service: strategy, limit: null };
    }
  }

  // 2. Built-in browser canonical messages (legacy rows without `code`).
  if (BUILTIN_CANCEL_RE.test(clause)) return { kind: "cancelled", status: null, service: null, limit: null };
  if (BUILTIN_NAV_RE.test(clause)) return { kind: "navigation_failed", status: null, service: null, limit: null };
  if (BUILTIN_PROBE_RE.test(clause)) return { kind: "probe_failed", status: null, service: null, limit: null };
  if (BUILTIN_EXTRACT_RE.test(clause)) return { kind: "extract_failed", status: null, service: null, limit: null };

  // 3. Local / live browser setup errors (checked before generic JS/HTTP).
  if (LIVE_BROWSER_MISSING_RE.test(clause)) return { kind: "live_browser_missing", status: null, service: null, limit: null };
  if (LIVE_BROWSER_PERM_RE.test(clause)) return { kind: "live_browser_permission", status: null, service: null, limit: null };
  if (LIVE_BROWSER_REJECTED_RE.test(clause)) return { kind: "live_browser_rejected", status: null, service: null, limit: null };
  if (BROWSER_UNAVAILABLE_RE.test(clause)) return { kind: "browser_unavailable", status: null, service: null, limit: null };

  // 4. JS rendering requirement.
  if (REQUIRES_JS_RE.test(clause)) return { kind: "js_required", status: null, service: null, limit: null };

  // 5. Site refusals: Cloudflare, verification, login, anti-bot, HTTP 403.
  if (CLOUDFLARE_RE.test(clause)) {
    const cfStatus = statusCode ?? /\b(403|429|503|52[0-9])\b/.exec(clause)?.[1] ?? null;
    return { kind: "cloudflare", status: cfStatus, service: null, limit: null };
  }
  if (VERIFICATION_RE.test(clause)) {
    return { kind: "verification", status: statusCode, service: null, limit: null };
  }
  if (LOGIN_RE.test(clause)) {
    const has401 = statusNum === 401 || /\b401\b/.test(clause);
    return { kind: "login", status: has401 ? "401" : statusCode, service: null, limit: null };
  }
  if (AUTOMATED_BLOCK_RE.test(clause) && (statusNum === 403 || statusNum === null)) {
    return { kind: "anti_bot", status: statusCode, service: null, limit: null };
  }
  if (statusNum === 403 || /\b403\s+forbidden\b/i.test(clause)) {
    return { kind: "denied", status: "403", service: null, limit: null };
  }

  // 6. Rate limits and other HTTP status codes.
  if (RATE_LIMIT_RE.test(clause)) return { kind: "rate_limit", status: statusCode ?? "429", service: null, limit: null };
  if (statusNum === 404 || /\b404\s+(?:not found|error page)\b/i.test(clause)) {
    return { kind: "not_found", status: "404", service: null, limit: null };
  }
  if (statusNum === 410 || /\b410\s+(?:gone|error page)\b/i.test(clause)) {
    return { kind: "gone", status: "410", service: null, limit: null };
  }
  if (statusNum !== null && statusNum >= 500 && statusNum < 600) {
    return { kind: "server_error", status: statusCode, service: null, limit: null };
  }
  if (/\bHTTP\s+5xx\b/i.test(clause)) return { kind: "server_error", status: "5xx", service: null, limit: null };
  if (statusNum !== null && statusNum >= 400 && statusNum < 500) {
    return { kind: "http_error", status: statusCode, service: null, limit: null };
  }

  // 7. Policy, timeout, network, empty content, size limit.
  if (FETCH_POLICY_RE.test(clause)) return { kind: "fetch_policy", status: null, service: null, limit: null };
  if (TIMEOUT_RE.test(clause)) return { kind: "timeout", status: null, service: null, limit: null };
  if (NETWORK_RE.test(clause)) return { kind: "network", status: null, service: null, limit: null };
  if (NO_CONTENT_RE.test(clause)) return { kind: "no_content", status: null, service: null, limit: null };
  const sizeMatch = TOO_LARGE_RE.exec(clause);
  if (sizeMatch) return { kind: "too_large", status: null, service: null, limit: sizeMatch[1] ?? null };
  if (AUTOMATED_BLOCK_RE.test(clause)) return { kind: "anti_bot", status: statusCode, service: null, limit: null };

  return null;
}

/** Classify a fetch/attempt failure from its raw text and optional structured code/strategy. */
export function classifyFailure(raw: string | null | undefined, ctx?: ClassifyContext): ClassifiedFailure | null {
  const cleaned = typeof raw === "string" ? stripFailurePrefixes(raw) : "";
  const byCode = classifyByCode(ctx?.code, cleaned);
  if (byCode) return byCode;

  if (cleaned) {
    // Classify the leading clause before `; ` first so trailing fallback notes never shadow site refusals.
    const semi = cleaned.indexOf("; ");
    if (semi > 0) {
      const lead = cleaned.slice(0, semi).trim();
      const leadHit = classifyClause(lead, ctx);
      if (leadHit) {
        // Preserve anti-bot qualifier if the HTTP 403 lead is paired with an explicit anti-bot clause.
        if (leadHit.kind === "denied" && AUTOMATED_BLOCK_RE.test(cleaned) && !CLOUDFLARE_RE.test(cleaned)) {
          return { kind: "anti_bot", status: leadHit.status, service: null, limit: null };
        }
        return leadHit;
      }
    }
    const fullHit = classifyClause(cleaned, ctx);
    if (fullHit) return fullHit;
  }

  const code = ctx?.code?.trim().toLowerCase();
  if (code === "fetch_error" || code === "fetch_failed") {
    return { kind: "fetch_generic", status: null, service: null, limit: null };
  }
  return null;
}

const SITE_REFUSAL_KINDS: ReadonlySet<FailureCauseKind> = new Set([
  "cloudflare",
  "verification",
  "login",
  "denied",
  "anti_bot",
]);

const MANUAL_RELAY_KINDS: ReadonlySet<FailureCauseKind> = new Set([
  "cloudflare",
  "verification",
  "login",
  "denied",
  "anti_bot",
  "js_required",
  "browser_unavailable",
  "reader_refused",
  "no_content",
]);

/** Site-sourced refusal (Cloudflare, verification, login, HTTP 403, anti-bot): eligible for automatic built-in browser fallback. */
export function isSiteRefusalCause(cause: ClassifiedFailure | null): boolean {
  return cause !== null && SITE_REFUSAL_KINDS.has(cause.kind);
}

/** Eligible for manual "Extract in built-in browser" CTA (site refusals + JS required, browser unavailable, reader refused, empty content). */
export function canRelayManuallyCause(cause: ClassifiedFailure | null): boolean {
  return cause !== null && MANUAL_RELAY_KINDS.has(cause.kind);
}

/** Whether a string looks like untranslated English text that must not appear as primary `zh`/`ja` copy. */
export function looksLikeRawEnglish(text: string): boolean {
  return /[A-Za-z]{4,}/.test(text) && !/[\u3040-\u30ff\u3400-\u9fff]/.test(text);
}

interface ShortCopy {
  cloudflare: (status: string | null) => string;
  verification: string;
  login: (status: string | null) => string;
  denied: string;
  antiBot: string;
  rateLimit: string;
  notFound: string;
  gone: string;
  serverError: (status: string | null) => string;
  httpError: (status: string | null) => string;
  jsRequired: string;
  browserUnavailable: string;
  liveBrowserMissing: string;
  liveBrowserPermission: string;
  liveBrowserRejected: string;
  readerRefused: (service: string | null, status: string | null) => string;
  timeout: string;
  network: string;
  noContent: string;
  fetchPolicy: string;
  tooLarge: (limit: string | null) => string;
  cancelled: string;
  partialText: string;
  probeFailed: string;
  extractFailed: string;
  navigationFailed: string;
  fetchGeneric: string;
}

const SHORT_COPY: Record<Locale, ShortCopy> = {
  en: {
    cloudflare: (s) => (s ? `Cloudflare blocked (${s})` : "Cloudflare blocked"),
    verification: "Verification challenge",
    login: (s) => (s === "401" ? "Login required (401)" : "Login required"),
    denied: "HTTP 403 Forbidden",
    antiBot: "Blocked automated access",
    rateLimit: "HTTP 429 Rate limited",
    notFound: "HTTP 404",
    gone: "HTTP 410 Gone",
    serverError: (s) => `HTTP ${s ?? "5xx"} Server error`,
    httpError: (s) => `HTTP ${s ?? "error"}`,
    jsRequired: "Requires JS",
    browserUnavailable: "Browser unavailable",
    liveBrowserMissing: "No live browser detected",
    liveBrowserPermission: "Browser permission denied",
    liveBrowserRejected: "Browser connection rejected",
    readerRefused: (svc, s) => {
      const name = svc ? svc[0]!.toUpperCase() + svc.slice(1) : "Remote reader";
      return s ? `${name} error (${s})` : `${name} unavailable`;
    },
    timeout: "Timed out",
    network: "Connection failed",
    noContent: "No extractable content",
    fetchPolicy: "Remote fetch disabled",
    tooLarge: (limit) => (limit ? `Over ${limit} limit` : "Page too large"),
    cancelled: "Cancelled",
    partialText: "Partial text only",
    probeFailed: "Page inspect failed",
    extractFailed: "Page extract failed",
    navigationFailed: "Page load failed",
    fetchGeneric: "Fetch failed",
  },
  zh: {
    cloudflare: (s) => (s ? `Cloudflare 拦截 (${s})` : "Cloudflare 拦截"),
    verification: "人机验证拦截",
    login: (s) => (s === "401" ? "需要登录 (401)" : "需要登录"),
    denied: "HTTP 403 拒绝访问",
    antiBot: "网站拦截自动访问",
    rateLimit: "HTTP 429 请求限流",
    notFound: "HTTP 404",
    gone: "HTTP 410 页面已移除",
    serverError: (s) => `HTTP ${s ?? "5xx"} 服务端错误`,
    httpError: (s) => `HTTP ${s ?? "错误"}`,
    jsRequired: "需要 JS 渲染",
    browserUnavailable: "浏览器不可用",
    liveBrowserMissing: "未检测到运行中的浏览器",
    liveBrowserPermission: "浏览器调试权限被拒",
    liveBrowserRejected: "浏览器连接被拒",
    readerRefused: (svc, s) => {
      const name = svc ? svc[0]!.toUpperCase() + svc.slice(1) : "远端服务";
      return s ? `${name} 服务失败 (${s})` : `${name} 服务不可用`;
    },
    timeout: "请求超时",
    network: "网络连接失败",
    noContent: "无可提取内容",
    fetchPolicy: "已关闭远端抓取",
    tooLarge: (limit) => (limit ? `超过 ${limit} 上限` : "页面过大"),
    cancelled: "已取消",
    partialText: "仅保留静态文本",
    probeFailed: "页面检测失败",
    extractFailed: "页面提取失败",
    navigationFailed: "页面加载失败",
    fetchGeneric: "抓取失败",
  },
  ja: {
    cloudflare: (s) => (s ? `Cloudflare ブロック (${s})` : "Cloudflare ブロック"),
    verification: "認証チャレンジでブロック",
    login: (s) => (s === "401" ? "ログイン必要 (401)" : "ログイン必要"),
    denied: "HTTP 403 アクセス拒否",
    antiBot: "自動アクセスがブロック",
    rateLimit: "HTTP 429 レート制限",
    notFound: "HTTP 404",
    gone: "HTTP 410 削除済み",
    serverError: (s) => `HTTP ${s ?? "5xx"} サーバーエラー`,
    httpError: (s) => `HTTP ${s ?? "エラー"}`,
    jsRequired: "JS レンダリング必要",
    browserUnavailable: "ブラウザー利用不可",
    liveBrowserMissing: "実行中のブラウザーなし",
    liveBrowserPermission: "ブラウザー権限拒否",
    liveBrowserRejected: "ブラウザー接続拒否",
    readerRefused: (svc, s) => {
      const name = svc ? svc[0]!.toUpperCase() + svc.slice(1) : "リモートサービス";
      return s ? `${name} エラー (${s})` : `${name} 利用不可`;
    },
    timeout: "タイムアウト",
    network: "接続失敗",
    noContent: "抽出可能な内容なし",
    fetchPolicy: "リモート取得オフ",
    tooLarge: (limit) => (limit ? `${limit} 上限超過` : "ページサイズ超過"),
    cancelled: "キャンセル済み",
    partialText: "静的テキストのみ",
    probeFailed: "ページ確認失敗",
    extractFailed: "ページ抽出失敗",
    navigationFailed: "ページ読み込み失敗",
    fetchGeneric: "取得失敗",
  },
};

/** Short localized diagnostic label for strategy step timelines and batch failure group titles. */
export function formatCauseShort(locale: Locale, cause: ClassifiedFailure): string {
  const copy = SHORT_COPY[locale] ?? SHORT_COPY.en;
  switch (cause.kind) {
    case "cloudflare":
      return copy.cloudflare(cause.status);
    case "verification":
      return copy.verification;
    case "login":
      return copy.login(cause.status);
    case "denied":
      return copy.denied;
    case "anti_bot":
      return copy.antiBot;
    case "rate_limit":
      return copy.rateLimit;
    case "not_found":
      return copy.notFound;
    case "gone":
      return copy.gone;
    case "server_error":
      return copy.serverError(cause.status);
    case "http_error":
      return copy.httpError(cause.status);
    case "js_required":
      return copy.jsRequired;
    case "browser_unavailable":
      return copy.browserUnavailable;
    case "live_browser_missing":
      return copy.liveBrowserMissing;
    case "live_browser_permission":
      return copy.liveBrowserPermission;
    case "live_browser_rejected":
      return copy.liveBrowserRejected;
    case "reader_refused":
      return copy.readerRefused(cause.service, cause.status);
    case "timeout":
      return copy.timeout;
    case "network":
      return copy.network;
    case "no_content":
      return copy.noContent;
    case "fetch_policy":
      return copy.fetchPolicy;
    case "too_large":
      return copy.tooLarge(cause.limit);
    case "cancelled":
      return copy.cancelled;
    case "partial_text":
      return copy.partialText;
    case "probe_failed":
      return copy.probeFailed;
    case "extract_failed":
      return copy.extractFailed;
    case "navigation_failed":
      return copy.navigationFailed;
    case "fetch_generic":
      return copy.fetchGeneric;
  }
}

export interface RecoveryEnv {
  desktopRelay: boolean;
  clipInbox: boolean;
  browserSettings?: boolean;
}

interface RecoveryCopy {
  desktopExtract: string;
  desktopLogin: string;
  clipBookmarklet: string;
  webSaveHtml: string;
  webLoginHtml: string;
}

const RECOVERY_COPY: Record<Locale, RecoveryCopy> = {
  en: {
    desktopExtract: "Extract this page in the built-in browser.",
    desktopLogin: "Extract in the built-in browser or import cookies from your browser.",
    clipBookmarklet: "Open the page in your browser and send it with the Markitai bookmarklet.",
    webSaveHtml: "Save the page as HTML in your browser and convert the local file.",
    webLoginHtml: "Save the page as HTML in your browser, or connect a logged-in browser in Config.",
  },
  zh: {
    desktopExtract: "可在内置浏览器中打开并提取此页面。",
    desktopLogin: "可在内置浏览器中提取，或导入本机浏览器 Cookie 后重试。",
    clipBookmarklet: "在浏览器中打开此网页，点击 Markitai 书签剪藏即可发送。",
    webSaveHtml: "请在浏览器中将网页保存为 HTML 后转换本地文件。",
    webLoginHtml: "请在浏览器中将网页保存为 HTML 后转换，或在配置中复用本机已登录浏览器。",
  },
  ja: {
    desktopExtract: "内蔵ブラウザーで開いてこのページを抽出できます。",
    desktopLogin: "内蔵ブラウザーで抽出するか、ブラウザーの Cookie をインポートしてください。",
    clipBookmarklet: "ブラウザーでこのページを開き、Markitai ブックマークレットで送信してください。",
    webSaveHtml: "ブラウザーでページを HTML として保存し、ローカルファイルを変換してください。",
    webLoginHtml: "ブラウザーで HTML として保存するか、設定でローカルブラウザーを接続してください。",
  },
};

/** Capability-aware recovery guidance kept strictly separate from the factual cause sentence.
 * Desktop never shows archaic "Save as HTML" advice; Web shows bookmarklet or HTML save. */
export function formatRecoveryHint(locale: Locale, cause: ClassifiedFailure | null, env: RecoveryEnv): string | null {
  if (!cause) return null;
  const copy = RECOVERY_COPY[locale] ?? RECOVERY_COPY.en;
  if (cause.kind === "login") {
    if (env.desktopRelay) return copy.desktopLogin;
    if (env.clipInbox) return copy.clipBookmarklet;
    return copy.webLoginHtml;
  }
  if (cause.kind === "cloudflare" || cause.kind === "verification" || cause.kind === "denied" || cause.kind === "anti_bot") {
    if (env.desktopRelay) return copy.desktopExtract;
    if (env.clipInbox) return copy.clipBookmarklet;
    return copy.webSaveHtml;
  }
  if (cause.kind === "js_required" || cause.kind === "reader_refused" || cause.kind === "no_content") {
    if (env.desktopRelay) return copy.desktopExtract;
    if (env.clipInbox) return copy.clipBookmarklet;
    return null;
  }
  return null;
}
