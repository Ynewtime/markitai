// URL fetch strategy, fallback-chain timeline, and localized attempt reason formatting.
import type { Dict } from "../i18n/index.ts";
import type { Locale } from "../i18n/locale.ts";
import type { FetchAttempt, SessionItem } from "./session.ts";

export interface ResolvedAttempt {
  strategy: string;
  outcome: "ok" | "failed";
  reason: string | null;
}

export interface ResolvedStrategy {
  /** Final winning strategy on success, or final attempted strategy on failure. */
  finalStrategy: string;
  /** Ordered list of attempted strategies (length >= 1). */
  chain: string[];
  /** Ordered per-step attempts with outcome and optional failure reason (length >= 1). */
  attempts: ResolvedAttempt[];
  /** True when more than one strategy step was attempted. */
  hadFallback: boolean;
  /** True when the item failed with no winning strategy. */
  failed: boolean;
  /** True when resolved from Markdown frontmatter on a backend that omits API strategy fields. */
  fromFrontmatter: boolean;
}

export interface StrategyTooltipStep {
  strategy: string;
  outcome: "ok" | "failed";
  reason: string | null;
}

export interface StrategyTooltipSummary {
  heading: string;
  steps: StrategyTooltipStep[];
  srText: string;
}

interface ReasonCopy {
  requiresJs: string;
  browserUnavailable: string;
  cloudflareBlocked: (status: string | null) => string;
  verificationChallenge: string;
  loginRequired: (with401: boolean) => string;
  http403: string;
  http429: string;
  http404: string;
  http410: string;
  http5xx: (code: string) => string;
  timedOut: string;
  connectionFailed: string;
  noContent: string;
  blockedAutomated: string;
}

const REASON_COPY: Record<Locale, ReasonCopy> = {
  en: {
    requiresJs: "Requires JS",
    browserUnavailable: "Browser unavailable",
    cloudflareBlocked: (status) => (status ? `Cloudflare blocked (${status})` : "Cloudflare blocked"),
    verificationChallenge: "Verification challenge",
    loginRequired: (with401) => (with401 ? "Login required (401)" : "Login required"),
    http403: "HTTP 403 Forbidden",
    http429: "HTTP 429 Rate limited",
    http404: "HTTP 404",
    http410: "HTTP 410 Gone",
    http5xx: (code) => `HTTP ${code} Server error`,
    timedOut: "Timed out",
    connectionFailed: "Connection failed",
    noContent: "No extractable content",
    blockedAutomated: "Blocked automated access",
  },
  zh: {
    requiresJs: "需要 JS 渲染",
    browserUnavailable: "浏览器不可用",
    cloudflareBlocked: (status) => (status ? `Cloudflare 拦截 (${status})` : "Cloudflare 拦截"),
    verificationChallenge: "人机验证拦截",
    loginRequired: (with401) => (with401 ? "需要登录 (401)" : "需要登录"),
    http403: "HTTP 403 拒绝访问",
    http429: "HTTP 429 请求限流",
    http404: "HTTP 404",
    http410: "HTTP 410 页面已移除",
    http5xx: (code) => `HTTP ${code} 服务端错误`,
    timedOut: "请求超时",
    connectionFailed: "网络连接失败",
    noContent: "无可提取内容",
    blockedAutomated: "网站拦截自动访问",
  },
  ja: {
    requiresJs: "JS レンダリング必要",
    browserUnavailable: "ブラウザー利用不可",
    cloudflareBlocked: (status) => (status ? `Cloudflare ブロック (${status})` : "Cloudflare ブロック"),
    verificationChallenge: "認証チャレンジでブロック",
    loginRequired: (with401) => (with401 ? "ログイン必要 (401)" : "ログイン必要"),
    http403: "HTTP 403 アクセス拒否",
    http429: "HTTP 429 レート制限",
    http404: "HTTP 404",
    http410: "HTTP 410 削除済み",
    http5xx: (code) => `HTTP ${code} サーバーエラー`,
    timedOut: "タイムアウト",
    connectionFailed: "接続失敗",
    noContent: "抽出可能な内容なし",
    blockedAutomated: "自動アクセスがブロック",
  },
};

const MAX_FALLBACK_REASON_LEN = 80;

const BROWSER_UNAVAILABLE_RE =
  /no local (?:headless )?browser|chromium is not installed|browser (?:is )?(?:unavailable|not found|not installed|missing)|failed to launch (?:local )?(?:browser|chrom)|browser launch failed|executable_path is .*not an executable|MARKITAI_BROWSER_EXECUTABLE|no running local browser|live browser connection was rejected|remote-debugging permission denied/i;
const REQUIRES_JS_RE =
  /empty shell|requires javascript|needs javascript|enable javascript|javascript rendering|script-rendered/i;
const CLOUDFLARE_RE = /cloudflare|cf-mitigated/i;
const VERIFICATION_RE = /verification page|challenge page|\bcaptcha\b|human verification|bot check|anti-bot/i;
const LOGIN_RE = /login page|login wall|sign[- ]?in required|login required|authentication required|\bHTTP\s+401\b|\b401\s+unauthorized\b/i;
const RATE_LIMIT_RE = /\bHTTP\s+429\b|\b429\s+too many requests\b|rate[- ]?limit|too many requests/i;
const HTTP_STATUS_RE = /\bHTTP\s+(\d{3})\b/i;
const TIMEOUT_RE = /timed out|\btimeout\b|deadline has elapsed/i;
const NETWORK_RE =
  /error sending request|dns error|failed to lookup address|connection refused|connection reset|connection closed|tcp connect error|cannot resolve url hostname|url has no hostname|network error|tls|ssl|certificate|unreachable|broken pipe|\beof\b/i;
const NO_CONTENT_RE = /no extractable content|returned no content|returned empty content/i;
const AUTOMATED_BLOCK_RE = /open the page in your browser and save it|block automated/i;

/** Format a backend attempt failure reason into a crisp, scannable localized diagnostic label. */
export function formatAttemptReason(locale: Locale, reason: string | null | undefined): string | null {
  if (typeof reason !== "string") return null;
  const cleaned = reason
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^(?:fetch|conversion)\s+failed:\s*/i, "")
    .trim();
  if (!cleaned) return null;

  const copy = REASON_COPY[locale] ?? REASON_COPY.en;

  if (BROWSER_UNAVAILABLE_RE.test(cleaned)) return copy.browserUnavailable;
  if (REQUIRES_JS_RE.test(cleaned)) return copy.requiresJs;

  const httpMatch = HTTP_STATUS_RE.exec(cleaned);
  const statusCode = httpMatch ? httpMatch[1]! : null;
  const statusNum = statusCode ? Number(statusCode) : null;

  if (CLOUDFLARE_RE.test(cleaned)) {
    const cfStatus = statusCode ?? /\b(403|429|503|52[0-9])\b/.exec(cleaned)?.[1] ?? null;
    return copy.cloudflareBlocked(cfStatus);
  }
  if (VERIFICATION_RE.test(cleaned)) return copy.verificationChallenge;
  if (LOGIN_RE.test(cleaned)) {
    const has401 = statusNum === 401 || /\b401\b/.test(cleaned);
    return copy.loginRequired(has401);
  }
  if (statusNum === 403 || /\b403\s+forbidden\b/i.test(cleaned)) return copy.http403;
  if (RATE_LIMIT_RE.test(cleaned)) return copy.http429;
  if (statusNum === 404 || /\b404\s+(?:not found|error page)\b/i.test(cleaned)) return copy.http404;
  if (statusNum === 410 || /\b410\s+(?:gone|error page)\b/i.test(cleaned)) return copy.http410;
  if (statusNum !== null && statusNum >= 500 && statusNum < 600) return copy.http5xx(statusCode!);
  if (/\bHTTP\s+5xx\b/i.test(cleaned)) return copy.http5xx("5xx");
  if (statusNum !== null && statusNum >= 400 && statusNum < 500) return `HTTP ${statusCode}`;
  if (TIMEOUT_RE.test(cleaned)) return copy.timedOut;
  if (NETWORK_RE.test(cleaned)) return copy.connectionFailed;
  if (NO_CONTENT_RE.test(cleaned)) return copy.noContent;
  if (AUTOMATED_BLOCK_RE.test(cleaned)) return copy.blockedAutomated;

  if (cleaned.length > MAX_FALLBACK_REASON_LEN) {
    return `${cleaned.slice(0, MAX_FALLBACK_REASON_LEN - 1).trimEnd()}…`;
  }
  return cleaned;
}

/** Human-readable localized name for a canonical strategy identifier, keeping unknown values verbatim. */
export function strategyDisplayName(t: Dict, strategy: string): string {
  const names: Record<string, string> = {
    static: t.strategyStatic,
    playwright: t.strategyPlaywright,
    attach: t.strategyAttach,
    builtin_browser: t.strategyBuiltinBrowser,
    vxtwitter: t.strategyVxtwitter,
    defuddle: t.strategyDefuddle,
    jina: t.strategyJina,
    cloudflare: t.strategyCloudflare,
  };
  return names[strategy] ?? strategy;
}

type StrategyInput = Pick<SessionItem, "kind" | "status" | "fetchStrategy" | "fetchChain"> & {
  error?: string | null;
  fetchAttempts?: FetchAttempt[];
};

/** Resolve the strategy summary to show on an item's Details panel.
 * Returns null for non-URL items (unless the backend explicitly attached fetch strategy metadata)
 * and for items with no recorded strategy or attempt chain. */
export function resolveItemStrategy(
  item: StrategyInput,
  frontmatterStrategy: string | null = null,
): ResolvedStrategy | null {
  const apiStrategy = typeof item.fetchStrategy === "string" && item.fetchStrategy.trim() ? item.fetchStrategy.trim() : null;
  const apiChain = Array.isArray(item.fetchChain)
    ? item.fetchChain.map((step) => step.trim()).filter((step) => step.length > 0)
    : [];
  const apiAttempts: ResolvedAttempt[] = Array.isArray(item.fetchAttempts)
    ? item.fetchAttempts
        .filter((entry) => entry && typeof entry.strategy === "string" && entry.strategy.trim().length > 0)
        .map((entry) => {
          const outcome = entry.outcome === "failed" ? "failed" : "ok";
          return {
            strategy: entry.strategy.trim(),
            outcome,
            reason: outcome === "failed" && typeof entry.reason === "string" && entry.reason.trim() ? entry.reason.trim() : null,
          };
        })
    : [];
  const itemError = typeof item.error === "string" && item.error.trim() ? item.error.trim() : null;

  if (apiAttempts.length > 0) {
    const lastOk = [...apiAttempts].reverse().find((entry) => entry.outcome === "ok");
    const failed = apiStrategy ? false : item.status === "error" || !lastOk;
    const attempts = apiAttempts.map((entry, index) => {
      if (failed && index === apiAttempts.length - 1 && entry.outcome === "failed" && !entry.reason && itemError) {
        return { ...entry, reason: itemError };
      }
      return entry;
    });
    const chain = attempts.map((entry) => entry.strategy);
    const finalStrategy = apiStrategy ?? lastOk?.strategy ?? chain[chain.length - 1]!;
    return {
      finalStrategy,
      chain,
      attempts,
      hadFallback: attempts.length > 1,
      failed,
      fromFrontmatter: false,
    };
  }

  if (apiStrategy) {
    const chain = apiChain.length > 0 ? apiChain : [apiStrategy];
    const attempts: ResolvedAttempt[] = chain.map((strategy, index) => ({
      strategy,
      outcome: index === chain.length - 1 ? "ok" : "failed",
      reason: null,
    }));
    return {
      finalStrategy: apiStrategy,
      chain,
      attempts,
      hadFallback: chain.length > 1,
      failed: false,
      fromFrontmatter: false,
    };
  }

  if (apiChain.length > 0) {
    const failed = item.status === "error";
    const attempts: ResolvedAttempt[] = apiChain.map((strategy, index) => {
      const isLast = index === apiChain.length - 1;
      if (failed) {
        return {
          strategy,
          outcome: "failed",
          reason: isLast ? itemError : null,
        };
      }
      return {
        strategy,
        outcome: isLast ? "ok" : "failed",
        reason: null,
      };
    });
    return {
      finalStrategy: apiChain[apiChain.length - 1]!,
      chain: apiChain,
      attempts,
      hadFallback: apiChain.length > 1,
      failed,
      fromFrontmatter: false,
    };
  }

  if (item.kind === "url" && item.status === "done") {
    const fm = typeof frontmatterStrategy === "string" && frontmatterStrategy.trim() ? frontmatterStrategy.trim() : null;
    if (fm) {
      return {
        finalStrategy: fm,
        chain: [fm],
        attempts: [{ strategy: fm, outcome: "ok", reason: null }],
        hadFallback: false,
        failed: false,
        fromFrontmatter: true,
      };
    }
  }

  return null;
}

/** Build minimal localized tooltip steps and screen-reader summary for a resolved fetch strategy. */
export function strategyTooltipSummary(
  t: Dict,
  locale: Locale,
  resolved: ResolvedStrategy,
): StrategyTooltipSummary {
  const heading = resolved.failed
    ? t.strategyChainFailedHeading
    : resolved.hadFallback
      ? t.strategyChainFallbackHeading
      : t.strategyChainHeading;
  const steps: StrategyTooltipStep[] = resolved.attempts.map((attempt) => ({
    strategy: attempt.strategy,
    outcome: attempt.outcome,
    reason: attempt.outcome === "failed" ? formatAttemptReason(locale, attempt.reason) : null,
  }));
  const srSteps = steps
    .map((step) => {
      if (step.outcome === "ok") return step.strategy;
      return step.reason
        ? `${step.strategy} (${t.strategyAttemptFailed}: ${step.reason})`
        : `${step.strategy} (${t.strategyAttemptFailed})`;
    })
    .join(" → ");
  return {
    heading,
    steps,
    srText: `${heading}: ${srSteps}`,
  };
}
