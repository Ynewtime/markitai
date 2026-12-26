// URL fetch strategy, fallback-chain timeline, and localized attempt reason formatting.
// Powered by the single `failure-cause.ts` classifier (P1 + P4).
import type { Dict } from "../i18n/index.ts";
import type { Locale } from "../i18n/locale.ts";
import { classifyFailure, formatCauseShort, looksLikeRawEnglish, stripFailurePrefixes } from "./failure-cause.ts";
import type { FetchAttempt, SessionItem } from "./session.ts";

export interface ResolvedAttempt {
  strategy: string;
  outcome: "ok" | "failed";
  code: string | null;
  reason: string | null;
}

export interface ResolvedStrategy {
  /** Final winning strategy on success, or final attempted strategy on failure. */
  finalStrategy: string;
  /** Ordered list of attempted strategies (length >= 1). */
  chain: string[];
  /** Ordered per-step attempts with outcome, optional structured code, and optional failure reason. */
  attempts: ResolvedAttempt[];
  /** True when more than one strategy step was attempted. */
  hadFallback: boolean;
  /** True when the item failed with no winning strategy. */
  failed: boolean;
  /** True when resolved from Markdown frontmatter on a backend that omits API strategy fields. */
  fromFrontmatter: boolean;
}

export type StrategyStepTone = "ok" | "warn" | "failed" | "cancelled";

export interface StrategyTooltipStep {
  strategy: string;
  outcome: "ok" | "failed";
  code: string | null;
  tone: StrategyStepTone;
  reason: string | null;
}

export interface StrategyTooltipSummary {
  heading: string;
  steps: StrategyTooltipStep[];
  srText: string;
}

const MAX_FALLBACK_REASON_LEN = 80;
const FALLBACK_GENERIC: Record<Locale, string> = {
  en: "Fetch failed",
  zh: "抓取失败",
  ja: "取得失敗",
};

/** Format a backend attempt failure/partial reason into a crisp, scannable localized label.
 * Never leaks untranslated English as a primary `zh`/`ja` label. */
export function formatAttemptReason(
  locale: Locale,
  reason: string | null | undefined,
  ctx?: { code?: string | null; strategy?: string | null },
): string | null {
  const classified = classifyFailure(reason, ctx);
  if (classified) return formatCauseShort(locale, classified);

  if (typeof reason !== "string") return null;
  const cleaned = stripFailurePrefixes(reason);
  if (!cleaned) return null;

  if (locale !== "en" && looksLikeRawEnglish(cleaned)) {
    return FALLBACK_GENERIC[locale];
  }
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
          const code = typeof entry.code === "string" && entry.code.trim() ? entry.code.trim() : null;
          return {
            strategy: entry.strategy.trim(),
            outcome,
            code,
            reason: outcome === "failed" && typeof entry.reason === "string" && entry.reason.trim() ? entry.reason.trim() : null,
          };
        })
    : [];
  const itemError = typeof item.error === "string" && item.error.trim() ? item.error.trim() : null;

  if (apiAttempts.length > 0) {
    const lastOk = [...apiAttempts].reverse().find((entry) => entry.outcome === "ok");
    const failed = apiStrategy ? false : item.status === "error" || !lastOk;
    const attempts = apiAttempts.map((entry, index) => {
      if (failed && index === apiAttempts.length - 1 && entry.outcome === "failed" && !entry.reason && !entry.code && itemError) {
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
      code: null,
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
          code: null,
          reason: isLast ? itemError : null,
        };
      }
      return {
        strategy,
        outcome: isLast ? "ok" : "failed",
        code: null,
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
        attempts: [{ strategy: fm, outcome: "ok", code: null, reason: null }],
        hadFallback: false,
        failed: false,
        fromFrontmatter: true,
      };
    }
  }

  return null;
}

function stepTone(attempt: ResolvedAttempt): StrategyStepTone {
  if (attempt.code === "cancelled") return "cancelled";
  if (attempt.outcome === "failed") return "failed";
  if (attempt.code === "partial_text") return "warn";
  return "ok";
}

/** Build minimal localized tooltip/ledger steps and screen-reader summary for a resolved fetch strategy. */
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
  const steps: StrategyTooltipStep[] = resolved.attempts.map((attempt) => {
    const tone = stepTone(attempt);
    const reason =
      attempt.outcome === "failed" || attempt.code === "partial_text"
        ? formatAttemptReason(locale, attempt.reason, { code: attempt.code, strategy: attempt.strategy })
        : null;
    return {
      strategy: attempt.strategy,
      outcome: attempt.outcome,
      code: attempt.code,
      tone,
      reason,
    };
  });
  const srSteps = steps
    .map((step) => {
      if (step.tone === "ok") return step.strategy;
      if (step.tone === "warn") return step.reason ? `${step.strategy} (${step.reason})` : step.strategy;
      if (step.tone === "cancelled") return step.reason ? `${step.strategy} (${step.reason})` : step.strategy;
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
