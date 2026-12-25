// URL fetch strategy and fallback-chain formatting for Details and front-matter views.
import type { Dict } from "../i18n/index.ts";
import type { SessionItem } from "./session.ts";

export interface ResolvedStrategy {
  /** Final winning strategy on success, or final attempted strategy on failure. */
  finalStrategy: string;
  /** Ordered list of attempted strategies (length >= 1). */
  chain: string[];
  /** True when more than one strategy step was attempted. */
  hadFallback: boolean;
  /** True when the item failed with no winning strategy. */
  failed: boolean;
  /** True when resolved from Markdown frontmatter on a backend that omits API strategy fields. */
  fromFrontmatter: boolean;
}

export interface StrategyTooltipSummary {
  heading: string;
  chainText: string;
  note: string;
  srText: string;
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

/** Resolve the strategy summary to show on an item's Details panel.
 * Returns null for non-URL items (unless the backend explicitly attached fetch strategy metadata)
 * and for items with no recorded strategy or attempt chain. */
export function resolveItemStrategy(
  item: Pick<SessionItem, "kind" | "status" | "fetchStrategy" | "fetchChain">,
  frontmatterStrategy: string | null = null,
): ResolvedStrategy | null {
  const apiStrategy = typeof item.fetchStrategy === "string" && item.fetchStrategy.trim() ? item.fetchStrategy.trim() : null;
  const apiChain = Array.isArray(item.fetchChain)
    ? item.fetchChain.map((step) => step.trim()).filter((step) => step.length > 0)
    : [];

  if (apiStrategy) {
    const chain = apiChain.length > 0 ? apiChain : [apiStrategy];
    return {
      finalStrategy: apiStrategy,
      chain,
      hadFallback: chain.length > 1,
      failed: false,
      fromFrontmatter: false,
    };
  }

  if (apiChain.length > 0) {
    return {
      finalStrategy: apiChain[apiChain.length - 1]!,
      chain: apiChain,
      hadFallback: apiChain.length > 1,
      failed: item.status === "error",
      fromFrontmatter: false,
    };
  }

  if (item.kind === "url" && item.status === "done") {
    const fm = typeof frontmatterStrategy === "string" && frontmatterStrategy.trim() ? frontmatterStrategy.trim() : null;
    if (fm) {
      return {
        finalStrategy: fm,
        chain: [fm],
        hadFallback: false,
        failed: false,
        fromFrontmatter: true,
      };
    }
  }

  return null;
}

/** Build localized tooltip copy and screen-reader summary for a resolved fetch strategy. */
export function strategyTooltipSummary(t: Dict, resolved: ResolvedStrategy): StrategyTooltipSummary {
  const chainText = resolved.chain.join(" → ");
  const finalName = strategyDisplayName(t, resolved.finalStrategy);
  const heading = resolved.failed
    ? t.strategyChainFailedHeading
    : resolved.hadFallback
      ? t.strategyChainFallbackHeading
      : t.strategyChainHeading;
  const note = resolved.failed
    ? t.strategyChainFailedNote(resolved.chain.length)
    : resolved.fromFrontmatter
      ? t.strategyChainNotRecorded(finalName)
      : resolved.hadFallback
        ? t.strategyChainFallbackNote(finalName, resolved.chain.length - 1)
        : t.strategyChainDirectNote(finalName);
  return {
    heading,
    chainText,
    note,
    srText: `${heading}: ${chainText}. ${note}`,
  };
}
