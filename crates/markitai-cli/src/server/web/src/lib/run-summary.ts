// Pure summary/triage helpers powering ItemInspector, JobInspector, and Overview (P2):
// - Consistent KPI grammar (`Status -> Duration -> Cost -> Kept until`) omitting absent facts.
// - Strict cost relevance (never shows LLM/Cost slot when LLM wasn't requested or incurred).
// - Cause-grouped batch failures replacing silent `.slice(0, 8)`.
// - Batch URL strategy mix summary for multi-URL submissions.
import type { Locale } from "../i18n/locale.ts";
import { itemErrorText } from "../i18n/errors.ts";
import { counts, isFailed, submissionDurationMs, type ConvJob } from "./conversions.ts";
import { itemCost, itemCostPhase, itemModelRan, llmAsked, totalCost, totalCostPhase } from "./cost.ts";
import { classifyFailure, formatCauseShort } from "./failure-cause.ts";
import { resolveItemStrategy } from "./fetch-strategy.ts";
import type { SessionItem } from "./session.ts";

export interface FailureGroup {
  key: string;
  label: string;
  count: number;
  itemKeys: string[];
  names: string[];
}

export interface StrategyMixSummary {
  urlCount: number;
  entries: { strategy: string; count: number }[];
  fallbackCount: number;
  failedCount: number;
}

/** Whether an item should display the Cost KPI cell (omitted when LLM was neither requested nor incurred). */
export function shouldShowItemCost(item: SessionItem, job?: ConvJob | null): boolean {
  if (item.costUsd !== null && item.costUsd > 0) return true;
  if (itemModelRan(item)) return true;
  if (item.operation === "enhance") return true;
  return llmAsked(item.options ?? job?.options);
}

/** Whether a batch or overview should display the Cost KPI cell. */
export function shouldShowBatchCost(items: readonly SessionItem[], job?: ConvJob | null): boolean {
  if (job?.costUsd !== null && job?.costUsd !== undefined && job.costUsd > 0) return true;
  return items.some((item) => shouldShowItemCost(item, job));
}

export interface ItemKpiPlan {
  durationMs: number | null;
  showCost: boolean;
  cost: ReturnType<typeof itemCost>;
  costPhase: ReturnType<typeof itemCostPhase>;
  kept: string | null;
}

export function kpisForItem(
  item: SessionItem,
  job: ConvJob | undefined,
  opts: { elapsed: number | null; kept: string | null },
): ItemKpiPlan {
  const durationMs = item.status === "running" ? opts.elapsed : item.durationMs;
  const showCost = shouldShowItemCost(item, job);
  return {
    durationMs,
    showCost,
    cost: itemCost(item),
    costPhase: itemCostPhase(item),
    kept: job?.status === "running" ? null : opts.kept,
  };
}

export interface JobKpiPlan {
  tally: ReturnType<typeof counts>;
  allDone: boolean;
  running: boolean;
  durationMs: number | null;
  showCost: boolean;
  cost: ReturnType<typeof totalCost>;
  costPhase: ReturnType<typeof totalCostPhase>;
  kept: string | null;
}

export function kpisForJob(job: ConvJob, items: SessionItem[], opts: { kept: string | null }): JobKpiPlan {
  const tally = counts(items);
  const running = job.status === "running";
  return {
    tally,
    allDone: tally.total > 0 && tally.done === tally.total,
    running,
    durationMs: running ? null : submissionDurationMs(job, items),
    showCost: shouldShowBatchCost(items, job),
    cost: totalCost(items),
    costPhase: totalCostPhase(items),
    kept: running ? null : opts.kept,
  };
}

export interface OverviewKpiPlan {
  tally: ReturnType<typeof counts>;
  allDone: boolean;
  showCost: boolean;
  cost: ReturnType<typeof totalCost>;
  costPhase: ReturnType<typeof totalCostPhase>;
}

export function kpisForOverview(items: SessionItem[]): OverviewKpiPlan {
  const tally = counts(items);
  return {
    tally,
    allDone: tally.total > 0 && tally.done === tally.total,
    showCost: shouldShowBatchCost(items),
    cost: totalCost(items),
    costPhase: totalCostPhase(items),
  };
}

/** Group ALL failed items (zero `.slice(0, 8)` cap) by unified P4 failure cause,
 * sorted descending by count so large batches triage cleanly in one glance. */
export function groupFailures(items: readonly SessionItem[], locale: Locale): FailureGroup[] {
  const map = new Map<string, FailureGroup>();
  for (const item of items) {
    if (!isFailed(item)) continue;
    const classified = classifyFailure(item.error, { code: item.errorCode, kind: item.kind });
    let key: string;
    let label: string;
    if (classified) {
      key = `cause:${classified.kind}:${classified.status ?? ""}:${classified.service ?? ""}`;
      label = formatCauseShort(locale, classified);
    } else {
      const problem = itemErrorText(locale, { error: item.error, error_code: item.errorCode, kind: item.kind });
      label = problem.text || item.errorCode || "error";
      key = `text:${item.errorCode ?? ""}:${label}`;
    }
    let group = map.get(key);
    if (!group) {
      group = { key, label, count: 0, itemKeys: [], names: [] };
      map.set(key, group);
    }
    group.count += 1;
    group.itemKeys.push(item.key);
    group.names.push(item.name);
  }
  return [...map.values()].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

/** Summarize fetch strategies across batches containing 2+ URL items. */
export function strategyMix(items: readonly SessionItem[]): StrategyMixSummary | null {
  const urls = items.filter((item) => item.kind === "url");
  if (urls.length < 2) return null;
  const countsByStrategy = new Map<string, number>();
  let fallbackCount = 0;
  let failedCount = 0;
  let sawAny = false;
  for (const item of urls) {
    const resolved = resolveItemStrategy(item);
    if (!resolved) {
      if (isFailed(item)) {
        failedCount += 1;
        sawAny = true;
      }
      continue;
    }
    sawAny = true;
    if (resolved.failed) {
      failedCount += 1;
    } else {
      countsByStrategy.set(resolved.finalStrategy, (countsByStrategy.get(resolved.finalStrategy) ?? 0) + 1);
      if (resolved.hadFallback) fallbackCount += 1;
    }
  }
  if (!sawAny) return null;
  const entries = [...countsByStrategy.entries()]
    .map(([strategy, count]) => ({ strategy, count }))
    .sort((a, b) => b.count - a.count || a.strategy.localeCompare(b.strategy));
  return {
    urlCount: urls.length,
    entries,
    fallbackCount,
    failedCount,
  };
}
