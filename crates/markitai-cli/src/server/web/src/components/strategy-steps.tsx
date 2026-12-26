// Outcome-aware fetch strategy disclosure:
// - Direct 1-step success (e.g. `static` without partial_text): calm plain text.
// - Recovered multi-step fallback (or partial_text warning): strictly single-line inline trail
//   directly in the metadata row (zero popover, zero chip button).
// - Failed attempt chain: concise status in the metadata row + detailed vertical ledger
//   (`StrategyStepsList`) rendered INLINE inside `.insp-diag` under the cause sentence.
import { Fragment } from "preact";
import type { Dict, Locale } from "../i18n/index.ts";
import {
  strategyDisplayName,
  strategyInlineTitle,
  strategySteps,
  type ResolvedStrategy,
  type StrategyStepView,
} from "../lib/fetch-strategy.ts";
import { Icon } from "./icons.tsx";

function StepIcon({ tone, size = 10 }: { tone: StrategyStepView["tone"]; size?: number }) {
  if (tone === "ok") return <Icon name="Check" size={size} />;
  if (tone === "warn") return <Icon name="Warning" size={size} />;
  if (tone === "cancelled") return <Icon name="Minus" size={size} />;
  return <Icon name="X" size={size} />;
}

export function StrategyStepsList({
  t,
  steps,
  heading,
}: {
  t: Dict;
  steps: readonly StrategyStepView[];
  heading: string;
}) {
  return (
    <div class="strategy-steps is-ledger">
      <div class="strategy-steps-head">{heading}</div>
      <ol class="strategy-steps-list">
        {steps.map((step, index) => (
          <li key={`${index}-${step.strategy}`} class={`strategy-steps-row is-${step.tone}`}>
            <span class="strategy-steps-rail" aria-hidden="true">
              <span class="strategy-steps-node">
                <StepIcon tone={step.tone} />
              </span>
            </span>
            <div class="strategy-steps-content">
              <span class="strategy-steps-name" title={step.strategy}>
                {strategyDisplayName(t, step.strategy)}
              </span>
              {step.reason && <span class="strategy-steps-reason">{step.reason}</span>}
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Metadata row representation for a URL item's fetch strategy:
 * - Direct 1-step clean hit: plain text.
 * - Failed URL: concise single-line failed status (full attempt chain renders inline inside `.insp-diag`).
 * - Recovered fallback (or partial_text): strictly single-line horizontal trail with native `title`. */
export function StrategyFact({
  t,
  locale,
  strategy,
}: {
  t: Dict;
  locale: Locale;
  strategy: ResolvedStrategy;
}) {
  const hasPartial = strategy.attempts.some((a) => a.code === "partial_text");
  const isDirectClean = !strategy.failed && !strategy.hadFallback && !hasPartial;

  // Direct 1-step success (e.g. `static`): calm plain text.
  if (isDirectClean) {
    return (
      <span class="insp-strategy-plain" title={strategy.finalStrategy}>
        {strategyDisplayName(t, strategy.finalStrategy)}
      </span>
    );
  }

  // Failed items show concise label in the metadata row while the full attempt chain renders
  // inline inside `.insp-diag` (zero hover-trapped errors).
  if (strategy.failed) {
    return (
      <span class="insp-strategy-plain is-failed" title={strategy.finalStrategy}>
        {strategyDisplayName(t, strategy.finalStrategy)}
        <span class="insp-strategy-tag is-failed">{t.strategyAttemptFailed}</span>
      </span>
    );
  }

  const steps = strategySteps(locale, strategy);
  const inlineTitle = strategyInlineTitle(t, steps);

  return (
    <span class="strategy-inline" title={inlineTitle}>
      {steps.map((step, index) => (
        <Fragment key={`${index}-${step.strategy}`}>
          {index > 0 && (
            <span class="strategy-inline-arrow" aria-hidden="true">
              →
            </span>
          )}
          <span class={`strategy-inline-step is-${step.tone}${step.reason ? " has-reason" : ""}`}>
            <span class="strategy-inline-icon" aria-hidden="true">
              <StepIcon tone={step.tone} size={11} />
            </span>
            <span class="strategy-inline-name">{strategyDisplayName(t, step.strategy)}</span>
            {step.reason && <span class="strategy-inline-reason">· {step.reason}</span>}
          </span>
        </Fragment>
      ))}
    </span>
  );
}
