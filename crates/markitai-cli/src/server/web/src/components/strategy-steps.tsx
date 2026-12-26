// Outcome-aware fetch strategy disclosure (P1):
// - Direct 1-step success (e.g. `static` without partial_text): plain text (zero noisy chip/tooltip).
// - Recovered multi-step fallback (or partial_text warning): interactive chip with collision-safe
//   `bottom-start` HelpTooltip (hover + focus + click-to-pin).
// - Failed attempt chain (`variant="ledger"`): rendered INLINE inside `.insp-diag` under the cause
//   sentence (never hover-trapped, never `aria-hidden="true"`).
import type { Dict, Locale } from "../i18n/index.ts";
import {
  strategyDisplayName,
  strategyTooltipSummary,
  type ResolvedStrategy,
  type StrategyTooltipStep,
} from "../lib/fetch-strategy.ts";
import { HelpTooltip } from "./help-tooltip.tsx";
import { Icon } from "./icons.tsx";

function StepIcon({ tone }: { tone: StrategyTooltipStep["tone"] }) {
  if (tone === "ok") return <Icon name="Check" size={10} />;
  if (tone === "warn") return <Icon name="Warning" size={10} />;
  if (tone === "cancelled") return <Icon name="Minus" size={10} />;
  return <Icon name="X" size={10} />;
}

export function StrategyStepsList({
  t,
  steps,
  heading,
  variant,
}: {
  t: Dict;
  steps: readonly StrategyTooltipStep[];
  heading: string;
  variant: "popover" | "ledger";
}) {
  return (
    <div class={variant === "ledger" ? "strategy-steps is-ledger" : "strategy-steps is-popover"}>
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

/** Metadata row representation for a URL item's fetch strategy (plain text when direct 1-step,
 * interactive fallback chip when multi-step recovered or partial_text). Failed URL chains render
 * inline inside `.insp-diag` via `<StrategyStepsList variant="ledger" />` instead of a chip. */
export function StrategyFact({
  t,
  locale,
  strategy,
}: {
  t: Dict;
  locale: Locale;
  strategy: ResolvedStrategy;
}) {
  const tip = strategyTooltipSummary(t, locale, strategy);
  const hasPartial = strategy.attempts.some((a) => a.code === "partial_text");
  const isDirectClean = !strategy.failed && !strategy.hadFallback && !hasPartial;

  // Direct 1-step success (e.g. `static`): calm plain text, zero button/tooltip noise.
  if (isDirectClean) {
    return (
      <span class="insp-strategy-plain" title={strategy.finalStrategy}>
        {strategyDisplayName(t, strategy.finalStrategy)}
      </span>
    );
  }

  // Failed items show plain label in the metadata row while the full attempt chain renders
  // inline inside `.insp-diag` (zero hover-trapped errors).
  if (strategy.failed) {
    return (
      <span class="insp-strategy-plain is-failed" title={strategy.finalStrategy}>
        {strategyDisplayName(t, strategy.finalStrategy)}
        <span class="insp-strategy-tag is-failed">{t.strategyAttemptFailed}</span>
      </span>
    );
  }

  return (
    <HelpTooltip
      text={tip.srText}
      placement="bottom-start"
      content={<StrategyStepsList t={t} steps={tip.steps} heading={tip.heading} variant="popover" />}
    >
      {(describedBy) => (
        <button
          type="button"
          class={`insp-strategy-chip${strategy.hadFallback ? " has-fallback" : ""}${hasPartial ? " is-warn" : ""}`}
          aria-describedby={describedBy}
        >
          <span class="insp-strategy-name">{strategyDisplayName(t, strategy.finalStrategy)}</span>
          {strategy.hadFallback && <span class="insp-strategy-meta">{t.strategySteps(strategy.chain.length)}</span>}
          <span class="insp-strategy-icon" aria-hidden="true">
            <Icon name="Info" size={12} />
          </span>
        </button>
      )}
    </HelpTooltip>
  );
}
