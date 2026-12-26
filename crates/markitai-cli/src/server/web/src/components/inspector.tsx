// The inspector (A3): what one conversion is, in plain words, as the Details
// tab of the peek window. For an item: unified KpiStrip (Status -> Duration ->
// Cost -> Kept until, omitting absent facts), concise facts (Source, Models,
// Finished, Fetch strategy), inline failed attempt chain + capability-aware
// recovery hint, and grouped notices. For a submission / Overview: 6-state
// ProgressStrip (skipped distinct from done), unified KpiStrip, URL strategy
// mix, cause-grouped failures (zero silent cap), and grouped notices (P1-P4).
import type { ComponentChildren } from "preact";
import { useEffect, useMemo, useState } from "preact/hooks";
import type { JobOptions, JobSettings } from "../api/types.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import {
  canRelayManually,
  isBrowserMissing,
  isSiteRefusal,
  itemErrorText,
  itemRecoveryHint,
  persistenceText,
} from "../i18n/errors.ts";
import { isDesktopRelayAvailable } from "../lib/page-capture.ts";
import { extractBaseDomain } from "../lib/relay-session.ts";
import { counts, isFailed, isStopped, presetOf, submissionLabel, type ConvJob, type LabelWords } from "../lib/conversions.ts";
import { costState, fmtUsd, itemCost, itemCostPhase, totalCost, totalCostPhase, type CostState } from "../lib/cost.ts";
import { displayName, fmtBytes, fmtDateTime, fmtDay, localeTag, readable, timestampMs } from "../lib/format.ts";
import { parseFrontMatter } from "../lib/frontmatter.ts";
import { splitFrontmatter } from "../lib/markdown.ts";
import { docsPage } from "../lib/docs.ts";
import { groupNotices, type NoticeGroup, noticeEntries } from "../lib/notices.ts";
import { copyText } from "../lib/clipboard.ts";
import type { PresetTable } from "../lib/options.ts";
import { readRequestOpen, storeRequestOpen } from "../lib/peek-pref.ts";
import { batchRequestView, ranApart, requestView, sharedRun, wrapUnits, type RequestView } from "../lib/request.ts";
import { cachedExcerpt, loadExcerpt, resultKey } from "../lib/results.ts";
import {
  groupFailures,
  kpisForItem,
  kpisForJob,
  kpisForOverview,
  strategyMix,
  type FailureGroup,
} from "../lib/run-summary.ts";
import { canRetry, isPreviewable, type SessionItem } from "../lib/session.ts";
import type { MenuDanger } from "./action-menu.tsx";
import { Duration, type Glyph, glyphOf, StatusGlyph, statusWord, useElapsed } from "./item-bits.tsx";
import type { IconName } from "./icon-paths.ts";
import { Icon } from "./icons.tsx";
import { KpiStrip, type KpiCell } from "./kpi-strip.tsx";
import { resolveItemStrategy, strategyDisplayName, strategySteps } from "../lib/fetch-strategy.ts";
import { StrategyFact, StrategyStepsList } from "./strategy-steps.tsx";
import type { DownloadEntry } from "./pick-menu.tsx";

type Described = { text: string; detail: string };

export interface ShowItemsOptions {
  /** Explicitly filter the list to these items without auto-opening a single-item Peek. */
  filterOnly?: boolean;
}

export interface ItemActionsApi {
  preview(item: SessionItem): void;
  compare(item: SessionItem): void;
  download(item: SessionItem, path: string): void;
  /** v1.19: save the item's document JSON. */
  downloadJson(item: SessionItem): void;
  /** Save the item's files as a .zip, or null when this server cannot zip them. */
  archive(item: SessionItem): (() => void) | null;
  copyFailed(item: SessionItem): void;
  retry(item: SessionItem): void;
  retryPlain(item: SessionItem): void;
  retryWithOcr(item: SessionItem): void;
  /** Convert this item's original again, its own options shown to change first: a new submission. */
  reconvert(item: SessionItem): void;
  remove(item: SessionItem): Promise<boolean>;
  openModels(): void;
  openConfig?: () => void;
  openRelay?: (url: string, item?: SessionItem) => void;
  openSourcePage?: (url: string, event?: MouseEvent) => void;
  openCookieImport?: (domain?: string) => void;
}

export interface JobActionsApi {
  zip(jobId: string): void;
  retryFailed(jobId: string): void;
  reconvert?: (jobId: string) => void;
  stop(jobId: string): void;
  remove(jobId: string): Promise<boolean>;
  select(key: string): void;
}

/** An action on this conversion that failed (Retry, Delete, Download, Re-convert,
 * Copy): one sentence, and the service's full wording behind Full details. */
export interface ActionFailure {
  key: string;
  text: string;
  detail: string;
}

/** The failed action, in the style of the conversion's own failure reason: a
 * red ✕, one sentence, Full details. No box: it reads as part of the inspector. */
export function ActionError({ t, failure }: { t: Dict; failure: ActionFailure | null }) {
  if (!failure) return null;
  return (
    <div class="action-error">
      <p class="action-error-line">
        <StatusGlyph glyph="failed" />
        <span>{failure.text}</span>
      </p>
      {failure.detail && (
        <details class="notice-details">
          <summary>{t.notificationDetails}</summary>
          <p class="raw">{failure.detail}</p>
        </details>
      )}
    </div>
  );
}

export interface InspectorContext {
  t: Dict;
  locale: Locale;
  llmReady: boolean;
  excerpts: boolean;
  /** v1.19: the server keeps each item's document JSON (`features.document_json`). */
  documentJson: boolean;
  /** v1.11: the server zips an item's files and its original (`features.item_archive`). */
  itemArchive?: boolean;
  compare: boolean;
  cancel: boolean;
  retentionDays: number | null;
  /** The token may open Models (v1.13: not a user token; v1.15: a user token too, for its own models). */
  admin: boolean;
  /** Admin session on a backend exposing `/api/settings/browser*` (`features.browser_settings`). */
  browserSettings?: boolean;
  /** Admin session on a backend exposing `/api/clips/*` (`features.clip_inbox`). */
  clipInbox?: boolean;
  docsUrl: string;
  busy: ReadonlySet<string>;
  labelWords: LabelWords;
  describe: (error: unknown) => Described;
  /** The selected conversion's failed action, if any. */
  failure: ActionFailure | null;
  /** The server's presets, for naming one in a conversion's command line. */
  presets?: PresetTable;
}

export function costText(t: Dict, state: CostState): string {
  switch (state.kind) {
    case "none":
      return t.costNone;
    case "complete":
      return fmtUsd(state.usd);
    case "partial":
      return t.costPartial(fmtUsd(state.usd), state.unpriced);
    default:
      return state.usd !== null && state.usd > 0 ? t.costUnknownKnown(fmtUsd(state.usd)) : t.costUnknown;
  }
}

/** An item's cost line: an amount only once the conversion has one; until then what will happen. */
export function itemCostText(t: Dict, item: SessionItem): string {
  const phase = itemCostPhase(item);
  if (phase === "amount") return costText(t, itemCost(item));
  return {
    queued: t.costQueued,
    counting: t.costCounting,
    waiting_model: t.costWaitingModel,
    no_model_asked: t.costNoModelAsked,
    no_model_answered: t.costNoModelAnswered,
    failed_none: t.costFailedNone,
    stopped_none: t.costStoppedNone,
  }[phase];
}

/** A job's or the list's cost line: while something that asks for a model still converts, the sum so far. */
function totalCostText(t: Dict, items: SessionItem[], cost: ReturnType<typeof totalCost>): string {
  if (totalCostPhase(items) === "amount") return costText(t, cost);
  return cost.kind === "none" || cost.usd === null ? t.costCounting : t.costSoFar(fmtUsd(cost.usd));
}

function keptUntil(ctx: InspectorContext, finishedAt: string | null): string | null {
  const ms = timestampMs(finishedAt);
  if (ctx.retentionDays === null || ms === null) return null;
  return fmtDay(ms + ctx.retentionDays * 86_400_000, ctx.locale);
}

type RequestArgs = { inputs: string[]; options: JobOptions | null | undefined; settings: JobSettings | null | undefined; url: boolean; origin: "web" | "cli" };

/** The request as its command line and the settings no flag sets as chips; null for an older CLI
 * history entry, which kept only its preset and switches (its summary stays an Options fact). */
function requestOf(ctx: InspectorContext, args: RequestArgs): RequestView | null {
  return args.origin === "cli" && !args.settings ? null : requestView(args.inputs, args.options, args.settings, args.url, ctx.presets);
}

/** Details' request options, open or folded: one choice for this browser, not per conversion. */
function useRequestOpen(): [boolean, () => void] {
  const [open, setOpen] = useState(readRequestOpen);
  return [
    open,
    () => {
      storeRequestOpen(!open);
      setOpen(!open);
    },
  ];
}

/** The request on the composer's dark strip with a copy button, and the settings no flag sets as chips under it;
 * `note` is a sentence under them, as a submission's when its items did not all run with this request. */
function RequestStrip({ t, view, id, note }: { t: Dict; view: RequestView; id: string; note?: string }) {
  const [copied, setCopied] = useState<"copied" | "failed" | null>(null);
  useEffect(() => {
    if (copied === null) return;
    const timer = setTimeout(() => setCopied(null), 1600);
    return () => clearTimeout(timer);
  }, [copied]);
  const copy = () => void copyText(view.command).then((ok) => setCopied(ok ? "copied" : "failed"));
  const label = copied === "copied" ? t.copied : copied === "failed" ? t.copyFailed : t.copyCommand;
  const multiline = view.command.includes("\n");
  return (
    <div id={id} class="insp-request">
      <div class="request-line">
        <code class={multiline ? "request-command is-multiline" : "request-command"} role="group" tabIndex={0} aria-label={t.cliAria}>
          {multiline ? (
            view.command
          ) : (
            <>
              <span class="cli-prompt" aria-hidden="true">
                ${" "}
              </span>
              {wrapUnits(view.words).map((unit, index) => (
                <span key={index}>
                  {index > 0 && " "}
                  <span class="request-unit">{unit}</span>
                </span>
              ))}
            </>
          )}
        </code>
        <button type="button" class={copied === "copied" ? "icon-btn request-copy is-done" : "icon-btn request-copy"} aria-label={label} title={label} onClick={copy}>
          <Icon name={copied === "copied" ? "Check" : "Copy"} size={14} />
        </button>
        <span class="sr-only" aria-live="polite">
          {copied === "copied" ? t.copied : copied === "failed" ? t.copyFailed : ""}
        </span>
      </div>
      {view.chips.length > 0 && (
        <ul class="request-chips" aria-label={t.requestSettings}>
          {view.chips.map((chip) => (
            <li key={chip.key} class="request-chip">
              <span class="request-chip-key">{chip.key}</span> {chip.value}
            </li>
          ))}
        </ul>
      )}
      {note && <p class="request-note">{note}</p>}
    </div>
  );
}

function optionsText(t: Dict, item: { options?: SessionItem["options"] | null }): string {
  const options = item.options;
  if (!options) return "";
  const parts: string[] = [];
  const preset = presetOf(options);
  if (preset) parts.push(t.presetName(preset));
  if (options.llm === true) parts.push("LLM");
  if (options.ocr === true) parts.push("OCR");
  if (options.screenshot === true) parts.push(t.advScreenshot);
  return parts.join(" · ");
}

/** Concise status label for the KPI Status cell; detailed error text goes in the diagnostic panel. */
function itemStatusLabel(t: Dict, item: SessionItem, glyph: Glyph): string {
  if (glyph === "done") return item.llmEnhanced ? t.convertedWithLlm : t.convertedPlain;
  return statusWord(t, glyph);
}

/** Secondary explanation for non-done, non-failed states (skipped, stopped, queued). */
function itemStateHint(t: Dict, item: SessionItem, glyph: Glyph): string | null {
  if (glyph === "queued") return t.waitingSlot;
  if (glyph === "stopped") return t.stoppedLine;
  if (glyph === "skipped") return item.skipReason === "image_only" ? t.skipImageOnly : item.skipReason ? t.skippedLine(item.skipReason) : null;
  return null;
}

/** One wording seen several times (a count to show, since the title does not say it). */
const isRepeated = (group: NoticeGroup) => group.kind === "other" && group.count > 1 && group.pages === null;

/** The names a notice covers listed as buttons that open that item: the first few, then "+N more" for the rest (all of them in the list). */
const NAMES_SHOWN = 3;
function WhereNames({ t, group, onOpen, onShow }: { t: Dict; group: NoticeGroup; onOpen?: (key: string) => void; onShow?: (group: NoticeGroup) => void }) {
  const shown = group.items.slice(0, NAMES_SHOWN);
  const rest = group.items.length - shown.length;
  return (
    <>
      {t.noticeIn}
      {shown.map((key, index) => (
        <span key={key}>
          {index > 0 && t.noticeNameSep}
          {onOpen ? (
            <button type="button" class="notice-name" onClick={() => onOpen(key)}>
              {displayName(group.names[index] ?? key)}
            </button>
          ) : (
            displayName(group.names[index] ?? key)
          )}
        </span>
      ))}
      {rest > 0 && (
        <>
          {t.noticeNameSep}
          <button type="button" class="notice-name notice-more" onClick={() => onShow?.(group)}>
            {t.noticeMore(rest)}
          </button>
        </>
      )}
    </>
  );
}

function NoticeList({ t, groups, docsUrl, where, onShow, onOpen }: { t: Dict; groups: NoticeGroup[]; docsUrl: string; where: boolean; onShow?: (group: NoticeGroup) => void; onOpen?: (key: string) => void }) {
  if (!groups.length) return null;
  return (
    <ul class="notices">
      {groups.map((group) => (
        <li key={group.key} class="notice">
          <span class="notice-mark" aria-hidden="true">
            <Icon name="Warning" size={14} />
          </span>
          <div class="notice-body">
            <p class="notice-text">
              {t.noticeTitle(group.kind, group.count, group.models, group.sample, group.pages)}
              {isRepeated(group) && !where && <span class="notice-count"> ×{group.count}</span>}
            </p>
            {where && (
              <p class="notice-where">
                {isRepeated(group) && <span class="notice-count">×{group.count}</span>}
                <WhereNames t={t} group={group} {...(onOpen ? { onOpen } : {})} {...(onShow ? { onShow } : {})} />
              </p>
            )}
            {(group.samples.length > 1 || group.kind !== "other") && (
              <details class="notice-details">
                <summary>{t.notificationDetails}</summary>
                <ul>{group.samples.map((sample) => <li key={sample}>{sample}</li>)}</ul>
              </details>
            )}
          </div>
          <span class="notice-action">
            {group.kind === "cost_incomplete" && (
              <a class="text-link" href={docsPage(docsUrl, "pricing")} target="_blank" rel="noopener noreferrer">
                {t.addPrice}
                <span class="sr-only"> {t.opensNewTab}</span>
              </a>
            )}
            {where && onShow && group.items.length > 0 && (
              <button type="button" class="text-link" onClick={() => onShow(group)}>
                {group.items.length === 1 ? t.showItem : t.showItems}
              </button>
            )}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Cause-grouped failure triage list (P2): shows every failed item grouped by unified P4 cause,
 * with up to 3 item names + `+N more`; clicking any group filters the list with explicit filter intent. */
function FailureGroupList({
  t,
  groups,
  onFilter,
}: {
  t: Dict;
  groups: readonly FailureGroup[];
  onFilter: (keys: string[]) => void;
}) {
  if (!groups.length) return null;
  return (
    <ul class="failures">
      {groups.map((group) => {
        const shownNames = group.names.slice(0, NAMES_SHOWN).map((name) => displayName(name));
        const rest = group.names.length - shownNames.length;
        const preview = rest > 0 ? `${shownNames.join(t.noticeNameSep)}${t.noticeNameSep}${t.noticeMore(rest)}` : shownNames.join(t.noticeNameSep);
        return (
          <li key={group.key}>
            <button type="button" class="failure-link" onClick={() => onFilter(group.itemKeys)}>
              <span class="failure-copy">
                <span class="failure-head-line">
                  <span class="failure-name">{group.label}</span>
                  <span class="failure-count">{group.count}</span>
                </span>
                <span class="failure-why">{preview}</span>
              </span>
              <span class="failure-chevron" aria-hidden="true">
                <Icon name="CaretRight" size={14} />
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

/** One action of a conversion: a button in the window's header, or an entry of its "⋯" menu. */
export interface Act {
  key: string;
  label: string;
  icon?: IconName;
  run: () => void;
  primary?: boolean;
  /** Stays a button on a phone, where the other secondary actions fold into "⋯":
   * Stop, while the full-screen window covers the list's own Stop. */
  keep?: boolean;
  title?: string;
  disabled?: boolean;
  busy?: boolean;
  /** Download's formats (.md, .json, .zip): a split button whose caret lists them. */
  menu?: DownloadEntry[];
}

/** What a conversion offers: shown as buttons, the rest in "⋯", and Delete (confirmed) last. */
export interface ActSet {
  shown: Act[];
  more: Act[];
  danger: MenuDanger | null;
}

/** An item's actions. Preview and Compare are the window's tabs, not actions.
 * `archiveFileCount`: when known (`number`), omits `.zip` unless downloadable archive count > 1 (P3);
 * when `null | undefined` (not yet loaded), keeps the header entry until the result loads. */
export function itemActs(
  ctx: InspectorContext,
  item: SessionItem,
  actions: ItemActionsApi,
  archiveFileCount?: number | null,
): ActSet {
  const { t } = ctx;
  const busy = ctx.busy.has(item.key);
  const previewable = isPreviewable(item);
  const retryable = canRetry(item);
  const noModel = item.status === "error" && item.errorCode === "no_model_configured";
  const noBrowser = item.status === "error" && isBrowserMissing({ error: item.error, error_code: item.errorCode });
  const siteRefusal = item.status === "error" && !noBrowser && isSiteRefusal({ error: item.error, error_code: item.errorCode, kind: item.kind });
  const relayEligible =
    item.status === "error" &&
    canRelayManually({ error: item.error, error_code: item.errorCode, kind: item.kind }) &&
    item.kind === "url" &&
    /^https?:\/\//i.test(item.name) &&
    !item.name.includes("REDACTED") &&
    isDesktopRelayAvailable() &&
    Boolean(actions.openRelay);
  const imageOnly = item.skipped && item.skipReason === "image_only";
  const shown: Act[] = [];
  const more: Act[] = [];
  if (previewable && item.output) {
    const output = item.output;
    const menu: DownloadEntry[] = [{ key: "dl-md", label: t.downloadMarkdown, ext: ".md", icon: "MarkdownLogo", run: () => actions.download(item, output) }];
    if (item.status === "done" && ctx.documentJson) menu.push({ key: "dl-json", label: t.downloadJson, ext: ".json", icon: "BracketsCurly", run: () => actions.downloadJson(item) });
    const zip = actions.archive(item);
    const offerZip = zip !== null && (archiveFileCount == null || archiveFileCount > 1);
    if (offerZip) menu.push({ key: "dl-zip", label: t.downloadAllFiles, ext: ".zip", icon: "FileZip", run: zip });
    shown.push({ key: "download", label: t.downloadShort, icon: "DownloadSimple", run: () => actions.download(item, output), menu });
  } else if (retryable && !noModel && !noBrowser && !relayEligible && !imageOnly) {
    shown.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", primary: true, disabled: busy, busy, run: () => actions.retry(item) });
  }
  if (relayEligible && actions.openRelay) {
    shown.push({ key: "relay", label: t.openRelayAction, icon: "Globe", primary: true, run: () => actions.openRelay?.(item.name, item) });
    if (retryable) {
      more.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", disabled: busy, busy, run: () => actions.retry(item) });
    }
    if (noBrowser && ctx.browserSettings && actions.openConfig) {
      more.push({ key: "browser", label: t.setupBrowserAction, icon: "Globe", run: actions.openConfig });
    }
    if (actions.openCookieImport) {
      more.push({
        key: "cookie-import",
        label: t.importCookiesAction,
        icon: "Key",
        run: () => actions.openCookieImport?.(extractBaseDomain(item.name) ?? undefined),
      });
    }
  } else if (noBrowser && retryable && ctx.browserSettings && actions.openConfig) {
    shown.push({ key: "browser", label: t.setupBrowserAction, icon: "Globe", primary: true, run: actions.openConfig });
    more.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", disabled: busy, busy, run: () => actions.retry(item) });
  } else if (noBrowser && retryable) {
    shown.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", primary: true, disabled: busy, busy, run: () => actions.retry(item) });
  }
  if (siteRefusal && ctx.browserSettings && actions.openConfig) {
    more.push({ key: "live-browser", label: t.useLiveBrowserAction, icon: "PlugsConnected", run: actions.openConfig });
  }
  if (noModel && retryable && ctx.admin) {
    shown.push({ key: "models", label: t.addModelAction, icon: "Cpu", primary: true, run: actions.openModels });
    more.push({ key: "plain", label: t.retryPlain, icon: "ArrowCounterClockwise", disabled: busy, run: () => actions.retryPlain(item) });
  } else if (noModel && retryable) {
    shown.push({ key: "plain", label: t.retryPlain, icon: "ArrowCounterClockwise", primary: true, disabled: busy, run: () => actions.retryPlain(item) });
  }
  if (imageOnly && retryable) {
    shown.push({ key: "ocr", label: t.enableOcr, icon: "Scan", primary: true, disabled: busy, run: () => actions.retryWithOcr(item) });
  }
  if (item.status !== "running" && item.status !== "queued") {
    more.push({ key: "reconvert", label: t.reconvert, title: t.reconvertItemTitle, icon: "Sliders", disabled: busy, run: () => actions.reconvert(item) });
  }
  const danger: MenuDanger | null =
    item.status !== "running" && item.status !== "queued"
      ? {
          label: t.deleteAction,
          title: t.deleteItemTitle(readable(item.name)),
          description: t.deleteItemDescription,
          confirmLabel: t.deletePermanently,
          cancelLabel: t.cancel,
          busyLabel: t.deleting,
          onConfirm: () => actions.remove(item),
        }
      : null;
  return { shown, more, danger };
}

export function ItemInspector({
  ctx,
  item,
  job,
  actions,
  peek = false,
  headingId = "insp-title",
}: {
  ctx: InspectorContext;
  item: SessionItem;
  job: ConvJob | undefined;
  actions: ItemActionsApi;
  /** In the peek window: its header carries the name, actions, and modal-level ActionError. */
  peek?: boolean;
  headingId?: string;
}) {
  const { t, locale } = ctx;
  const glyph = glyphOf(item);
  const elapsed = useElapsed(item.status === "running" ? item.startedAt : null);
  const needsFrontmatterStrategy =
    item.kind === "url" &&
    item.status === "done" &&
    !item.fetchStrategy &&
    !(item.fetchChain?.length) &&
    !(item.fetchAttempts?.length);
  const result = needsFrontmatterStrategy ? cachedExcerpt(resultKey(item)) : null;
  const [, rerender] = useState(0);
  // Legacy backends omit API strategy fields; quietly load excerpt once to read frontmatter fetch_strategy.
  useEffect(() => {
    if (!needsFrontmatterStrategy || !isPreviewable(item) || result) return;
    let stale = false;
    loadExcerpt(item, ctx.excerpts).then(
      () => !stale && rerender((value) => value + 1),
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [resultKey(item), needsFrontmatterStrategy]);
  const failed = isFailed(item);
  const errorPayload = {
    error: item.rerunFailure?.error ?? item.error,
    error_code: item.rerunFailure?.error_code ?? item.errorCode,
    kind: item.kind,
  };
  const problem = failed || item.rerunFailure ? itemErrorText(locale, errorPayload) : null;
  const recoveryHint =
    problem && item.kind === "url"
      ? itemRecoveryHint(locale, errorPayload, {
          desktopRelay: isDesktopRelayAvailable(),
          clipInbox: Boolean(ctx.clipInbox),
          browserSettings: Boolean(ctx.browserSettings),
        })
      : null;
  const notices = useMemo(() => groupNotices(noticeEntries(item)), [item.warnings, item.key, item.name]);
  const kept = keptUntil(ctx, item.finishedAt);
  const kpiPlan = kpisForItem(item, job, { elapsed, kept });
  const url = item.kind === "url" && /^https?:\/\//i.test(item.name) ? item.name : null;
  const frontmatterStrategy = useMemo(() => {
    if (!needsFrontmatterStrategy || !result) return null;
    const fm = parseFrontMatter(splitFrontmatter(result.markdown).frontmatter);
    return fm?.fields.find(([key]) => key === "fetch_strategy")?.[1] ?? null;
  }, [needsFrontmatterStrategy, result]);
  const strategy = useMemo(
    () => resolveItemStrategy(item, frontmatterStrategy),
    [item.kind, item.status, item.error, item.fetchStrategy, item.fetchChain, item.fetchAttempts, frontmatterStrategy],
  );
  const failedStrategySteps = useMemo(
    () => (failed && strategy?.failed ? strategySteps(locale, strategy) : null),
    [failed, strategy, locale],
  );
  const request = requestOf(ctx, {
    inputs: [item.name],
    options: item.options ?? job?.options,
    settings: item.settings ?? (item.options ? null : job?.settings),
    url: item.kind === "url",
    origin: job?.origin ?? "web",
  });
  const [requestOpen, toggleRequest] = useRequestOpen();
  const statusLabel = itemStatusLabel(t, item, glyph);
  const stateHint = itemStateHint(t, item, glyph);
  const legacyOptions = !request ? optionsText(t, { options: item.options ?? job?.options }) : "";

  const costUnknown = kpiPlan.cost.kind === "unknown" && kpiPlan.costPhase === "amount";
  const costNumeric = kpiPlan.costPhase === "amount" && (kpiPlan.cost.kind === "complete" || kpiPlan.cost.kind === "partial");
  const costLabel = itemCostText(t, item);

  const kpiCells: KpiCell[] = [
    {
      key: "status",
      label: t.kpiStatus,
      tone: glyph,
      title: statusLabel,
      value: (
        <>
          <StatusGlyph glyph={glyph} />
          <span class="insp-kpi-text">{statusLabel}</span>
        </>
      ),
    },
  ];
  if (kpiPlan.durationMs !== null) {
    kpiCells.push({
      key: "duration",
      label: t.kpiDuration,
      numeric: true,
      value: <Duration t={t} ms={kpiPlan.durationMs} />,
    });
  }
  if (kpiPlan.showCost) {
    kpiCells.push({
      key: "cost",
      label: t.factCost,
      tone: costUnknown ? "unknown" : "default",
      title: costLabel,
      value: (
        <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"}>
          {costLabel}
        </span>
      ),
    });
  }
  if (kpiPlan.kept) {
    kpiCells.push({
      key: "kept",
      label: t.factKept,
      numeric: true,
      value: kpiPlan.kept,
    });
  }

  return (
    <section class={peek ? "insp is-peek" : "insp"} aria-labelledby={peek ? undefined : headingId}>
      {!peek && <ActionError t={t} failure={ctx.failure?.key === item.key ? ctx.failure : null} />}
      {!peek && (
        <header class="insp-head">
          <h2 id={headingId} class="insp-title">
            <StatusGlyph glyph={glyph} label={statusWord(t, glyph)} />
            <span class="insp-name">{readable(item.name)}</span>
          </h2>
        </header>
      )}
      <div class="insp-stack">
        <KpiStrip cells={kpiCells} />

        {stateHint && <p class="insp-state-hint">{stateHint}</p>}

        <div class="insp-card">
          <dl class="insp-rows">
            <div class="insp-row">
              <dt>{t.factSource}</dt>
              <dd>
                {url ? (
                  <a
                    class="text-link fact-link"
                    href={url}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={(event) => actions.openSourcePage?.(url, event)}
                  >
                    {readable(url)}
                    <span class="sr-only"> {t.opensNewTab}</span>
                  </a>
                ) : (
                  <span class="fact-name">{readable(item.name)}</span>
                )}
                {item.sizeBytes !== null && <span class="fact-dim"> {fmtBytes(item.sizeBytes)}</span>}
              </dd>
            </div>
            {(item.models.length > 0 || (item.llmEnhanced && kpiPlan.cost.kind !== "none")) && (
              <div class="insp-row">
                <dt>{t.factModels}</dt>
                <dd class="mono">{item.models.length ? item.models.join(", ") : t.modelsNotReported}</dd>
              </div>
            )}
            {!request && legacyOptions && (
              <div class="insp-row">
                <dt>{t.factOptions}</dt>
                <dd>{legacyOptions}</dd>
              </div>
            )}
            {item.finishedAt && (
              <div class="insp-row">
                <dt>{t.factFinished}</dt>
                <dd class="insp-val-num">{fmtWhen(item.finishedAt, locale)}</dd>
              </div>
            )}
            {strategy && (
              <div class="insp-row is-strategy">
                <dt>{t.factStrategy}</dt>
                <dd class="insp-val-strategy">
                  <StrategyFact t={t} locale={locale} strategy={strategy} />
                </dd>
              </div>
            )}
          </dl>
          {request && (
            <div class="insp-card-req">
              <button
                type="button"
                class="insp-req-btn"
                aria-expanded={requestOpen}
                aria-controls={requestOpen ? `${headingId}-request` : undefined}
                onClick={toggleRequest}
              >
                <span class="insp-req-label">
                  <Icon name="Terminal" size={14} />
                  <span>{t.requestParamsLabel}</span>
                </span>
                <span class="req-caret" aria-hidden="true">
                  <Icon name="CaretDown" size={12} />
                </span>
              </button>
              {requestOpen && <RequestStrip t={t} view={request} id={`${headingId}-request`} />}
            </div>
          )}
        </div>

        {job?.persistenceError && (
          <div class="insp-diag is-error is-banner" role="alert">
            <StatusGlyph glyph="failed" />
            <span>{persistenceText(locale, job.persistenceError).text}</span>
          </div>
        )}

        {problem && (
          <div class={failed ? "insp-diag is-error" : "insp-diag is-error is-retained"}>
            <div class="insp-diag-body">
              <p class="insp-diag-title">
                {item.rerunFailure && !failed ? t.rerunRetained(item.rerunFailure.operation) : t.failureReasonHeading}
              </p>
              <p class="insp-diag-text">{problem.text}</p>
              {recoveryHint && <p class="insp-diag-hint">{recoveryHint}</p>}
              {failedStrategySteps && (
                <StrategyStepsList t={t} steps={failedStrategySteps} heading={t.strategyChainFailedHeading} />
              )}
              {problem.formats && (
                <details class="notice-details">
                  <summary>{t.supportedFormats}</summary>
                  <p class="formats">{problem.formats}</p>
                </details>
              )}
              {problem.detail && (
                <details class="notice-details">
                  <summary>{t.notificationDetails}</summary>
                  <p class="raw">{problem.detail}</p>
                </details>
              )}
            </div>
          </div>
        )}

        {notices.length > 0 && (
          <section class="insp-diag is-warn" aria-labelledby={`${headingId}-notices`}>
            <div class="insp-diag-head">
              <h3 id={`${headingId}-notices`} class="insp-diag-heading">
                <span class="insp-diag-icon" aria-hidden="true">
                  <Icon name="Warning" size={14} />
                </span>
                <span>{t.noticesTitle}</span>
              </h3>
            </div>
            <NoticeList t={t} groups={notices} docsUrl={ctx.docsUrl} where={false} />
          </section>
        )}
      </div>
    </section>
  );
}

export function fmtWhen(value: string, locale: Locale): string {
  const ms = timestampMs(value);
  if (ms === null) return fmtDateTime(value);
  return new Intl.DateTimeFormat(localeTag(locale), { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(ms));
}

type StripState = "done" | "failed" | "skipped" | "stopped" | "running" | "queued";

function keysForStripState(items: readonly SessionItem[], kind: StripState): string[] {
  return items
    .filter((item) => {
      if (kind === "running") return item.status === "running";
      if (kind === "queued") return item.status === "queued";
      if (kind === "stopped") return isStopped(item);
      if (kind === "failed") return isFailed(item);
      if (kind === "skipped") return item.status === "done" && item.skipped && !isStopped(item);
      return item.status === "done" && !item.skipped;
    })
    .map((item) => item.key);
}

/** Strict 6-state progress strip (skipped strictly separated from done) with optional click-to-filter legend. */
function ProgressStrip({
  t,
  items,
  meta,
  onPick,
}: {
  t: Dict;
  items: SessionItem[];
  meta?: ComponentChildren;
  onPick?: (keys: string[]) => void;
}) {
  const tally = counts(items);
  const parts: [StripState, number, string][] = [
    ["done", tally.done, t.statusDone],
    ["failed", tally.failed, t.statusFailed],
    ["skipped", tally.skipped, t.statusSkipped],
    ["stopped", tally.stopped, t.statusStopped],
    ["running", tally.running, t.statusRunning],
    ["queued", tally.queued, t.statusQueued],
  ];
  const visible = parts.filter(([, n]) => n > 0);
  return (
    <div class="insp-progress-card">
      <div class="insp-progress-head">
        {meta && <div class="insp-progress-meta">{meta}</div>}
        <div class="strip-legend">
          {visible.map(([kind, n, word]) =>
            onPick ? (
              <button
                key={kind}
                type="button"
                class={`legend-${kind} legend-btn`}
                onClick={() => onPick(keysForStripState(items, kind))}
              >
                <i aria-hidden="true" />
                {n} {word}
              </button>
            ) : (
              <span key={kind} class={`legend-${kind}`}>
                <i aria-hidden="true" />
                {n} {word}
              </span>
            ),
          )}
        </div>
      </div>
      <div class="strip" role="img" aria-label={visible.map(([, n, word]) => `${n} ${word}`).join(", ")}>
        {visible.map(([kind, n]) => (
          <span key={kind} class={`strip-${kind}`} style={{ flexGrow: n }} />
        ))}
      </div>
    </div>
  );
}

export function JobInspector({
  ctx,
  job,
  items,
  actions,
  peek = false,
  headingId = "insp-title",
  onShowItems,
}: {
  ctx: InspectorContext;
  job: ConvJob;
  items: SessionItem[];
  actions: JobActionsApi;
  peek?: boolean;
  headingId?: string;
  onShowItems: (keys: string[], opts?: ShowItemsOptions) => void;
}) {
  const { t, locale } = ctx;
  const label = submissionLabel(job, items, ctx.labelWords);
  const notices = useMemo(
    () => groupNotices(items.flatMap((item) => noticeEntries(item, { includeRerun: true }))),
    [items],
  );
  const failureGroups = useMemo(() => groupFailures(items, locale), [items, locale]);
  const mix = useMemo(() => strategyMix(items), [items]);
  const kept = keptUntil(ctx, job.finishedAt);
  const plan = kpisForJob(job, items, { kept });
  const { tally, running } = plan;
  const costNumeric = plan.costPhase === "amount" && (plan.cost.kind === "complete" || plan.cost.kind === "partial");
  const costUnknown = plan.cost.kind === "unknown" && plan.costPhase === "amount";
  const costLabel = totalCostText(t, items, plan.cost);

  const ran = sharedRun(items) ?? { options: job.options, settings: job.settings };
  const apart = ranApart(items);
  const preset = presetOf(ran.options);
  const request =
    job.origin === "cli" && !ran.settings
      ? null
      : batchRequestView(items, job.label, ran.options, ran.settings, ctx.presets) ??
        requestOf(ctx, { inputs: [], options: ran.options, settings: ran.settings, url: items.some((item) => item.kind === "url"), origin: job.origin });
  const requestNote = apart ? t.requestApart : undefined;
  const legacyOptions = !request ? optionsText(t, { options: ran.options }) : "";
  const hasCardRows = Boolean(legacyOptions) || job.origin === "cli" || Boolean(job.finishedAt && !running) || mix !== null;
  const [requestOpen, toggleRequest] = useRequestOpen();

  const kpiCells: KpiCell[] = [
    {
      key: "status",
      label: t.kpiStatus,
      numeric: true,
      tone: running ? "running" : plan.allDone ? "done" : tally.failed > 0 ? "failed" : "default",
      value: `${tally.done} / ${tally.total}`,
    },
  ];
  if (plan.durationMs !== null) {
    kpiCells.push({
      key: "duration",
      label: t.kpiDuration,
      numeric: true,
      value: <Duration t={t} ms={plan.durationMs} />,
    });
  }
  if (plan.showCost) {
    kpiCells.push({
      key: "cost",
      label: t.factCost,
      tone: costUnknown ? "unknown" : "default",
      title: costLabel,
      value: (
        <>
          <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"}>
            {costLabel}
          </span>
          {plan.cost.kind === "unknown" && plan.cost.unknownItems > 0 && (
            <span class="fact-dim"> · {t.costUnknownItems(plan.cost.unknownItems)}</span>
          )}
        </>
      ),
    });
  }
  if (plan.kept) {
    kpiCells.push({
      key: "kept",
      label: t.factKept,
      numeric: true,
      value: plan.kept,
    });
  }

  return (
    <section class={peek ? "insp is-peek" : "insp"} aria-labelledby={peek ? undefined : headingId}>
      {!peek && <ActionError t={t} failure={ctx.failure?.key === `job:${job.jobId}` ? ctx.failure : null} />}
      {!peek && (
        <header class="insp-head">
          <h2 id={headingId} class="insp-title">
            <span class="insp-name">{label}</span>
          </h2>
        </header>
      )}
      <div class="insp-stack">
        <ProgressStrip
          t={t}
          items={items}
          onPick={(keys) => keys.length > 0 && onShowItems(keys, { filterOnly: true })}
          meta={
            <>
              <Icon name="Files" size={14} />
              <span>
                {t.itemsCount(items.length)}
                {preset && ` · ${t.presetName(preset)}`}
              </span>
            </>
          }
        />

        <KpiStrip cells={kpiCells} />

        {(hasCardRows || request) && (
          <div class="insp-card">
            {hasCardRows && (
              <dl class="insp-rows">
                {legacyOptions && (
                  <div class="insp-row">
                    <dt>{t.factOptions}</dt>
                    <dd>{legacyOptions}</dd>
                  </div>
                )}
                {job.origin === "cli" && (
                  <div class="insp-row">
                    <dt>{t.factOrigin}</dt>
                    <dd>{t.originCliLong}</dd>
                  </div>
                )}
                {job.finishedAt && !running && (
                  <div class="insp-row">
                    <dt>{t.factFinished}</dt>
                    <dd class="insp-val-num">{fmtWhen(job.finishedAt, locale)}</dd>
                  </div>
                )}
                {mix && (
                  <div class="insp-row">
                    <dt>{t.factStrategy}</dt>
                    <dd class="insp-strategy-mix">
                      {mix.entries.map((entry) => (
                        <span key={entry.strategy} class="insp-mix-pill">
                          {strategyDisplayName(t, entry.strategy)} ×{entry.count}
                        </span>
                      ))}
                      {mix.fallbackCount > 0 && (
                        <span class="insp-mix-pill is-fallback">{t.strategyMixFallback(mix.fallbackCount)}</span>
                      )}
                      {mix.failedCount > 0 && (
                        <span class="insp-mix-pill is-failed">{t.strategyMixFailed(mix.failedCount)}</span>
                      )}
                    </dd>
                  </div>
                )}
              </dl>
            )}
            {request && (
              <div class={hasCardRows ? "insp-card-req" : "insp-card-req is-solo"}>
                <button
                  type="button"
                  class="insp-req-btn"
                  aria-expanded={requestOpen}
                  aria-controls={requestOpen ? `${headingId}-request` : undefined}
                  onClick={toggleRequest}
                >
                  <span class="insp-req-label">
                    <Icon name="Terminal" size={14} />
                    <span>{t.requestParamsLabel}</span>
                  </span>
                  <span class="req-caret" aria-hidden="true">
                    <Icon name="CaretDown" size={12} />
                  </span>
                </button>
                {requestOpen && <RequestStrip t={t} view={request} id={`${headingId}-request`} note={requestNote} />}
              </div>
            )}
          </div>
        )}

        {job.persistenceError && (
          <div class="insp-diag is-error is-banner" role="alert">
            <StatusGlyph glyph="failed" />
            <span>{persistenceText(locale, job.persistenceError).text}</span>
          </div>
        )}

        {failureGroups.length > 0 && (
          <section class="insp-diag is-error" aria-labelledby={`${headingId}-failed`}>
            <div class="insp-diag-head">
              <h3 id={`${headingId}-failed`} class="insp-diag-heading">
                <StatusGlyph glyph="failed" />
                <span>{t.failedHeading(tally.failed)}</span>
              </h3>
            </div>
            <FailureGroupList
              t={t}
              groups={failureGroups}
              onFilter={(keys) => onShowItems(keys, { filterOnly: true })}
            />
          </section>
        )}

        {notices.length > 0 && (
          <section class="insp-diag is-warn" aria-labelledby={`${headingId}-notices`}>
            <div class="insp-diag-head">
              <h3 id={`${headingId}-notices`} class="insp-diag-heading">
                <span class="insp-diag-icon" aria-hidden="true">
                  <Icon name="Warning" size={14} />
                </span>
                <span>{t.noticeKinds(notices.length)}</span>
              </h3>
            </div>
            <NoticeList
              t={t}
              groups={notices}
              docsUrl={ctx.docsUrl}
              where
              onShow={(group) => onShowItems(group.items, { filterOnly: true })}
              onOpen={(key) => actions.select(key)}
            />
          </section>
        )}

        {tally.stopped > 0 && <p class="insp-state-hint">{t.stoppedCount(tally.stopped)}</p>}
      </div>
    </section>
  );
}

/** Stop for a submission whose items still wait: shown wherever its window covers the list's Stop. */
export function stopAct(ctx: InspectorContext, jobId: string, actions: Pick<JobActionsApi, "stop">): Act {
  const busy = ctx.busy.has(`job:${jobId}`);
  return { key: "stop", label: ctx.t.stopRemaining, title: ctx.t.stopTitle, icon: "Stop", keep: true, disabled: busy, busy, run: () => actions.stop(jobId) };
}

/** A submission's actions: its archive, a retry of what failed, Stop while items wait, Delete. */
export function jobActs(ctx: InspectorContext, job: ConvJob, items: SessionItem[], actions: JobActionsApi): ActSet {
  const { t } = ctx;
  const retryable = items.filter((item) => (isFailed(item) || isStopped(item)) && canRetry(item)).length;
  const waiting = items.some((item) => item.status === "queued" && item.operation === "convert");
  const running = job.status === "running";
  const busy = ctx.busy.has(`job:${job.jobId}`);
  const shown: Act[] = [];
  const more: Act[] = [];
  if (retryable > 0)
    shown.push({ key: "retry-failed", label: t.retryFailedN(retryable), icon: "ArrowCounterClockwise", primary: true, disabled: busy, busy, run: () => actions.retryFailed(job.jobId) });
  if (!running) shown.push({ key: "zip", label: t.downloadAllZip, icon: "DownloadSimple", run: () => actions.zip(job.jobId) });
  if (!running && items.length > 0 && actions.reconvert)
    more.push({ key: "reconvert", label: t.reconvert, icon: "Sliders", disabled: busy, run: () => actions.reconvert?.(job.jobId) });
  if (waiting && ctx.cancel) shown.push(stopAct(ctx, job.jobId, actions));
  const danger: MenuDanger | null = running
    ? null
    : {
        label: t.deleteAction,
        title: t.deleteSubmissionTitle(items.length),
        description: t.deleteItemDescription,
        confirmLabel: t.deletePermanently,
        cancelLabel: t.cancel,
        busyLabel: t.deleting,
        onConfirm: () => actions.remove(job.jobId),
      };
  return { shown, more, danger };
}

/** Nothing selected: what the whole list adds up to, and what needs a look (A4). */
export function Overview({
  ctx,
  items,
  peek = false,
  onShowItems,
}: {
  ctx: InspectorContext;
  items: SessionItem[];
  peek?: boolean;
  onShowItems: (keys: string[], opts?: ShowItemsOptions) => void;
}) {
  const { t, locale } = ctx;
  const notices = useMemo(
    () => groupNotices(items.flatMap((item) => noticeEntries(item, { includeRerun: true }))),
    [items],
  );
  const failureGroups = useMemo(() => groupFailures(items, locale), [items, locale]);
  const plan = kpisForOverview(items);
  const { tally } = plan;
  const costNumeric = plan.costPhase === "amount" && (plan.cost.kind === "complete" || plan.cost.kind === "partial");
  const costUnknown = plan.cost.kind === "unknown" && plan.costPhase === "amount";
  const costLabel = totalCostText(t, items, plan.cost);

  if (!items.length) return <div class="insp is-empty"><p>{t.overviewEmpty}</p></div>;

  const kpiCells: KpiCell[] = [
    {
      key: "done",
      label: t.statusDone,
      numeric: true,
      tone: plan.allDone ? "done" : "default",
      value: `${tally.done} / ${tally.total}`,
    },
    {
      key: "failed",
      label: t.statusFailed,
      numeric: true,
      tone: tally.failed > 0 ? "failed" : "default",
      value: tally.failed > 0 ? tally.failed : <span class="insp-kpi-muted">0</span>,
    },
    {
      key: "notices",
      label: t.filterNotices,
      numeric: true,
      tone: tally.notices > 0 ? "unknown" : "default",
      value: tally.notices > 0 ? tally.notices : <span class="insp-kpi-muted">0</span>,
    },
  ];
  if (tally.skipped > 0) {
    kpiCells.push({
      key: "skipped",
      label: t.statusSkipped,
      numeric: true,
      tone: "skipped",
      value: tally.skipped,
    });
  }
  if (plan.showCost) {
    kpiCells.push({
      key: "cost",
      label: t.factCost,
      tone: costUnknown ? "unknown" : "default",
      title: costLabel,
      value: (
        <>
          <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"}>
            {costLabel}
          </span>
          {plan.cost.kind === "unknown" && plan.cost.unknownItems > 0 && (
            <span class="fact-dim"> · {t.costUnknownItems(plan.cost.unknownItems)}</span>
          )}
        </>
      ),
    });
  }

  return (
    <section class={peek ? "insp is-overview is-peek" : "insp is-overview"} aria-labelledby={peek ? undefined : "overview-title"}>
      {!peek && (
        <header class="insp-head">
          <h2 id="overview-title" class="insp-title">
            <span class="insp-name">{t.overviewTitle}</span>
          </h2>
        </header>
      )}
      <div class="insp-stack">
        <ProgressStrip
          t={t}
          items={items}
          meta={<span>{t.itemsCount(items.length)}</span>}
          onPick={(keys) => keys.length > 0 && onShowItems(keys, { filterOnly: true })}
        />

        <KpiStrip cells={kpiCells} />

        {failureGroups.length > 0 && (
          <section class="insp-diag is-error" aria-labelledby="overview-failed">
            <div class="insp-diag-head">
              <h3 id="overview-failed" class="insp-diag-heading">
                <StatusGlyph glyph="failed" />
                <span>{t.failedHeading(tally.failed)}</span>
              </h3>
            </div>
            <FailureGroupList
              t={t}
              groups={failureGroups}
              onFilter={(keys) => onShowItems(keys, { filterOnly: true })}
            />
          </section>
        )}

        {notices.length > 0 && (
          <section class="insp-diag is-warn" aria-labelledby="overview-notices">
            <div class="insp-diag-head">
              <h3 id="overview-notices" class="insp-diag-heading">
                <span class="insp-diag-icon" aria-hidden="true">
                  <Icon name="Warning" size={14} />
                </span>
                <span>{t.noticeKinds(notices.length)}</span>
              </h3>
            </div>
            <NoticeList
              t={t}
              groups={notices}
              docsUrl={ctx.docsUrl}
              where
              onShow={(group) => onShowItems(group.items, { filterOnly: true })}
              onOpen={(key) => onShowItems([key])}
            />
          </section>
        )}
      </div>
    </section>
  );
}

export { costState };
