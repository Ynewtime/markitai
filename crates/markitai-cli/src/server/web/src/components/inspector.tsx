// The inspector (A3): what one conversion is, in plain words, as the Details
// tab of the peek window. For an item: its state, facts (source, output,
// models, cost, when), notices grouped by kind, and the start of the result.
// For a submission: its progress, facts and the notices of all its items (A4).
// The summary of everything listed is the Overview. The actions are an action
// set the window's header draws: the one or two that matter, the rest in "⋯".
import type { ComponentChildren } from "preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { fetchBlob, filePath, imagePath } from "../api/client.ts";
import { hasToken } from "../api/token.ts";
import type { ItemResult, JobOptions, JobSettings } from "../api/types.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { isBrowserMissing, isSiteRefusal, itemErrorText, persistenceText } from "../i18n/errors.ts";
import { isDesktopRelayAvailable } from "../lib/page-capture.ts";
import { extractBaseDomain } from "../lib/relay-session.ts";
import { counts, isFailed, isStopped, presetOf, submissionLabel, type ConvJob, type LabelWords } from "../lib/conversions.ts";
import { costState, fmtUsd, itemCost, itemCostPhase, totalCost, totalCostPhase, type CostState } from "../lib/cost.ts";
import { basename, displayName, fmtBytes, fmtDateTime, fmtDay, localeTag, readable, timestampMs } from "../lib/format.ts";
import { cardFacts, parseFrontMatter } from "../lib/frontmatter.ts";
import { FrontCard } from "./front-matter.tsx";
import { loadArtifactImages, renderMarkdown, splitFrontmatter, type ImageLoads } from "../lib/markdown.ts";
import { docsPage } from "../lib/docs.ts";
import { drawDiagrams } from "../lib/diagram.ts";
import { typeset } from "../lib/math.ts";
import { groupNotices, type NoticeGroup, noticeEntries } from "../lib/notices.ts";
import { copyText } from "../lib/clipboard.ts";
import type { PresetTable } from "../lib/options.ts";
import { openPreviewAs, readRequestOpen, storeRequestOpen } from "../lib/peek-pref.ts";
import { batchRequestView, ranApart, requestView, sharedRun, wrapUnits, type RequestView } from "../lib/request.ts";
import { cachedExcerpt, loadExcerpt, resultKey, sourceStart } from "../lib/results.ts";
import { canRetry, isPreviewable, type SessionItem } from "../lib/session.ts";
import type { MenuDanger } from "./action-menu.tsx";
import { FileName } from "./file-name.tsx";
import { HelpTooltip } from "./help-tooltip.tsx";
import { Duration, type Glyph, glyphOf, StatusGlyph, statusWord, useElapsed } from "./item-bits.tsx";
import type { IconName } from "./icon-paths.ts";
import { Icon } from "./icons.tsx";
import { resolveItemStrategy, strategyTooltipSummary } from "../lib/fetch-strategy.ts";
import type { DownloadEntry } from "./pick-menu.tsx";
import { Skeleton } from "./skeleton.tsx";

type Described = { text: string; detail: string };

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
  compare: boolean;
  cancel: boolean;
  retentionDays: number | null;
  /** The token may open Models (v1.13: not a user token; v1.15: a user token too, for its own models). */
  admin: boolean;
  /** Admin session on a backend exposing `/api/settings/browser*` (`features.browser_settings`). */
  browserSettings?: boolean;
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

/** Rendered or Source for the start of a result: Rendered unless chosen otherwise on this page. */
type StartView = "rendered" | "source";
let startView: StartView = "rendered";

/** The first blocks of a result, with the item's own pictures as small figures, or (Source) its
 * first lines as written. Either card opens Preview in the same view, Rendered or Source. */
function Excerpt({ ctx, item, headingId, onOpen }: { ctx: InspectorContext; item: SessionItem; headingId: string; onOpen: () => void }) {
  const { t } = ctx;
  const [view, setView] = useState<StartView>(startView);
  const choose = (value: StartView) => {
    startView = value;
    setView(value);
  };
  // Only a Markdown text has a source to show; another output keeps the plain heading.
  const markdown = /\.md$/i.test(item.output ?? "");
  const key = resultKey(item);
  const [result, setResult] = useState<ItemResult | null>(() => cachedExcerpt(key));
  const [error, setError] = useState<unknown>(null);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const known = cachedExcerpt(key);
    setResult(known);
    setError(null);
    if (known) return;
    let stale = false;
    loadExcerpt(item, ctx.excerpts).then(
      (value) => !stale && setResult(value),
      (reason: unknown) => !stale && setError(reason),
    );
    return () => {
      stale = true;
    };
  }, [key]);
  const split = useMemo(() => (result ? splitFrontmatter(result.markdown) : null), [result]);
  const front = useMemo(() => cardFacts(parseFrontMatter(split?.frontmatter ?? null), split?.body ?? ""), [split]);
  const source = useMemo(() => (result && markdown ? sourceStart(result) : null), [result, markdown]);
  useEffect(() => {
    const target = body.current;
    if (!target || !split || !result) return;
    let stale = false;
    let loads: ImageLoads | null = null;
    const placeholder = (alt: string) => t.imagePlaceholder(alt || t.imageUnavailable);
    // About a screenful: cut at a blank line near 1,800 characters.
    const text = split.body.trimStart();
    const cut = text.length > 1800 ? text.slice(0, Math.max(text.lastIndexOf("\n\n", 1800), 600)) : text;
    renderMarkdown(cut, {
      documentPath: item.output ?? "",
      artifacts: result.artifacts,
      imageURL: (path) => (hasToken() ? null : imagePath(item.jobId, item.itemId, path)),
      fileURL: (path) => filePath(item.jobId, path),
      placeholder,
      fallbackAlt: t.figureFrom(readable(item.name)),
      tableLabel: t.tableAria,
      codeLabel: t.codeAria,
      taskCheckedLabel: t.taskChecked,
      taskUncheckedLabel: t.taskUnchecked,
      calloutTitle: t.calloutTitle,
    }).then(
      (fragment) => {
        if (stale) return;
        // Links inside an excerpt would compete with the excerpt's own action.
        for (const link of [...fragment.querySelectorAll("a")]) link.replaceWith(...link.childNodes);
        // The excerpt clips its own overflow: its few pictures load at once.
        for (const image of fragment.querySelectorAll("img")) image.setAttribute("loading", "eager");
        target.replaceChildren(fragment);
        void typeset(target);
        void drawDiagrams(target, t, { links: false });
        loads = loadArtifactImages(
          target,
          (path) => fetchBlob(imagePath(item.jobId, item.itemId, path)).then((file) => file.blob),
          (image) => {
            const span = document.createElement("span");
            span.className = "img-blocked";
            span.textContent = placeholder(image.getAttribute("alt") ?? "");
            image.replaceWith(span);
          },
          { limit: 2 },
        );
      },
      () => undefined,
    );
    return () => {
      stale = true;
      loads?.dispose();
    };
  }, [split, result, item.jobId, item.output, item.name, t]);
  const shownSource = markdown && view === "source";
  const head = markdown ? (
    <div class="start-head">
      <h3 id={headingId} class="sr-only">
        {t.resultStart}
      </h3>
      <span class="seg start-views" role="group" aria-label={t.startViews}>
        {(["rendered", "source"] as const).map((value) => (
          <button key={value} type="button" class={view === value ? "is-on" : undefined} aria-pressed={view === value} onClick={() => choose(value)}>
            {value === "rendered" ? t.rendered : t.source}
          </button>
        ))}
      </span>
      {source && (source.total !== null || shownSource) && (
        <span class="start-count">{shownSource ? t.startLines(source.lines.length, source.total) : t.startLines(source.total ?? 0, source.total)}</span>
      )}
    </div>
  ) : (
    <h3 id={headingId}>{t.resultStart}</h3>
  );
  if (error)
    return (
      <>
        {head}
        <p class="pane-note line-error">{ctx.describe(error).text}</p>
      </>
    );
  if (!result || !split)
    return (
      <>
        {head}
        <Skeleton label={t.loading} kind="list" />
      </>
    );
  return (
    <>
      {head}
      <div class="excerpt is-link">
        {/* The whole card opens Preview; its properties control stays above this button. */}
        <button
          type="button"
          class="excerpt-open"
          onClick={() => {
            openPreviewAs(shownSource ? "source" : "rendered");
            onOpen();
          }}
        >
          <span class="sr-only">{t.openInPreview}</span>
        </button>
        {/* Rendered stays drawn while Source shows, so switching back is immediate. */}
        <div hidden={shownSource}>
          {front && <FrontCard t={t} front={front} compact />}
          {/* A picture of the result's start: nothing in it is read or reached by the keyboard. */}
          <div ref={body} class="doc-body excerpt-body" aria-hidden="true" inert />
        </div>
        {shownSource && source && (
          <ol class="start-source" aria-hidden="true" inert>
            {source.lines.map((line, index) => (
              <li key={index} class={line.front ? "is-front" : undefined}>
                <span class="start-no">{index + 1}</span>
                <span class="start-text">{line.text}</span>
              </li>
            ))}
          </ol>
        )}
      </div>
    </>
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

/** An item's actions. Preview and Compare are the window's tabs, not actions. */
export function itemActs(ctx: InspectorContext, item: SessionItem, actions: ItemActionsApi): ActSet {
  const { t } = ctx;
  const busy = ctx.busy.has(item.key);
  const previewable = isPreviewable(item);
  const retryable = canRetry(item);
  const noModel = item.status === "error" && item.errorCode === "no_model_configured";
  const noBrowser = item.status === "error" && isBrowserMissing({ error: item.error });
  const siteRefusal = item.status === "error" && !noBrowser && isSiteRefusal({ error: item.error });
  const canRelay =
    siteRefusal &&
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
    if (zip) menu.push({ key: "dl-zip", label: t.downloadAllFiles, ext: ".zip", icon: "FileZip", run: zip });
    shown.push({ key: "download", label: t.downloadShort, icon: "DownloadSimple", run: () => actions.download(item, output), menu });
  }
  else if (retryable && !noModel && !noBrowser && !canRelay && !imageOnly)
    shown.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", primary: true, disabled: busy, busy, run: () => actions.retry(item) });
  if (canRelay && actions.openRelay) {
    shown.push({ key: "relay", label: t.openRelayAction, icon: "Globe", primary: true, run: () => actions.openRelay?.(item.name, item) });
    if (retryable) {
      more.push({ key: "retry", label: t.retryPlainVerb, icon: "ArrowCounterClockwise", disabled: busy, busy, run: () => actions.retry(item) });
    }
    if (actions.openCookieImport) {
      more.push({
        key: "cookie-import",
        label: t.importCookiesAction,
        icon: "Key",
        run: () => actions.openCookieImport?.(extractBaseDomain(item.name) ?? undefined),
      });
    }
  }
  if (noBrowser && retryable && ctx.browserSettings && actions.openConfig) {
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
  } else if (noModel && retryable) shown.push({ key: "plain", label: t.retryPlain, icon: "ArrowCounterClockwise", primary: true, disabled: busy, run: () => actions.retryPlain(item) });
  if (imageOnly && retryable) shown.push({ key: "ocr", label: t.enableOcr, icon: "Scan", primary: true, disabled: busy, run: () => actions.retryWithOcr(item) });
  // Enhance with LLM and Run again are Re-convert…, whose options start from this item's (LLM one switch there).
  if (item.status !== "running" && item.status !== "queued")
    more.push({ key: "reconvert", label: t.reconvert, title: t.reconvertItemTitle, icon: "Sliders", disabled: busy, run: () => actions.reconvert(item) });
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
  /** In the peek window: its header carries the name and the actions. */
  peek?: boolean;
  headingId?: string;
}) {
  const { t, locale } = ctx;
  const glyph = glyphOf(item);
  const elapsed = useElapsed(item.status === "running" ? item.startedAt : null);
  const result = cachedExcerpt(resultKey(item));
  const [, rerender] = useState(0);
  // The facts that come from the result (output size, images) appear once it is read.
  useEffect(() => {
    if (!isPreviewable(item) || result) return;
    let stale = false;
    loadExcerpt(item, ctx.excerpts).then(
      () => !stale && rerender((value) => value + 1),
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [resultKey(item)]);
  const artifacts = result?.artifacts ?? [];
  const output = item.output ? artifacts.find((artifact) => artifact.relpath === item.output) : undefined;
  const images = artifacts.filter((artifact) => /\.(png|jpe?g|gif|webp|avif|svg)$/i.test(artifact.relpath) && !artifact.relpath.includes("/screenshots/")).length;
  const shots = artifacts.filter((artifact) => artifact.relpath.includes("/screenshots/")).length;
  const base = item.llmEnhanced ? artifacts.find((artifact) => artifact.relpath.endsWith(".md") && !artifact.relpath.endsWith(".llm.md")) : undefined;
  const failed = isFailed(item);
  const problem = failed || item.rerunFailure ? itemErrorText(locale, { error: item.rerunFailure?.error ?? item.error, error_code: item.rerunFailure?.error_code ?? item.errorCode, kind: item.kind }) : null;
  const notices = useMemo(() => groupNotices(noticeEntries(item)), [item.warnings, item.key, item.name]);
  const cost = itemCost(item);
  const kept = keptUntil(ctx, item.finishedAt);
  const also = [
    base ? t.alsoBase(basename(base.relpath)) : null,
    images > 0 ? t.imagesSaved(images) : null,
    shots > 0 ? t.screenshotsSaved(shots) : null,
  ].filter(Boolean);
  const url = item.kind === "url" && /^https?:\/\//i.test(item.name) ? item.name : null;
  const frontmatterStrategy = useMemo(() => {
    if (item.kind !== "url" || item.status !== "done" || item.fetchStrategy || (item.fetchChain?.length ?? 0) > 0 || !result) return null;
    const fm = parseFrontMatter(splitFrontmatter(result.markdown).frontmatter);
    return fm?.fields.find(([key]) => key === "fetch_strategy")?.[1] ?? null;
  }, [result, item.kind, item.status, item.fetchStrategy, item.fetchChain]);
  const strategy = useMemo(() => resolveItemStrategy(item, frontmatterStrategy), [item.kind, item.status, item.fetchStrategy, item.fetchChain, frontmatterStrategy]);
  const strategyTip = useMemo(() => (strategy ? strategyTooltipSummary(t, strategy) : null), [t, strategy]);
  const request = requestOf(ctx, { inputs: [item.name], options: item.options ?? job?.options, settings: item.settings ?? (item.options ? null : job?.settings), url: item.kind === "url", origin: job?.origin ?? "web" });
  const [requestOpen, toggleRequest] = useRequestOpen();
  const statusLabel = itemStatusLabel(t, item, glyph);
  const stateHint = itemStateHint(t, item, glyph);
  const costPhase = itemCostPhase(item);
  const noModelConfigured = !ctx.llmReady && item.status === "done" && !item.llmEnhanced && !item.skipped;
  const costUnknown = cost.kind === "unknown" && costPhase === "amount";
  const costNumeric = costPhase === "amount" && (cost.kind === "complete" || cost.kind === "partial");
  const costLabel = itemCostText(t, item);
  const legacyOptions = !request ? optionsText(t, { options: item.options ?? job?.options }) : "";
  const durationMs = glyph === "running" ? elapsed : item.durationMs;
  const noticeCount = notices.reduce((sum, group) => sum + group.count, 0);
  return (
    <section class={peek ? "insp is-peek" : "insp"} aria-labelledby={peek ? undefined : headingId}>
      <ActionError t={t} failure={ctx.failure?.key === item.key ? ctx.failure : null} />
      {!peek && (
        <header class="insp-head">
          <h2 id={headingId} class="insp-title">
            <StatusGlyph glyph={glyph} label={statusWord(t, glyph)} />
            <span class="insp-name">{readable(item.name)}</span>
          </h2>
        </header>
      )}
      <div class="insp-stack">
        <div class="insp-kpis">
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.kpiStatus}</div>
            <div class={`insp-kpi-val is-${glyph}`} title={statusLabel}>
              <StatusGlyph glyph={glyph} />
              <span class="insp-kpi-text">{statusLabel}</span>
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.kpiDuration}</div>
            <div class="insp-kpi-val insp-kpi-num">
              {durationMs !== null ? <Duration t={t} ms={durationMs} /> : <span class="insp-kpi-muted">—</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.kpiLlmCost}</div>
            <div class={`insp-kpi-val${costUnknown && !noModelConfigured ? " is-unknown" : ""}`}>
              {noModelConfigured ? (
                <>
                  <span class="insp-kpi-text">{t.kpiLlmNotSet}</span>
                  {ctx.admin && (
                    <button type="button" class="inline-action insp-kpi-action" onClick={actions.openModels}>
                      {t.configureModels}
                    </button>
                  )}
                </>
              ) : (
                <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"} title={costLabel}>
                  {costLabel}
                </span>
              )}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factKept}</div>
            <div class="insp-kpi-val insp-kpi-num">
              {kept && job?.status !== "running" ? kept : <span class="insp-kpi-muted">—</span>}
            </div>
          </div>
        </div>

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
            {strategy && strategyTip && (
              <div class="insp-row">
                <dt>{t.factStrategy}</dt>
                <dd class="insp-val-strategy">
                  <HelpTooltip
                    text={strategyTip.srText}
                    content={
                      <div class="strategy-tip">
                        <div class="strategy-tip-head">{strategyTip.heading}</div>
                        <div class="strategy-tip-chain" aria-hidden="true">
                          {strategy.chain.map((step, index) => {
                            const isLast = index === strategy.chain.length - 1;
                            const stepClass = isLast
                              ? strategy.failed
                                ? "strategy-tip-step is-failed"
                                : "strategy-tip-step is-final"
                              : "strategy-tip-step";
                            return (
                              <span key={`${index}-${step}`} class="strategy-tip-entry">
                                {index > 0 && <span class="strategy-tip-arrow">→</span>}
                                <code class={stepClass}>{step}</code>
                              </span>
                            );
                          })}
                        </div>
                        <p class="strategy-tip-note">{strategyTip.note}</p>
                      </div>
                    }
                  >
                    {(describedBy) => (
                      <button
                        type="button"
                        class={`insp-strategy-chip${strategy.hadFallback ? " has-fallback" : ""}${strategy.failed ? " is-failed" : ""}`}
                        aria-describedby={describedBy}
                      >
                        <code class="insp-strategy-code">{strategy.finalStrategy}</code>
                        {strategy.failed && <span class="insp-strategy-tag is-failed">{t.strategyAttemptFailed}</span>}
                        {strategy.hadFallback && <span class="insp-strategy-meta">{t.strategySteps(strategy.chain.length)}</span>}
                        <span class="insp-strategy-icon" aria-hidden="true">
                          <Icon name="Info" size={12} />
                        </span>
                      </button>
                    )}
                  </HelpTooltip>
                </dd>
              </div>
            )}
            {item.output && (
              <div class="insp-row">
                <dt>{t.factOutput}</dt>
                <dd class="insp-val-output">
                  <span class="mono insp-output-name">
                    <FileName name={basename(item.output)} />
                  </span>
                  {output && <span class="fact-dim fact-size">{fmtBytes(output.size)}</span>}
                  {also.length > 0 && <span class="fact-dim">· {also.join(" · ")}</span>}
                </dd>
              </div>
            )}
            {!item.output && also.length > 0 && (
              <div class="insp-row">
                <dt>{t.factAlso}</dt>
                <dd>{also.join(" · ")}</dd>
              </div>
            )}
            {(item.models.length > 0 || (item.llmEnhanced && cost.kind !== "none")) && (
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
              <span class="insp-diag-badge">{noticeCount}</span>
            </div>
            <NoticeList t={t} groups={notices} docsUrl={ctx.docsUrl} where={false} />
          </section>
        )}
      </div>
      {isPreviewable(item) && (
        <section class="insp-section" aria-labelledby={`${headingId}-start`}>
          <Excerpt ctx={ctx} item={item} headingId={`${headingId}-start`} onOpen={() => actions.preview(item)} />
        </section>
      )}
    </section>
  );
}

export function fmtWhen(value: string, locale: Locale): string {
  const ms = timestampMs(value);
  if (ms === null) return fmtDateTime(value);
  return new Intl.DateTimeFormat(localeTag(locale), { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(ms));
}

/** Done, failed, converting and waiting, inside one calm header-and-track card. */
function ProgressStrip({ t, items, meta }: { t: Dict; items: SessionItem[]; meta?: ComponentChildren }) {
  const tally = counts(items);
  const parts: [string, number, string][] = [
    ["done", tally.done + tally.skipped, t.statusDone],
    ["failed", tally.failed, t.statusFailed],
    ["stopped", tally.stopped, t.statusStopped],
    ["running", tally.running, t.statusRunning],
    ["queued", tally.queued, t.statusQueued],
  ];
  return (
    <div class="insp-progress-card">
      <div class="insp-progress-head">
        {meta && <div class="insp-progress-meta">{meta}</div>}
        <p class="strip-legend" aria-hidden="true">
          {parts
            .filter(([, n]) => n > 0)
            .map(([kind, n, word]) => (
              <span key={kind} class={`legend-${kind}`}>
                <i />
                {n} {word}
              </span>
            ))}
        </p>
      </div>
      <div class="strip" role="img" aria-label={parts.filter(([, n]) => n > 0).map(([, n, word]) => `${n} ${word}`).join(", ")}>
        {parts.map(([kind, n]) => (n > 0 ? <span key={kind} class={`strip-${kind}`} style={{ flexGrow: n }} /> : null))}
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
  onShowItems: (keys: string[]) => void;
}) {
  const { t, locale } = ctx;
  const tally = counts(items);
  const label = submissionLabel(job, items, ctx.labelWords);
  const notices = useMemo(() => groupNotices(items.flatMap((item) => noticeEntries(item))), [items]);
  const cost = totalCost(items);
  const costPhase = totalCostPhase(items);
  const costNumeric = costPhase === "amount" && (cost.kind === "complete" || cost.kind === "partial");
  const costUnknown = cost.kind === "unknown" && costPhase === "amount";
  const costLabel = totalCostText(t, items, cost);
  const running = job.status === "running";
  const kept = keptUntil(ctx, job.finishedAt);
  // How the items last ran, which a retry changes for each, when they agree; else what was asked,
  // with a sentence under it when some of them ran with other options since.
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
  const hasCardRows = Boolean(legacyOptions) || job.origin === "cli";
  const noticeCount = notices.reduce((sum, group) => sum + group.count, 0);
  const [requestOpen, toggleRequest] = useRequestOpen();
  return (
    <section class={peek ? "insp is-peek" : "insp"} aria-labelledby={peek ? undefined : headingId}>
      <ActionError t={t} failure={ctx.failure?.key === `job:${job.jobId}` ? ctx.failure : null} />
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
          meta={
            <>
              <Icon name="Files" size={14} />
              <span>
                {t.itemsCount(items.length)}
                {preset && ` · ${t.presetName(preset)}`}
                {job.createdAt && ` · ${fmtWhen(job.createdAt, locale)}`}
              </span>
            </>
          }
        />

        <div class="insp-kpis">
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factCost}</div>
            <div class={`insp-kpi-val${costUnknown ? " is-unknown" : ""}`}>
              <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"} title={costLabel}>
                {costLabel}
              </span>
              {cost.kind === "unknown" && cost.unknownItems > 0 && <span class="fact-dim"> · {t.costUnknownItems(cost.unknownItems)}</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factTook}</div>
            <div class="insp-kpi-val insp-kpi-num">
              {!running && job.durationMs !== null ? <Duration t={t} ms={job.durationMs} /> : <span class="insp-kpi-muted">—</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factFinished}</div>
            <div class="insp-kpi-val insp-kpi-num">
              {job.finishedAt && !running ? fmtWhen(job.finishedAt, locale) : <span class="insp-kpi-muted">—</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factKept}</div>
            <div class="insp-kpi-val insp-kpi-num">
              {kept && !running ? kept : <span class="insp-kpi-muted">—</span>}
            </div>
          </div>
        </div>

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

        {tally.failed > 0 && (
          <section class="insp-diag is-error" aria-labelledby={`${headingId}-failed`}>
            <div class="insp-diag-head">
              <h3 id={`${headingId}-failed`} class="insp-diag-heading">
                <StatusGlyph glyph="failed" />
                <span>{t.failedHeading(tally.failed)}</span>
              </h3>
              <span class="insp-diag-badge">{tally.failed}</span>
            </div>
            <ul class="failures">
              {items.filter(isFailed).slice(0, 8).map((item) => (
                <li key={item.key}>
                  <button type="button" class="failure-link" onClick={() => actions.select(item.key)}>
                    <span class="failure-copy">
                      <span class="failure-name">{readable(item.name)}</span>
                      <span class="failure-why">{itemErrorText(locale, { error: item.error, error_code: item.errorCode, kind: item.kind }).text}</span>
                    </span>
                    <span class="failure-chevron" aria-hidden="true">
                      <Icon name="CaretRight" size={14} />
                    </span>
                  </button>
                </li>
              ))}
            </ul>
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
              <span class="insp-diag-badge">{noticeCount}</span>
            </div>
            <NoticeList t={t} groups={notices} docsUrl={ctx.docsUrl} where onShow={(group) => onShowItems(group.items)} onOpen={(key) => onShowItems([key])} />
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
export function Overview({ ctx, items, peek = false, onShowItems }: { ctx: InspectorContext; items: SessionItem[]; peek?: boolean; onShowItems: (keys: string[]) => void }) {
  const { t } = ctx;
  const tally = counts(items);
  const notices = useMemo(() => groupNotices(items.flatMap((item) => noticeEntries(item))), [items]);
  const cost = totalCost(items);
  const costPhase = totalCostPhase(items);
  const costNumeric = costPhase === "amount" && (cost.kind === "complete" || cost.kind === "partial");
  const costUnknown = cost.kind === "unknown" && costPhase === "amount";
  const costLabel = totalCostText(t, items, cost);
  const noticeCount = notices.reduce((sum, group) => sum + group.count, 0);
  if (!items.length) return <div class="insp is-empty"><p>{t.overviewEmpty}</p></div>;
  const doneCount = tally.done + tally.skipped;
  const allDone = tally.failed === 0 && tally.running === 0 && tally.queued === 0 && tally.stopped === 0;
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
        <ProgressStrip t={t} items={items} meta={<span>{t.selectHint}</span>} />

        <div class="insp-kpis">
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.statusDone}</div>
            <div class={`insp-kpi-val insp-kpi-num${allDone ? " is-done" : ""}`}>
              {doneCount} / {tally.total}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.statusFailed}</div>
            <div class={`insp-kpi-val insp-kpi-num${tally.failed > 0 ? " is-failed" : ""}`}>
              {tally.failed > 0 ? tally.failed : <span class="insp-kpi-muted">0</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.filterNotices}</div>
            <div class={`insp-kpi-val insp-kpi-num${tally.notices > 0 ? " is-unknown" : ""}`}>
              {tally.notices > 0 ? tally.notices : <span class="insp-kpi-muted">0</span>}
            </div>
          </div>
          <div class="insp-kpi">
            <div class="insp-kpi-label">{t.factCost}</div>
            <div class={`insp-kpi-val${costUnknown ? " is-unknown" : ""}`}>
              <span class={costNumeric ? "mono insp-kpi-cost" : costUnknown ? "insp-kpi-cost" : "insp-kpi-cost is-desc"} title={costLabel}>
                {costLabel}
              </span>
              {cost.kind === "unknown" && cost.unknownItems > 0 && <span class="fact-dim"> · {t.costUnknownItems(cost.unknownItems)}</span>}
            </div>
          </div>
        </div>

        {tally.failed > 0 && (
          <button
            type="button"
            class="insp-diag is-error is-banner is-action"
            onClick={() => onShowItems(items.filter(isFailed).map((item) => item.key))}
          >
            <StatusGlyph glyph="failed" />
            <span class="insp-banner-label">{t.failedHeading(tally.failed)}</span>
            <Icon name="CaretRight" size={14} />
          </button>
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
              <span class="insp-diag-badge">{noticeCount}</span>
            </div>
            <NoticeList t={t} groups={notices} docsUrl={ctx.docsUrl} where onShow={(group) => onShowItems(group.items)} onOpen={(key) => onShowItems([key])} />
          </section>
        )}
      </div>
    </section>
  );
}

export { costState };
