// The Conversions view: a summary, New conversion and "⋯" for the batch
// actions, filters (All / Failed / Notices and a name filter), and the list at
// the page's width. A click on a conversion opens the peek window (Details,
// Preview and Compare as tabs) over the list, or over the whole page at full
// screen; on phones the window fills the screen. Dropping files
// anywhere still converts; typing URLs is the Convert page's job.
import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import type { RemoveManyResult } from "../hooks/use-conversions.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { checkable, checkState, counts, deletable, FILTERS, isFailed, isGroup, isJobKey, isStopped, itemOrder, sortSubmissions, submissionLabel, submissions, toggleAll, type ConvJob, type Filter, type LabelWords, type SortDir, type SortKey } from "../lib/conversions.ts";
import { planBatchDelete, remainingChecked } from "../lib/delete-batch.ts";
import { readable } from "../lib/format.ts";
import { isDesktopRelayAvailable } from "../lib/page-capture.ts";
import { extractBaseDomain } from "../lib/relay-session.ts";
import { listEntry, SUMMARY_ENTRY, type PaneMode } from "../lib/route.ts";
import { canRetry, isPreviewable, waitingJobs, type SessionItem } from "../lib/session.ts";
import { ActionMenu, type MenuAction } from "./action-menu.tsx";
import { ConfirmPopover } from "./confirm-popover.tsx";
import { ContextMenu } from "./context-menu.tsx";
import { ConfirmDialog } from "../ui/confirm-dialog.tsx";
import { ConversionList, rowId, SelectAll } from "./conversion-list.tsx";
import { Icon, SelectModeIcon } from "./icons.tsx";
import { ItemInspector, itemActs, JobInspector, jobActs, Overview, stopAct, type ActSet, type InspectorContext, type ItemActionsApi, type JobActionsApi, type ShowItemsOptions } from "./inspector.tsx";
import type { IconName } from "./icon-paths.ts";
import { Peek, type PeekTab } from "./peek.tsx";
import { StateBlock, type StateAction } from "./state-block.tsx";

/** A panel's content: why the list or the inspector has nothing to show, and the way on. */
export interface PanelState {
  icon: IconName;
  title: string;
  text: string;
  primary?: StateAction;
  secondary?: StateAction;
  tone?: "error";
}

export interface ConversionsPageProps {
  t: Dict;
  locale: Locale;
  phone: boolean;
  jobs: Record<string, ConvJob>;
  items: SessionItem[];
  loaded: boolean;
  /** Why the saved conversions cannot be shown (no token, no server, an
   * error), with the way out; null while they load or once they have. */
  blocked: PanelState | null;
  /** The conversion a link named no longer exists. */
  gone: PanelState | null;
  selected: string | null;
  mode: PaneMode;
  filter: Filter;
  query: string;
  /** Batch jobIds currently expanded (all batches default to collapsed). */
  expanded: ReadonlySet<string>;
  ctx: InspectorContext;
  itemActions: ItemActionsApi;
  jobActions: JobActionsApi;
  labelWords: LabelWords;
  head: { stopping: boolean; retrying: boolean; waiting: boolean; retryable: number; canZip: boolean; onStop: () => void; onRetry: () => void; onZip: () => void };
  compareAvailable: boolean;
  originalCapture?: boolean;
  supervised: boolean;
  onSelect: (key: string | null, from?: "pointer" | "keyboard", mode?: PaneMode) => void;
  onMode: (mode: PaneMode) => void;
  onNewConversion: () => void;
  onFilter: (filter: Filter) => void;
  onQuery: (query: string) => void;
  onToggleGroup: (jobId: string, open?: boolean) => void;
  /** Expand or collapse every listed batch group at once. */
  onToggleAllGroups: (jobIds: string[], open: boolean) => void;
  /** Rename an existing batch submission (`PATCH /api/jobs/{id}`), or undefined when unsupported. */
  onRenameGroup?: (jobId: string, label: string | null) => Promise<boolean>;
  onShowItems: (keys: string[], opts?: ShowItemsOptions) => void;
  /** The list shows only these items (a notice's "Show items"), or all when null. */
  only: string[] | null;
  onOnly: (keys: string[] | null) => void;
  /** Download all .zip for an item's Files, or null when this server cannot zip it. */
  downloadAll: (item: SessionItem) => (() => void) | null;
  onCopied: () => void;
  announce: (message: string) => void;
  describe: (error: unknown) => { text: string; detail: string };
  /** Delete whole submissions and single items; returns per-item outcomes so failed items stay selected. */
  onDeleteMany: (jobIds: string[], items: SessionItem[]) => Promise<RemoveManyResult>;
  /** Take the originals of these items to the Convert page, options open, as a new conversion. */
  onReconvert: (items: SessionItem[]) => void;
}

function summaryText(t: Dict, items: SessionItem[]): string {
  const tally = counts(items);
  if (!tally.total) return t.summaryEmpty;
  if (tally.running || tally.queued) return t.summaryRunning(tally.done, tally.total, tally.running, tally.queued);
  return t.summaryDone(tally.done, tally.total, tally.failed, tally.stopped, tally.skipped);
}

const TAB_MODE: Record<PeekTab, PaneMode> = { details: "inspector", preview: "preview", compare: "compare", files: "files" };

export function ConversionsPage(props: ConversionsPageProps) {
  const { t, locale, phone, jobs, items, loaded, selected, mode, filter, query, expanded, ctx } = props;
  const onlySet = useMemo(() => (props.only === null ? null : new Set(props.only)), [props.only]);
  // The bar counts the narrowed items still there (a deleted one drops out).
  const onlyLeft = useMemo(() => (onlySet === null ? 0 : items.filter((item) => onlySet.has(item.key)).length), [onlySet, items]);
  const [sortKey, setSortKey] = useState<SortKey>("completed");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const toggleSort = (next: SortKey) => {
    if (sortKey === next) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else {
      setSortKey(next);
      setSortDir("desc");
    }
  };
  const filteredList = useMemo(() => submissions(jobs, items, filter, query, onlySet), [jobs, items, filter, query, onlySet]);
  const list = useMemo(() => sortSubmissions(filteredList, sortKey, sortDir), [filteredList, sortKey, sortDir]);

  // ---- row right-click context menu + row-anchored delete confirmation
  const [ctxMenu, setCtxMenu] = useState<{ key: string; x: number; y: number } | null>(null);
  const [ctxDelete, setCtxDelete] = useState<
    { kind: "item"; key: string; item: SessionItem } | { kind: "job"; key: string; job: ConvJob; items: SessionItem[] } | null
  >(null);
  const [renameRequest, setRenameRequest] = useState<{ jobId: string; seq: number } | null>(null);
  const closeCtxMenu = useCallback(() => setCtxMenu(null), []);
  const openRowContext = useCallback((key: string, event: MouseEvent) => {
    setCtxDelete(null);
    setCtxMenu({ key, x: event.clientX, y: event.clientY });
  }, []);
  const groupIds = useMemo(() => list.filter(isGroup).map((submission) => submission.job.jobId), [list]);
  const [subsetCollapsed, setSubsetCollapsed] = useState<Set<string>>(() => new Set());
  useEffect(() => {
    setSubsetCollapsed(new Set());
  }, [props.only]);
  const collapsed = useMemo(
    () =>
      onlySet !== null
        ? new Set(groupIds.filter((id) => subsetCollapsed.has(id)))
        : new Set(groupIds.filter((id) => !expanded.has(id))),
    [groupIds, expanded, onlySet, subsetCollapsed],
  );
  const allGroupsExpanded = groupIds.length > 0 && groupIds.every((id) => !collapsed.has(id));
  const toggleGroup = (jobId: string) => {
    if (onlySet !== null) {
      setSubsetCollapsed((prev) => {
        const next = new Set(prev);
        if (next.has(jobId)) next.delete(jobId);
        else next.add(jobId);
        return next;
      });
      return;
    }
    props.onToggleGroup(jobId);
  };
  const toggleAllGroups = (ids: string[], expand: boolean) => {
    if (onlySet !== null) {
      setSubsetCollapsed(expand ? new Set() : new Set(ids));
      return;
    }
    props.onToggleAllGroups(ids, expand);
  };
  const order = useMemo(() => itemOrder(list), [list]);
  const tally = useMemo(() => counts(items), [items]);
  const selectedItem = selected !== null && !isJobKey(selected) ? (items.find((item) => item.key === selected) ?? null) : null;
  const selectedJobId = selected !== null && isJobKey(selected) ? selected.slice(4) : null;
  const selectedJob = selectedJobId !== null ? (jobs[selectedJobId] ?? null) : null;
  const jobItems = selectedJob ? items.filter((item) => item.jobId === selectedJob.jobId) : [];
  const position = selectedItem ? order.findIndex((item) => item.key === selectedItem.key) : -1;
  const step = (delta: number) => {
    const next = order[position + delta];
    return next ? () => props.onSelect(next.key, "keyboard") : null;
  };
  // The summary of everything listed opens in the same window as a conversion, with a history entry of its
  // own: Back from an item or a narrowed list opened from it comes back to it.
  const [overview, setOverview] = useState(() => listEntry()?.wb === SUMMARY_ENTRY);
  useEffect(() => {
    const follow = () => setOverview(listEntry()?.wb === SUMMARY_ENTRY);
    window.addEventListener("popstate", follow);
    return () => window.removeEventListener("popstate", follow);
  }, []);

  /** Several items (or explicit filterOnly intent) narrow the list (a history entry over the window's), so the window closes. */
  const showItems = (keys: string[], opts?: ShowItemsOptions) => {
    if (opts?.filterOnly || keys.length > 1) setOverview(false);
    props.onShowItems(keys, opts);
  };

  /** Close the window and give the keyboard back to the row it was opened from. */
  const close = () => {
    const key = selected;
    // The summary's window has a history entry of its own (Back closes it): closing by hand goes back over it.
    if (overview && listEntry()?.wb === SUMMARY_ENTRY) history.back();
    setOverview(false);
    props.onSelect(null);
    if (key) requestAnimationFrame(() => document.querySelector<HTMLElement>(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true }));
  };

  // ---- selection for deleting several: item keys; only items listed and settled count
  const [checked, setChecked] = useState<ReadonlySet<string>>(() => new Set());
  const [selectMode, setSelectMode] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const deleteButton = useRef<HTMLButtonElement>(null);
  const selecting = selectMode;
  const listed = useMemo(() => checkable(list), [list]);
  const chosen = useMemo(() => listed.filter((item) => checked.has(item.key)), [listed, checked]);
  // Keys of items that are gone (deleted, or retried into running) drop out.
  useEffect(() => {
    if (!checked.size) return;
    const live = new Set(items.filter(deletable).map((item) => item.key));
    if ([...checked].some((key) => !live.has(key))) setChecked(new Set([...checked].filter((key) => live.has(key))));
  }, [items]);
  const check = (keys: string[], on: boolean) =>
    setChecked((previous) => {
      const next = new Set(previous);
      for (const key of keys) {
        if (on) next.add(key);
        else next.delete(key);
      }
      return next;
    });
  const clearChecks = () => setChecked(new Set());
  const checkAll = () => setChecked(new Set(listed.map((item) => item.key)));
  const leaveSelect = () => {
    setSelectMode(false);
    clearChecks();
  };
  /** Whole submissions go as one request each; the rest item by item. Failed items remain checked. */
  const deleteChosen = async () => {
    const snapshot = [...chosen];
    if (!snapshot.length) return true;
    const { jobIds, singles } = planBatchDelete(items, snapshot);
    const result = await props.onDeleteMany(jobIds, singles);
    setChecked((previous) => remainingChecked(previous, result.deletedKeys));
    if (result.failed.length === 0) setSelectMode(false);
    return true;
  };

  const counters: Record<Filter, number> = { all: tally.total, failed: tally.failed, notices: tally.notices };
  const filterLabels: Record<Filter, string> = { all: t.filterAll, failed: t.filterFailed, notices: t.filterNotices };
  const tab: PeekTab = mode === "compare" ? "compare" : mode === "files" ? "files" : mode === "preview" ? "preview" : "details";
  const url = selectedItem && selectedItem.kind === "url" && /^https?:\/\//i.test(selectedItem.name) ? selectedItem.name : null;

  // The full-screen window on a phone covers the list's Stop: an item's window
  // offers its submission's, and the overview the list's.
  const acts = (): ActSet | null => {
    if (selectedItem) {
      const own = itemActs(ctx, selectedItem, props.itemActions);
      const waiting = ctx.cancel && waitingJobs(items, jobs).includes(selectedItem.jobId);
      return waiting ? { ...own, shown: [...own.shown, stopAct(ctx, selectedItem.jobId, props.jobActions)] } : own;
    }
    if (selectedJob) return jobActs(ctx, selectedJob, jobItems, props.jobActions);
    if (!props.head.waiting || !ctx.cancel) return null;
    const stopping = props.head.stopping;
    return { shown: [{ key: "stop", label: t.stopRemaining, title: t.stopTitle, icon: "Stop", keep: true, disabled: stopping, busy: stopping, run: props.head.onStop }], more: [], danger: null };
  };
  const peekOpen = selectedItem !== null || selectedJob !== null || (overview && items.length > 0);
  const peek = peekOpen && (
    <Peek
      t={t}
      locale={locale}
      item={selectedItem}
      title={selectedItem ? selectedItem.name : selectedJob ? submissionLabel(selectedJob, jobItems, props.labelWords) : t.overviewTitle}
      createdAt={selectedItem ? (jobs[selectedItem.jobId]?.createdAt ?? null) : null}
      position={selectedItem && position >= 0 ? { index: position, total: order.length } : null}
      tab={tab}
      phone={phone}
      compareAvailable={props.compareAvailable}
      originalCapture={props.originalCapture}
      supervised={props.supervised}
      originals={props.compareAvailable}
      itemArchive={ctx.itemArchive === true}
      excerpts={ctx.excerpts}
      onDownloadAll={selectedItem ? props.downloadAll(selectedItem) : null}
      acts={acts()}
      url={url}
      onOpenSourcePage={props.itemActions.openSourcePage}
      failure={
        ctx.failure && [selectedItem?.key, `job:${selectedJob?.jobId ?? selectedItem?.jobId ?? ""}`].includes(ctx.failure.key) ? ctx.failure : null
      }
      details={
        selectedItem ? (
          <ItemInspector ctx={ctx} item={selectedItem} job={jobs[selectedItem.jobId]} actions={props.itemActions} peek headingId="peek-title" />
        ) : selectedJob ? (
          <JobInspector ctx={ctx} job={selectedJob} items={jobItems} actions={props.jobActions} peek headingId="peek-title" onShowItems={showItems} />
        ) : (
          <Overview ctx={ctx} items={items} peek onShowItems={showItems} />
        )
      }
      onTab={(next) => props.onMode(TAB_MODE[next])}
      onPrevious={selectedItem ? step(-1) : null}
      onNext={selectedItem ? step(1) : null}
      onClose={close}
      onRename={selectedJob && props.onRenameGroup ? (label) => props.onRenameGroup!(selectedJob.jobId, label) : undefined}
      renameKey={selectedJob?.jobId}
      renameValue={selectedJob?.label ?? null}
      renamePlaceholder={selectedJob ? submissionLabel({ ...selectedJob, label: null }, jobItems, props.labelWords) : undefined}
      onCopied={props.onCopied}
      onCopyFailed={() => selectedItem && props.itemActions.copyFailed(selectedItem)}
      announce={props.announce}
      describe={props.describe}
    />
  );

  const ctxMenuContent = useMemo(() => {
    if (!ctxMenu) return null;
    const key = ctxMenu.key;
    if (isJobKey(key)) {
      const jobId = key.slice(4);
      const job = jobs[jobId];
      if (!job) return null;
      const members = items.filter((candidate) => candidate.jobId === jobId);
      const open = !collapsed.has(jobId);
      const running = job.status === "running";
      const busy = ctx.busy.has(key);
      const retryableN = members.filter((member) => (isFailed(member) || isStopped(member)) && canRetry(member)).length;
      const waiting = members.some((member) => member.status === "queued" && member.operation === "convert");
      const actions: MenuAction[] = [
        {
          key: "toggle",
          label: open ? t.collapseGroup : t.expandGroup,
          icon: open ? "ArrowsInSimple" : "ArrowsOutSimple",
          group: "view",
          run: () => props.onToggleGroup(jobId),
        },
        {
          key: "details",
          label: t.peekDetails,
          icon: "Info",
          group: "view",
          run: () => props.onSelect(key, "pointer", "inspector"),
        },
        ...(props.onRenameGroup
          ? [
              {
                key: "rename",
                label: t.renameBatch,
                icon: "PencilSimple" as const,
                group: "view",
                run: () => setRenameRequest((prev) => ({ jobId, seq: (prev?.seq ?? 0) + 1 })),
              },
            ]
          : []),
        ...(retryableN > 0
          ? [
              {
                key: "retry-failed",
                label: t.retryFailedN(retryableN),
                icon: "ArrowCounterClockwise" as const,
                group: "acts",
                disabled: busy,
                run: () => props.jobActions.retryFailed(jobId),
              },
            ]
          : []),
        ...(!running && members.length > 0
          ? [
              {
                key: "reconvert",
                label: t.reconvert,
                icon: "Sliders" as const,
                group: "acts",
                disabled: busy,
                run: () => props.onReconvert(members),
              },
            ]
          : []),
        ...(!running
          ? [
              {
                key: "zip",
                label: t.downloadAllZip,
                icon: "DownloadSimple" as const,
                group: "acts",
                run: () => props.jobActions.zip(jobId),
              },
            ]
          : []),
        ...(waiting && ctx.cancel
          ? [
              {
                key: "stop",
                label: t.stopRemaining,
                icon: "Stop" as const,
                group: "acts",
                disabled: busy,
                run: () => props.jobActions.stop(jobId),
              },
            ]
          : []),
      ];
      const danger = !running
        ? {
            label: t.deleteAction,
            run: () => setCtxDelete({ kind: "job", key, job, items: members }),
          }
        : null;
      return { actions, danger };
    }
    const item = items.find((candidate) => candidate.key === key);
    if (!item) return null;
    const busy = ctx.busy.has(item.key);
    const previewable = isPreviewable(item);
    const retryable = canRetry(item);
    const httpUrl = item.kind === "url" && /^https?:\/\//i.test(item.name) && !item.name.includes("REDACTED") ? item.name : null;
    const canRelay = Boolean(httpUrl && isDesktopRelayAvailable() && props.itemActions.openRelay);
    const actions: MenuAction[] = [
      ...(previewable
        ? [
            {
              key: "preview",
              label: t.preview,
              icon: "Eye" as const,
              group: "view",
              run: () => props.itemActions.preview(item),
            },
          ]
        : []),
      {
        key: "details",
        label: t.peekDetails,
        icon: "Info",
        group: "view",
        run: () => props.onSelect(item.key, "pointer", "inspector"),
      },
      ...(httpUrl
        ? [
            {
              key: "open-page",
              label: t.openPage,
              icon: "ArrowSquareOut" as const,
              href: httpUrl,
              onClick: (event: MouseEvent) => props.itemActions.openSourcePage?.(httpUrl, event),
              hint: t.opensNewTab,
              group: "view",
              run: () => undefined,
            },
          ]
        : []),
      ...(retryable
        ? [
            {
              key: "retry",
              label: t.contextRetry,
              icon: "ArrowCounterClockwise" as const,
              group: "retry",
              disabled: busy,
              run: () => props.itemActions.retry(item),
            },
          ]
        : []),
      ...(item.status !== "running" && item.status !== "queued"
        ? [
            {
              key: "reconvert",
              label: t.reconvert,
              icon: "Sliders" as const,
              group: "retry",
              disabled: busy,
              run: () => props.itemActions.reconvert(item),
            },
          ]
        : []),
      ...(canRelay
        ? [
            {
              key: "relay",
              label: t.openRelayAction,
              icon: "Globe" as const,
              group: "retry",
              run: () => props.itemActions.openRelay?.(httpUrl!, item),
            },
          ]
        : []),
      ...(canRelay && props.itemActions.openCookieImport
        ? [
            {
              key: "cookie-import",
              label: t.importCookiesAction,
              icon: "Key" as const,
              group: "retry",
              run: () => props.itemActions.openCookieImport?.(extractBaseDomain(httpUrl!) ?? undefined),
            },
          ]
        : []),
      ...(previewable && item.output
        ? [
            {
              key: "download",
              label: t.downloadMarkdown,
              icon: "DownloadSimple" as const,
              group: "export",
              run: () => props.itemActions.download(item, item.output!),
            },
          ]
        : []),
    ];
    const danger = deletable(item)
      ? {
          label: t.deleteAction,
          run: () => setCtxDelete({ kind: "item", key: item.key, item }),
        }
      : null;
    return { actions, danger };
  }, [ctxMenu, jobs, items, collapsed, ctx.busy, ctx.cancel, t, props.onToggleGroup, props.onSelect, props.onRenameGroup, props.jobActions, props.itemActions]);

  const empty = loaded && items.length === 0;
  const unloaded = !loaded && items.length === 0;
  const clearFilter = { label: t.clearFilter, run: () => (props.onQuery(""), props.onFilter("all"), props.onOnly(null)) };
  const noMatch = query.trim() ? t.filterNoMatchQuery(query.trim()) : filter === "failed" ? t.filterNoFailed : filter === "notices" ? t.filterNoNotices : t.filterNoMatch;
  const gone = props.gone && selected === null ? <StateBlock {...props.gone} /> : null;

  const hasCols = items.length > 0 && list.length > 0;
  return (
    <div class="page conversions">
      <div class={`conv-sticky${items.length > 0 ? " has-items" : ""}${hasCols ? " has-cols" : ""}`} data-overlay-avoid="">
        <header class="page-head conv-head">
          <div class="conv-title">
            <h1>{t.conversions}</h1>
            {!unloaded && !empty && (
              <div class="conv-summary">
                <span aria-live="polite">{summaryText(t, items)}</span>
                {items.length > 0 && (
                  <button type="button" class="text-link" onClick={() => (props.onSelect(null), history.pushState({ wb: SUMMARY_ENTRY, only: props.only ?? undefined }, "", location.href), setOverview(true))}>
                    {t.overviewLink}
                  </button>
                )}
              </div>
            )}
          </div>
          {/* Beside New conversion; on a phone, a row of its own under the status. */}
          {props.head.waiting && ctx.cancel && (
            <button type="button" class="btn head-stop" title={t.stopTitle} disabled={props.head.stopping} aria-busy={props.head.stopping || undefined} onClick={props.head.onStop}>
              <Icon name="Stop" size={14} />
              {t.stopRemaining}
            </button>
          )}
          {!empty && (
            <div class="head-actions">
              <button type="button" class="btn btn-primary" onClick={props.onNewConversion}>
                <Icon name="Plus" size={14} />
                {t.newConversion}
              </button>
              {items.length > 0 && (
                <ActionMenu
                  label={t.moreActions}
                  actions={[
                    { key: "zip", label: t.downloadAllZip, icon: "DownloadSimple" as const, run: props.head.onZip, disabled: !props.head.canZip },
                    ...(props.head.retryable > 0
                      ? [{ key: "retry", label: t.retryFailedN(props.head.retryable), icon: "ArrowCounterClockwise" as const, run: props.head.onRetry, disabled: props.head.retrying }]
                      : []),
                  ]}
                />
              )}
            </div>
          )}
        </header>
        {items.length > 0 && (
          <div class="toolbar">
            <label class="search">
              <Icon name="MagnifyingGlass" size={14} />
              <input type="search" value={query} placeholder={t.filterByName} aria-label={t.filterAria} onInput={(event) => props.onQuery(event.currentTarget.value)} />
            </label>
            <div class="chips" role="group" aria-label={t.filterStatusAria}>
              {FILTERS.map((value) => (
                <button key={value} type="button" class={filter === value ? "filter-chip is-on" : "filter-chip"} aria-pressed={filter === value} onClick={() => props.onFilter(value)}>
                  {filterLabels[value]}
                  <span class="chip-count">{counters[value]}</span>
                </button>
              ))}
            </div>
            {groupIds.length > 0 && (
              <button
                type="button"
                class="icon-btn toolbar-toggle-groups"
                title={allGroupsExpanded ? t.collapseAllGroups : t.expandAllGroups}
                aria-label={allGroupsExpanded ? t.collapseAllGroups : t.expandAllGroups}
                onClick={() => toggleAllGroups(groupIds, !allGroupsExpanded)}
              >
                <Icon name={allGroupsExpanded ? "ArrowsInSimple" : "ArrowsOutSimple"} size={15} />
              </button>
            )}
          </div>
        )}
        {/* A notice's "Show items" narrows the list: a thin bar over it, the width of the list, says so and clears it. */}
        {props.only !== null && items.length > 0 && (
          <div class="subset-bar">
            <Icon name="FunnelSimple" size={14} />
            <span class="subset-text">{t.showingItems(onlyLeft)}</span>
            <button type="button" class="icon-btn subset-clear" title={t.showingItemsClear} aria-label={t.showingItemsClear} onClick={() => props.onOnly(null)}>
              <Icon name="X" size={14} />
            </button>
          </div>
        )}
        {hasCols && (
          <div class={selecting ? "conv-cols has-check" : "conv-cols"}>
            {selecting ? (
              <>
                <SelectAll t={t} state={checkState(listed, checked)} onToggle={() => setChecked(toggleAll(list, checked))} />
                <button
                  type="button"
                  class="col-select-toggle is-active"
                  aria-label={t.selectModeExit}
                  aria-pressed={true}
                  title={t.selectModeExit}
                  onClick={leaveSelect}
                >
                  <Icon name="X" size={13} />
                </button>
              </>
            ) : listed.length > 0 ? (
              <button
                type="button"
                class="col-select-toggle"
                aria-label={t.selectModeEnter}
                aria-pressed={false}
                title={t.selectModeEnter}
                onClick={() => setSelectMode(true)}
              >
                <SelectModeIcon size={14} />
              </button>
            ) : (
              <span aria-hidden="true" />
            )}
            <span class="conv-col-name">{t.colTask}</span>
            <button
              type="button"
              class={`conv-col-sort conv-col-dur${sortKey === "duration" ? " is-on" : ""}`}
              aria-label={t.sortByDuration(sortKey === "duration" ? sortDir : null)}
              aria-pressed={sortKey === "duration"}
              onClick={() => toggleSort("duration")}
            >
              <span>{t.colDuration}</span>
              <span class="conv-sort-icon" aria-hidden="true">
                <Icon name={sortKey === "duration" && sortDir === "asc" ? "CaretUp" : "CaretDown"} size={11} />
              </span>
            </button>
            <button
              type="button"
              class={`conv-col-sort conv-col-time${sortKey === "completed" ? " is-on" : ""}`}
              aria-label={t.sortByCompleted(sortKey === "completed" ? sortDir : null)}
              aria-pressed={sortKey === "completed"}
              onClick={() => toggleSort("completed")}
            >
              <span>{t.colCompleted}</span>
              <span class="conv-sort-icon" aria-hidden="true">
                <Icon name={sortKey === "completed" && sortDir === "asc" ? "CaretUp" : "CaretDown"} size={11} />
              </span>
            </button>
          </div>
        )}
      </div>
      <div class="split is-single">
        <div class="list-col">
          {gone}
          {empty ? (
            <StateBlock icon="Tray" title={t.emptyTitle} text={ctx.retentionDays ? t.emptyTextKept(ctx.retentionDays) : t.emptyText} primary={{ label: t.newConversion, run: props.onNewConversion }} />
          ) : unloaded && props.blocked ? (
            <StateBlock {...props.blocked} />
          ) : unloaded ? (
            <p class="pane-note">{t.loading}</p>
          ) : list.length === 0 ? (
            <StateBlock icon="MagnifyingGlass" title={t.filterNoneTitle} text={noMatch} secondary={clearFilter} />
          ) : (
            <ConversionList
              t={t}
              list={list}
              collapsed={collapsed}
              selected={selected}
              contextKey={ctxMenu?.key ?? ctxDelete?.key ?? null}
              labelWords={props.labelWords}
              onSelect={(key, from) => props.onSelect(key, from)}
              onToggle={toggleGroup}
              onOpen={(key) => {
                const item = items.find((candidate) => candidate.key === key);
                if (item) props.itemActions.preview(item);
              }}
              onContextMenu={openRowContext}
              renameRequest={renameRequest}
              checked={checked}
              selecting={selecting}
              tapChecks={selectMode}
              onCheck={check}
              onCheckAll={checkAll}
              onClearChecks={clearChecks}
              onExitSelect={leaveSelect}
              onDeleteChecked={() => chosen.length > 0 && setConfirming(true)}
              onRenameGroup={props.onRenameGroup}
            />
          )}
          {selecting && list.length > 0 && (chosen.length > 0 || selectMode) && (
            <div class="select-bar" role="region" aria-label={t.selectionAria}>
              <span class="select-count" role="status">
                {t.selectedCount(chosen.length)}
              </span>
              {chosen.length < listed.length && (
                <button type="button" class="select-link" onClick={checkAll}>
                  {t.selectAllN(listed.length)}
                </button>
              )}
              <button type="button" class="select-link" disabled={chosen.length === 0} onClick={clearChecks}>
                {t.clearSelection}
              </button>
              <button type="button" class="select-link" onClick={leaveSelect}>
                {t.done}
              </button>
              <button
                type="button"
                class="btn select-reconvert"
                disabled={chosen.length === 0}
                title={t.reconvertTitle}
                aria-label={t.reconvert}
                onClick={() => props.onReconvert(chosen)}
              >
                <Icon name="Sliders" size={14} />
                <span class="select-reconvert-text">{t.reconvert}</span>
              </button>
              <button
                ref={deleteButton}
                type="button"
                class="btn btn-danger select-delete"
                disabled={chosen.length === 0}
                aria-haspopup="dialog"
                aria-expanded={confirming}
                onClick={() => setConfirming((open) => !open)}
              >
                <Icon name="Trash" size={14} />
                {t.deleteSelected}
              </button>
              {chosen.length === 1 ? (
                <ConfirmPopover
                  triggerLabel={t.deleteSelected}
                  title={t.deleteManyTitle(chosen.length)}
                  description={t.deleteManyText(chosen.length)}
                  confirmLabel={t.deleteManyConfirm(chosen.length)}
                  cancelLabel={t.cancel}
                  busyLabel={t.deleting}
                  anchor={() => deleteButton.current}
                  open={confirming && chosen.length === 1}
                  onClose={() => setConfirming(false)}
                  onConfirm={deleteChosen}
                />
              ) : (
                <ConfirmDialog
                  open={confirming && chosen.length > 1}
                  title={t.deleteManyTitle(chosen.length)}
                  description={t.deleteManyScope(chosen.length)}
                  inspectLabel={t.deleteManyInspect(chosen.length)}
                  irreversibleLabel={t.deleteIrreversible}
                  closeLabel={t.close}
                  confirmLabel={t.deleteManyConfirm(chosen.length)}
                  cancelLabel={t.cancel}
                  busyLabel={t.deleting}
                  items={chosen.map((item) => ({
                    key: item.key,
                    name: item.name,
                    kind: item.kind,
                    status: item.status,
                    timestamp: item.finishedAt ?? jobs[item.jobId]?.createdAt ?? null,
                  }))}
                  onClose={() => setConfirming(false)}
                  onConfirm={deleteChosen}
                />
              )}
            </div>
          )}
        </div>
      </div>
      {peek}
      {ctxMenu && ctxMenuContent && (
        <ContextMenu
          x={ctxMenu.x}
          y={ctxMenu.y}
          label={t.rowActionsAria}
          actions={ctxMenuContent.actions}
          danger={ctxMenuContent.danger}
          onClose={closeCtxMenu}
          returnFocusTo={() => document.getElementById(rowId(ctxMenu.key))}
        />
      )}
      {ctxDelete && (
        <ConfirmPopover
          triggerLabel={t.deleteAction}
          title={
            ctxDelete.kind === "item"
              ? t.deleteItemTitle(readable(ctxDelete.item.name))
              : t.deleteSubmissionTitle(ctxDelete.items.length)
          }
          description={t.deleteItemDescription}
          confirmLabel={t.deletePermanently}
          cancelLabel={t.cancel}
          busyLabel={t.deleting}
          anchor={() => document.getElementById(rowId(ctxDelete.key))}
          open={true}
          onClose={() => setCtxDelete(null)}
          onConfirm={() =>
            ctxDelete.kind === "item" ? props.itemActions.remove(ctxDelete.item) : props.jobActions.remove(ctxDelete.job.jobId)
          }
        />
      )}
    </div>
  );
}
