// The peek window: a click on a conversion opens one window over the dimmed
// list, with Preview, Compare, Files and Details in the header (a clean tab row
// on phones), previous/next with its position, the one or two actions that
// matter and "⋯" for the rest. The expand button (or F) grows it to the whole
// viewport and back, remembered per browser; on a phone it always fills the
// screen. Up/Down move between items (outside the scrolling document), C
// switches Compare, Escape closes.
import type { ComponentChildren } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { normalizeJobLabel } from "../api/client.ts";
import { useModal } from "../hooks/use-modal.ts";
import { useFileOriginal } from "../hooks/use-original.ts";
import { usePaneStacked } from "../hooks/use-pane-width.ts";
import { useResultDocument } from "../hooks/use-result-document.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { headerActs } from "../lib/acts.ts";
import { isImeKey } from "../lib/keys.ts";
import { readFull, storeFull } from "../lib/peek-pref.ts";
import { copyText } from "../lib/clipboard.ts";
import { basename, readable } from "../lib/format.ts";
import { printDocument, type PrintJob } from "../lib/print.ts";
import { cachedExcerpt, loadExcerpt, loadResult, resultKey } from "../lib/results.ts";
import { dismissToast, toast } from "../lib/toast.ts";
import type { SessionItem } from "../lib/session.ts";
import { hasOpenLayer } from "../ui/layer-stack.ts";
import { ActionMenu, type MenuAction } from "./action-menu.tsx";
import { CompareView } from "./compare-view.tsx";
import { FileName } from "./file-name.tsx";
import { Icon } from "./icons.tsx";
import { ActionError, type ActionFailure, type ActSet } from "./inspector.tsx";
import { MarkdownView, type RenderedState, type Tab } from "./markdown-view.tsx";
import { PdfExportCard, readFurniture, storeFurniture } from "./pdf-settings.tsx";
import { SplitDownload, type DownloadEntry } from "./pick-menu.tsx";

export type PeekTab = "details" | "preview" | "compare" | "files";

const DOC_TOAST = "document";

const typing = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || /^(?:INPUT|TEXTAREA|SELECT)$/.test(target.tagName));

/** What the open document lets the header's "⋯" do with it. */
interface DocTools {
  key: string;
  ready: boolean;
  copy: () => void;
  exportPdf: () => void;
  furniture: boolean;
  toggleFurniture: () => void;
}

export interface PeekProps {
  t: Dict;
  locale: Locale;
  /** The item shown, or null for a submission or the overview (Details only). */
  item: SessionItem | null;
  title: string;
  createdAt: string | null;
  position: { index: number; total: number } | null;
  tab: PeekTab;
  /** Compact viewport shell (`<= 760px`): Peek fills the viewport as a full-screen sheet. */
  phone: boolean;
  compareAvailable: boolean;
  /** The server can capture URL snapshots on demand for Compare (`features.original_capture`). */
  originalCapture?: boolean;
  /** Capabilities `supervised`: an app saves the exported PDF itself (PdfExportCard). */
  supervised: boolean;
  /** The server keeps originals (`features.original`): Files lists the item's own. */
  originals: boolean;
  /** The server zips an item's files and its original (`features.item_archive`). */
  itemArchive?: boolean;
  excerpts: boolean;
  /** Download all .zip of the item, or null when the server offers none. */
  onDownloadAll: (() => void) | null;
  acts: ActSet | null;
  /** The source page of a URL item, offered as "Open the page". */
  url: string | null;
  /** Routes source-page clicks through the global open-web-page preference. */
  onOpenSourcePage?: (url: string, event?: MouseEvent) => void;
  failure: ActionFailure | null;
  details: ComponentChildren;
  onTab: (tab: PeekTab) => void;
  onPrevious: (() => void) | null;
  onNext: (() => void) | null;
  onClose: () => void;
  /** Rename the open batch submission (`PATCH /api/jobs/{id}`), or undefined for items/overview/unsupported backends. */
  onRename?: (label: string | null) => Promise<boolean>;
  /** Stable key identifying the renameable batch so switching batches exits inline editing. */
  renameKey?: string;
  /** Current custom batch label (null when showing the generated default name). */
  renameValue?: string | null;
  /** Generated default batch name shown as placeholder while renaming. */
  renamePlaceholder?: string;
  onCopied: () => void;
  onCopyFailed: () => void;
  announce: (message: string) => void;
  describe: (error: unknown) => { text: string; detail: string };
}

/** Keyed by result. Share the document request, or just the excerpt on Details.
 * Wait for the original descriptor before showing the count so a kept upload or
 * conversion snapshot never appears as a delayed +1 jump. Reports the downloadable
 * archive file count (`artifacts + keptOriginal * itemArchive`) back to Peek so
 * `.zip` is suppressed whenever `<= 1` file would be archived (P3). */
function FileCount({
  item,
  tab,
  originals,
  itemArchive,
  excerpts,
  onArchiveCount,
}: Pick<PeekProps, "tab" | "originals" | "excerpts"> & {
  item: SessionItem;
  itemArchive: boolean;
  onArchiveCount?: (count: number | null) => void;
}) {
  const details = tab === "details";
  const [outputs, setOutputs] = useState(() => cachedExcerpt(resultKey(item))?.artifacts.length);
  const [failed, setFailed] = useState(false);
  const { kept, loading } = useFileOriginal(item, originals);
  useEffect(() => {
    if (outputs !== undefined) return;
    let stale = false;
    const result = details ? loadExcerpt(item, excerpts) : loadResult(item);
    result.then(
      (value) => !stale && setOutputs(value.artifacts.length),
      () => !stale && setFailed(true),
    );
    return () => {
      stale = true;
    };
  }, [details, excerpts, outputs]);
  useEffect(() => {
    if (!onArchiveCount) return;
    if (outputs === undefined || loading) {
      onArchiveCount(null);
      return;
    }
    onArchiveCount(outputs + (kept && itemArchive ? 1 : 0));
  }, [outputs, loading, kept, itemArchive, onArchiveCount]);
  if (failed && outputs === undefined) return null;
  const count = outputs === undefined || loading ? null : outputs + (kept ? 1 : 0);
  return (
    <span class={count === null ? "tab-count is-pending" : "tab-count"} aria-hidden={count === null || undefined}>
      {count ?? 0}
    </span>
  );
}

export function Peek(props: PeekProps) {
  const { t, item, title, position, phone, compareAvailable, acts, url, failure, onTab, onPrevious, onNext, onClose } = props;
  const frame = useRef<HTMLDivElement>(null);
  const stacked = usePaneStacked(frame, { initial: phone });
  const tabRefs = useRef<Record<PeekTab, HTMLButtonElement | null>>({ details: null, preview: null, compare: null, files: null });
  const [docTools, setTools] = useState<DocTools | null>(null);
  const [archiveCount, setArchiveCount] = useState<number | null>(null);
  const [pdfOpen, setPdfOpen] = useState(false);
  const [renamingTitle, setRenamingTitle] = useState(false);
  const [draftTitle, setDraftTitle] = useState("");
  const [savingTitle, setSavingTitle] = useState(false);
  const titleInput = useRef<HTMLInputElement | null>(null);
  const titleTrigger = useRef<HTMLButtonElement | null>(null);
  const titleSettled = useRef(false);
  const titleEpoch = useRef(0);
  const menuButton = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    titleEpoch.current += 1;
    titleSettled.current = true;
    setRenamingTitle(false);
    setDraftTitle("");
  }, [props.renameKey, props.onRename === undefined]);
  const beginTitleRename = useCallback(() => {
    if (!props.onRename || savingTitle) return;
    titleEpoch.current += 1;
    titleSettled.current = false;
    setDraftTitle(props.renameValue ?? "");
    setRenamingTitle(true);
    requestAnimationFrame(() => {
      titleInput.current?.focus();
      titleInput.current?.select();
    });
  }, [props.onRename, props.renameValue, savingTitle]);
  const cancelTitleRename = useCallback(() => {
    titleEpoch.current += 1;
    titleSettled.current = true;
    setRenamingTitle(false);
    setDraftTitle("");
    requestAnimationFrame(() => titleTrigger.current?.focus({ preventScroll: true }));
  }, []);
  const submitTitleRename = async (restoreFocus = true) => {
    if (!props.onRename || savingTitle || titleSettled.current) return;
    const epoch = titleEpoch.current;
    titleSettled.current = true;
    const cleaned = normalizeJobLabel(draftTitle);
    if (cleaned === normalizeJobLabel(props.renameValue ?? null)) {
      if (titleEpoch.current === epoch) {
        setRenamingTitle(false);
        setDraftTitle("");
        if (restoreFocus) requestAnimationFrame(() => titleTrigger.current?.focus({ preventScroll: true }));
      }
      return;
    }
    setSavingTitle(true);
    try {
      const ok = await props.onRename(cleaned);
      if (titleEpoch.current !== epoch) return;
      if (ok) {
        setRenamingTitle(false);
        setDraftTitle("");
        if (restoreFocus) requestAnimationFrame(() => titleTrigger.current?.focus({ preventScroll: true }));
      } else {
        titleSettled.current = false;
      }
    } finally {
      setSavingTitle(false);
    }
  };
  // Export PDF's card points at what opened it: Download's caret, or "⋯".
  const pdfFrom = useRef<"split" | "menu">("menu");
  const menuAnchor = useCallback(
    () => (pdfFrom.current === "split" ? (frame.current?.querySelector<HTMLElement>(".peek-head .split-caret") ?? menuButton.current) : menuButton.current),
    [],
  );
  const closePdf = useCallback(() => setPdfOpen(false), []);
  const previewable = item !== null && item.status === "done" && item.output !== null && !item.skipped;
  const invKey = previewable && item ? resultKey(item) : null;
  const tools = docTools?.key === invKey ? docTools : null;
  useEffect(() => setArchiveCount(null), [invKey]);
  useEffect(() => setPdfOpen(false), [invKey, tools === null]);
  // Preview first, then Compare, Files (the item's output inventory), and Details last.
  const tabs: PeekTab[] = previewable ? (compareAvailable ? ["preview", "compare", "files", "details"] : ["preview", "files", "details"]) : ["details"];
  const tab = tabs.includes(props.tab) ? props.tab : "details";
  const labels: Record<PeekTab, string> = { details: t.peekDetails, preview: t.preview, compare: t.compare, files: t.filesTab };
  const summary = item === null;
  const compactSingleTab = !phone && !summary && tabs.length === 1;
  const [full, setFull] = useState(readFull);
  const wide = !summary && !compactSingleTab && full && !phone;
  const toggleFull = useCallback(() => {
    setFull((value) => {
      storeFull(!value);
      return !value;
    });
  }, []);

  // Keys that work anywhere in the window.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || isImeKey(event) || event.altKey || event.ctrlKey || event.metaKey || typing(event.target)) return;
      if (hasOpenLayer((entry) => entry.kind !== "modal")) return;
      const target = event.target as Element | null;
      if (target?.closest?.(".conv-list, .find-bar")) return;
      if ((event.key === "f" || event.key === "F") && !phone && !summary && !compactSingleTab) {
        event.preventDefault();
        toggleFull();
      } else if ((event.key === "c" || event.key === "C") && tabs.includes("compare")) {
        event.preventDefault();
        onTab(tab === "compare" ? "preview" : "compare");
      } else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && !target?.closest?.(".pane, .orig-scroll, [role=tablist]")) {
        const go = event.key === "ArrowDown" ? onNext : onPrevious;
        if (!go) return;
        event.preventDefault();
        go();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [phone, summary, compactSingleTab, tab, tabs.join(), onTab, onNext, onPrevious, toggleFull]);

  const onTabKey = (event: KeyboardEvent) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const index = tabs.indexOf(tab);
    const next =
      event.key === "Home" ? tabs[0] : event.key === "End" ? tabs[tabs.length - 1] : tabs[(index + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    if (!next) return;
    onTab(next);
    tabRefs.current[next]?.focus();
  };

  // One list everywhere, in groups: Download (its formats, PDF…, the file list), Copy Markdown and
  // the page, Re-convert…, then Delete. A wide header shows Download as a split button whose caret
  // is the first group; a phone folds it into "⋯" with the other secondary buttons, keeping the
  // ones that must stay in reach (Retry and the other fixes, Stop while items wait).
  const { inline, folded } = headerActs(acts?.shown ?? [], phone);
  const openFiles = () => onTab("files");
  // PDF… after Markdown (it asks about the header and footer, then prints), and last the
  // result's file list, Preview's Files, where each file has its own download.
  // Omit `.zip` once loaded when downloadable archive file count <= 1 (P3).
  const formats = (act: ActSet["shown"][number], from: "split" | "menu"): DownloadEntry[] => {
    const rawEntries = (act.menu ?? []).filter((entry) => entry.key !== "dl-zip" || archiveCount === null || archiveCount > 1);
    const [first, ...rest] = rawEntries;
    return [
      ...(first ? [first] : []),
      ...(tools
        ? [
            {
              key: "dl-pdf",
              label: t.downloadPdf,
              ext: ".pdf",
              icon: "FilePdf" as const,
              disabled: !tools.ready,
              run: () => {
                pdfFrom.current = from;
                setPdfOpen(true);
              },
            },
          ]
        : []),
      ...rest,
      ...(previewable ? [{ key: "dl-files", label: t.viewFileList, icon: "Files" as const, run: openFiles }] : []),
    ];
  };
  const menu: MenuAction[] = [
    ...(props.onRename ? [{ key: "rename", label: t.renameBatch, icon: "PencilSimple" as const, run: beginTitleRename, group: "acts" }] : []),
    ...folded.flatMap((act): MenuAction[] =>
      act.menu
        ? formats(act, "menu").map((entry) => ({ key: entry.key, label: entry.label, ext: entry.ext, icon: entry.icon, run: entry.run, disabled: act.disabled || entry.disabled, group: "download" }))
        : [{ key: act.key, label: act.label, icon: act.icon, run: act.run, disabled: act.disabled, group: "acts" }],
    ),
    // Keep "Open the page" at a stable slot across Details, Preview, Compare and Files;
    // Copy Markdown lives solely on the Markdown toolbar so "⋯" never duplicates it.
    ...(url
      ? [
          {
            key: "page",
            label: t.openPage,
            icon: "ArrowSquareOut" as const,
            run: () => undefined,
            href: url,
            onClick: (event: MouseEvent) => props.onOpenSourcePage?.(url, event),
            hint: t.opensNewTab,
            group: "copy",
          },
        ]
      : []),
    ...(acts?.more ?? []).map((act) => ({ key: act.key, label: act.label, icon: act.icon, run: act.run, disabled: act.disabled, group: "again" })),
  ];

  const viewTabs = tabs.length > 1 && (
    <div class={phone ? "peek-tablist" : "seg peek-views"} role="tablist" aria-label={t.peekViews}>
      {tabs.map((value) => (
        <button
          key={value}
          ref={(node) => {
            tabRefs.current[value] = node;
          }}
          type="button"
          role="tab"
          id={`peek-tab-${value}`}
          aria-selected={tab === value}
          aria-controls="peek-panel"
          tabIndex={tab === value ? 0 : -1}
          class={phone ? (tab === value ? "tab is-on" : "tab") : tab === value ? "is-on" : undefined}
          onClick={() => onTab(value)}
          onKeyDown={onTabKey}
        >
          {labels[value]}
          {value === "files" && item && (
            <FileCount
              key={invKey}
              item={item}
              tab={tab}
              originals={props.originals}
              itemArchive={props.itemArchive === true}
              excerpts={props.excerpts}
              onArchiveCount={setArchiveCount}
            />
          )}
        </button>
      ))}
    </div>
  );

  const header = (
    <header class="peek-head" data-overlay-avoid="">
      {phone && (
        <button type="button" class="icon-btn" aria-label={t.close} onClick={onClose}>
          <Icon name="ArrowLeft" size={18} />
        </button>
      )}
      {position && !phone && (
        <span class="peek-nav">
          <button type="button" class="icon-btn" aria-label={t.previousItem} title={`${t.previousItem} (↑)`} disabled={onPrevious === null} onClick={() => onPrevious?.()}>
            <Icon name="CaretUp" size={15} />
          </button>
          <button type="button" class="icon-btn" aria-label={t.nextItem} title={`${t.nextItem} (↓)`} disabled={onNext === null} onClick={() => onNext?.()}>
            <Icon name="CaretDown" size={15} />
          </button>
          <span class="peek-pos">{t.positionOf(position.index + 1, position.total)}</span>
        </span>
      )}
      {/* An item's name gives up its middle, as file names do; a phone puts it on its own row. */}
      {!item && props.onRename ? (
        <h2 id="peek-title" class={renamingTitle ? "peek-title is-renaming" : "peek-title is-editable"} title={renamingTitle ? undefined : title}>
          {renamingTitle ? (
            <span class="peek-rename-sizer" data-value={draftTitle || props.renamePlaceholder || t.renameBatchPlaceholder}>
              <input
                ref={titleInput}
                type="text"
                class="peek-rename-input"
                value={draftTitle}
                placeholder={props.renamePlaceholder ?? t.renameBatchPlaceholder}
                aria-label={t.batchNameAria}
                disabled={savingTitle}
                onInput={(event) => {
                  const chars = Array.from(event.currentTarget.value);
                  setDraftTitle(chars.length > 120 ? chars.slice(0, 120).join("") : event.currentTarget.value);
                }}
                onBlur={() => void submitTitleRename(false)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !isImeKey(event)) {
                    event.preventDefault();
                    event.stopPropagation();
                    void submitTitleRename(true);
                  }
                }}
              />
            </span>
          ) : (
            <button ref={titleTrigger} type="button" class="peek-title-btn" title={t.renameBatch} onClick={beginTitleRename}>
              <span class="peek-title-text">{title}</span>
              <span class="peek-title-edit" aria-hidden="true">
                <Icon name="PencilSimple" size={13} />
              </span>
            </button>
          )}
        </h2>
      ) : (
        <h2 id="peek-title" class="peek-title" title={item ? undefined : title}>
          {item ? <FileName name={title} url={url !== null} /> : title}
        </h2>
      )}
      {!phone && viewTabs}
      <span class="peek-tools">
        {position && phone && (
          <>
            <button type="button" class="icon-btn" aria-label={t.previousItem} disabled={onPrevious === null} onClick={() => onPrevious?.()}>
              <Icon name="CaretUp" size={16} />
            </button>
            <button type="button" class="icon-btn" aria-label={t.nextItem} disabled={onNext === null} onClick={() => onNext?.()}>
              <Icon name="CaretDown" size={16} />
            </button>
          </>
        )}
        {inline.map((act) =>
          act.menu ? (
            <SplitDownload key={act.key} label={act.label} menuLabel={t.downloadFormats} title={act.title} entries={formats(act, "split")} disabled={act.disabled} />
          ) : (
          <button
            key={act.key}
            type="button"
            class={act.primary ? "btn is-primary-act" : "btn"}
            title={act.title}
            disabled={act.disabled}
            aria-busy={act.busy || undefined}
            onClick={act.run}
          >
            {act.icon && <Icon name={act.icon} size={14} />}
            {act.label}
          </button>
          ),
        )}
        <ActionMenu label={t.moreActions} actions={menu} danger={acts?.danger ?? undefined} plain triggerRef={menuButton} captions={{ download: t.downloadShort }} />
        {pdfOpen && tools && (
          <PdfExportCard t={t} anchor={menuAnchor} furniture={tools.furniture} supervised={props.supervised} onToggle={tools.toggleFurniture} onPrint={tools.exportPdf} onClose={closePdf} />
        )}
        {!summary && !compactSingleTab && !phone && (
          <button type="button" class="icon-btn" aria-pressed={full} aria-label={t.peekFullScreen} title={`${full ? t.peekExitFullScreen : t.peekFullScreen} (F)`} onClick={toggleFull}>
            <Icon name={full ? "ArrowsInSimple" : "ArrowsOutSimple"} size={15} />
          </button>
        )}
        {!phone && (
          <button type="button" class="icon-btn" aria-label={t.close} title={`${t.close} (Esc)`} onClick={onClose}>
            <Icon name="X" size={15} />
          </button>
        )}
      </span>
    </header>
  );

  const body = (
    <div
      ref={frame}
      class={`peek${wide ? " is-full" : ""}${summary && !phone ? " is-summary" : ""}${compactSingleTab ? " is-compact" : ""}${phone ? " is-phone" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-labelledby="peek-title"
      tabIndex={-1}
    >
      {header}
      <ActionError t={t} failure={failure} />
      {phone && tabs.length > 1 && <div class="peek-tabs">{viewTabs}</div>}
      <div id="peek-panel" class="peek-body" role={tabs.length > 1 ? "tabpanel" : undefined} aria-labelledby={tabs.length > 1 ? `peek-tab-${tab}` : undefined}>
        {tab === "details" || item === null ? (
          <div class="peek-details">{props.details}</div>
        ) : (
          <PeekDocument key={invKey} {...props} item={item} mode={tab} stacked={stacked} onTools={setTools} />
        )}
      </div>
      {!phone && !summary && (
        <footer class="peek-keys" aria-hidden="true">
          {position && (
            <span>
              <kbd>↑</kbd>
              <kbd>↓</kbd> {t.keysMove}
            </span>
          )}
          <span>
            <kbd>Esc</kbd> {t.keysClose}
          </span>
          {tabs.includes("compare") && (
            <span>
              <kbd>C</kbd> {t.compare}
            </span>
          )}
          {!compactSingleTab && (
            <span>
              <kbd>F</kbd> {full ? t.peekExitFullScreen : t.peekFullScreen}
            </span>
          )}
        </footer>
      )}
    </div>
  );
  return (
    <PeekVeil frame={frame} phone={phone} full={wide} onClose={onClose} onEscape={renamingTitle ? cancelTitleRename : onClose}>
      {body}
    </PeekVeil>
  );
}

/** The window over the dimmed list; a click on the dimmed part closes it. */
function PeekVeil({
  frame,
  phone,
  full,
  onClose,
  onEscape = onClose,
  children,
}: {
  frame: { current: HTMLDivElement | null };
  phone: boolean;
  full: boolean;
  onClose: () => void;
  onEscape?: () => void;
  children: ComponentChildren;
}) {
  useModal(frame, onEscape);
  // Notices sit at the bottom edge while the phone window covers the tab bar.
  useEffect(() => {
    if (!phone) return;
    const root = document.documentElement;
    root.style.setProperty("--strips-bottom", "env(safe-area-inset-bottom)");
    return () => root.style.removeProperty("--strips-bottom");
  }, [phone]);
  return (
    <div class={`veil peek-veil${phone ? " is-phone" : full ? " is-full" : ""}`} onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      {children}
    </div>
  );
}

/** Keep the document across views of one result. A different result gets fresh
 * state immediately, before the first paint under the new title. */
function PeekDocument({
  t,
  locale,
  item,
  createdAt,
  mode,
  phone,
  stacked,
  onTab,
  onTools,
  onCopied,
  onCopyFailed,
  onOpenSourcePage,
  announce,
  describe,
  originals,
  itemArchive = false,
  originalCapture = false,
  onDownloadAll,
}: PeekProps & { item: SessionItem; mode: "preview" | "compare" | "files"; stacked: boolean; onTools: (tools: DocTools | null) => void }) {
  const doc = useResultDocument(item);
  const invKey = resultKey(item);
  const [tab, setTab] = useState<Tab>("rendered");
  // A failed export or download: an error toast, replaced by the next one.
  const setError = useCallback((message: string | null) => (message === null ? dismissToast(DOC_TOAST) : toast({ id: DOC_TOAST, tone: "error", text: message })), []);
  const [furniture, setFurniture] = useState(readFurniture);
  const rendered = useRef<RenderedState>({ printable: null, images: null, complete: null });
  const printing = useRef<PrintJob | null>(null);
  const exportGen = useRef(0);
  useEffect(() => setError(null), [setError]);
  useEffect(() => {
    exportGen.current += 1;
    printing.current?.cancel();
    printing.current = null;
    return () => {
      exportGen.current += 1;
      printing.current?.cancel();
      printing.current = null;
    };
  }, [item.key, doc.path]);

  const copyMarkdown = useCallback(async (): Promise<boolean> => {
    if (doc.markdown === null) return false;
    const ok = await copyText(doc.markdown);
    if (ok) {
      announce(t.copied);
      onCopied();
    } else onCopyFailed();
    return ok;
  }, [doc.markdown, announce, t.copied, onCopied, onCopyFailed]);

  const exportPdf = useCallback(async () => {
    if (doc.markdown === null) return;
    const gen = ++exportGen.current;
    printing.current?.cancel();
    printing.current = null;
    // The document must be on screen (Rendered, not Compare) to be printed.
    if (tab !== "rendered" || mode !== "preview") {
      onTab("preview");
      setTab("rendered");
      await new Promise((resolve) => setTimeout(resolve, 60));
      if (exportGen.current !== gen) return;
    }
    if (!rendered.current.printable) return;
    setError(null);
    const path = doc.path;
    // A long document is drawn in steps and its pictures load as they come into view: print all of it.
    await rendered.current.complete;
    if (exportGen.current !== gen) return;
    await rendered.current.images?.all();
    if (exportGen.current !== gen) return;
    const source = rendered.current.printable;
    if (!source) return;
    const job = printDocument({
      source,
      title: readable(basename(path || item.name)).replace(/\.llm\.md$/i, "").replace(/\.md$/i, ""),
      furniture,
      isCurrent: () => exportGen.current === gen,
      messages: { loading: t.printImagesLoading, broken: t.printImageBroken },
    });
    printing.current = job;
    announce(t.exportPdf);
    job.done.then(
      () => undefined,
      (failure: Error) => {
        if (failure.name !== "AbortError" && exportGen.current === gen) setError(failure.message);
      },
    );
  }, [doc.markdown, doc.path, tab, mode, furniture, item.name, t, announce, onTab]);

  useEffect(() => {
    onTools({
      key: invKey,
      ready: doc.markdown !== null,
      copy: () => void copyMarkdown(),
      exportPdf: () => void exportPdf(),
      furniture,
      toggleFurniture: () => {
        const next = !furniture;
        setFurniture(next);
        storeFurniture(next);
      },
    });
  }, [invKey, doc.path, doc.markdown, copyMarkdown, exportPdf, furniture]);
  useEffect(() => () => onTools(null), []);

  return (
    <>
      {mode === "compare" ? (
        <CompareView t={t} locale={locale} item={item} doc={doc} createdAt={createdAt} describe={describe} phone={phone} stacked={stacked} originalCapture={originalCapture} onCopy={copyMarkdown} onOpenSourcePage={onOpenSourcePage} />
      ) : (
        <MarkdownView
          t={t}
          locale={locale}
          item={item}
          doc={doc}
          createdAt={createdAt}
          describe={describe}
          tab={mode === "files" ? "files" : tab}
          onTab={(next) => {
            if (next === "files") onTab("files");
            else {
              if (mode === "files") onTab("preview");
              setTab(next);
            }
          }}
          rendered={rendered}
          onError={setError}
          onCopy={copyMarkdown}
          originals={originals}
          itemArchive={itemArchive}
          onDownloadAll={onDownloadAll}
        />
      )}
    </>
  );
}
