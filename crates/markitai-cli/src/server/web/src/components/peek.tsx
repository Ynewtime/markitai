// The peek window: a click on a conversion opens one window over the dimmed
// list, with Preview, Compare, Files and Details in the header (a clean tab row
// on phones), previous/next with its position, the one or two actions that
// matter and "⋯" for the rest. The expand button (or F) grows it to the whole
// viewport and back, remembered per browser; on a phone it always fills the
// screen. Up/Down move between items (outside the scrolling document), C
// switches Compare, Escape closes.
import type { ComponentChildren } from "preact";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { useModal } from "../hooks/use-modal.ts";
import { useOriginal, cachedOriginal } from "../hooks/use-original.ts";
import { useResultDocument } from "../hooks/use-result-document.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { headerActs } from "../lib/acts.ts";
import { readFull, storeFull, takePreviewView } from "../lib/peek-pref.ts";
import { copyText } from "../lib/clipboard.ts";
import { basename, readable } from "../lib/format.ts";
import { printDocument, type PrintJob } from "../lib/print.ts";
import { cachedExcerpt, loadExcerpt, resultKey } from "../lib/results.ts";
import { dismissToast, toast } from "../lib/toast.ts";
import type { SessionItem } from "../lib/session.ts";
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
  phone: boolean;
  compareAvailable: boolean;
  /** The server can capture URL snapshots on demand for Compare (`features.original_capture`). */
  originalCapture?: boolean;
  /** Capabilities `supervised`: an app saves the exported PDF itself (PdfExportCard). */
  supervised: boolean;
  /** The server keeps originals (`features.original`): Files lists the item's own. */
  originals: boolean;
  /** Download all .zip of the item, or null when the server offers none. */
  onDownloadAll: (() => void) | null;
  acts: ActSet | null;
  /** The source page of a URL item, offered as "Open the page". */
  url: string | null;
  failure: ActionFailure | null;
  details: ComponentChildren;
  onTab: (tab: PeekTab) => void;
  onPrevious: (() => void) | null;
  onNext: (() => void) | null;
  onClose: () => void;
  onCopied: () => void;
  onCopyFailed: () => void;
  announce: (message: string) => void;
  describe: (error: unknown) => { text: string; detail: string };
}

export function Peek(props: PeekProps) {
  const { t, item, title, position, phone, compareAvailable, acts, url, failure, onTab, onPrevious, onNext, onClose } = props;
  const frame = useRef<HTMLDivElement>(null);
  const tabRefs = useRef<Record<PeekTab, HTMLButtonElement | null>>({ details: null, preview: null, compare: null, files: null });
  const [docTools, setTools] = useState<DocTools | null>(null);
  const [docCount, setDocCount] = useState<{ key: string; count: number } | null>(null);
  const [excerptCount, setExcerptCount] = useState<{ key: string; count: number } | null>(null);
  const [pdfOpen, setPdfOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement | null>(null);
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
  useEffect(() => setPdfOpen(false), [invKey, tools === null]);
  // Populate the Files count badge from the shared 16 KiB excerpt cache even when on
  // Details (without mounting PeekDocument or issuing a redundant whole-document fetch).
  useEffect(() => {
    if (!previewable || !item || !invKey) return;
    const origBonus = props.originals && cachedOriginal(item)?.download ? 1 : 0;
    const known = cachedExcerpt(invKey);
    if (known) {
      setExcerptCount({ key: invKey, count: known.artifacts.length + origBonus });
      return;
    }
    let stale = false;
    loadExcerpt(item, true).then(
      (value) => {
        if (stale) return;
        const bonus = props.originals && cachedOriginal(item)?.download ? 1 : 0;
        setExcerptCount({ key: invKey, count: value.artifacts.length + bonus });
      },
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [previewable, invKey, props.originals]);
  const fileCount =
    invKey !== null && docCount?.key === invKey
      ? docCount.count
      : invKey !== null && excerptCount?.key === invKey
        ? excerptCount.count
        : undefined;
  const handleFileCount = useCallback(
    (key: string, count: number | undefined) => {
      if (count !== undefined) setDocCount({ key, count });
    },
    [],
  );
  // Preview first, then Compare, Files (the item's output inventory), and Details last.
  const tabs: PeekTab[] = previewable ? (compareAvailable ? ["preview", "compare", "files", "details"] : ["preview", "files", "details"]) : ["details"];
  const tab = tabs.includes(props.tab) ? props.tab : "details";
  const labels: Record<PeekTab, string> = { details: t.peekDetails, preview: t.preview, compare: t.compare, files: t.filesTab };
  const summary = item === null;
  const [full, setFull] = useState(readFull);
  const wide = !summary && full && !phone;
  const toggleFull = useCallback(() => {
    setFull((value) => {
      storeFull(!value);
      return !value;
    });
  }, []);

  // Keys that work anywhere in the window.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || typing(event.target)) return;
      if (document.querySelector(".confirm-card, .menu, .pdf-card, .toc-sheet")) return;
      const target = event.target as Element | null;
      if (target?.closest?.(".conv-list")) return;
      if ((event.key === "f" || event.key === "F") && !phone && !summary) {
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
  }, [phone, summary, tab, tabs.join(), onTab, onNext, onPrevious, toggleFull]);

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
  const formats = (act: ActSet["shown"][number], from: "split" | "menu"): DownloadEntry[] => {
    const [first, ...rest] = act.menu ?? [];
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
    ...folded.flatMap((act): MenuAction[] =>
      act.menu
        ? formats(act, "menu").map((entry) => ({ key: entry.key, label: entry.label, ext: entry.ext, icon: entry.icon, run: entry.run, disabled: act.disabled || entry.disabled, group: "download" }))
        : [{ key: act.key, label: act.label, icon: act.icon, run: act.run, disabled: act.disabled, group: "acts" }],
    ),
    ...(tools ? [{ key: "copy", label: t.copyMarkdown, icon: "Copy" as const, run: tools.copy, disabled: !tools.ready, group: "copy" }] : []),
    // Compare's header opens the page itself; elsewhere "⋯" does.
    ...(url && tab !== "compare" ? [{ key: "page", label: t.openPage, icon: "ArrowSquareOut" as const, run: () => undefined, href: url, hint: t.opensNewTab, group: "copy" }] : []),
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
          {value === "files" && previewable && (
            <span class={fileCount === undefined ? "tab-count is-pending" : "tab-count"} aria-hidden={fileCount === undefined ? "true" : undefined}>
              {fileCount ?? 0}
            </span>
          )}
        </button>
      ))}
    </div>
  );

  const header = (
    <header class="peek-head">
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
      <h2 id="peek-title" class="peek-title" title={item ? undefined : title}>
        {item ? <FileName name={title} url={url !== null} /> : title}
      </h2>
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
            class={act.primary ? "btn btn-primary" : "btn"}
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
        {!summary && !phone && (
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
      class={`peek${wide ? " is-full" : ""}${summary && !phone ? " is-summary" : ""}${phone ? " is-phone" : ""}`}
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
          <PeekDocument key={invKey} {...props} item={item} mode={tab} onTools={setTools} onFileCount={handleFileCount} />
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
          <span>
            <kbd>F</kbd> {full ? t.peekExitFullScreen : t.peekFullScreen}
          </span>
        </footer>
      )}
    </div>
  );
  return (
    <PeekVeil frame={frame} phone={phone} full={wide} onClose={onClose}>
      {body}
    </PeekVeil>
  );
}

/** The window over the dimmed list; a click on the dimmed part closes it. */
function PeekVeil({ frame, phone, full, onClose, children }: { frame: { current: HTMLDivElement | null }; phone: boolean; full: boolean; onClose: () => void; children: ComponentChildren }) {
  useModal(frame, onClose);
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
  onTab,
  onTools,
  onFileCount,
  onCopied,
  onCopyFailed,
  announce,
  describe,
  originals,
  originalCapture = false,
  onDownloadAll,
}: PeekProps & { item: SessionItem; mode: "preview" | "compare" | "files"; onTools: (tools: DocTools | null) => void; onFileCount: (key: string, count: number | undefined) => void }) {
  const doc = useResultDocument(item);
  const { descriptor: original } = useOriginal(item, originals);
  const invKey = resultKey(item);
  // Rendered, or Source when Details' result start asked for it
  const [tab, setTab] = useState<Tab>(takePreviewView);
  // A failed export or download: an error toast, replaced by the next one.
  const setError = useCallback((message: string | null) => (message === null ? dismissToast(DOC_TOAST) : toast({ id: DOC_TOAST, tone: "error", text: message })), []);
  const [furniture, setFurniture] = useState(readFurniture);
  const rendered = useRef<RenderedState>({ printable: null, images: null, complete: null });
  const printing = useRef<PrintJob | null>(null);
  const exportGen = useRef(0);
  useEffect(() => setError(null), [setError]);
  useEffect(() => {
    const kept = original?.download ? original : null;
    onFileCount(invKey, doc.result ? doc.result.artifacts.length + (kept ? 1 : 0) : undefined);
  }, [invKey, doc.result, original?.download, onFileCount]);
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
        <CompareView t={t} locale={locale} item={item} doc={doc} createdAt={createdAt} describe={describe} phone={phone} originalCapture={originalCapture} onCopy={copyMarkdown} />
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
          onDownloadAll={onDownloadAll}
        />
      )}
    </>
  );
}
