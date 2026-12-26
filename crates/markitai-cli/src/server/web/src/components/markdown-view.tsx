// A result's document: Rendered, Source, Diff (only for an exact base/LLM
// pair) and Files, with the Base | LLM switch. Rendered starts with the
// front-matter card and the conversion's notices; long tables show their first
// 500 rows with a sticky header and "Show all rows"; code blocks are
// highlighted by a module loaded only when there is code, and ```mermaid
// blocks drawn as diagrams by one loaded only when there is one. Every pane has the
// same fixed height, so switching tabs never moves the frame. Rendering is
// sanitized and pinned to the result's own files.
//
// A long document stays responsive: Rendered draws its first chunk at once and
// the rest a few chunks per frame, each chunk laid out and painted only near
// the viewport (`content-visibility`), pictures fetched only as they come
// near; a drawn document is kept for the next view of it (Details, Compare and
// back) instead of being drawn again. Source and Diff are built the first time
// they are opened, in blocks the browser also skips off screen, and Diff folds
// unchanged stretches. A document with enough headings gets its contents.
import type { ComponentChildren } from "preact";
import { createPortal } from "preact/compat";
import type { RefObject } from "preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { fetchBlob, fetchText, filePath, imagePath, ticketDownloads } from "../api/client.ts";
import { hasToken } from "../api/token.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { useFileOriginal } from "../hooks/use-original.ts";
import type { ResultDocument } from "../hooks/use-result-document.ts";
import { compareLines, foldRows, sideBySide, type Comparison, type DiffRow, type SideCell, type SideRow } from "../lib/diff.ts";
import { download, interceptDownload } from "../lib/download.ts";
import {
  FIND_EVENT,
  FindHighlighter,
  MAX_FIND_MATCHES,
  findStringMatches,
  findTextMatches,
  supportsCssHighlights,
  type FindAction,
} from "../lib/find.ts";
import { basename, fmtBytes, localeTag, readable } from "../lib/format.ts";
import { scrollBehavior } from "../lib/motion.ts";
import { cardFacts, parseFrontMatter } from "../lib/frontmatter.ts";
import { collectFootnoteDefinitions } from "../lib/footnote-syntax.ts";
import {
  type DocumentPlan,
  type Heading,
  type ImageLoads,
  loadArtifactImages,
  countTableRows,
  emptyPlan,
  loadLibraries,
  isInternalAnchorId,
  readPiece,
  renderChunk,
  renderMarkdown,
  replacePicture,
  type RenderContext,
  splitFrontmatter,
  splitMarkdown,
} from "../lib/markdown.ts";
import { drawDiagrams } from "../lib/diagram.ts";
import { typeset } from "../lib/math.ts";
import { groupNotices, noticeEntries } from "../lib/notices.ts";
import { cachedExcerpt, resultKey } from "../lib/results.ts";
import type { SessionItem } from "../lib/session.ts";
import { hasOpenLayer } from "../ui/layer-stack.ts";
import {
  capTables,
  repairTables,
  freezeColumns,
  unfreezeColumns,
  markNumericColumns,
  syncTableWrapNeed,
  MARKER,
  ROW_CHUNK,
  ROW_LIMIT,
  tableSlice,
  type CappedTable,
} from "../lib/tables.ts";
import { entryAt, tocEntries } from "../lib/toc.ts";
import { FindBar } from "./find-bar.tsx";
import { FrontCard } from "./front-matter.tsx";
import { Icon, Logo } from "./icons.tsx";
import { Skeleton } from "./skeleton.tsx";
import { TocAside, TocSheet } from "./toc.tsx";

/** Larger sides are offered as downloads instead of being compared in the page. */
const DIFF_BYTES = 8 * 1024 * 1024;
/** Tables taller than this scroll inside their own frame, under a sticky header. */
const TALL_ROWS = 24;

export type Tab = "rendered" | "source" | "diff" | "files";

export interface RenderedState {
  printable: HTMLElement | null;
  images: ImageLoads | null;
  /** Settles once every chunk of the document is drawn. */
  complete: Promise<void> | null;
}

/** Work per slice while the rest of a document is drawn; then the page answers again. */
const SLICE_MS = 10;
/** The reading line, below the pane's top: the heading at or above it is the one being read (a
 * heading the contents scrolls to sits 12 px below the top). */
const SPY_LINE = 32;
/** What the reader does to scroll (any of these ends the contents' pin). */
const UNPIN_EVENTS = ["wheel", "touchstart", "keydown", "pointerdown"] as const;
/** Contents beside the document from this window width; below, a sheet. */
const TOC_WIDE = 900;
const TOC_KEY = "markitai.toc";
/** Drawn documents kept for their next view. */
const KEEP_DRAWN = 2;

/** A document drawn in full, kept while another view shows. */
interface Drawn {
  nodes: HTMLElement[];
  plan: DocumentPlan;
  /** The element of each of the plan's headings, once its chunk is drawn. */
  headings: (HTMLElement | null)[];
  capped: CappedTable[];
  capHosts: HTMLElement[];
  loads: ImageLoads;
  scroll: number;
}
const drawnDocuments = new Map<string, Drawn>();
function keepDrawn(key: string, drawn: Drawn): void {
  drawnDocuments.get(key)?.loads.dispose();
  drawnDocuments.delete(key);
  drawnDocuments.set(key, drawn);
  while (drawnDocuments.size > KEEP_DRAWN) {
    const [oldest, entry] = drawnDocuments.entries().next().value as [string, Drawn];
    entry.loads.dispose();
    drawnDocuments.delete(oldest);
  }
}
/** A kept document leaves the cache while a view shows it, so two views never share its nodes. */
function takeDrawn(key: string): Drawn | null {
  const drawn = drawnDocuments.get(key) ?? null;
  drawnDocuments.delete(key);
  return drawn;
}
const comparisons = new Map<string, Comparison>();

const yieldToMain = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/** A chunk's height before it is laid out, from its length and pictures, so the scroll bar is about right. */
function estimateHeight(characters: number, images: number, width: number): number {
  const perLine = Math.max(16, (width - 64) / 11);
  return Math.round((characters / perLine) * 29 + images * 300 + 24);
}

function readTocOpen(): boolean {
  try {
    return localStorage.getItem(TOC_KEY) !== "hidden";
  } catch {
    return true;
  }
}
function storeTocOpen(open: boolean): void {
  try {
    localStorage.setItem(TOC_KEY, open ? "shown" : "hidden");
  } catch {
    // A browser without storage keeps the choice for this page only.
  }
}

interface HighlightModule {
  highlightAll(root: ParentNode, done?: () => void): () => void;
}
let highlighter: Promise<HighlightModule> | null = null;
function loadHighlighter(): Promise<HighlightModule> {
  highlighter ??= import("/ui/highlight.js") as Promise<HighlightModule>;
  highlighter.catch(() => {
    highlighter = null;
  });
  return highlighter;
}

export function MarkdownView({
  t,
  locale,
  item,
  doc,
  createdAt,
  describe,
  tab,
  onTab,
  compact = false,
  rendered,
  onRendered,
  onError,
  onCopy,
  originals = false,
  itemArchive = false,
  onDownloadAll = null,
}: {
  t: Dict;
  locale: Locale;
  item: SessionItem;
  doc: ResultDocument;
  createdAt: string | null;
  describe: (error: unknown) => { text: string; detail: string };
  tab: Tab;
  onTab: (tab: Tab) => void;
  /** Compare: only Rendered and Source, no notices. */
  compact?: boolean;
  rendered?: RefObject<RenderedState>;
  /** Files lists the item's original too (the server keeps originals). */
  originals?: boolean;
  /** The server zips an item's files and its original (`features.item_archive`). */
  itemArchive?: boolean;
  /** Files' Download all .zip; null hides it. */
  onDownloadAll?: (() => void) | null;
  /** Called with the rendered body once its content is in place (and with null when it goes). */
  onRendered?: (root: HTMLElement | null) => void;
  onError?: (message: string) => void;
  /** Copy the currently active Markdown source (resolves true on success). */
  onCopy?: () => Promise<boolean>;
}) {
  const { result, pair, shown, path, markdown } = doc;
  const { kept, loading: originalLoading } = useFileOriginal(item, originals && !compact);
  const fileCount = result ? result.artifacts.length + (kept ? 1 : 0) : undefined;
  const body = useRef<HTMLDivElement>(null);
  const printable = useRef<HTMLDivElement>(null);
  const tabs = useRef<Record<Tab, HTMLButtonElement | null>>({ rendered: null, source: null, diff: null, files: null });
  const [renderError, setRenderError] = useState<unknown>(null);
  /** The rendered body is in place; until then its skeleton holds the frame. */
  const [ready, setReady] = useState(false);
  const [diff, setDiff] = useState<Comparison | { kind: "error"; error: unknown } | null>(null);
  const [expanding, setExpanding] = useState<Record<number, number>>({});
  const capped = useRef<CappedTable[]>([]);
  /** The caption placeholder of each capped table, by index: never looked up in a large document. */
  const capHosts = useRef<HTMLElement[]>([]);
  const filesOnly = !compact && tab === "files";
  const order: Tab[] = compact ? ["rendered", "source"] : pair ? ["rendered", "source", "diff"] : ["rendered", "source"];
  const active: Tab = filesOnly ? "files" : order.includes(tab) ? tab : "rendered";
  const [copied, setCopied] = useState(false);
  useEffect(() => setCopied(false), [item.key, path]);
  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1600);
    return () => clearTimeout(timer);
  }, [copied]);
  const copySource = () => {
    if (!onCopy || markdown === null) return;
    void onCopy().then((ok) => {
      if (ok) setCopied(true);
    });
  };
  const viewer = useRef<HTMLDivElement>(null);
  const pane = useRef<HTMLDivElement>(null);
  const sourcePane = useRef<HTMLDivElement>(null);
  const diffPane = useRef<HTMLDivElement>(null);
  const findInput = useRef<HTMLInputElement>(null);
  const findHighlighter = useRef<FindHighlighter | null>(null);
  const findKeyRef = useRef("");
  const findScrolledKeyRef = useRef("");
  const findIndexRef = useRef(-1);
  const findTotalRef = useRef(0);
  const [findOpen, setFindOpen] = useState(false);
  const [findQuery, setFindQuery] = useState("");
  const [findCase, setFindCase] = useState(false);
  const [findIndex, setFindIndex] = useState(-1);
  const [findTotal, setFindTotal] = useState(0);
  const [findTruncated, setFindTruncated] = useState(false);
  const [contentEpoch, setContentEpoch] = useState(0);
  const searchable = active === "rendered" || active === "source" || active === "diff";
  const declarativeFind = !supportsCssHighlights() && findOpen && findQuery.length > 0 && (active === "source" || active === "diff");
  const findSpec: DeclarativeFind | null = declarativeFind
    ? { query: findQuery, caseSensitive: findCase, activeIndex: findIndex }
    : null;
  /** Draws every chunk up to the given one now (a contents jump past the drawn part). */
  const drawUpTo = useRef<(chunk: number) => void>(() => undefined);
  /** Incrementally draws remaining chunks across animation slices until `predicate()` succeeds. */
  const drawUntil = useRef<(predicate: () => boolean) => Promise<void>>(async () => undefined);
  /** Active cleanup for in-pane fragment jump listeners / highlight timers. */
  const anchorCleanup = useRef<(() => void) | null>(null);
  const loadsRef = useRef<ImageLoads | null>(null);
  const headingEls = useRef<(HTMLElement | null)[]>([]);
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [reading, setReading] = useState(0);
  /** The heading chosen in the contents, kept marked until the reader scrolls. */
  const pinned = useRef<number | null>(null);
  const [wide, setWide] = useState(true);
  const [tocOpen, setTocOpen] = useState(readTocOpen);
  const [sheet, setSheet] = useState(false);
  const [sourceSeen, setSourceSeen] = useState(active === "source");
  const [opened, setOpened] = useState<ReadonlySet<number>>(new Set());

  const split = useMemo(() => (markdown === null ? null : splitFrontmatter(markdown)), [markdown]);
  // The card leaves out a title the document repeats as its first heading.
  const front = useMemo(() => cardFacts(parseFrontMatter(split?.frontmatter ?? null), split?.body ?? ""), [split]);
  const notices = useMemo(() => (compact ? [] : groupNotices(noticeEntries(item))), [compact, item.warnings, item.key, item.name]);

  // ---- Rendered: the first chunk at once, the rest a few per frame
  useEffect(() => {
    const target = body.current;
    if (!target || split === null || !result) return;
    let stale = false;
    let complete = false;
    let drawn: Drawn | null = null;
    const stops: (() => void)[] = [];
    let finished: () => void = () => undefined;
    const done = new Promise<void>((resolve) => {
      finished = resolve;
    });
    if (rendered) rendered.current.complete = done;
    setRenderError(null);
    setExpanding({});
    setReading(0);
    pinned.current = null;
    const key = `${resultKey(item)}|${item.itemId}|${path}|${locale}|${hasToken() ? "header" : "url"}`;
    const placeholder = (alt: string) => t.imagePlaceholder(alt || t.imageUnavailable);
    const context: RenderContext = {
      documentPath: path,
      artifacts: result.artifacts,
      // With a token, images are fetched with the header instead of a tokened URL.
      imageURL: (relpath) => (hasToken() ? null : imagePath(item.jobId, item.itemId, relpath)),
      fileURL: (relpath) => filePath(item.jobId, relpath),
      placeholder,
      fallbackAlt: t.figureFrom(readable(item.name)),
      tableLabel: t.tableAria,
      codeLabel: t.codeAria,
      taskCheckedLabel: t.taskChecked,
      taskUncheckedLabel: t.taskUnchecked,
      calloutTitle: t.calloutTitle,
      seenAnchors: new Set<string>(),
    };
    // The section being read: the last heading at or above the top of the reading area. The
    // chunk at that line is found by its box (a chunk off screen is never laid out for this),
    // then only that chunk's headings are measured. After a jump from the contents the chosen
    // entry stays marked until the reader scrolls (pictures loading below it move the rest).
    let frame = 0;
    const locate = () => {
      frame = 0;
      if (pinned.current !== null) return setReading(pinned.current);
      const scroller = pane.current;
      const nodes = drawn?.nodes ?? [];
      if (!scroller || !drawn || !nodes.length) return;
      const line = scroller.getBoundingClientRect().top + SPY_LINE;
      let low = 0;
      let high = nodes.length - 1;
      let at = 0;
      while (low <= high) {
        const middle = (low + high) >> 1;
        if ((nodes[middle] as HTMLElement).getBoundingClientRect().top <= line) {
          at = middle;
          low = middle + 1;
        } else high = middle - 1;
      }
      let found = 0;
      for (const [index, heading] of drawn.plan.headings.entries()) {
        if (heading.chunk > at) break;
        const element = headingEls.current[index];
        if (heading.chunk < at || (element && element.getBoundingClientRect().top <= line)) found = index;
      }
      setReading(found);
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(locate);
    };
    // The reader's own scrolling (wheel, touch, keys, the scroll bar) ends a jump's pin.
    const unpin = () => {
      pinned.current = null;
    };
    const spying = !compact ? pane.current : null;
    spying?.addEventListener("scroll", onScroll, { passive: true });
    for (const kind of UNPIN_EVENTS) spying?.addEventListener(kind, unpin, { passive: true });
    const highlight = (root: HTMLElement) => {
      if (!root.querySelector("pre > code")) return;
      loadHighlighter().then(
        (module) => {
          if (!stale) stops.push(module.highlightAll(root, () => !stale && setContentEpoch((n) => n + 1)));
        },
        () => undefined,
      );
    };
    const finish = () => {
      complete = true;
      if (rendered) rendered.current.images = drawn?.loads ?? null;
      setExpanding(Object.fromEntries((drawn?.capped ?? []).map((_, index) => [index, -1])));
      finished();
      onRendered?.(target);
    };

    const tableObserver =
      typeof ResizeObserver === "function"
        ? new ResizeObserver((entries) => {
            for (const entry of entries) {
              const frame = (entry.target as HTMLElement).closest<HTMLElement>(".table-wrap");
              if (frame) syncTableWrapNeed(frame);
            }
          })
        : null;
    if (tableObserver) stops.push(() => tableObserver.disconnect());
    const observeTables = (root: ParentNode, reset = false) => {
      for (const frame of root.querySelectorAll<HTMLElement>(".table-wrap")) {
        if (reset) delete frame.dataset.wrapWidth;
        const scroller = frame.querySelector<HTMLElement>(":scope > .table-scroll");
        if (scroller) tableObserver?.observe(scroller);
        syncTableWrapNeed(frame);
      }
    };

    const kept = takeDrawn(key);
    if (kept) {
      // Shown before: its nodes come back as they were, pictures included.
      drawn = kept;
      loadsRef.current = kept.loads;
      target.replaceChildren(...kept.nodes);
      observeTables(target, true);
      capped.current = kept.capped;
      capHosts.current = kept.capHosts;
      headingEls.current = kept.headings;
      setHeadings(kept.plan.headings);
      setReady(true);
      const scroll = kept.scroll;
      requestAnimationFrame(() => {
        if (stale || !pane.current) return;
        if (scroll) pane.current.scrollTop = scroll;
        locate();
      });
      finish();
    } else {
      setReady(false);
      target.replaceChildren();
      headingEls.current = [];
      capHosts.current = [];
      const cut = capTables(repairTables(split.body));
      capped.current = cut.tables;
      loadLibraries()
        .then(async (libraries) => {
          if (stale) return;
          // Read a piece at a time as the chunks need them; the contents grow with it.
          const pieces = splitMarkdown(cut.markdown);
          const knownFootnotes = collectFootnoteDefinitions(cut.markdown);
          const plan = emptyPlan(countTableRows(cut.markdown));
          let read = 0;
          const loads = loadArtifactImages(
            target,
            (relpath) => fetchBlob(imagePath(item.jobId, item.itemId, relpath)).then((file) => file.blob),
            (image) => void replacePicture(image, placeholder(image.getAttribute("alt") ?? "")),
            { lazy: true },
          );
          if (rendered) rendered.current.images = loads;
          loadsRef.current = loads;
          const current: Drawn = { nodes: [], plan, headings: [], capped: cut.tables, capHosts: capHosts.current, loads, scroll: 0 };
          drawn = current;
          headingEls.current = current.headings;
          let listed = -1;
          const list = () => {
            if (plan.headings.length === listed) return;
            listed = plan.headings.length;
            setHeadings(plan.headings.slice());
          };
          const tables = { offset: 0 };
          const width = target.clientWidth || 760;
          let next = 0;
          let headingCursor = 0;
          const more = () => {
            while (next >= plan.chunks.length && read < pieces.length) readPiece(libraries, plan, pieces[read++] ?? "", knownFootnotes);
            return next < plan.chunks.length;
          };
          const drawOne = () => {
            const index = next++;
            const fragment = renderChunk(libraries, plan, index, context, tables);
            // A capped table's marker paragraph becomes its caption bar.
            for (const paragraph of [...fragment.querySelectorAll("p")]) {
              const text = paragraph.textContent ?? "";
              if (!text.startsWith(MARKER)) continue;
              const table = Number(text.slice(MARKER.length));
              if (!cut.tables[table] || !Number.isSafeInteger(table)) continue;
              const bar = document.createElement("div");
              bar.className = "table-cap";
              bar.setAttribute("data-cap", String(table));
              current.capHosts[table] = bar;
              paragraph.replaceWith(bar);
              bar.previousElementSibling?.classList.add("is-capped");
              setExpanding((previous) => ({ ...previous, [table]: -1 }));
            }
            for (const wrap of fragment.querySelectorAll<HTMLElement>(".table-scroll")) {
              const table = wrap.querySelector("table");
              if (!table) continue;
              markNumericColumns(table);
              const isTall = table.rows.length > TALL_ROWS;
              if (isTall) wrap.classList.add("is-tall");
              else wrap.classList.add("is-wrapped");
              const frame = document.createElement("div");
              const emptyHead = Boolean(
                table.tHead &&
                  table.tHead.rows.length > 0 &&
                  [...table.tHead.rows].every((row) => [...row.cells].every((cell) => !(cell.textContent ?? "").trim())),
              );
              frame.className = [
                "table-wrap",
                wrap.classList.contains("is-capped") ? "is-capped" : "",
                emptyHead ? "has-empty-head" : "",
              ]
                .filter(Boolean)
                .join(" ");
              const bar = document.createElement("div");
              bar.className = "table-bar";
              const btn = document.createElement("button");
              btn.type = "button";
              btn.className = "table-wrap-btn";
              btn.setAttribute("aria-pressed", String(!isTall));
              btn.setAttribute("aria-label", t.tableWrapAria);
              btn.title = t.tableWrapAria;
              const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
              svg.setAttribute("width", "15");
              svg.setAttribute("height", "15");
              svg.setAttribute("viewBox", "0 0 256 256");
              svg.setAttribute("fill", "none");
              svg.setAttribute("stroke", "currentColor");
              svg.setAttribute("stroke-width", "18");
              svg.setAttribute("stroke-linecap", "round");
              svg.setAttribute("stroke-linejoin", "round");
              svg.setAttribute("aria-hidden", "true");
              svg.setAttribute("focusable", "false");
              const l1 = document.createElementNS("http://www.w3.org/2000/svg", "line");
              l1.setAttribute("x1", "36");
              l1.setAttribute("y1", "64");
              l1.setAttribute("x2", "220");
              l1.setAttribute("y2", "64");
              const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
              p.setAttribute("d", "M36 128 H184 a32 32 0 0 1 0 64 H136");
              const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
              poly.setAttribute("points", "156 172 136 192 156 212");
              const l2 = document.createElementNS("http://www.w3.org/2000/svg", "line");
              l2.setAttribute("x1", "36");
              l2.setAttribute("y1", "192");
              l2.setAttribute("x2", "96");
              l2.setAttribute("y2", "192");
              svg.append(l1, p, poly, l2);
              btn.append(svg);
              bar.append(btn);
              // Share the row with an immediately preceding short table caption paragraph when present.
              let captionCandidate: Element | null = wrap.previousElementSibling;
              while (
                captionCandidate &&
                captionCandidate.tagName === "P" &&
                !(captionCandidate.textContent ?? "").trim() &&
                captionCandidate.querySelector("a[id]")
              ) {
                captionCandidate = captionCandidate.previousElementSibling;
              }
              if (!captionCandidate && target.lastElementChild?.classList.contains("doc-chunk")) {
                captionCandidate = target.lastElementChild.lastElementChild;
              }
              if (
                captionCandidate instanceof HTMLElement &&
                captionCandidate.tagName === "P" &&
                !captionCandidate.querySelector("img, svg, video, pre, table")
              ) {
                const captionText = (captionCandidate.textContent ?? "").trim();
                if (captionText.length > 0 && (captionText.length <= 140 || /^(?:Table|Tab\.|表)\s*[\dA-Za-z]/i.test(captionText))) {
                  frame.classList.add("has-caption");
                  bar.classList.add("has-caption");
                  bar.prepend(captionCandidate);
                }
              }
              wrap.replaceWith(frame);
              frame.append(bar, wrap);
            }
            const chunk = document.createElement("div");
            chunk.className = "doc-chunk";
            chunk.style.setProperty("contain-intrinsic-size", `auto ${estimateHeight(plan.sizes[index] ?? 0, fragment.querySelectorAll("img").length, width)}px`);
            chunk.append(fragment);
            // The chunk's top-level headings, in order, are the plan's headings of this chunk.
            while (headingCursor < plan.headings.length && (plan.headings[headingCursor] as Heading).chunk < index) headingCursor++;
            const start = headingCursor;
            while (headingCursor < plan.headings.length && (plan.headings[headingCursor] as Heading).chunk === index) headingCursor++;
            if (headingCursor > start) {
              const count = headingCursor - start;
              const found = [...chunk.children].filter((element): element is HTMLElement => /^H[1-6]$/.test(element.tagName));
              let cursor = 0;
              for (let position = start; position < headingCursor; position++) {
                const heading = plan.headings[position] as Heading;
                let exact: HTMLElement | undefined;
                if (found.length === count) {
                  exact = found[cursor];
                  if (exact) cursor += 1;
                } else {
                  for (let i = cursor; i < found.length; i++) {
                    if ((found[i]?.textContent ?? "").trim() === heading.text) {
                      exact = found[i];
                      cursor = i + 1;
                      break;
                    }
                  }
                }
                if (!exact) continue;
                current.headings[position] = exact;
              }
            }
            target.append(chunk);
            observeTables(chunk);
            void typeset(chunk).then(() => !stale && setContentEpoch((n) => n + 1));
            void drawDiagrams(chunk, t).then(() => !stale && setContentEpoch((n) => n + 1));
            current.nodes.push(chunk);
            loads.add(chunk);
            highlight(chunk);
          };
          drawUpTo.current = (chunk) => {
            while (!stale && next <= chunk && more()) drawOne();
            list();
          };
          drawUntil.current = async (predicate) => {
            while (!stale && !predicate() && more()) {
              const until = performance.now() + SLICE_MS;
              do drawOne();
              while (!stale && !predicate() && more() && performance.now() < until);
              list();
              if (!stale && !predicate() && more()) await yieldToMain();
            }
          };
          if (more()) drawOne();
          list();
          setReady(true);
          while (more()) {
            await yieldToMain();
            if (stale) return;
            const until = performance.now() + SLICE_MS;
            do drawOne();
            while (more() && performance.now() < until);
            list();
          }
          finish();
        })
        .catch((error: unknown) => !stale && setRenderError(error));
    }
    return () => {
      stale = true;
      drawUpTo.current = () => undefined;
      drawUntil.current = async () => undefined;
      anchorCleanup.current?.();
      anchorCleanup.current = null;
      for (const stop of stops) stop();
      spying?.removeEventListener("scroll", onScroll);
      for (const kind of UNPIN_EVENTS) spying?.removeEventListener(kind, unpin);
      cancelAnimationFrame(frame);
      if (drawn && complete) {
        drawn.scroll = pane.current?.scrollTop ?? 0;
        keepDrawn(key, drawn);
      } else drawn?.loads.dispose();
      if (rendered && rendered.current.images === drawn?.loads) rendered.current.images = null;
      if (loadsRef.current === drawn?.loads) loadsRef.current = null;
      onRendered?.(null);
    };
  }, [split, path, result, item.jobId, item.name, t]);

  useEffect(() => {
    if (rendered) rendered.current.printable = printable.current;
  });

  // ---- Contents: beside the document on a wide view, a sheet otherwise
  useEffect(() => {
    const root = viewer.current;
    if (!root || compact || typeof ResizeObserver !== "function") return;
    const observer = new ResizeObserver(() => setWide(root.clientWidth >= TOC_WIDE));
    observer.observe(root);
    return () => observer.disconnect();
  }, [compact]);
  const entries = useMemo(() => (compact ? [] : tocEntries(headings)), [compact, headings]);
  const readingEntry = entryAt(entries, reading);
  const showAside = entries.length > 0 && wide && tocOpen && active === "rendered";
  useEffect(() => {
    if (!wide || active !== "rendered") setSheet(false);
  }, [wide, active]);
  /** Scroll the document to a heading, drawing the chunks before it first. */
  const goTo = (index: number) => {
    const heading = headings[index];
    const scroller = pane.current;
    if (!heading || !scroller) return;
    drawUpTo.current(heading.chunk);
    const element = headingEls.current[index];
    if (!element) return;
    const place = () => {
      scroller.scrollTop += element.getBoundingClientRect().top - scroller.getBoundingClientRect().top - 12;
    };
    pinned.current = index;
    place();
    // Chunks above it are laid out once they come near; put it back at the top if they moved it.
    requestAnimationFrame(() => requestAnimationFrame(place));
    setReading(index);
    element.tabIndex = -1;
    element.focus({ preventScroll: true });
  };
  const toggleToc = () => {
    if (wide) {
      setTocOpen(!tocOpen);
      storeTocOpen(!tocOpen);
    } else setSheet(true);
  };

  useEffect(() => {
    if (active === "source") setSourceSeen(true);
  }, [active]);

  // ---- In-page Find (Cmd/Ctrl+F, Cmd/Ctrl+G, macOS Edit → Find)
  const activeScroller = (): HTMLDivElement | null =>
    active === "rendered"
      ? pane.current
      : active === "source"
        ? sourcePane.current
        : active === "diff"
          ? diffPane.current
          : null;

  const ensureHighlighter = () => {
    findHighlighter.current ??= new FindHighlighter();
    return findHighlighter.current;
  };

  useEffect(() => () => findHighlighter.current?.clear(), []);

  useEffect(() => {
    if (!findOpen || active !== "rendered" || !ready) return;
    let cancelled = false;
    void drawUntil.current(() => cancelled).then(() => {
      if (!cancelled) setContentEpoch((n) => n + 1);
    });
    return () => {
      cancelled = true;
    };
  }, [findOpen, active, ready, item.key, path]);

  useEffect(() => {
    const hl = ensureHighlighter();
    // Always clear previous imperative fallback highlights BEFORE scanning so
    // repeated queries never scan fragmented `<mark>` DOM or disconnect matches.
    hl.clear();
    if (!findOpen || !searchable || !findQuery) {
      findKeyRef.current = "";
      findScrolledKeyRef.current = "";
      findTotalRef.current = 0;
      findIndexRef.current = -1;
      setFindTotal(0);
      setFindIndex(-1);
      setFindTruncated(false);
      return;
    }
    const scroller = activeScroller();
    const searchRoot = active === "rendered" ? (printable.current ?? pane.current) : scroller;
    if (!searchRoot || !scroller) {
      findTotalRef.current = 0;
      findIndexRef.current = -1;
      setFindTotal(0);
      setFindIndex(-1);
      setFindTruncated(false);
      return;
    }
    const searchKey = `${item.key}|${path}|${active}|${findCase ? "1" : "0"}|${findQuery}`;
    const sameQuery = findKeyRef.current === searchKey;
    findKeyRef.current = searchKey;

    if (declarativeFind) {
      const idxSet = new Set<number>();
      for (const mark of searchRoot.querySelectorAll<HTMLElement>("mark.find-hit[data-find-idx]")) {
        const parsed = Number(mark.getAttribute("data-find-idx"));
        if (Number.isInteger(parsed) && parsed >= 0) idxSet.add(parsed);
      }
      const total = idxSet.size;
      const truncated = searchRoot.querySelector("[data-find-truncated='1']") !== null;
      const nextIdx =
        total === 0
          ? -1
          : sameQuery && findIndexRef.current >= 0
            ? Math.min(findIndexRef.current, total - 1)
            : 0;
      findTotalRef.current = total;
      findIndexRef.current = nextIdx;
      setFindTotal(total);
      setFindIndex(nextIdx);
      setFindTruncated(truncated);
      hl.setDeclarativeActive(searchRoot, nextIdx);
      if (nextIdx >= 0 && findScrolledKeyRef.current !== searchKey) {
        findScrolledKeyRef.current = searchKey;
        requestAnimationFrame(() => hl.scrollActiveIntoView(scroller));
      }
      return;
    }

    const { matches, truncated } = findTextMatches(searchRoot, findQuery, findCase);
    const total = matches.length;
    const nextIdx =
      total === 0
        ? -1
        : sameQuery && findIndexRef.current >= 0
          ? Math.min(findIndexRef.current, total - 1)
          : 0;
    findTotalRef.current = total;
    findIndexRef.current = nextIdx;
    setFindTotal(total);
    setFindIndex(nextIdx);
    setFindTruncated(truncated);
    hl.apply(matches, nextIdx, { allowDomFallback: active === "rendered" });
    if (nextIdx >= 0 && findScrolledKeyRef.current !== searchKey) {
      findScrolledKeyRef.current = searchKey;
      hl.scrollActiveIntoView(scroller);
    }
  }, [findOpen, searchable, declarativeFind, findQuery, findCase, active, ready, sourceSeen, diff, opened, wide, item.key, path, markdown, contentEpoch]);

  const stepFind = (delta: 1 | -1) => {
    const total = findTotalRef.current;
    if (total === 0) return;
    const current = findIndexRef.current;
    const next = current < 0 ? 0 : (current + delta + total) % total;
    findIndexRef.current = next;
    setFindIndex(next);
    const hl = ensureHighlighter();
    hl.setActive(next);
    const scroller = activeScroller();
    if (declarativeFind) {
      requestAnimationFrame(() => hl.scrollActiveIntoView(scroller));
    } else {
      hl.scrollActiveIntoView(scroller);
    }
  };

  const openFind = () => {
    if (!searchable) return;
    if (typeof window !== "undefined") {
      const sel = window.getSelection();
      const rawSel = sel?.toString() ?? "";
      const trimmed = rawSel.trim();
      const anchorEl =
        sel?.anchorNode?.nodeType === 1
          ? (sel.anchorNode as Element)
          : sel?.anchorNode?.parentElement ?? null;
      if (
        trimmed.length > 0 &&
        trimmed.length <= 120 &&
        !/[\r\n]/.test(trimmed) &&
        anchorEl &&
        viewer.current?.contains(anchorEl) &&
        !anchorEl.closest(".find-bar")
      ) {
        setFindQuery(trimmed);
      }
    }
    setFindOpen(true);
    requestAnimationFrame(() => {
      const input = findInput.current;
      if (input) {
        input.focus({ preventScroll: true });
        input.select();
      }
    });
  };

  const closeFind = () => {
    setFindOpen(false);
    findHighlighter.current?.clear();
    requestAnimationFrame(() => activeScroller()?.focus({ preventScroll: true }));
  };

  const findActionsRef = useRef({
    searchable,
    findOpen,
    hasQuery: false,
    openFind,
    stepFind,
  });
  findActionsRef.current = {
    searchable,
    findOpen,
    hasQuery: findQuery.length > 0,
    openFind,
    stepFind,
  };

  useEffect(() => {
    const blockedByOverlay = () =>
      hasOpenLayer((entry) => entry.kind !== "modal" && !entry.id.startsWith("find-bar-"));
    const onKey = (event: KeyboardEvent) => {
      const state = findActionsRef.current;
      if (!state.searchable || blockedByOverlay()) return;
      if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === "f") {
        event.preventDefault();
        event.stopPropagation();
        state.openFind();
      } else if (key === "g" && state.findOpen && state.hasQuery) {
        event.preventDefault();
        event.stopPropagation();
        state.stepFind(event.shiftKey ? -1 : 1);
      }
    };
    const onFindEvent = (event: Event) => {
      const state = findActionsRef.current;
      if (!state.searchable || blockedByOverlay()) return;
      const action = (event as CustomEvent<{ action?: FindAction }>).detail?.action ?? "open";
      event.preventDefault();
      if (action === "open") {
        state.openFind();
      } else if (action === "next") {
        if (state.findOpen && state.hasQuery) state.stepFind(1);
        else state.openFind();
      } else if (action === "prev") {
        if (state.findOpen && state.hasQuery) state.stepFind(-1);
        else state.openFind();
      }
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener(FIND_EVENT, onFindEvent);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener(FIND_EVENT, onFindEvent);
    };
  }, []);

  /** Draw a capped table's remaining rows in steps, so the page keeps answering. */
  const showAll = async (index: number) => {
    const table = capped.current[index];
    const bar = capHosts.current[index];
    const wrap = bar?.previousElementSibling;
    const tbody = wrap?.querySelector("table")?.tBodies[0];
    if (!table || !tbody || !result) return;
    const element = tbody.closest("table");
    if (element) freezeColumns(element as HTMLTableElement);
    let from = ROW_LIMIT;
    setExpanding((previous) => ({ ...previous, [index]: from }));
    while (from < table.total) {
      const to = Math.min(table.total, from + ROW_CHUNK);
      const fragment = await renderMarkdown(tableSlice(table, from, to), {
        documentPath: path,
        artifacts: result.artifacts,
        imageURL: (relpath) => (hasToken() ? null : imagePath(item.jobId, item.itemId, relpath)),
        fileURL: (relpath) => filePath(item.jobId, relpath),
        placeholder: (alt) => t.imagePlaceholder(alt || t.imageUnavailable),
        fallbackAlt: t.figureFrom(readable(item.name)),
        tableLabel: t.tableAria,
        codeLabel: t.codeAria,
        taskCheckedLabel: t.taskChecked,
        taskUncheckedLabel: t.taskUnchecked,
        calloutTitle: t.calloutTitle,
      });
      if (!tbody.isConnected) return;
      const rows = fragment.querySelector("tbody");
      if (rows) {
        // The new rows take the numeric alignment of the columns they join,
        // in a row group of their own so the rows above are not laid out again.
        const numeric = [...(tbody.rows[0]?.cells ?? [])].map((cell) => cell.classList.contains("num"));
        for (const row of rows.querySelectorAll("tr")) for (let index = 0; index < row.cells.length; index++) if (numeric[index]) row.cells[index]?.classList.add("num");
        tbody.closest("table")?.append(rows);
        loadsRef.current?.add(rows);
        void typeset(rows);
      }
      from = to;
      setExpanding((previous) => ({ ...previous, [index]: from }));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (wrap instanceof HTMLElement && wrap.classList.contains("table-wrap")) {
      delete wrap.dataset.wrapWidth;
      syncTableWrapNeed(wrap);
    }
    setContentEpoch((n) => n + 1);
  };

  // ---- Diff
  useEffect(() => {
    if (active !== "diff" || !pair || !result) return;
    let stale = false;
    const key = `${resultKey(item)}|${pair.base}|${pair.llm}`;
    const known = comparisons.get(key);
    setOpened(new Set());
    if (known) {
      setDiff(known);
      return;
    }
    setDiff(null);
    const sizes = new Map(result.artifacts.map((artifact) => [artifact.relpath, artifact.size]));
    if ((sizes.get(pair.base) ?? 0) > DIFF_BYTES || (sizes.get(pair.llm) ?? 0) > DIFF_BYTES) {
      setDiff({ kind: "too-large" });
      return;
    }
    const read = (relpath: string) => {
      const known = doc.text(relpath);
      return known !== null ? Promise.resolve(known) : fetchText(filePath(item.jobId, relpath), DIFF_BYTES);
    };
    Promise.all([read(pair.base), read(pair.llm)]).then(
      ([base, llm]) => {
        if (stale) return;
        const comparison = compareLines(base, llm);
        comparisons.set(key, comparison);
        while (comparisons.size > KEEP_DRAWN) comparisons.delete(comparisons.keys().next().value as string);
        setDiff(comparison);
      },
      (error: unknown) => {
        if (stale) return;
        setDiff(error instanceof RangeError ? { kind: "too-large" } : { kind: "error", error });
      },
    );
    return () => {
      stale = true;
    };
  }, [active, pair, result, item.jobId]);

  const onTabKey = (event: KeyboardEvent) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const index = order.indexOf(active);
    const next =
      event.key === "Home" ? order[0] : event.key === "End" ? order[order.length - 1] : order[(index + (event.key === "ArrowRight" ? 1 : order.length - 1)) % order.length];
    onTab(next ?? "rendered");
    tabs.current[next ?? "rendered"]?.focus();
  };
  const prefix = compact ? "cmp" : "pv";
  const tabButton = (value: Tab, label: string, count?: number) => (
    <button
      ref={(node) => {
        tabs.current[value] = node;
      }}
      type="button"
      role="tab"
      id={`${prefix}-tab-${value}`}
      aria-selected={active === value}
      aria-controls={`${prefix}-pane-${value}`}
      tabIndex={active === value ? 0 : -1}
      class={active === value ? "is-on" : undefined}
      onClick={() => onTab(value)}
      onKeyDown={onTabKey}
    >
      {label}
      {count !== undefined && <span class="tab-count">{count}</span>}
    </button>
  );

  const failure = doc.error ?? renderError;
  // While the result loads: its size when the inspector already read its start.
  const known = cachedExcerpt(resultKey(item));
  const bytes = result?.markdown_bytes ?? known?.markdown_bytes ?? known?.artifacts.find((artifact) => artifact.relpath === item.output)?.size ?? null;
  const loadingLabel = result === null ? t.previewLoading(bytes !== null && bytes > 256 * 1024 ? fmtBytes(bytes) : null) : t.previewRendering;
  const note = (error: unknown, kind: "doc" | "source" | "list" = "doc") =>
    error ? <p class="pane-note line-error">{describe(error).text}</p> : <Skeleton label={loadingLabel} kind={kind} />;
  const docName = readable(basename(path || item.name)).replace(/\.llm\.md$/i, "").replace(/\.md$/i, "");
  // An upload keeps its name; a URL's kept original is a PDF when served as one, else its HTML snapshot.
  const originalName =
    item.kind === "url"
      ? kept?.kind === "pdf"
        ? docName.toLowerCase().endsWith(".pdf")
          ? docName
          : `${docName}.pdf`
        : /\.html?$/i.test(docName)
          ? docName
          : `${docName}.html`
      : basename(kept?.name || item.name);
  const onDocumentLink = (event: MouseEvent) => {
    const clicked = event.target as Element | null;
    const wrapBtn = event.type === "click" ? clicked?.closest?.<HTMLButtonElement>("button.table-wrap-btn") : null;
    if (wrapBtn) {
      event.preventDefault();
      const scroller = wrapBtn.closest<HTMLElement>(".table-wrap")?.querySelector<HTMLElement>(".table-scroll");
      if (scroller) {
        const wrapped = scroller.classList.toggle("is-wrapped");
        wrapBtn.setAttribute("aria-pressed", String(wrapped));
        if (wrapped) {
          const table = scroller.querySelector("table");
          if (table) unfreezeColumns(table);
        }
      }
      return;
    }
    const link = clicked?.closest?.("a[data-artifact]");
    const relpath = link?.getAttribute("data-artifact");
    if (relpath) {
      interceptDownload(event, filePath(item.jobId, relpath), basename(relpath), (error) => onError?.(describe(error).text));
      return;
    }
    const anchor = clicked?.closest?.('a[href^="#"]');
    const rawHref = anchor?.getAttribute("href");
    if (!rawHref || rawHref.length < 2) return;
    let id = "";
    try {
      id = decodeURIComponent(rawHref.slice(1));
    } catch {
      return;
    }
    if (!id) return;
    const root = body.current;
    const scroller = pane.current;
    if (!root || !scroller) return;
    const findTarget = () => {
      const escaped = typeof CSS !== "undefined" && typeof CSS.escape === "function" ? CSS.escape(id) : id.replace(/["\\]/g, "\\$&");
      return root.querySelector<HTMLElement>(`[id="${escaped}"], [data-md-anchor="${escaped}"]`);
    };
    const jumpTo = (target: HTMLElement) => {
      anchorCleanup.current?.();
      anchorCleanup.current = null;
      const highlightEl = ((): HTMLElement => {
        const block = target.closest<HTMLElement>("h1, h2, h3, h4, h5, h6, li, tr, p, .fn-def");
        if (block && block.tagName === "P" && !block.textContent?.trim() && block.nextElementSibling instanceof HTMLElement) {
          return block.nextElementSibling;
        }
        return block ?? target;
      })();
      const behavior = scrollBehavior();
      const computeTop = () => {
        const offset = Math.min(96, scroller.clientHeight * 0.24);
        return Math.max(0, scroller.scrollTop + highlightEl.getBoundingClientRect().top - scroller.getBoundingClientRect().top - offset);
      };
      const beforeTop = scroller.scrollTop;
      const desiredTop = computeTop();
      const needsScroll = Math.abs(desiredTop - beforeTop) > 2;
      const cleanups: (() => void)[] = [];
      if (needsScroll) {
        scroller.scrollTo({ top: desiredTop, behavior });
        if (behavior === "auto") {
          let raf1 = 0;
          let raf2 = 0;
          raf1 = requestAnimationFrame(() => {
            raf2 = requestAnimationFrame(() => scroller.scrollTo({ top: computeTop(), behavior: "auto" }));
          });
          cleanups.push(() => {
            cancelAnimationFrame(raf1);
            cancelAnimationFrame(raf2);
          });
        } else {
          const stopSettle = () => {
            scroller.removeEventListener("scrollend", settle);
            for (const kind of UNPIN_EVENTS) scroller.removeEventListener(kind, stopSettle);
            clearTimeout(settleTimer);
          };
          const settle = () => {
            stopSettle();
            const box = highlightEl.getBoundingClientRect();
            const frame = scroller.getBoundingClientRect();
            if (box.top < frame.top || box.bottom > frame.bottom) scroller.scrollTo({ top: computeTop(), behavior: "auto" });
          };
          scroller.addEventListener("scrollend", settle, { once: true });
          for (const kind of UNPIN_EVENTS) scroller.addEventListener(kind, stopSettle, { passive: true, once: true });
          const settleTimer = window.setTimeout(stopSettle, 900);
          cleanups.push(stopSettle);
        }
      }
      highlightEl.tabIndex = -1;
      highlightEl.focus({ preventScroll: true });
      highlightEl.classList.remove("anchor-flash");
      if (behavior !== "auto") {
        void highlightEl.offsetWidth;
        highlightEl.classList.add("anchor-flash");
        const clearFlash = () => {
          highlightEl.classList.remove("anchor-flash");
          highlightEl.removeEventListener("animationend", clearFlash);
          clearTimeout(flashTimer);
        };
        highlightEl.addEventListener("animationend", clearFlash, { once: true });
        const flashTimer = window.setTimeout(clearFlash, 1600);
        cleanups.push(clearFlash);
      }
      anchorCleanup.current = () => {
        for (const stop of cleanups) stop();
      };
    };
    const immediate = findTarget();
    if (immediate) {
      event.preventDefault();
      jumpTo(immediate);
      return;
    }
    if (!isInternalAnchorId(id)) return;
    event.preventDefault();
    anchorCleanup.current?.();
    let cancelled = false;
    anchorCleanup.current = () => {
      cancelled = true;
    };
    void drawUntil.current(() => cancelled || findTarget() !== null).then(() => {
      if (cancelled || body.current !== root || pane.current !== scroller) return;
      const found = findTarget();
      if (found) jumpTo(found);
    });
  };
  const words = new Intl.NumberFormat(localeTag(locale));

  // Diff compares both versions: the switch stays, with both on; choosing one shows it rendered.
  const versioned = pair !== null && (active === "rendered" || active === "source" || active === "diff");
  const comparing = active === "diff";
  // Wide panes show the two versions side by side; narrow ones, one column of changes.
  const sideBySideDiff = wide;
  const contentsToggle = entries.length > 0 && wide && active === "rendered";
  const tabLabels: Record<Tab, string> = { rendered: t.rendered, source: t.source, diff: t.diffTab, files: t.filesTab };
  // Document views belong to the context bar's tablist; top-level Files has no context bar, so it is a named region.
  const panel = (view: Tab) =>
    view === "files"
      ? { role: "region" as const, "aria-label": tabLabels[view] }
      : { role: "tabpanel" as const, "aria-labelledby": `${prefix}-tab-${view}` };
  // Context bar: document presentation on the left (Rendered | Source [| Diff] + TOC), version switch and Copy Markdown on the right.
  const bar = (
    <>
      <span class="viewer-bar-start">
        <div class="seg viewer-modes" role="tablist" aria-label={t.previewAria}>
          {tabButton("rendered", t.rendered)}
          {tabButton("source", t.source)}
          {!compact && pair && tabButton("diff", t.diffTab)}
        </div>
        {contentsToggle && (
          <button
            type="button"
            class={showAside ? "icon-btn toc-toggle is-on" : "icon-btn toc-toggle"}
            aria-label={t.tocTitle}
            title={tocOpen ? t.tocHide : t.tocShow}
            aria-pressed={tocOpen}
            onClick={toggleToc}
          >
            <Icon name="ListBullets" size={16} />
          </button>
        )}
      </span>
      {versioned || onCopy || searchable ? (
        <span class="viewer-side">
          {versioned && (
            <span class="seg" role="group" aria-label={t.versionAria}>
              {(["base", "llm"] as const).map((value) => (
                <button
                  key={value}
                  type="button"
                  class={comparing || shown === value ? "is-on" : undefined}
                  aria-pressed={comparing || shown === value}
                  onClick={() => {
                    doc.setVersion(value);
                    if (comparing) onTab("rendered");
                  }}
                >
                  {value === "base" ? t.baseTag : t.llmTag}
                </button>
              ))}
            </span>
          )}
          {searchable && (
            <button
              type="button"
              class={findOpen ? "icon-btn viewer-find-btn is-on" : "icon-btn viewer-find-btn"}
              aria-label={t.findOpen}
              title={t.findOpen}
              aria-pressed={findOpen}
              disabled={markdown === null}
              onClick={() => (findOpen ? closeFind() : openFind())}
            >
              <Icon name="MagnifyingGlass" size={15} />
            </button>
          )}
          {onCopy && (
            <button
              type="button"
              class={copied ? "btn viewer-copy is-copied" : "btn viewer-copy"}
              title={copied ? t.copied : t.copyMarkdown}
              aria-label={copied ? t.copied : t.copyMarkdown}
              disabled={markdown === null}
              onClick={copySource}
            >
              <Icon name={copied ? "Check" : "Copy"} size={14} />
              <span class="viewer-copy-label">{compact ? t.copy : t.copyMarkdown}</span>
              <span class="viewer-copy-short">{t.copy}</span>
              <span class="viewer-copy-done">{t.copied}</span>
            </button>
          )}
        </span>
      ) : null}
    </>
  );

  return (
    <div ref={viewer} class={compact ? "viewer is-compact" : "viewer"}>
      {!filesOnly && <div class="viewer-bar">{bar}</div>}

      <div class="viewer-main">
      {findOpen && searchable && (
        <FindBar
          t={t}
          query={findQuery}
          caseSensitive={findCase}
          count={findTotal}
          truncated={findTruncated}
          activeIndex={findIndex}
          inputRef={findInput}
          onQuery={setFindQuery}
          onToggleCase={() => setFindCase((value) => !value)}
          onPrev={() => stepFind(-1)}
          onNext={() => stepFind(1)}
          onClose={closeFind}
        />
      )}
      {showAside && <TocAside t={t} entries={entries} active={readingEntry} onPick={goTo} />}
      <div ref={pane} id={`${prefix}-pane-rendered`} {...panel("rendered")} class="pane" tabIndex={0} hidden={active !== "rendered"}>
        {markdown === null || renderError ? (
          note(failure)
        ) : (
          <>
          {!ready && <Skeleton label={t.previewRendering} />}
          <div ref={printable} class={ready ? "pdf-doc" : "pdf-doc is-pending"}>
            <div class="print-head" aria-hidden="true">
              <span class="print-brand">
                <Logo size={20} />
                <strong>Markitai</strong>
              </span>
              <span class="print-title">{docName}</span>
            </div>
            <div class="doc">
              {notices.length > 0 && (
                <details class="doc-notices">
                  <summary>
                    <Icon name="Warning" size={14} />
                    <span>{t.noticesHeading(notices.reduce((sum, group) => sum + group.count, 0))}</span>
                    <span class="doc-notices-first">{t.noticeTitle(notices[0]?.kind ?? "other", notices[0]?.count ?? 0, notices[0]?.models ?? [], notices[0]?.sample ?? "", notices[0]?.pages ?? null)}</span>
                  </summary>
                  <ul>
                    {notices.map((group) => (
                      <li key={group.key}>
                        {t.noticeTitle(group.kind, group.count, group.models, group.sample, group.pages)}
                        {group.kind === "other" && group.count > 1 && group.pages === null && ` ×${group.count}`}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              {front && <FrontCard t={t} front={front} />}
              <div ref={body} class={(markdown?.length ?? 0) > 400_000 ? "doc-body is-huge" : "doc-body"} onClick={onDocumentLink} onAuxClick={onDocumentLink} />
              {Object.entries(expanding).map(([key, from]) => {
                const index = Number(key);
                const table = capped.current[index];
                const bar = capHosts.current[index];
                if (!table || !bar?.isConnected) return null;
                return (
                  <CapBar key={key} t={t} words={words} host={bar} total={table.total} shown={from < 0 ? ROW_LIMIT : from} busy={from >= 0 && from < table.total} onShowAll={() => void showAll(index)} onSource={() => onTab("source")} />
                );
              })}
            </div>
            <div class="print-foot" aria-hidden="true">
              <span>{t.pdfPreparedBy}</span>
              <span class="print-source">
                {t.pdfSource}: {readable(item.name)}
                {createdAt !== null && ` · ${createdAt.slice(0, 10)}`}
              </span>
            </div>
          </div>
          </>
        )}
      </div>

      <div ref={sourcePane} id={`${prefix}-pane-source`} {...panel("source")} class="pane is-source" tabIndex={0} hidden={active !== "source"}>
        {markdown === null || split === null ? (
          note(failure, "source")
        ) : sourceSeen ? (
          <SourceText label={t.srcAria} frontmatter={split.frontmatter} body={split.body} find={active === "source" ? findSpec : null} />
        ) : null}
      </div>

      {!compact && pair && (
        <div ref={diffPane} id={`${prefix}-pane-diff`} {...panel("diff")} class="pane" tabIndex={0} hidden={active !== "diff"}>
          {diff === null ? (
            <Skeleton label={t.loading} />
          ) : diff.kind === "error" ? (
            note(diff.error)
          ) : diff.kind === "too-large" ? (
            <p class="pane-note">{t.diffTooLarge}</p>
          ) : (
            (() => {
              const diffCounter: DeclarativeCounter = { count: 0, truncated: false };
              const diffFind = active === "diff" ? findSpec : null;
              return (
                <div class={sideBySideDiff ? "diff is-split" : "diff"} aria-label={t.diffAria}>
                  <p class="doc-meta diff-meta">
                    {basename(pair.base)} → {basename(pair.llm)} · +{diff.added} -{diff.removed}
                    {diff.added === 0 && diff.removed === 0 && ` · ${t.diffSame}`}
                  </p>
                  {foldRows(diff.rows).map((segment, index) =>
                    segment.kind === "rows" || opened.has(index) ? (
                      sideBySideDiff ? (
                        <DiffSplit key={index} rows={segment.rows} marks={{ add: t.diffAdded, del: t.diffRemoved }} find={diffFind} counter={diffCounter} />
                      ) : (
                        <DiffRows key={index} rows={segment.rows} find={diffFind} counter={diffCounter} />
                      )
                    ) : (
                      <button key={index} type="button" class="diff-fold" onClick={() => setOpened((previous) => new Set(previous).add(index))}>
                        <Icon name="CaretDown" size={13} />
                        {t.diffFold(words.format(segment.rows.length))}
                      </button>
                    ),
                  )}
                  {diffCounter.truncated && <span data-find-truncated="1" hidden />}
                </div>
              );
            })()
          )}
        </div>
      )}

      {!compact && (
        <div id={`${prefix}-pane-files`} {...panel("files")} class="pane" tabIndex={0} hidden={active !== "files"}>
          {result === null || originalLoading ? (
            note(doc.error, "list")
          ) : result.artifacts.length === 0 && !kept ? (
            <p class="pane-note">{t.filesNone}</p>
          ) : (
            <div class="files">
              <ul class="file-list" aria-label={t.filesAria}>
                {kept && <OriginalRow t={t} item={item} original={kept} name={originalName} onError={(error) => onError?.(describe(error).text)} />}
                {result.artifacts.map((artifact) => (
                  <li key={artifact.relpath}>
                    <Icon name={/\.(png|jpe?g|gif|webp|avif|svg)$/i.test(artifact.relpath) ? "Image" : "FileText"} size={14} />
                    <span class="file-path" title={readable(artifact.relpath)}>
                      {readable(artifact.relpath)}
                    </span>
                    <span class="file-size">{fmtBytes(artifact.size)}</span>
                    <a
                      class="icon-btn"
                      href={filePath(item.jobId, artifact.relpath)}
                      download={readable(basename(artifact.relpath))}
                      aria-label={t.downloadFile(readable(artifact.relpath))}
                      title={t.downloadFile(readable(artifact.relpath))}
                      onClick={(event) => interceptDownload(event, filePath(item.jobId, artifact.relpath), readable(basename(artifact.relpath)), (error) => onError?.(describe(error).text))}
                      onAuxClick={(event) => interceptDownload(event, filePath(item.jobId, artifact.relpath), readable(basename(artifact.relpath)), (error) => onError?.(describe(error).text))}
                    >
                      <Icon name="DownloadSimple" size={15} />
                    </a>
                  </li>
                ))}
              </ul>
              {(fileCount ?? 0) > 1 && (
                <div class="files-foot">
                  <span class="files-total">{t.filesTotal(fileCount ?? 0, fmtBytes(result.artifacts.reduce((sum, artifact) => sum + artifact.size, kept?.size ?? 0)))}</span>
                  {onDownloadAll && result.artifacts.length + (kept && itemArchive ? 1 : 0) > 1 && (
                    <button type="button" class="btn" onClick={onDownloadAll}>
                      <Icon name="DownloadSimple" size={14} />
                      {t.downloadAllZip}
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
      </div>
      {/* A phone or a narrow window: the contents open from a button over the document's corner. */}
      {entries.length > 0 && !wide && active === "rendered" && (
        <button type="button" class="toc-fab" aria-label={t.tocTitle} title={t.tocTitle} aria-haspopup="dialog" aria-expanded={sheet} onClick={toggleToc}>
          <Icon name="ListBullets" size={18} />
        </button>
      )}
      {sheet && entries.length > 0 && (
        <TocSheet
          t={t}
          entries={entries}
          active={readingEntry}
          onPick={(index) => {
            setSheet(false);
            requestAnimationFrame(() => goTo(index));
          }}
          onClose={() => setSheet(false)}
        />
      )}
    </div>
  );
}

/** Files' first row: what was converted, as the server kept it. */
function OriginalRow({
  t,
  item,
  original,
  name,
  onError,
}: {
  t: Dict;
  item: SessionItem;
  original: { kind?: string; download: string | null; size: number | null };
  name: string;
  onError: (error: unknown) => void;
}) {
  const path = original.download ?? "";
  const webSnapshot = item.kind === "url" && original.kind !== "pdf";
  return (
    <li class="is-original">
      <Icon name={webSnapshot ? "Globe" : "FileText"} size={14} />
      <span class="file-path" title={readable(item.kind === "url" ? item.name : name)}>
        {readable(name)}
      </span>
      <span class="file-tag">{webSnapshot ? t.filesOriginalPage : t.original}</span>
      <span class="file-size">{original.size != null ? fmtBytes(original.size) : ""}</span>
      <button
        type="button"
        class="icon-btn"
        aria-label={t.downloadFile(readable(name))}
        title={t.downloadFile(readable(name))}
        // An upload can be large: the browser streams it through a ticket when the server issues them.
        onClick={() => void download(path, readable(name), ticketDownloads()).catch(onError)}
      >
        <Icon name="DownloadSimple" size={15} />
      </button>
    </li>
  );
}

/** Lines per block of Source and Diff: a block off screen is not laid out. */
const BLOCK_LINES = 200;

interface DeclarativeFind {
  query: string;
  caseSensitive: boolean;
  activeIndex: number;
}

interface DeclarativeCounter {
  count: number;
  truncated: boolean;
}

/** Render plain text with declarative `<mark class="find-hit">` spans for fallback browsers
 * (used only when CSS Custom Highlight API is absent so Preact owns every DOM node). */
function renderMarkedPlain(text: string, find: DeclarativeFind | null, counter: DeclarativeCounter): ComponentChildren {
  if (!find || !text) return text;
  const remaining = MAX_FIND_MATCHES - counter.count;
  if (remaining <= 0) {
    if (!counter.truncated && findStringMatches(text, find.query, find.caseSensitive, 1).matches.length > 0) {
      counter.truncated = true;
    }
    return text;
  }
  const { matches, truncated } = findStringMatches(text, find.query, find.caseSensitive, remaining);
  if (truncated) counter.truncated = true;
  if (matches.length === 0) return text;
  const out: ComponentChildren[] = [];
  let cursor = 0;
  for (const m of matches) {
    if (m.start > cursor) out.push(text.slice(cursor, m.start));
    const idx = counter.count++;
    out.push(
      <mark key={`f-${idx}`} class={idx === find.activeIndex ? "find-hit is-active" : "find-hit"} data-find-idx={idx}>
        {text.slice(m.start, m.end)}
      </mark>,
    );
    cursor = m.end;
  }
  if (cursor < text.length) out.push(text.slice(cursor));
  return out;
}

/** Render a DiffSplit cell's inline parts with declarative fallback find marks that span across `diff-word` boundaries. */
function renderMarkedDiffParts(
  text: string,
  parts: readonly { text: string; changed: boolean }[],
  find: DeclarativeFind | null,
  counter: DeclarativeCounter,
): ComponentChildren {
  if (!find) {
    return parts.map((part, index) => (part.changed ? <mark key={index} class="diff-word">{part.text}</mark> : part.text));
  }
  const remaining = MAX_FIND_MATCHES - counter.count;
  const found =
    remaining > 0
      ? findStringMatches(text, find.query, find.caseSensitive, remaining)
      : { matches: [], truncated: !counter.truncated && findStringMatches(text, find.query, find.caseSensitive, 1).matches.length > 0 };
  if (found.truncated) counter.truncated = true;
  if (found.matches.length === 0) {
    return parts.map((part, index) => (part.changed ? <mark key={index} class="diff-word">{part.text}</mark> : part.text));
  }
  const baseIdx = counter.count;
  counter.count += found.matches.length;
  let partOffset = 0;
  return parts.map((part, pIndex) => {
    const pStart = partOffset;
    const pEnd = pStart + part.text.length;
    partOffset = pEnd;
    const pieces: ComponentChildren[] = [];
    let cursor = pStart;
    found.matches.forEach((m, offset) => {
      const ovStart = Math.max(cursor, m.start);
      const ovEnd = Math.min(pEnd, m.end);
      if (ovStart >= ovEnd) return;
      if (ovStart > cursor) pieces.push(part.text.slice(cursor - pStart, ovStart - pStart));
      const idx = baseIdx + offset;
      pieces.push(
        <mark key={`f-${pIndex}-${idx}`} class={idx === find.activeIndex ? "find-hit is-active" : "find-hit"} data-find-idx={idx}>
          {part.text.slice(ovStart - pStart, ovEnd - pStart)}
        </mark>,
      );
      cursor = ovEnd;
    });
    if (cursor < pEnd) pieces.push(part.text.slice(cursor - pStart));
    const inner = pieces.length > 0 ? pieces : part.text;
    return part.changed ? <mark key={pIndex} class="diff-word">{inner}</mark> : <span key={pIndex}>{inner}</span>;
  });
}

/** The Markdown as written, in blocks of lines the browser lays out only near the viewport. */
function SourceText({ label, frontmatter, body, find = null }: { label: string; frontmatter: string | null; body: string; find?: DeclarativeFind | null }) {
  const blocks = useMemo(() => {
    const lines = (frontmatter !== null ? body.replace(/^\n/, "") : body).split("\n");
    const out: string[] = [];
    for (let index = 0; index < lines.length; index += BLOCK_LINES) out.push(lines.slice(index, index + BLOCK_LINES).join("\n"));
    return out;
  }, [frontmatter, body]);
  const counter: DeclarativeCounter = { count: 0, truncated: false };
  return (
    <pre class="source" aria-label={label}>
      {frontmatter !== null && <span class="fm source-block">{renderMarkedPlain(frontmatter, find, counter)}</span>}
      {blocks.map((text, index) => (
        <span key={index} class="source-block" style={{ containIntrinsicSize: `auto ${Math.max(1, Math.ceil(text.length / 60)) * 23}px` }}>
          {renderMarkedPlain(text, find, counter)}
        </span>
      ))}
      {counter.truncated && <span data-find-truncated="1" hidden />}
    </pre>
  );
}

/** The diff side by side: the base on the left, the LLM version on the right, a change's lines
 * beside each other with the words that changed marked; blocks of rows the browser skips off screen. */
function DiffSplit({
  rows,
  marks,
  find = null,
  counter,
}: {
  rows: DiffRow[];
  marks: { add: string; del: string };
  find?: DeclarativeFind | null;
  counter?: DeclarativeCounter;
}) {
  const sides = useMemo(() => sideBySide(rows), [rows]);
  const blocks: SideRow[][] = [];
  for (let index = 0; index < sides.length; index += BLOCK_LINES) blocks.push(sides.slice(index, index + BLOCK_LINES));
  const localCounter: DeclarativeCounter = counter ?? { count: 0, truncated: false };
  const cell = (side: SideCell | null, which: "a" | "b") =>
    side === null ? (
      <span class={`dsplit-cell is-${which} is-empty`} aria-hidden="true">
        <span class="diff-no" />
        <span class="diff-text" />
      </span>
    ) : (
      <span class={side.type === "ctx" ? `dsplit-cell is-${which}` : `dsplit-cell is-${which} is-${side.type}`}>
        <span class="diff-no" aria-hidden="true">
          {side.no}
        </span>
        {side.type !== "ctx" && <span class="sr-only">{side.type === "add" ? marks.add : marks.del} </span>}
        <span class="diff-text">
          {side.parts
            ? renderMarkedDiffParts(side.text, side.parts, find, localCounter)
            : renderMarkedPlain(side.text, find, localCounter)}
        </span>
      </span>
    );
  return (
    <>
      {blocks.map((block, index) => (
        <div key={index} class="diff-block">
          {block.map((row, line) => (
            <div key={line} class="dsplit-row">
              {cell(row.left, "a")}
              {cell(row.right, "b")}
            </div>
          ))}
        </div>
      ))}
    </>
  );
}

/** Diff lines in blocks; `marks` names an added or removed line for screen readers. */
export function DiffRows({
  rows,
  marks,
  find = null,
  counter,
}: {
  rows: DiffRow[];
  marks?: { add: string; del: string };
  find?: DeclarativeFind | null;
  counter?: DeclarativeCounter;
}) {
  const blocks: DiffRow[][] = [];
  for (let index = 0; index < rows.length; index += BLOCK_LINES) blocks.push(rows.slice(index, index + BLOCK_LINES));
  const localCounter: DeclarativeCounter = counter ?? { count: 0, truncated: false };
  return (
    <>
      {blocks.map((block, index) => (
        <div key={index} class="diff-block">
          {block.map((row, line) => (
            <div key={line} class={row.type === "add" ? "diff-line is-add" : row.type === "del" ? "diff-line is-del" : "diff-line"}>
              <span class="diff-no" aria-hidden="true">
                {row.aNo ?? ""}
              </span>
              <span class="diff-no" aria-hidden="true">
                {row.bNo ?? ""}
              </span>
              <span class="diff-mark" aria-hidden="true">
                {row.type === "add" ? "+" : row.type === "del" ? "-" : " "}
              </span>
              {marks && row.type !== "ctx" && <span class="sr-only">{row.type === "add" ? marks.add : marks.del} </span>}
              <span class="diff-text">{renderMarkedPlain(row.text, find, localCounter)}</span>
            </div>
          ))}
        </div>
      ))}
    </>
  );
}

/** The caption under a capped table, drawn into the placeholder the renderer left there. */
function CapBar({
  t,
  words,
  host,
  total,
  shown,
  busy,
  onShowAll,
  onSource,
}: {
  t: Dict;
  words: Intl.NumberFormat;
  host: HTMLElement;
  total: number;
  shown: number;
  busy: boolean;
  onShowAll: () => void;
  onSource: () => void;
}) {
  const [, setTick] = useState(0);
  useEffect(() => setTick((value) => value + 1), [host]);
  const complete = shown >= total;
  const content = (
    <>
      <span role="status">{complete ? t.tableAllShown(words.format(total)) : t.tableCapped(words.format(Math.min(shown, total)), words.format(total))}</span>
      {!complete && (
        <>
          <button type="button" class="btn btn-sm" disabled={busy} aria-busy={busy || undefined} onClick={onShowAll}>
            {busy ? t.tableShowing : t.tableShowAll}
          </button>
          <button type="button" class="text-link" onClick={onSource}>
            {t.tableOpenSource}
          </button>
        </>
      )}
    </>
  );
  return <Portal host={host}>{content}</Portal>;
}

function Portal({ host, children }: { host: HTMLElement; children: ComponentChildren }) {
  return createPortal(children, host);
}
