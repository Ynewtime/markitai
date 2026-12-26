// Compare (B2): the original beside the Markdown. The original is whatever the
// backend kept (a PDF's pages, an image, an HTML snapshot, plain text, or the
// conversion's page screenshots); page images load as they scroll into view,
// fetched with the header token. Hovering a heading or table on either side
// outlines its counterpart: PDF pages are matched through their text layer,
// HTML by element; a PDF opens in the PDF viewer (pdf-viewer.tsx: zoom, page
// box, outline). A web page opens on its kept HTML snapshot first (it links
// block by block in a sandboxed frame that runs no script and supports
// independent inner scroll regions for split-pane SPAs), with the conversion's
// page screenshots available as an alternate view; uploaded HTML files use the
// same sandboxed frame when `/original/view` is within its 10 MiB limit. The
// frame shares the workbench's origin (it still runs nothing: no `allow-scripts`,
// and its policy has no script source), so the workbench reads its blocks, pairs
// them with the Markdown's by their words and outlines them with a style of its own.
// On phones the original sits above the Markdown.
import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { ApiError, downloadTicket, fetchBlob, fetchShotBlocks, fetchText, filePath, originalPagePath } from "../api/client.ts";
import { hasToken } from "../api/token.ts";
import type { CaptureQuality, OriginalDescriptor } from "../api/types.ts";
import { useFolds, type FoldSwitch } from "../hooks/use-folds.ts";
import { useOriginal } from "../hooks/use-original.ts";
import type { ResultDocument } from "../hooks/use-result-document.ts";
import type { Dict, Locale } from "../i18n/index.ts";
import { captureErrorText } from "../i18n/errors.ts";
import { imagePages, norm, onShots, pageBlocks, pairBlocks, pairElements, placePictures, shotBlocks, TARGET_SELECTOR, targetsOf, unplacedPictures, webViews, type Located, type Target } from "../lib/compare.ts";
import { foldedIn, isHidden, sectionsAround } from "../lib/compare-details.ts";
import { placeCollapsedGroup, syncBidirectionalScrollTop, type ScrollAnchor, type ScrollPeer, type ScrollRegion } from "../lib/compare-sync.ts";
import { download } from "../lib/download.ts";
import { dispatchFindEvent } from "../lib/find.ts";
import { fmtBytes, readable } from "../lib/format.ts";
import { scrollBehavior } from "../lib/motion.ts";
import { loadLibraries, shownAs, shownFor } from "../lib/markdown.ts";
import type { SessionItem } from "../lib/session.ts";
import { InfoTip } from "./help-tooltip.tsx";
import { Icon, SyncScrollIcon } from "./icons.tsx";
import { Skeleton } from "./skeleton.tsx";
import { MarkdownView, type Tab } from "./markdown-view.tsx";
import { NO_IDS, PageMarks, PdfViewer, usePaired, type Linked } from "./pdf-viewer.tsx";

/** Compact scriptless snapshots of virtualized infinite lists (X/Twitter
 * `react-virtualized`, Discord, Slack, Reddit, Linear) where a `position: relative`
 * container retains a huge `min-height` (e.g. 18000px) and places only mounted
 * full-width `position: absolute; transform: translateY(Npx)` rows inside it.
 * Sorts mounted rows by visual Y and reflows them into normal block flow so
 * Compare shows zero blank virtualizer gaps and scroll sync reaches every item. */
function compactVirtualizedLists(doc: Document): boolean {
  const view = doc.defaultView;
  const body = doc.body;
  if (!view || !body) return false;
  let changed = false;

  const parseTranslateY = (el: HTMLElement): number | null => {
    const inline = el.style.transform;
    if (inline) {
      const m = /translate(?:3d|Y)\(\s*(?:[^,]+,\s*)?(-?[\d.]+)px/i.exec(inline);
      if (m) return Number(m[1]);
    }
    const computed = view.getComputedStyle(el).transform;
    if (computed && computed !== "none") {
      const m2 = /^matrix\(([^)]+)\)$/.exec(computed);
      if (m2) {
        const parts = m2[1]!.split(",").map(Number);
        if (parts.length === 6 && Number.isFinite(parts[5]) && Math.abs(parts[4] ?? 0) < 2) {
          return parts[5]!;
        }
      }
      const m3 = /^matrix3d\(([^)]+)\)$/.exec(computed);
      if (m3) {
        const parts = m3[1]!.split(",").map(Number);
        if (parts.length === 16 && Number.isFinite(parts[13]) && Math.abs(parts[12] ?? 0) < 2) {
          return parts[13]!;
        }
      }
    }
    const top = parseFloat(view.getComputedStyle(el).top);
    return Number.isFinite(top) ? top : null;
  };

  const candidates = body.querySelectorAll<HTMLElement>("div, section, ul, ol");
  const limit = Math.min(candidates.length, 4000);
  for (let i = 0; i < limit; i += 1) {
    const container = candidates[i];
    if (!container || container.dataset.markitaiCompacted === "1") continue;
    const cStyle = view.getComputedStyle(container);
    if (cStyle.position !== "relative") continue;
    const cRect = container.getBoundingClientRect();
    if (cRect.width < 200 || cRect.height < 900) continue;

    const kids = [...container.children].filter((c): c is HTMLElement => c.nodeType === 1);
    if (kids.length < 2) continue;

    const virtualRows: { el: HTMLElement; y: number; height: number }[] = [];
    let totalHeight = 0;
    let hasTransformRow = false;
    const hasExplicitContainerHeight = Boolean(container.style.minHeight || container.style.height);
    for (const kid of kids) {
      const ks = view.getComputedStyle(kid);
      if (ks.display === "none" || ks.position !== "absolute") continue;
      const kr = kid.getBoundingClientRect();
      if (kr.width < cRect.width * 0.78) continue;
      if (kid.style.transform || (ks.transform && ks.transform !== "none")) {
        hasTransformRow = true;
      }
      const y = parseTranslateY(kid);
      if (y === null) continue;
      virtualRows.push({ el: kid, y, height: kr.height });
      totalHeight += kr.height;
    }
    if (!hasTransformRow && !hasExplicitContainerHeight) continue;
    if (virtualRows.length < 2 || virtualRows.length < kids.length * 0.7) continue;
    if (new Set(virtualRows.map((r) => Math.round(r.y))).size < 2) continue;
    const deadSpace = cRect.height - totalHeight;
    const minY = Math.min(...virtualRows.map((r) => r.y));
    if (deadSpace < 240 && minY < 160) continue;

    virtualRows.sort((a, b) => a.y - b.y);
    for (const row of virtualRows) {
      row.el.style.setProperty("position", "relative", "important");
      row.el.style.setProperty("transform", "none", "important");
      row.el.style.setProperty("top", "auto", "important");
      row.el.style.setProperty("width", "100%", "important");
      container.appendChild(row.el);
    }
    container.style.setProperty("min-height", "0px", "important");
    container.style.setProperty("height", "auto", "important");
    container.dataset.markitaiCompacted = "1";
    changed = true;
  }
  return changed;
}

/** Split multi-paragraph `white-space: pre-wrap` / `pre-line` leaf text blocks
 * (such as X/Twitter `tweetText`, Bluesky, Threads, Discord, Slack, or plain
 * chat bubbles where paragraphs are separated by blank lines `\n\n` inside a
 * single `<div>`/`<p>`) into individual `[data-markitai-para="1"]` blocks
 * (`<span>` inside `<p>` to avoid invalid nested `<p>`, `<p>` otherwise) with
 * exact line-height spacing and preserved inline wrappers (`<span>`, `<a>`,
 * emojis, `<svg>`). Skips flex/grid containers and blocks holding inline code. */
export function splitPreWrapParagraphs(doc: Document): boolean {
  const view = doc.defaultView;
  const body = doc.body;
  if (!view || !body) return false;
  const EXCLUDED_DESC = "h1, h2, h3, h4, h5, h6, p, div, section, article, ul, ol, li, table, pre, code, kbd, samp, blockquote, hr";
  const SEP_RE = /(\r?\n[ \t]*\r?\n+)/;
  let changed = false;

  const candidates = body.querySelectorAll<HTMLElement>("div, p, blockquote, dd");
  const limit = Math.min(candidates.length, 4000);
  for (let i = 0; i < limit; i += 1) {
    const container = candidates[i];
    if (!container || container.dataset.markitaiParasSplit === "1") continue;
    if (container.closest("pre, code, kbd, samp, textarea, script, style, svg, template, noscript, [hidden], [data-markitai-paras-split]")) continue;
    if (container.querySelector(EXCLUDED_DESC)) continue;
    const rawText = container.textContent ?? "";
    if (!SEP_RE.test(rawText)) continue;
    const style = view.getComputedStyle(container);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      style.display.includes("flex") ||
      style.display.includes("grid")
    ) {
      continue;
    }
    const ws = style.whiteSpace;
    if (ws !== "pre-wrap" && ws !== "pre-line" && ws !== "pre") continue;

    // Partition the inline subtree into paragraph fragments while preserving
    // every ancestor inline element (`<span>`, `<a>`, `<strong>`, etc.).
    const paragraphs: { frag: DocumentFragment; gapBefore: number; hasContent: boolean }[] = [
      { frag: doc.createDocumentFragment(), gapBefore: 0, hasContent: false },
    ];
    let lastChain: { orig: Element[]; clones: Element[] } | null = null;

    const startNewPara = (gapLines: number) => {
      paragraphs.push({ frag: doc.createDocumentFragment(), gapBefore: gapLines, hasContent: false });
      lastChain = null;
    };

    const appendLeaf = (leaf: Node, wrappers: Element[], countsAsContent: boolean) => {
      const current = paragraphs[paragraphs.length - 1]!;
      if (countsAsContent) current.hasContent = true;
      if (wrappers.length === 0) {
        current.frag.appendChild(leaf);
        lastChain = null;
        return;
      }
      // Reuse matching cloned wrapper prefix inside the same paragraph so links
      // and styled spans stay intact instead of fragmenting per text node.
      let shared = 0;
      if (lastChain) {
        const max = Math.min(lastChain.orig.length, wrappers.length);
        while (shared < max && lastChain.orig[shared] === wrappers[shared]) shared += 1;
      }
      const clones: Element[] = lastChain ? lastChain.clones.slice(0, shared) : [];
      let parent: Node = shared > 0 ? clones[shared - 1]! : current.frag;
      for (let w = shared; w < wrappers.length; w += 1) {
        const clone = wrappers[w]!.cloneNode(false) as Element;
        clone.removeAttribute("id");
        parent.appendChild(clone);
        clones.push(clone);
        parent = clone;
      }
      parent.appendChild(leaf);
      lastChain = { orig: [...wrappers], clones };
    };

    const walk = (node: Node, wrappers: Element[]) => {
      if (node.nodeType === 3) {
        const text = node.nodeValue ?? "";
        if (!text) return;
        const parts = text.split(SEP_RE);
        for (let p = 0; p < parts.length; p += 1) {
          const piece = parts[p] ?? "";
          if (p % 2 === 1) {
            const newlines = (piece.match(/\n/g) ?? []).length;
            startNewPara(Math.max(1, newlines - 1));
          } else if (piece.length > 0) {
            appendLeaf(doc.createTextNode(piece), wrappers, piece.trim().length > 0);
          }
        }
        return;
      }
      if (node.nodeType !== 1) return;
      const el = node as Element;
      const tag = el.tagName.toLowerCase();
      if (tag === "img" || tag === "svg" || tag === "br" || tag === "wbr" || el.childNodes.length === 0) {
        appendLeaf(el.cloneNode(true), wrappers, tag !== "br" && tag !== "wbr");
        return;
      }
      const nextWrappers = [...wrappers, el];
      for (const child of [...el.childNodes]) walk(child, nextWrappers);
    };

    for (const child of [...container.childNodes]) walk(child, []);
    const nonEmpty = paragraphs.filter((p) => p.hasContent);
    if (nonEmpty.length < 2) continue;

    const fontSize = parseFloat(style.fontSize) || 15;
    const lineHeight = parseFloat(style.lineHeight) || fontSize * 1.35;
    const itemTag = container.tagName.toLowerCase() === "p" ? "span" : "p";
    const replacement = doc.createDocumentFragment();
    for (let k = 0; k < nonEmpty.length; k += 1) {
      const entry = nonEmpty[k]!;
      const block = doc.createElement(itemTag);
      block.setAttribute("data-markitai-para", "1");
      const gapPx = k > 0 ? Math.round(Math.max(1, entry.gapBefore) * lineHeight) : 0;
      block.style.cssText = `display:block;margin:${gapPx}px 0 0 0;padding:0;font:inherit;color:inherit;line-height:inherit;white-space:inherit;overflow-wrap:inherit`;
      block.appendChild(entry.frag);
      replacement.appendChild(block);
    }
    container.replaceChildren(replacement);
    container.dataset.markitaiParasSplit = "1";
    changed = true;
  }
  return changed;
}

/** Fit desktop-captured snapshots (e.g. X's 1200px 3-column layout) cleanly
 * inside narrower Compare panes so they never clip content or produce an
 * unwanted horizontal scrollbar. Re-runs automatically when the pane resizes. */
function fitFrameWidth(doc: Document): void {
  const view = doc.defaultView;
  const root = doc.documentElement;
  if (!view || !root) return;
  root.style.removeProperty("zoom");
  root.style.removeProperty("overflow-x");
  const avail = root.clientWidth || view.innerWidth;
  if (avail < 120) return;
  const natural = Math.max(root.scrollWidth, doc.body?.scrollWidth ?? 0);
  if (natural > avail + 12) {
    const ratio = Math.max(0.35, Math.min(1, Math.floor(((avail - 2) / natural) * 1000) / 1000));
    root.style.setProperty("zoom", String(ratio));
  }
  root.style.setProperty("overflow-x", "hidden");
}

/** Effective CSS `zoom` applied to the framed document's root by `fitFrameWidth`.
 * In Chromium, `getBoundingClientRect()` returns zoom-scaled coordinates while
 * `scrollTop` / `scrollHeight` / `clientHeight` stay in unzoomed CSS layout pixels. */
function frameZoom(doc: Document): number {
  const view = doc.defaultView;
  if (!view || !doc.documentElement) return 1;
  const raw = parseFloat(view.getComputedStyle(doc.documentElement).zoom);
  return Number.isFinite(raw) && raw > 0.1 ? raw : 1;
}

function isScrollableContainer(doc: Document, view: Window, el: HTMLElement): boolean {
  if (el === doc.documentElement || el === doc.body) return false;
  if (el.scrollHeight - el.clientHeight <= 24) return false;
  const rect = el.getBoundingClientRect();
  if (rect.height < 80 || rect.width < 120) return false;
  const style = view.getComputedStyle(el);
  return (
    style.display !== "none" &&
    style.visibility !== "hidden" &&
    (style.overflowY === "auto" || style.overflowY === "scroll" || style.overflowY === "overlay")
  );
}

interface ScrollerIndex {
  scrollers: HTMLElement[];
  /** Unique ownership map: each paired anchor belongs ONLY to its nearest scrollable ancestor. */
  owned: Map<HTMLElement, Map<string, Element>>;
}

/** Discover independent inner scroll containers of a framed SPA and assign each
 * paired element to its SINGLE nearest scrollable ancestor (preventing nested
 * scrollers from sharing anchors). Returns empty scrollers for ordinary pages
 * that use native document scrolling. */
function indexFrameScrollers(doc: Document, pairs: ReadonlyMap<string, Element>): ScrollerIndex {
  const view = doc.defaultView;
  const root = doc.scrollingElement ?? doc.documentElement;
  if (!view || !root) return { scrollers: [], owned: new Map() };
  if (root.scrollHeight - view.innerHeight > 24) return { scrollers: [], owned: new Map() };

  const owned = new Map<HTMLElement, Map<string, Element>>();
  for (const [id, el] of pairs) {
    let cur = el.parentElement;
    while (cur && cur !== doc.body && cur !== doc.documentElement) {
      if (isScrollableContainer(doc, view, cur)) {
        let bucket = owned.get(cur);
        if (!bucket) {
          bucket = new Map();
          owned.set(cur, bucket);
        }
        bucket.set(id, el);
        break;
      }
      cur = cur.parentElement;
    }
  }
  if (owned.size > 0) {
    const scrollers = [...owned.entries()]
      .sort((a, b) => b[1].size - a[1].size || (b[0].scrollHeight - b[0].clientHeight) - (a[0].scrollHeight - a[0].clientHeight))
      .map(([el]) => el);
    return { scrollers, owned };
  }

  const body = doc.body;
  if (!body) return { scrollers: [], owned };
  let best: HTMLElement | null = null;
  let bestRange = 0;
  const nodes = body.querySelectorAll<HTMLElement>("*");
  const limit = Math.min(nodes.length, 4000);
  for (let i = 0; i < limit; i += 1) {
    const el = nodes[i];
    if (!el || !isScrollableContainer(doc, view, el)) continue;
    const range = el.scrollHeight - el.clientHeight;
    if (range > bestRange) {
      best = el;
      bestRange = range;
    }
  }
  if (best) {
    owned.set(best, new Map());
    return { scrollers: [best], owned };
  }
  return { scrollers: [], owned };
}

/** Primary inner scroll container (highest paired-block count), or `null` for native window scroll. */
function findFrameScroller(doc: Document, pairs: ReadonlyMap<string, Element>): HTMLElement | null {
  return indexFrameScrollers(doc, pairs).scrollers[0] ?? null;
}

/** Nearest visible inner scroll container enclosing `node`, or `null`. */
function closestFrameScroller(doc: Document, node: Element | null): HTMLElement | null {
  const view = doc.defaultView;
  if (!view || !node) return null;
  let cur: Element | null = node;
  while (cur && cur !== doc.body && cur !== doc.documentElement) {
    if (cur.nodeType === 1 && isScrollableContainer(doc, view, cur as HTMLElement)) {
      return cur as HTMLElement;
    }
    cur = cur.parentElement;
  }
  return null;
}

/** Collect document-absolute scroll anchors for `pairs`, mapping descendants of
 * closed `<details>` across their outermost collapsed `<details>` bounds so
 * collapsed sections stay aligned with their expanded Markdown counterparts.
 * When `zoom != 1` (e.g. desktop snapshots scaled via `fitFrameWidth`), divides
 * viewport deltas by `zoom` so anchor positions match unzoomed `scrollTop`. */
function collectDomAnchors(
  pairs: ReadonlyMap<string, Element>,
  scrollTop: number,
  originRectTop = 0,
  zoom = 1,
): ScrollAnchor[] {
  const scale = zoom > 0.1 ? zoom : 1;
  const toDocY = (clientY: number) => scrollTop + (clientY - originRectTop) / scale;
  const result: ScrollAnchor[] = [];
  const collapsed = new Map<HTMLDetailsElement, { top: number; bottom: number; ids: string[] }>();
  for (const [id, element] of pairs) {
    if (!element.isConnected) continue;
    const tag = element.tagName;
    if (tag === "TD" || tag === "TH") continue;
    // Asked before its box: a folded element still reports one, far below the fold.
    const details = foldedIn(element);
    if (!details) {
      if (isHidden(element)) continue;
      const box = element.getBoundingClientRect();
      if (box.width > 0 || box.height > 0) result.push({ id, top: toDocY(box.top) });
      continue;
    }
    let group = collapsed.get(details);
    if (!group) {
      if (isHidden(details)) continue;
      const dBox = details.getBoundingClientRect();
      if (dBox.width === 0 && dBox.height === 0) continue;
      group = { top: toDocY(dBox.top), bottom: toDocY(dBox.bottom), ids: [] };
      collapsed.set(details, group);
    }
    group.ids.push(id);
  }
  for (const group of collapsed.values()) {
    result.push(...placeCollapsedGroup(group.ids, group.top, group.bottom));
  }
  return result;
}

const ORIGINAL_TEXT_BYTES = 5 * 1024 * 1024;
const SYNC_PREF_KEY = "markitai.compare.sync";
const SPLIT_PREF_KEY = "markitai.compare.split";
const SPLIT_DEFAULT = 50;
const SPLIT_MIN = 25;
const SPLIT_MAX = 75;
/** Frames after a synced scroll over which the panes are aligned again. */
const SETTLE_FRAMES = 3;

const clampSplit = (pct: number): number => Math.min(SPLIT_MAX, Math.max(SPLIT_MIN, Math.round(pct * 10) / 10));

const readSplitPref = (): number => {
  try {
    const raw = localStorage.getItem(SPLIT_PREF_KEY);
    if (!raw) return SPLIT_DEFAULT;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? clampSplit(parsed) : SPLIT_DEFAULT;
  } catch {
    return SPLIT_DEFAULT;
  }
};
const writeSplitPref = (pct: number) => {
  try {
    localStorage.setItem(SPLIT_PREF_KEY, String(clampSplit(pct)));
  } catch {
    // Storage unavailable; keep preference for this session only.
  }
};

const readSyncPref = (): boolean => {
  try {
    return localStorage.getItem(SYNC_PREF_KEY) !== "0";
  } catch {
    return true;
  }
};
const writeSyncPref = (on: boolean) => {
  try {
    localStorage.setItem(SYNC_PREF_KEY, on ? "1" : "0");
  } catch {
    // Storage unavailable; keep preference for this session only.
  }
};

/** Times a page refused as busy (429) is asked again before it reads as not drawn. */
const RENDER_RETRIES = 4;

export function CompareView({
  t,
  locale,
  item,
  doc,
  createdAt,
  describe,
  phone,
  stacked = phone,
  originalCapture = false,
  onCopy,
  onOpenSourcePage,
}: {
  t: Dict;
  locale: Locale;
  item: SessionItem;
  doc: ResultDocument;
  createdAt: string | null;
  describe: (error: unknown) => { text: string; detail: string };
  phone: boolean;
  /** Whether Compare stacks Original above Markdown (driven by Peek pane width, independent of phone sheet). */
  stacked?: boolean;
  originalCapture?: boolean;
  onCopy?: () => Promise<boolean>;
  onOpenSourcePage?: (url: string, event?: MouseEvent) => void;
}) {
  const { descriptor, error, capturing, captureError, capture } = useOriginal(item, true, originalCapture);
  const [tab, setTab] = useState<Tab>("rendered");
  const [targets, setTargets] = useState<{ element: HTMLElement; target: Target }[]>([]);
  const [hover, setHover] = useState<Linked | null>(null);
  // The blocks the original can show: only those are outlined when the Markdown is hovered.
  const [paired, setPaired] = useState<ReadonlySet<string>>(NO_IDS);
  const [syncScroll, setSyncScrollState] = useState<boolean>(readSyncPref);
  const setSyncScroll = useCallback((next: boolean) => {
    setSyncScrollState(next);
    writeSyncPref(next);
  }, []);
  const [split, setSplit] = useState<number>(readSplitPref);
  const splitRef = useRef(split);
  splitRef.current = split;
  const [resizing, setResizing] = useState(false);
  const compareRef = useRef<HTMLDivElement | null>(null);
  const markdownRoot = useRef<HTMLElement | null>(null);
  const compareDocRef = useRef<HTMLDivElement | null>(null);

  const commitSplit = useCallback((next: number) => {
    const clamped = clampSplit(next);
    splitRef.current = clamped;
    setSplit(clamped);
    writeSplitPref(clamped);
  }, []);

  const onSplitterDown = useCallback((event: PointerEvent) => {
    if (event.button !== 0 || !compareRef.current) return;
    event.preventDefault();
    const handle = event.currentTarget as HTMLElement;
    try {
      handle.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture may fail in synthetic or non-primary environments.
    }
    setResizing(true);
    const updateFromClientX = (clientX: number) => {
      const box = compareRef.current?.getBoundingClientRect();
      if (!box || box.width <= 0) return;
      const clamped = clampSplit(((clientX - box.left) / box.width) * 100);
      splitRef.current = clamped;
      setSplit(clamped);
    };
    const onMove = (moveEvent: PointerEvent) => updateFromClientX(moveEvent.clientX);
    const finish = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", finish);
      window.removeEventListener("pointercancel", finish);
      setResizing(false);
      writeSplitPref(splitRef.current);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", finish);
    window.addEventListener("pointercancel", finish);
  }, []);

  const onSplitterKeyDown = useCallback(
    (event: KeyboardEvent) => {
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        commitSplit(splitRef.current - 2);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        commitSplit(splitRef.current + 2);
      } else if (event.key === "Home") {
        event.preventDefault();
        commitSplit(SPLIT_MIN);
      } else if (event.key === "End") {
        event.preventDefault();
        commitSplit(SPLIT_MAX);
      } else if (event.key === "Enter" || event.key === "0") {
        event.preventDefault();
        commitSplit(SPLIT_DEFAULT);
      }
    },
    [commitSplit],
  );
  const [scrollPeer, setScrollPeer] = useState<ScrollPeer | null>(null);
  const [folds, setFolds] = useState<FoldSwitch | null>(null);
  const syncLock = useRef<{ leader: "original" | "markdown" | null; suppressOrig: number; suppressMd: number; raf: number }>({
    leader: null,
    suppressOrig: 0,
    suppressMd: 0,
    raf: 0,
  });
  const pauseSync = useCallback((ms = 420) => {
    const until = performance.now() + ms;
    syncLock.current.suppressOrig = Math.max(syncLock.current.suppressOrig, until);
    syncLock.current.suppressMd = Math.max(syncLock.current.suppressMd, until);
  }, []);
  const url = item.kind === "url" && /^https?:\/\//i.test(item.name) ? item.name : null;
  // A web page: its kept page, its screenshots, or neither when what was kept is not the page
  // (a check page, a blank page built by script).
  const web = useMemo(() => (url !== null && descriptor ? webViews(descriptor) : null), [url, descriptor]);
  const webPage = web !== null && (web.page || web.shot || web.failed !== null);
  const [chosenView, setSnapView] = useState<"page" | "shot" | null>(null);
  const [frameFallback, setFrameFallback] = useState(false);
  useEffect(() => {
    setSnapView(null);
    setFrameFallback(false);
  }, [item.key]);
  // The page itself first (it links block by block and shows what the site serves), else its screenshot.
  const snapView = web && chosenView && web[chosenView] ? chosenView : web?.page ? "page" : web?.shot ? "shot" : null;
  // Uploaded or bookmarked HTML files also use the sandboxed full-fidelity frame when `/original/view` is available.
  const htmlFrame = !webPage && !frameFallback && descriptor?.kind === "html" && typeof descriptor.view === "string";

  useEffect(() => setHover(null), [item.key, snapView]);

  // A PDF's pictures find their boxes by page. The LLM version's alt texts are the model's, so a
  // picture whose page its own Markdown does not say takes it from the Base version, which names
  // every picture by page (`Image on page 2`); both name a picture's file alike.
  const pdfOriginal = descriptor?.kind === "pdf";
  const shownPages = useMemo(() => (pdfOriginal && doc.markdown ? imagePages(doc.markdown) : null), [pdfOriginal, doc.markdown]);
  const basePath = doc.pair && doc.shown === "llm" ? doc.pair.base : null;
  const [baseText, setBaseText] = useState<{ path: string; text: string } | null>(null);
  const wantBase = basePath !== null && shownPages !== null && unplacedPictures(shownPages) > 0;
  const knownBase = basePath ? (doc.text(basePath) ?? (baseText?.path === basePath ? baseText.text : null)) : null;
  useEffect(() => {
    if (!wantBase || !basePath || knownBase !== null) return;
    let stale = false;
    fetchText(filePath(item.jobId, basePath), 64 * 1024 * 1024).then(
      (text) => !stale && setBaseText({ path: basePath, text }),
      // Without it those pictures stay unlinked, as before.
      () => undefined,
    );
    return () => {
      stale = true;
    };
  }, [wantBase, basePath, knownBase, item.jobId]);
  const basePages = useMemo(() => (wantBase && knownBase ? imagePages(knownBase) : undefined), [wantBase, knownBase]);
  const [rendered, setRendered] = useState(0);
  const onRendered = useCallback((root: HTMLElement | null) => {
    markdownRoot.current = root;
    setRendered((count) => count + 1);
  }, []);
  useEffect(() => {
    const root = markdownRoot.current;
    if (root && shownPages) placePictures(root, shownPages, basePages);
    setTargets(root ? targetsOf(root) : []);
  }, [rendered, shownPages, basePages]);

  const ordinals = useMemo(() => {
    const counters = { heading: 0, table: 0, block: 0, image: 0, cell: 0 };
    return new Map(targets.map(({ target }) => [target.id, ++counters[target.kind]]));
  }, [targets]);
  // A document has many blocks: look them up by id and by element.
  const byId = useMemo(() => new Map(targets.map((entry) => [entry.target.id, entry])), [targets]);
  const byElement = useMemo(() => new Map(targets.map((entry) => [entry.element as Element, entry])), [targets]);
  const focusSeq = useRef(0);
  const linkOf = (id: string, source: "markdown" | "original", force = false, ids?: readonly string[]): Linked | null => {
    const entry = byId.get(id);
    if (!entry) return null;
    const validIds = ids && ids.length > 1 ? ids.filter((itemId) => byId.has(itemId)) : undefined;
    return {
      id,
      ...(validIds && validIds.length > 1 ? { ids: validIds } : {}),
      kind: entry.target.kind,
      ordinal: ordinals.get(id) ?? 1,
      source,
      ...(force ? { focus: ++focusSeq.current } : {}),
    };
  };

  // Markdown side: the hovered block (or every Markdown block mapped to the same
  // multi-paragraph original element, such as X's `tweetText` pre-wrap block).
  useEffect(() => {
    if (!hover) return;
    const ids = hover.ids && hover.ids.length > 0 ? hover.ids : [hover.id];
    const elements: Element[] = [];
    for (const id of ids) {
      const entry = byId.get(id);
      if (!entry) continue;
      // A picture that could not load is outlined as the placeholder shown in its place.
      const shown = shownAs(entry.element);
      const element = entry.target.kind === "table" ? (shown.closest(".table-scroll") ?? shown) : shown;
      element.classList.add("is-linked");
      elements.push(element);
    }
    return () => {
      for (const element of elements) element.classList.remove("is-linked");
    };
  }, [hover, byId]);
  // On a touch screen a tap links a block until the next tap, and only a tap does: the mouse
  // events a browser makes up when a pane scrolls (at the finger's or the last mouse's place) do
  // not move or clear the link.
  const touched = useRef(false);
  const onMarkdownTap = (event: MouseEvent) => {
    if ((event.target as Element | null)?.closest?.("a, button")) return;
    if (!touched.current && window.getSelection()?.toString()) return;
    pauseSync();
    pickMarkdown(event, true);
  };
  const onMarkdownOver = (event: MouseEvent) => {
    if (!touched.current) pickMarkdown(event);
  };
  const pickMarkdown = (event: MouseEvent, force = false) => {
    const raw = event.target as Element | null;
    // Prefer a paired table cell (`td`/`th`) when present; fall back to the innermost block or enclosing table.
    const cell = raw?.closest?.("td, th");
    const cellEntry = cell ? byElement.get(cell) : undefined;
    let entry = cellEntry && paired.has(cellEntry.target.id) ? cellEntry : undefined;
    if (!entry) {
      const element = raw?.closest?.(`${TARGET_SELECTOR}, .img-blocked`);
      entry = element ? byElement.get(shownFor(element)) : undefined;
    }
    const nextId = entry && paired.has(entry.target.id) ? entry.target.id : null;
    setHover((previous) => {
      if (!force && nextId === (previous?.id ?? null) && previous?.source === "markdown") return previous;
      return nextId ? linkOf(nextId, "markdown", force) : null;
    });
  };
  const revealSeq = useRef(0);
  const reveal = (id: string, align: "center" | "top" = "center") => {
    const entry = byId.get(id);
    const element = entry ? shownAs(entry.element) : null;
    if (!element) return;
    const pane = element.closest(".pane");
    if (!pane) return;
    const box = element.getBoundingClientRect();
    const frame = pane.getBoundingClientRect();
    const scroller = element.closest(".table-scroll");
    const outX = scroller
      ? (() => {
          const sb = scroller.getBoundingClientRect();
          return box.left < sb.left || box.right > sb.right;
        })()
      : false;
    const far = Math.abs(box.top - frame.top) > frame.height * 2;
    const place = () => {
      if (align === "top") {
        pane.scrollTop += element.getBoundingClientRect().top - pane.getBoundingClientRect().top - 12;
      } else {
        element.scrollIntoView({ block: "center", inline: "nearest", behavior: "auto" });
      }
    };
    if (align === "top" || far) {
      const seq = ++revealSeq.current;
      place();
      // Chunks above use content-visibility: auto; once laid out they can shift the target by thousands of px.
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (revealSeq.current === seq && element.isConnected) place();
        }),
      );
    } else if (box.top < frame.top || box.bottom > frame.bottom || outX) {
      ++revealSeq.current;
      element.scrollIntoView({ block: "center", inline: "nearest", behavior: scrollBehavior() });
    }
  };
  const onOriginalHover = (id: string | null, ids?: readonly string[]) => {
    if (id === null && touched.current) return;
    setHover((previous) => {
      if (id === null) return null;
      if (previous?.id === id && previous.source === "original" && (previous.ids?.length ?? 0) === (ids && ids.length > 1 ? ids.length : 0)) {
        return previous;
      }
      return linkOf(id, "original", false, ids);
    });
  };
  const onOriginalActivate = (id: string, ids?: readonly string[]) => {
    pauseSync();
    setHover(linkOf(id, "original", true, ids));
  };
  // Explicit click or touch tap on the original side reveals the matching Markdown block.
  useEffect(() => {
    if (!hover || hover.source !== "original" || !hover.focus) return;
    reveal(hover.id);
  }, [hover]);
  const onOutlinePick = ({ targetId, title }: { page: number; title?: string; targetId?: string }) => {
    pauseSync();
    if (targetId) {
      reveal(targetId, "top");
      return;
    }
    if (!title) return;
    const wanted = norm(title);
    if (!wanted) return;
    const match = targets.find(({ target }) => target.kind === "heading" && norm(target.text.join(" ")) === wanted);
    if (match) reveal(match.target.id, "top");
  };

  // Bidirectional anchor-based scroll sync between the active original viewer and Markdown pane.
  const alignOriginal = useRef<(() => void) | null>(null);
  const followMarkdown = useCallback(() => {
    alignOriginal.current?.();
    return alignOriginal.current !== null;
  }, []);
  const targetsRef = useRef(targets);
  targetsRef.current = targets;
  const tabRef = useRef(tab);
  tabRef.current = tab;
  useEffect(() => {
    if (!syncScroll || !scrollPeer) return;
    const mdPane = compareDocRef.current?.querySelector<HTMLElement>(".pane:not([hidden])") ?? null;
    if (!mdPane) return;

    const mdMetrics = () => ({
      top: mdPane.scrollTop,
      max: Math.max(0, mdPane.scrollHeight - mdPane.clientHeight),
      height: mdPane.clientHeight,
    });
    const mdAnchors = (): ScrollAnchor[] => {
      if (tabRef.current !== "rendered") return [];
      const paneRect = mdPane.getBoundingClientRect();
      const base = mdPane.scrollTop - paneRect.top;
      const result: ScrollAnchor[] = [];
      for (const { element, target } of targetsRef.current) {
        if (target.kind === "cell") continue;
        const shown = shownAs(element);
        if (!shown.isConnected) continue;
        const box = shown.getBoundingClientRect();
        if (box.width === 0 && box.height === 0) continue;
        result.push({ id: target.id, top: box.top + base });
      }
      return result;
    };

    let settleRaf = 0;
    const applySync = (dir: "original" | "markdown") => {
      const lock = syncLock.current;
      const mdM = mdMetrics();
      const mdA = mdAnchors();
      const ts = performance.now();
      const regions = scrollPeer.regions?.() ?? [];
      if (regions.length > 1) {
        if (dir === "original") {
          const active = scrollPeer.activeRegion?.() ?? regions[0]!;
          const origM = active.metrics();
          if (!origM) return;
          const origA = active.anchors();
          if (origA.length === 0) return;
          const dstTop = syncBidirectionalScrollTop("original", origM, mdM, origA, mdA, { partition: true });
          if (dstTop !== null && Math.abs(mdPane.scrollTop - dstTop) >= 1) {
            lock.suppressMd = ts + 180;
            mdPane.scrollTo({ top: dstTop, behavior: "instant" as ScrollBehavior });
          }
        } else {
          let moved = false;
          for (const region of regions) {
            const origM = region.metrics();
            if (!origM || origM.max <= 0) continue;
            const origA = region.anchors();
            if (origA.length === 0) continue;
            const dstTop = syncBidirectionalScrollTop("markdown", origM, mdM, origA, mdA, { partition: true });
            if (dstTop !== null && Math.abs(origM.top - dstTop) >= 1) {
              moved = true;
              region.scrollTo(dstTop);
            }
          }
          if (moved) lock.suppressOrig = ts + 180;
        }
        return;
      }

      const origM = scrollPeer.metrics();
      if (!origM) return;
      if (dir === "original") {
        const dstTop = syncBidirectionalScrollTop("original", origM, mdM, scrollPeer.anchors(), mdA);
        if (dstTop !== null && Math.abs(mdPane.scrollTop - dstTop) >= 1) {
          lock.suppressMd = ts + 180;
          mdPane.scrollTo({ top: dstTop, behavior: "instant" as ScrollBehavior });
        }
      } else {
        const dstTop = syncBidirectionalScrollTop("markdown", origM, mdM, scrollPeer.anchors(), mdA);
        if (dstTop !== null && Math.abs(origM.top - dstTop) >= 1) {
          lock.suppressOrig = ts + 180;
          scrollPeer.scrollTo(dstTop);
        }
      }
    };
    // Markdown chunks out of view have an estimated height (`content-visibility: auto`), and a jump
    // to one lays it out a frame or two later: align again over the next frames, until the reader
    // takes the other pane.
    const follow = (dir: "original" | "markdown", frames = SETTLE_FRAMES) => {
      if (settleRaf) cancelAnimationFrame(settleRaf);
      settleRaf = 0;
      applySync(dir);
      if (frames <= 0) return;
      settleRaf = requestAnimationFrame(() => {
        settleRaf = 0;
        if (syncLock.current.leader === dir) follow(dir, frames - 1);
      });
    };

    const schedule = (from: "original" | "markdown") => {
      const lock = syncLock.current;
      const now = performance.now();
      if (from === "original" && now < lock.suppressOrig) return;
      if (from === "markdown" && now < lock.suppressMd) return;
      lock.leader = from;
      if (lock.raf) return;
      lock.raf = requestAnimationFrame(() => {
        lock.raf = 0;
        const dir = lock.leader;
        if (!dir) return;
        follow(dir);
      });
    };

    const claim = (side: "original" | "markdown") => {
      const lock = syncLock.current;
      lock.leader = side;
      if (side === "original") lock.suppressOrig = 0;
      else lock.suppressMd = 0;
    };

    const onOrigScroll = () => schedule("original");
    const onOrigInput = () => claim("original");
    const onMdScroll = () => schedule("markdown");
    const onMdInput = () => claim("markdown");

    alignOriginal.current = () => {
      syncLock.current.leader = "markdown";
      follow("markdown");
    };
    const unsubOrig = scrollPeer.subscribe(onOrigScroll, onOrigInput);
    mdPane.addEventListener("scroll", onMdScroll, { passive: true });
    mdPane.addEventListener("wheel", onMdInput, { passive: true });
    mdPane.addEventListener("pointerdown", onMdInput, { passive: true });
    mdPane.addEventListener("touchstart", onMdInput, { passive: true });
    mdPane.addEventListener("keydown", onMdInput, { passive: true });

    return () => {
      alignOriginal.current = null;
      unsubOrig();
      mdPane.removeEventListener("scroll", onMdScroll);
      mdPane.removeEventListener("wheel", onMdInput);
      mdPane.removeEventListener("pointerdown", onMdInput);
      mdPane.removeEventListener("touchstart", onMdInput);
      mdPane.removeEventListener("keydown", onMdInput);
      if (settleRaf) {
        cancelAnimationFrame(settleRaf);
        settleRaf = 0;
      }
      if (syncLock.current.raf) {
        cancelAnimationFrame(syncLock.current.raf);
        syncLock.current.raf = 0;
      }
    };
  }, [syncScroll, scrollPeer, tab, rendered, item.key, snapView]);

  const header = (tools?: ComponentChildren) => (
    <OriginalHeader
      t={t}
      item={item}
      descriptor={descriptor}
      url={url}
      views={web?.page && web.shot && snapView ? { value: snapView, onChange: setSnapView } : null}
      folds={folds}
      sync={{ value: syncScroll, onChange: setSyncScroll }}
      framed={webPage || htmlFrame}
      shot={snapView === "shot"}
      onOpenSourcePage={onOpenSourcePage}
    >
      {tools}
    </OriginalHeader>
  );
  const captureInfo = useMemo(() => (captureError ? captureErrorText(locale, captureError, describe) : null), [locale, captureError, describe]);
  const urlUnsupported = url !== null && descriptor?.kind === "none" && (descriptor.reason === "unsupported_format" || captureInfo?.unsupported === true);
  // A PDF: the viewer holds its tools in the header.
  const pdf = !error && descriptor?.kind === "pdf" && !(webPage && url);
  const original = pdf ? (
    <div class="orig">
      <PdfViewer t={t} item={item} descriptor={descriptor} doc={doc} targets={targets} hover={hover} onHover={onOriginalHover} onActivate={onOriginalActivate} onOutlinePick={onOutlinePick} onPaired={setPaired} onScrollPeer={setScrollPeer} header={header} phone={phone} />
    </div>
  ) : (
    <div class="orig">
      {header()}
      {error ? (
        <p class="pane-note line-error">{describe(error).text}</p>
      ) : capturing ? (
        <div class="orig-none orig-capturing" role="status" aria-live="polite">
          <span class="spinner" aria-hidden="true" />
          <p>{t.urlPreviewLoading}</p>
        </div>
      ) : descriptor === null ? (
        <Skeleton label={t.loading} kind="page" />
      ) : webPage && url ? (
        snapView === "shot" ? (
          <Pages t={t} item={item} descriptor={descriptor} targets={targets} hover={hover} onHover={onOriginalHover} onActivate={onOriginalActivate} onPaired={setPaired} onScrollPeer={setScrollPeer} />
        ) : snapView === "page" ? (
          <PageFrame
            t={t}
            item={item}
            view={descriptor.view as string}
            describe={describe}
            onFailed={web?.shot ? () => setSnapView("shot") : null}
            targets={targets}
            hover={hover}
            onHover={onOriginalHover}
            onActivate={onOriginalActivate}
            onPaired={setPaired}
            onScrollPeer={setScrollPeer}
            onFolds={setFolds}
            pauseSync={pauseSync}
            followMarkdown={followMarkdown}
          />
        ) : (
          <PageNotKept t={t} url={url} failed={web?.failed ?? null} onOpenSourcePage={onOpenSourcePage} />
        )
      ) : htmlFrame ? (
        <PageFrame
          t={t}
          item={item}
          view={descriptor.view as string}
          describe={describe}
          onFailed={() => setFrameFallback(true)}
          targets={targets}
          hover={hover}
          onHover={onOriginalHover}
          onActivate={onOriginalActivate}
          onPaired={setPaired}
          onScrollPeer={setScrollPeer}
          onFolds={setFolds}
          pauseSync={pauseSync}
          followMarkdown={followMarkdown}
        />
      ) : urlUnsupported ? (
        <UrlUnsupportedFormat t={t} url={url} onOpenSourcePage={onOpenSourcePage} />
      ) : url && descriptor.kind === "none" && descriptor.reason === "not_kept" ? (
        <UrlPreviewUnavailable t={t} url={url} detail={captureInfo?.text ?? null} busy={capturing} onRetry={originalCapture ? capture : null} onOpenSourcePage={onOpenSourcePage} />
      ) : (
        <OriginalBody t={t} item={item} descriptor={descriptor} targets={targets} hover={hover} describe={describe} onHover={onOriginalHover} onActivate={onOriginalActivate} onPaired={setPaired} onScrollPeer={setScrollPeer} onOpenSourcePage={onOpenSourcePage} />
      )}
    </div>
  );
  return (
    <div
      ref={compareRef}
      class={stacked ? "compare is-stacked" : resizing ? "compare is-resizing" : "compare"}
      style={!stacked ? ({ "--compare-split": `${split}%` } as Record<string, string>) : undefined}
      onPointerDown={(event) => (touched.current = event.pointerType === "touch")}
      onPointerMove={(event) => event.pointerType === "mouse" && (touched.current = false)}
      onMouseLeave={() => !touched.current && setHover(null)}
    >
      {original}
      {!stacked && (
        <div
          class="compare-splitter"
          role="separator"
          aria-orientation="vertical"
          aria-label={t.compareResize}
          aria-valuemin={SPLIT_MIN}
          aria-valuemax={SPLIT_MAX}
          aria-valuenow={Math.round(split)}
          title={t.compareResizeHint}
          tabIndex={0}
          onPointerDown={onSplitterDown}
          onDblClick={() => commitSplit(SPLIT_DEFAULT)}
          onKeyDown={onSplitterKeyDown}
        />
      )}
      <div ref={compareDocRef} class="compare-doc" onMouseOver={onMarkdownOver} onClick={onMarkdownTap}>
        <MarkdownView t={t} locale={locale} item={item} doc={doc} createdAt={createdAt} describe={describe} tab={tab} onTab={setTab} compact onRendered={onRendered} onCopy={onCopy} />
      </div>
    </div>
  );
}

/** A web page whose kept copy is not the page (a check page, a blank page, a JavaScript notice) and
 * that has no usable screenshot: say so, and open the page itself. */
function PageNotKept({ t, url, failed, onOpenSourcePage }: { t: Dict; url: string; failed: CaptureQuality | null; onOpenSourcePage?: (url: string, event?: MouseEvent) => void }) {
  return (
    <div class="orig-none">
      <Icon name="Globe" size={28} />
      <p>{t.pageNotKept(failed?.state ?? null, failed?.reason ?? null)}</p>
      <a class="btn btn-sm" href={url} target="_blank" rel="noopener noreferrer" onClick={(event) => onOpenSourcePage?.(url, event)}>
        <Icon name="ArrowSquareOut" size={14} />
        {t.openPage}
        <span class="sr-only"> {t.opensNewTab}</span>
      </a>
    </div>
  );
}

/** Extract a clean short file extension from a URL's path (ignoring query/fragment), or empty string. */
function urlExtension(address: string): string {
  try {
    const leaf = new URL(address).pathname.split("/").pop() ?? "";
    const match = /\.([a-z0-9]{1,8})$/i.exec(leaf);
    return match ? (match[1] ?? "") : "";
  } catch {
    return "";
  }
}

/** A direct document/binary URL whose format cannot be previewed inline in Compare. */
function UrlUnsupportedFormat({ t, url, onOpenSourcePage }: { t: Dict; url: string; onOpenSourcePage?: (url: string, event?: MouseEvent) => void }) {
  const ext = urlExtension(url);
  return (
    <div class="orig-none">
      <Icon name="FileText" size={28} />
      <p>{t.urlUnsupportedFormat(ext)}</p>
      <div class="orig-none-actions">
        <a class="btn btn-sm" href={url} target="_blank" rel="noopener noreferrer" onClick={(event) => onOpenSourcePage?.(url, event)}>
          <Icon name="ArrowSquareOut" size={14} />
          {t.openPage}
          <span class="sr-only"> {t.opensNewTab}</span>
        </a>
      </div>
    </div>
  );
}

/** A web page whose preview snapshot couldn't be loaded here (site refused snapshot or server lacks capture). */
function UrlPreviewUnavailable({ t, url, detail, busy = false, onRetry, onOpenSourcePage }: { t: Dict; url: string; detail: string | null; busy?: boolean; onRetry: (() => void) | null; onOpenSourcePage?: (url: string, event?: MouseEvent) => void }) {
  return (
    <div class="orig-none">
      <Icon name="Globe" size={28} />
      <p>{t.urlPreviewUnavailable}</p>
      {detail && <p class="orig-none-detail">{detail}</p>}
      <div class="orig-none-actions">
        {onRetry && (
          <button type="button" class="btn btn-sm" disabled={busy} aria-busy={busy || undefined} onClick={onRetry}>
            <Icon name="ArrowCounterClockwise" size={14} />
            {t.retryPreview}
          </button>
        )}
        <a class="btn btn-sm" href={url} target="_blank" rel="noopener noreferrer" onClick={(event) => onOpenSourcePage?.(url, event)}>
          <Icon name="ArrowSquareOut" size={14} />
          {t.openPage}
          <span class="sr-only"> {t.opensNewTab}</span>
        </a>
      </div>
    </div>
  );
}

function OriginalHeader({
  t,
  item,
  descriptor,
  url,
  views,
  folds,
  sync,
  framed,
  shot,
  onOpenSourcePage,
  children,
}: {
  t: Dict;
  item: SessionItem;
  descriptor: OriginalDescriptor | null;
  url: string | null;
  views: { value: "page" | "shot"; onChange: (value: "page" | "shot") => void } | null;
  /** The sections Compare unfolded in the original, when it holds any. */
  folds: FoldSwitch | null;
  sync: { value: boolean; onChange: (value: boolean) => void };
  /** A web page: the page itself is the original, so no download here (Files keeps it). */
  framed: boolean;
  /** Its screenshot is shown. */
  shot: boolean;
  onOpenSourcePage?: (url: string, event?: MouseEvent) => void;
  /** A viewer's tools (the PDF viewer's), between the label and the trailing actions. */
  children?: ComponentChildren;
}) {
  const [failed, setFailed] = useState(false);
  const fetchable = framed ? null : descriptor?.download;
  const fallbackName = (() => {
    const raw = readable(descriptor?.name.split("/").pop() || item.name);
    if (descriptor?.kind === "pdf" && url && !raw.toLowerCase().endsWith(".pdf")) return `${raw}.pdf`;
    return raw;
  })();
  const sizeLabel = descriptor?.size != null ? fmtBytes(descriptor.size) : null;
  const infoText = framed
    ? sizeLabel
      ? `${shot ? t.originalShotNote : t.originalPageNote} (${sizeLabel})`
      : shot
        ? t.originalShotNote
        : t.originalPageNote
    : null;
  return (
    <div class={children ? "orig-head has-tools" : "orig-head"} data-overlay-avoid="">
      <span class="orig-label">{t.original}</span>
      {infoText && <InfoTip label={t.originalPageInfo} text={infoText} class="icon-btn info-tip" size={15} />}
      {views && (
        <span class="seg orig-views" role="group" aria-label={t.originalViews}>
          {(["shot", "page"] as const).map((value) => (
            <button key={value} type="button" class={views.value === value ? "is-on" : undefined} aria-pressed={views.value === value} onClick={() => views.onChange(value)}>
              {value === "page" ? t.originalPage : t.originalScreenshot}
            </button>
          ))}
        </span>
      )}
      {children}
      {/* Keep the controls known at first paint at the trailing edge. */}
      <span class="orig-actions">
        {fetchable && (
          <button
            type="button"
            class="icon-btn"
            aria-label={t.downloadOriginal}
            title={failed ? t.downloadFailed : sizeLabel ? `${t.downloadOriginal} (${sizeLabel})` : t.downloadOriginal}
            onClick={() =>
              void download(fetchable, fallbackName).then(
                () => setFailed(false),
                () => setFailed(true),
              )
            }
          >
            <Icon name="DownloadSimple" size={15} />
          </button>
        )}
        {folds && (
          <button
            type="button"
            class={folds.open ? "icon-btn is-on" : "icon-btn"}
            aria-label={t.unfoldSections}
            aria-pressed={folds.open}
            title={folds.open ? t.unfoldSectionsOn(folds.count) : t.unfoldSectionsOff(folds.count)}
            onClick={folds.toggle}
          >
            <Icon name={folds.open ? "ArrowsInSimple" : "ArrowsOutSimple"} size={15} />
          </button>
        )}
        <button
          type="button"
          class={sync.value ? "icon-btn is-on" : "icon-btn"}
          aria-label={t.syncScroll}
          aria-pressed={sync.value}
          title={sync.value ? t.syncScrollOn : t.syncScrollOff}
          onClick={() => sync.onChange(!sync.value)}
        >
          <SyncScrollIcon size={15} synced={sync.value} />
        </button>
        {url && (
          <a
            class="icon-btn"
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`${t.openPage} ${t.opensNewTab}`}
            title={t.openPage}
            onClick={(event) => onOpenSourcePage?.(url, event)}
          >
            <Icon name="ArrowSquareOut" size={15} />
          </a>
        )}
      </span>
    </div>
  );
}

/** A web page as the server fetched it, in a frame that runs no script and sends
 * no form; it loads only the site's pictures, style sheets and fonts (the
 * server's own CSP for this route). The frame is same-origin with the workbench
 * so the workbench can read it: hovering a block on either side outlines its
 * counterpart, drawn by a style the workbench puts in the frame. A frame cannot
 * send the token, so it opens with a single-use ticket. */
function PageFrame({
  t,
  item,
  view,
  describe,
  onFailed,
  targets,
  hover,
  onHover,
  onActivate,
  onPaired,
  onScrollPeer,
  onFolds,
  pauseSync,
  followMarkdown,
}: {
  t: Dict;
  item: SessionItem;
  view: string;
  describe: (error: unknown) => { text: string; detail: string };
  onFailed: (() => void) | null;
  targets: { element: HTMLElement; target: Target }[];
  hover: Linked | null;
  onHover: (id: string | null, ids?: readonly string[]) => void;
  onActivate: (id: string, ids?: readonly string[]) => void;
  onPaired: (ids: ReadonlySet<string>) => void;
  onScrollPeer: (peer: ScrollPeer | null) => void;
  onFolds: (folds: FoldSwitch | null) => void;
  pauseSync: () => void;
  followMarkdown: () => boolean;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loaded, setLoaded] = useState(false);
  const frame = useRef<HTMLIFrameElement>(null);
  const loadedTimer = useRef(0);
  const [page, setPage] = useState<Document | null>(null);
  const [layoutTick, setLayoutTick] = useState(0);
  useEffect(() => {
    let stale = false;
    clearTimeout(loadedTimer.current);
    loadedTimer.current = 0;
    setSrc(null);
    setError(null);
    setLoaded(false);
    setPage(null);
    (hasToken() ? downloadTicket(view) : Promise.resolve(view)).then(
      (value) => !stale && setSrc(value),
      (reason: unknown) => {
        if (stale) return;
        if (onFailed) onFailed();
        else setError(reason);
      },
    );
    return () => {
      stale = true;
      clearTimeout(loadedTimer.current);
      loadedTimer.current = 0;
    };
  }, [item.key, view]);
  // Re-fit frame zoom and re-align synced scroll whenever the Compare pane width
  // changes (e.g. dragging the split divider or toggling fullscreen).
  const followMdRef = useRef(followMarkdown);
  followMdRef.current = followMarkdown;
  useEffect(() => {
    const el = frame.current;
    if (!page || !el || typeof ResizeObserver === "undefined") return;
    let raf = 0;
    let lastW = Math.round(el.getBoundingClientRect().width);
    const observer = new ResizeObserver(() => {
      if (raf) cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        raf = 0;
        fitFrameWidth(page);
        const nextW = Math.round(el.getBoundingClientRect().width);
        if (Math.abs(nextW - lastW) >= 4) {
          lastW = nextW;
          followMdRef.current();
        }
      });
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
  }, [page]);
  // The page's blocks paired with the Markdown's; an empty map when the frame cannot be read.
  const pairs = useMemo(() => {
    if (!page?.body) return new Map<string, Element>();
    const blocks = pageBlocks(page.body);
    const found = pairBlocks(
      targets.map((entry) => entry.target),
      blocks.map((entry) => entry.block),
    );
    return new Map([...found].map(([id, index]) => [id, blocks[index]?.element as Element]));
  }, [page, targets, layoutTick]);
  usePaired(onPaired, pairs.keys(), pairs);
  const pairsRef = useRef(pairs);
  pairsRef.current = pairs;
  const reveal = useFolds({
    root: page?.body ?? null,
    ready: loaded,
    pairs,
    scroller: () => {
      if (!page) return null;
      const inner = findFrameScroller(page, pairsRef.current);
      if (inner) {
        return {
          top: inner.getBoundingClientRect().top,
          height: inner.clientHeight,
          scrollBy: (delta) => inner.scrollBy({ top: delta, behavior: "instant" as ScrollBehavior }),
        };
      }
      const view = page.defaultView;
      return view ? { top: 0, height: view.innerHeight, scrollBy: (delta) => view.scrollBy({ top: delta, behavior: "instant" as ScrollBehavior }) } : null;
    },
    onSwitch: onFolds,
    pauseSync,
    followMarkdown,
  });
  useEffect(() => {
    if (!page) {
      onScrollPeer(null);
      return;
    }
    const lastByScroller = new WeakMap<HTMLElement, number>();
    let lastWindowY = page.defaultView?.scrollY ?? 0;
    let activeEl: HTMLElement | null = null;
    // Cache scroller discovery & unique anchor ownership until `pairs` changes,
    // a viewport resize occurs, or a cached scroller disconnects — avoiding
    // repeated `getComputedStyle` & DOM walks on every scroll event and 60ms poll.
    let cachedIndex: ScrollerIndex | null = null;
    let cachedPairsRef: ReadonlyMap<string, Element> | null = null;
    const getIndex = (): ScrollerIndex => {
      if (
        cachedIndex !== null &&
        cachedPairsRef === pairsRef.current &&
        cachedIndex.scrollers.every((el) => el.isConnected)
      ) {
        return cachedIndex;
      }
      cachedPairsRef = pairsRef.current;
      cachedIndex = indexFrameScrollers(page, pairsRef.current);
      return cachedIndex;
    };
    const invalidateIndex = () => {
      cachedIndex = null;
    };

    const makeRegion = (el: HTMLElement, ownedPairs: ReadonlyMap<string, Element>): ScrollRegion => ({
      key: el,
      metrics() {
        if (!el.isConnected) return null;
        return {
          top: el.scrollTop,
          max: Math.max(0, el.scrollHeight - el.clientHeight),
          height: el.clientHeight,
        };
      },
      anchors() {
        if (!el.isConnected || ownedPairs.size === 0) return [];
        const rect = el.getBoundingClientRect();
        return collectDomAnchors(ownedPairs, el.scrollTop, rect.top, frameZoom(page));
      },
      scrollTo(top) {
        if (!el.isConnected) return;
        el.scrollTo({ top, behavior: "instant" as ScrollBehavior });
        lastByScroller.set(el, el.scrollTop);
      },
    });

    const peer: ScrollPeer = {
      metrics() {
        const view = page.defaultView;
        const rootEl = page.scrollingElement ?? page.documentElement;
        if (!view || !rootEl) return null;
        const inner = getIndex().scrollers[0] ?? null;
        if (inner) {
          return {
            top: inner.scrollTop,
            max: Math.max(0, inner.scrollHeight - inner.clientHeight),
            height: inner.clientHeight,
          };
        }
        return {
          top: view.scrollY,
          max: Math.max(0, rootEl.scrollHeight - view.innerHeight),
          height: view.innerHeight,
        };
      },
      anchors() {
        const view = page.defaultView;
        if (!view) return [];
        const zoom = frameZoom(page);
        const index = getIndex();
        const inner = index.scrollers[0] ?? null;
        if (inner) {
          const owned = index.owned.get(inner) ?? pairsRef.current;
          const rect = inner.getBoundingClientRect();
          return collectDomAnchors(owned, inner.scrollTop, rect.top, zoom);
        }
        return collectDomAnchors(pairsRef.current, view.scrollY, 0, zoom);
      },
      scrollTo(top) {
        const inner = getIndex().scrollers[0] ?? null;
        if (inner) {
          inner.scrollTo({ top, behavior: "instant" as ScrollBehavior });
          lastByScroller.set(inner, inner.scrollTop);
          return;
        }
        const view = page.defaultView;
        if (view) {
          // Use `instant` so target-site CSS `html { scroll-behavior: smooth }` never
          // turns programmatic sync jumps into multi-frame animations that echo back.
          view.scrollTo({ top, behavior: "instant" as ScrollBehavior });
          lastWindowY = view.scrollY;
        }
      },
      regions() {
        const index = getIndex();
        if (index.scrollers.length <= 1) return [];
        const active: ScrollRegion[] = [];
        for (const el of index.scrollers) {
          const owned = index.owned.get(el);
          if (owned && owned.size > 0) active.push(makeRegion(el, owned));
        }
        return active.length > 1 ? active : [];
      },
      activeRegion() {
        const index = getIndex();
        if (index.scrollers.length <= 1) return null;
        const chosen = activeEl && index.scrollers.includes(activeEl) ? activeEl : index.scrollers[0]!;
        const owned = index.owned.get(chosen);
        return owned && owned.size > 0 ? makeRegion(chosen, owned) : null;
      },
      subscribe(onScrollCb, onUserInput) {
        const view = page.defaultView;
        if (!view) return () => undefined;
        lastWindowY = view.scrollY;
        for (const s of getIndex().scrollers) {
          lastByScroller.set(s, s.scrollTop);
        }
        let sawNativeScroll = false;
        const onWindowScroll = () => {
          if (getIndex().scrollers.length > 0) return;
          sawNativeScroll = true;
          lastWindowY = view.scrollY;
          onScrollCb();
        };
        // Scroll events do not bubble, but they do capture on `document`, which
        // lets us observe EVERY inner scroll container (e.g. Gemini Chat + Deep
        // Research report panel side-by-side) without re-subscribing.
        const onCaptureScroll = (event: Event) => {
          const target = event.target as HTMLElement | null;
          if (!target || target.nodeType !== 1) return;
          const scrollers = getIndex().scrollers;
          if (!scrollers.includes(target)) return;
          sawNativeScroll = true;
          activeEl = target;
          lastByScroller.set(target, target.scrollTop);
          onScrollCb();
        };
        const onPointerOrWheel = (event: Event) => {
          const target = event.target as Element | null;
          const owner = closestFrameScroller(page, target);
          if (owner) activeEl = owner;
          onUserInput();
        };
        try {
          view.addEventListener("resize", invalidateIndex, { passive: true });
          view.addEventListener("scroll", onWindowScroll, { passive: true });
          page.addEventListener("scroll", onCaptureScroll, { passive: true, capture: true });
          page.addEventListener("wheel", onPointerOrWheel, { passive: true, capture: true });
          page.addEventListener("pointerdown", onPointerOrWheel, { passive: true, capture: true });
          page.addEventListener("touchstart", onPointerOrWheel, { passive: true, capture: true });
          page.addEventListener("keydown", onUserInput, { passive: true });
        } catch {
          // Scriptless iframe listeners may be suppressed in WebKit; poll below covers it.
        }
        // WebKit/Safari does not fire listeners inside scriptless sandboxed iframes, so
        // also poll every active scroller gently when native scroll events have not fired.
        const pollTimer = window.setInterval(() => {
          if (sawNativeScroll) return;
          const scrollers = getIndex().scrollers;
          if (scrollers.length > 0) {
            for (const s of scrollers) {
              const prev = lastByScroller.get(s) ?? s.scrollTop;
              if (Math.abs(s.scrollTop - prev) >= 1) {
                lastByScroller.set(s, s.scrollTop);
                activeEl = s;
                onScrollCb();
                return;
              }
              lastByScroller.set(s, s.scrollTop);
            }
            return;
          }
          if (Math.abs(view.scrollY - lastWindowY) >= 1) {
            lastWindowY = view.scrollY;
            onScrollCb();
          }
        }, 60);
        return () => {
          window.clearInterval(pollTimer);
          try {
            view.removeEventListener("resize", invalidateIndex);
            view.removeEventListener("scroll", onWindowScroll);
            page.removeEventListener("scroll", onCaptureScroll, { capture: true });
            page.removeEventListener("wheel", onPointerOrWheel, { capture: true });
            page.removeEventListener("pointerdown", onPointerOrWheel, { capture: true });
            page.removeEventListener("touchstart", onPointerOrWheel, { capture: true });
            page.removeEventListener("keydown", onUserInput);
          } catch {
            // Frame may already be detached.
          }
        };
      },
    };
    onScrollPeer(peer);
    return () => onScrollPeer(null);
  }, [page, onScrollPeer]);
  // Forward Cmd/Ctrl+F and Cmd/Ctrl+G from the framed HTML document independently of
  // synchronized scrolling so Find works even when sync scroll is toggled off.
  useEffect(() => {
    if (!page) return;
    const onFrameFindKey = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === "f") {
        event.preventDefault();
        dispatchFindEvent("open");
      } else if (key === "g") {
        event.preventDefault();
        dispatchFindEvent(event.shiftKey ? "prev" : "next");
      }
    };
    try {
      page.addEventListener("keydown", onFrameFindKey, true);
    } catch {
      return;
    }
    return () => {
      try {
        page.removeEventListener("keydown", onFrameFindKey, true);
      } catch {
        // Frame may already be detached.
      }
    };
  }, [page]);
  const reverse = useMemo(() => {
    const grouped = new Map<Element, string[]>();
    for (const [id, element] of pairs) {
      const list = grouped.get(element);
      if (list) list.push(id);
      else grouped.set(element, [id]);
    }
    return grouped;
  }, [pairs]);
  // Pointer over the page: the innermost paired block under it. Read from the page's own
  // :hover while the pointer is over the frame: WebKit (Safari) runs no listener in a page
  // that may run no script, not even one the workbench adds, so events cannot carry it.
  const reverseRef = useRef(reverse);
  reverseRef.current = reverse;
  const onHoverRef = useRef(onHover);
  onHoverRef.current = onHover;
  const onActivateRef = useRef(onActivate);
  onActivateRef.current = onActivate;
  useEffect(() => {
    if (!page) return;
    const onClick = (event: MouseEvent) => {
      // A summary folds its section: that click is not a request to show the block's counterpart.
      if ((event.target as Element | null)?.closest?.("a, summary")) return;
      if (page.defaultView?.getSelection()?.toString()) return;
      let node = event.target as Element | null;
      while (node) {
        const ids = reverseRef.current.get(node);
        if (ids && ids.length > 0) {
          onActivateRef.current(ids[0]!, ids);
          return;
        }
        node = node.parentElement;
      }
    };
    try {
      page.addEventListener("click", onClick);
      return () => page.removeEventListener("click", onClick);
    } catch {
      return undefined;
    }
  }, [page]);
  const watch = useRef<{ timer: number; id: string | null } | null>(null);
  const stopWatching = useCallback(() => {
    if (!watch.current) return;
    clearInterval(watch.current.timer);
    const had = watch.current.id;
    watch.current = null;
    if (had) onHoverRef.current(null);
  }, []);
  const startWatching = useCallback(() => {
    if (!page || watch.current) return;
    const state = { timer: 0, id: null as string | null };
    const read = () => {
      const hovered = page.querySelectorAll(HOVERED);
      let ids: string[] | null = null;
      for (let index = hovered.length - 1; index >= 0 && ids === null; index--) {
        ids = reverseRef.current.get(hovered[index] as Element) ?? null;
      }
      const nextId = ids?.[0] ?? null;
      if (nextId === state.id) return;
      state.id = nextId;
      onHoverRef.current(nextId, ids ?? undefined);
    };
    state.timer = window.setInterval(read, HOVER_POLL_MS);
    watch.current = state;
    read();
  }, [page]);
  useEffect(() => {
    // The page arrived under a pointer that is already over the frame.
    if (page && frame.current?.matches(":hover")) startWatching();
    return stopWatching;
  }, [page, startWatching, stopWatching]);
  // The outline: an attribute on the paired block and the workbench's style for it.
  // Only an explicit click (`hover.focus`) scrolls the opposite frame so casual
  // pointer movement never yanks either pane away from the reader's position.
  useEffect(() => {
    const element = hover ? pairs.get(hover.id) : undefined;
    if (!page || !element) return;
    element.setAttribute(LINKED, "");
    if (hover?.source !== "original" && hover?.focus) {
      // Unfold what hides the paired element, so an explicit click always shows it.
      reveal(element);
      const zoom = frameZoom(page);
      const inner = closestFrameScroller(page, element) ?? findFrameScroller(page, pairsRef.current);
      const box = element.getBoundingClientRect();
      if (inner && inner.contains(element)) {
        const ir = inner.getBoundingClientRect();
        if (box.top < ir.top || box.bottom > ir.bottom) {
          inner.scrollTo({
            top: inner.scrollTop + (box.top - ir.top) / zoom - Math.max(16, (inner.clientHeight - box.height / zoom) / 2),
            behavior: scrollBehavior(),
          });
        }
      } else {
        const view = page.defaultView;
        if (view && (box.top < 0 || box.bottom > view.innerHeight)) {
          view.scrollTo({ top: view.scrollY + box.top / zoom - Math.max(16, (view.innerHeight - box.height / zoom) / 2), behavior: scrollBehavior() });
        }
      }
    }
    return () => element.removeAttribute(LINKED);
  }, [hover, pairs, page]);
  // The page is read as soon as it is parsed, not at its load event: a page that runs no script
  // loads every picture at once (lazy loading needs script), and on a slow or filtered network the
  // load event comes late or never, which left the page unlinked.
  const attach = useCallback((): boolean => {
    let doc: Document | null = null;
    try {
      doc = frame.current?.contentDocument ?? null;
    } catch {
      // A backend still on the opaque frame (v1.12) gives no document: the page shows, unlinked.
      return true;
    }
    if (!doc || doc.URL === "about:blank" || doc.readyState === "loading" || !doc.head || !doc.body) return false;
    if (!doc.getElementById(STYLE_ID)) {
      const style = doc.createElement("style");
      style.id = STYLE_ID;
      style.textContent = FRAME_STYLE;
      doc.head.append(style);
    }
    const compacted = compactVirtualizedLists(doc);
    const splitParas = splitPreWrapParagraphs(doc);
    fitFrameWidth(doc);
    if (compacted || splitParas) setLayoutTick((n) => n + 1);
    setPage((current) => (current === doc ? current : doc));
    if (doc.readyState === "complete") {
      clearTimeout(loadedTimer.current);
      setLoaded(true);
    } else if (!loadedTimer.current) {
      // Wait briefly for stylesheets/fonts (e.g. WebKit first paint) without stalling on blocked images.
      loadedTimer.current = window.setTimeout(() => setLoaded(true), 1500);
    }
    return true;
  }, []);
  useEffect(() => {
    if (src === null) return;
    let timer = 0;
    const started = Date.now();
    const poll = () => {
      if (attach() || Date.now() - started > ATTACH_MS) return;
      timer = window.setTimeout(poll, 50);
    };
    poll();
    return () => clearTimeout(timer);
  }, [src, attach]);
  const onLoad = () => {
    clearTimeout(loadedTimer.current);
    setLoaded(true);
    if (!attach()) setPage(null);
  };
  if (error) return <p class="pane-note line-error">{describe(error).text}</p>;
  const pending = src === null || !loaded;
  return (
    <div class="orig-frame-wrap">
      {pending && (
        <div class="orig-frame-loading" role="status" aria-live="polite">
          <span class="spinner" aria-hidden="true" />
          <span>{t.loading}</span>
        </div>
      )}
      {src !== null && (
        <iframe
          ref={frame}
          class="orig-frame"
          src={src}
          title={t.originalPageTitle}
          sandbox="allow-same-origin allow-popups allow-popups-to-escape-sandbox"
          referrerpolicy="no-referrer"
          onLoad={onLoad}
          onMouseEnter={startWatching}
          onMouseLeave={stopWatching}
        />
      )}
    </div>
  );
}

/** The hovered elements of a framed page. A page kept without a doctype is in quirks mode, where a
 * bare `:hover` matches only links (the spec's :hover quirk); a compound with another pseudo-class
 * is exempt. */
const HOVERED = ":not(markitai-none):hover";
/** How often the hovered block of a framed page is read while the pointer is over it. */
const HOVER_POLL_MS = 60;
/** How long a framed page is waited for before it is left unlinked until its load event. */
const ATTACH_MS = 60_000;

/** The outline the workbench draws in a framed page (the Markdown side's mark colour). */
const LINKED = "data-markitai-linked";
const STYLE_ID = "markitai-compare-style";
const FRAME_STYLE = `[${LINKED}]{outline:2px solid #7c3aed!important;outline-offset:-2px!important;border-radius:3px;background-color:rgb(124 58 237 / 0.08)!important;transition:outline-color 120ms ease}@media (prefers-reduced-motion:reduce){[${LINKED}]{transition:none}}`;

function OriginalBody({
  t,
  item,
  descriptor,
  targets,
  hover,
  describe,
  onHover,
  onActivate,
  onPaired,
  onScrollPeer,
  onOpenSourcePage,
}: {
  t: Dict;
  item: SessionItem;
  descriptor: OriginalDescriptor;
  targets: { element: HTMLElement; target: Target }[];
  hover: Linked | null;
  describe: (error: unknown) => { text: string; detail: string };
  onHover: (id: string | null) => void;
  onActivate: (id: string) => void;
  onPaired: (ids: ReadonlySet<string>) => void;
  onScrollPeer: (peer: ScrollPeer | null) => void;
  onOpenSourcePage?: (url: string, event?: MouseEvent) => void;
}) {
  switch (descriptor.kind) {
    case "image":
    case "screenshots":
      return <Pages t={t} item={item} descriptor={descriptor} targets={targets} hover={hover} onHover={onHover} onActivate={onActivate} onPaired={onPaired} onScrollPeer={onScrollPeer} />;
    case "html":
      return <HtmlOriginal t={t} descriptor={descriptor} targets={targets} hover={hover} describe={describe} onHover={onHover} onActivate={onActivate} onPaired={onPaired} onScrollPeer={onScrollPeer} />;
    case "text":
      return <TextOriginal t={t} descriptor={descriptor} targets={targets} hover={hover} describe={describe} onHover={onHover} onActivate={onActivate} onPaired={onPaired} onScrollPeer={onScrollPeer} />;
    default: {
      const url = item.kind === "url" && /^https?:\/\//i.test(item.name) ? item.name : null;
      return (
        <div class="orig-none">
          <Icon name="FileText" size={28} />
          <p>{t.originalUnavailable(descriptor.reason ?? "", readable(item.name))}</p>
          {url && (
            <a class="btn btn-sm" href={url} target="_blank" rel="noopener noreferrer" onClick={(event) => onOpenSourcePage?.(url, event)}>
              <Icon name="ArrowSquareOut" size={14} />
              {t.openPage}
              <span class="sr-only"> {t.opensNewTab}</span>
            </a>
          )}
        </div>
      );
    }
  }
}

/** Page images (an image, a web page's screenshots), loaded as they come into view, with the located outlines on top. */
function Pages({
  t,
  item,
  descriptor,
  targets,
  hover,
  onHover,
  onActivate,
  onPaired,
  onScrollPeer,
}: {
  t: Dict;
  item: SessionItem;
  descriptor: OriginalDescriptor;
  targets: { element: HTMLElement; target: Target }[];
  hover: Linked | null;
  onHover: (id: string | null) => void;
  onActivate: (id: string) => void;
  onPaired: (ids: ReadonlySet<string>) => void;
  onScrollPeer: (peer: ScrollPeer | null) => void;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const [urls, setUrls] = useState<Record<number, string>>({});
  const [broken, setBroken] = useState<Record<number, boolean>>({});
  const [current, setCurrent] = useState(1);
  const [located, setLocated] = useState<Map<string, Located>>(new Map());
  const pages = descriptor.pages;
  const owned = useRef<string[]>([]);

  // Page images: requested when a page nears the viewport, at the pane's pixel width.
  useEffect(() => {
    const root = scroller.current;
    if (!root) return;
    let stale = false;
    const requested = new Set<number>();
    const width = () => {
      const css = root.clientWidth - 24;
      return Math.min(2400, Math.max(400, Math.ceil((css * (window.devicePixelRatio || 1)) / 200) * 200));
    };
    // The server draws a few pages at a time and answers the rest 429 render_busy:
    // those are asked again, a little later each time, four times at most.
    const load = (page: number, attempt = 0) => {
      if (attempt === 0 && requested.has(page)) return;
      requested.add(page);
      fetchBlob(originalPagePath(item.jobId, item.itemId, page, width())).then(
        ({ blob }) => {
          if (stale) return;
          const url = URL.createObjectURL(blob);
          owned.current.push(url);
          setUrls((previous) => ({ ...previous, [page]: url }));
        },
        (error: unknown) => {
          if (stale) return;
          if (error instanceof ApiError && error.status === 429 && attempt < RENDER_RETRIES) {
            setTimeout(() => !stale && load(page, attempt + 1), 400 * (attempt + 1));
            return;
          }
          setBroken((previous) => ({ ...previous, [page]: true }));
        },
      );
    };
    const observer = new IntersectionObserver(
      (entries) => {
        let best: { page: number; ratio: number } | null = null;
        for (const entry of entries) {
          const page = Number((entry.target as HTMLElement).dataset.page);
          if (entry.isIntersecting) load(page);
          if (entry.intersectionRatio > (best?.ratio ?? 0)) best = { page, ratio: entry.intersectionRatio };
        }
        if (best) setCurrent(best.page);
      },
      { root, rootMargin: "600px 0px", threshold: [0, 0.25, 0.5, 0.75] },
    );
    for (const node of root.querySelectorAll<HTMLElement>(".opage")) observer.observe(node);
    return () => {
      stale = true;
      observer.disconnect();
      for (const url of owned.current.splice(0)) URL.revokeObjectURL(url);
      setUrls({});
    };
  }, [item.key, descriptor]);

  usePaired(onPaired, located.keys(), located);

  // A web page's screenshots: the boxes its blocks had when they were taken (v1.14), paired like the page's own.
  useEffect(() => {
    const path = descriptor.blocks;
    if (!path || !targets.length) {
      setLocated(new Map());
      return;
    }
    let stale = false;
    fetchShotBlocks(path).then(
      (shot) => {
        if (stale || !Array.isArray(shot?.blocks)) return;
        const found = pairBlocks(
          targets.map((entry) => entry.target),
          shotBlocks(shot.blocks),
        );
        const spots = new Map<string, Located>();
        for (const [id, index] of found) {
          const box = shot.blocks[index]?.bbox;
          const spot = box ? onShots(box, shot.width, pages) : null;
          if (spot && spot.box[2] > spot.box[0] && spot.box[3] > spot.box[1]) spots.set(id, spot);
        }
        setLocated(spots);
      },
      // Without the boxes the screenshots show unlinked.
      () => !stale && setLocated(new Map()),
    );
    return () => {
      stale = true;
    };
  }, [item.key, descriptor, targets]);

  // Only an explicit click/tap (`hover.focus`) scrolls the screenshot pane into view.
  useEffect(() => {
    if (!hover || hover.source === "original" || !hover.focus) return;
    const spot = located.get(hover.id);
    const root = scroller.current;
    if (!spot || !root) return;
    const node = root.querySelector<HTMLElement>(`.opage[data-page="${spot.page}"]`);
    if (!node) return;
    const size = pages[spot.page - 1];
    const top = node.offsetTop + (size ? (spot.box[1] / size.height) * node.clientHeight : 0);
    if (top < root.scrollTop + 40 || top > root.scrollTop + root.clientHeight - 80) root.scrollTo({ top: Math.max(0, top - root.clientHeight / 3), behavior: scrollBehavior() });
  }, [hover, located]);

  const locatedRef = useRef(located);
  locatedRef.current = located;
  const pagesRef = useRef(pages);
  pagesRef.current = pages;
  useEffect(() => {
    const peer: ScrollPeer = {
      metrics() {
        const root = scroller.current;
        if (!root) return null;
        return { top: root.scrollTop, max: Math.max(0, root.scrollHeight - root.clientHeight), height: root.clientHeight };
      },
      anchors() {
        const root = scroller.current;
        if (!root) return [];
        const result: ScrollAnchor[] = [];
        for (const [id, spot] of locatedRef.current) {
          const node = root.querySelector<HTMLElement>(`.opage[data-page="${spot.page}"]`);
          const size = pagesRef.current[spot.page - 1];
          if (!node || !size || size.height <= 0) continue;
          result.push({ id, top: node.offsetTop + (spot.box[1] / size.height) * node.clientHeight });
        }
        return result;
      },
      scrollTo(top) {
        if (scroller.current) scroller.current.scrollTop = top;
      },
      subscribe(onScrollCb, onUserInput) {
        const root = scroller.current;
        if (!root) return () => undefined;
        root.addEventListener("scroll", onScrollCb, { passive: true });
        root.addEventListener("wheel", onUserInput, { passive: true });
        root.addEventListener("pointerdown", onUserInput, { passive: true });
        root.addEventListener("touchstart", onUserInput, { passive: true });
        root.addEventListener("keydown", onUserInput, { passive: true });
        return () => {
          root.removeEventListener("scroll", onScrollCb);
          root.removeEventListener("wheel", onUserInput);
          root.removeEventListener("pointerdown", onUserInput);
          root.removeEventListener("touchstart", onUserInput);
          root.removeEventListener("keydown", onUserInput);
        };
      },
    };
    onScrollPeer(peer);
    return () => onScrollPeer(null);
  }, [onScrollPeer]);

  return (
    <div class="orig-pages-wrap">
      {descriptor.page_count > 1 && (
        <p class="orig-position" aria-live="polite">
          {t.pageOf(current, descriptor.page_count)}
        </p>
      )}
      <div ref={scroller} class="orig-scroll" tabIndex={0} aria-label={t.original}>
        {pages.map((size, index) => {
          const page = index + 1;
          return (
            <div key={page} class="opage" data-page={page} style={{ aspectRatio: `${size.width} / ${size.height}` }}>
              {urls[page] ? (
                <img src={urls[page]} alt={t.pageImage(page)} draggable={false} />
              ) : broken[page] ? (
                <span class="page-note">{t.pageUnavailable}</span>
              ) : (
                <span class="page-note">{t.loading}</span>
              )}
              <PageMarks t={t} page={page} size={size} targets={targets} located={located} hover={hover} onHover={onHover} onActivate={onActivate} />
            </div>
          );
        })}
        {descriptor.page_count > pages.length && <p class="pane-note">{t.morePages(descriptor.page_count - pages.length)}</p>}
      </div>
    </div>
  );
}

const HTML_FORBID = ["style", "script", "iframe", "frame", "frameset", "object", "embed", "form", "input", "button", "textarea", "select", "video", "audio", "source", "picture", "link", "meta", "base", "svg", "math", "noscript", "template", "canvas", "dialog"];
const HTML_FORBID_ATTR = ["style", "class", "id", "name", "srcset", "poster", "ping", "target", "action", "formaction", "background", "width", "height"];

/** The kept page, sanitized: no scripts, styles, frames, forms or remote requests. */
function HtmlOriginal({
  t,
  descriptor,
  targets,
  hover,
  describe,
  onHover,
  onActivate,
  onPaired,
  onScrollPeer,
}: {
  t: Dict;
  descriptor: OriginalDescriptor;
  targets: { element: HTMLElement; target: Target }[];
  hover: Linked | null;
  describe: (error: unknown) => { text: string; detail: string };
  onHover: (id: string | null) => void;
  onActivate: (id: string) => void;
  onPaired: (ids: ReadonlySet<string>) => void;
  onScrollPeer: (peer: ScrollPeer | null) => void;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<"loading" | "ready" | { error: unknown }>("loading");
  const [pairs, setPairs] = useState<Map<string, HTMLElement>>(new Map());
  useEffect(() => {
    const node = root.current;
    if (!node || !descriptor.download) return;
    let stale = false;
    setState("loading");
    Promise.all([fetchText(descriptor.download, ORIGINAL_TEXT_BYTES).catch((error: unknown) => (error instanceof RangeError ? null : Promise.reject(error))), loadLibraries()]).then(
      ([html, { purify }]) => {
        if (stale) return;
        if (html === null) {
          setState({ error: new RangeError("too-large") });
          return;
        }
        const fragment = purify.sanitize(html, { RETURN_DOM_FRAGMENT: true, WHOLE_DOCUMENT: false, FORBID_TAGS: HTML_FORBID, FORBID_ATTR: HTML_FORBID_ATTR, ALLOW_DATA_ATTR: false, ALLOW_ARIA_ATTR: false });
        // Nothing in the copy may load or navigate: images become their alt text, links plain text.
        for (const image of [...fragment.querySelectorAll("img")]) {
          const span = document.createElement("span");
          span.className = "img-blocked";
          span.textContent = t.imagePlaceholder(image.getAttribute("alt") || t.imageUnavailable);
          image.replaceWith(span);
        }
        for (const link of [...fragment.querySelectorAll("a")]) {
          const span = document.createElement("span");
          span.className = "orig-link";
          span.append(...link.childNodes);
          link.replaceWith(span);
        }
        for (const element of fragment.querySelectorAll("[src], [href]")) {
          element.removeAttribute("src");
          element.removeAttribute("href");
        }
        node.replaceChildren(fragment);
        setState("ready");
      },
      (error: unknown) => !stale && setState({ error }),
    );
    return () => {
      stale = true;
    };
  }, [descriptor]);
  useEffect(() => {
    if (state !== "ready" || !root.current) return;
    setPairs(pairElements(targets, root.current));
  }, [state, targets]);
  useEffect(() => {
    for (const [id, element] of pairs) element.classList.toggle("is-linked", hover?.id === id);
    const element = hover && hover.source !== "original" && hover.focus ? pairs.get(hover.id) : undefined;
    const pane = root.current?.parentElement;
    if (element && pane) {
      for (const details of sectionsAround(element)) details.open = true;
      const box = element.getBoundingClientRect();
      const frame = pane.getBoundingClientRect();
      if (box.top < frame.top || box.bottom > frame.bottom) element.scrollIntoView({ block: "center", behavior: scrollBehavior() });
    }
  }, [hover, pairs]);
  usePaired(onPaired, pairs.keys(), pairs);
  const pairsRef = useRef(pairs);
  pairsRef.current = pairs;
  useEffect(() => {
    const peer: ScrollPeer = {
      metrics() {
        const node = scroller.current;
        if (!node) return null;
        return { top: node.scrollTop, max: Math.max(0, node.scrollHeight - node.clientHeight), height: node.clientHeight };
      },
      anchors() {
        const node = scroller.current;
        if (!node) return [];
        return collectDomAnchors(pairsRef.current, node.scrollTop, node.getBoundingClientRect().top);
      },
      scrollTo(top) {
        scroller.current?.scrollTo({ top, behavior: "instant" as ScrollBehavior });
      },
      subscribe(onScrollCb, onUserInput) {
        const node = scroller.current;
        if (!node) return () => undefined;
        node.addEventListener("scroll", onScrollCb, { passive: true });
        node.addEventListener("wheel", onUserInput, { passive: true });
        node.addEventListener("pointerdown", onUserInput, { passive: true });
        node.addEventListener("touchstart", onUserInput, { passive: true });
        node.addEventListener("keydown", onUserInput, { passive: true });
        return () => {
          node.removeEventListener("scroll", onScrollCb);
          node.removeEventListener("wheel", onUserInput);
          node.removeEventListener("pointerdown", onUserInput);
          node.removeEventListener("touchstart", onUserInput);
          node.removeEventListener("keydown", onUserInput);
        };
      },
    };
    onScrollPeer(peer);
    return () => onScrollPeer(null);
  }, [onScrollPeer]);
  const reverse = useMemo(() => new Map([...pairs].map(([id, element]) => [element, id])), [pairs]);
  return (
    <div
      ref={scroller}
      class="orig-scroll is-html"
      tabIndex={0}
      aria-label={t.original}
      onMouseOver={(event) => {
        const element = (event.target as Element | null)?.closest?.("h1, h2, h3, h4, h5, h6, table");
        onHover(element ? (reverse.get(element as HTMLElement) ?? null) : null);
      }}
      onClick={(event) => {
        if (window.getSelection()?.toString()) return;
        const element = (event.target as Element | null)?.closest?.("h1, h2, h3, h4, h5, h6, table");
        const id = element ? (reverse.get(element as HTMLElement) ?? null) : null;
        if (id) onActivate(id);
      }}
    >
      {state === "loading" && <p class="pane-note">{t.loading}</p>}
      {typeof state === "object" && <p class="pane-note line-error">{state.error instanceof RangeError ? t.originalTooLarge : describe(state.error).text}</p>}
      <div ref={root} class="doc-body orig-html" />
    </div>
  );
}

/** A plain-text original, line by line; Markdown headings are matched by their text. */
function TextOriginal({
  t,
  descriptor,
  targets,
  hover,
  describe,
  onHover,
  onActivate,
  onPaired,
  onScrollPeer,
}: {
  t: Dict;
  descriptor: OriginalDescriptor;
  targets: { element: HTMLElement; target: Target }[];
  hover: Linked | null;
  describe: (error: unknown) => { text: string; detail: string };
  onHover: (id: string | null) => void;
  onActivate: (id: string) => void;
  onPaired: (ids: ReadonlySet<string>) => void;
  onScrollPeer: (peer: ScrollPeer | null) => void;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    if (!descriptor.download) return;
    let stale = false;
    setText(null);
    fetchText(descriptor.download, ORIGINAL_TEXT_BYTES).then(
      (value) => !stale && setText(value),
      (reason: unknown) => !stale && setError(reason),
    );
    return () => {
      stale = true;
    };
  }, [descriptor]);
  const lines = useMemo(() => (text === null ? [] : text.split("\n").slice(0, 20_000)), [text]);
  const lineOf = useMemo(() => {
    const map = new Map<string, number>();
    let from = 0;
    for (const { target } of targets) {
      if (target.kind !== "heading") continue;
      const wanted = norm(target.text.join(" "));
      for (let index = from; index < lines.length; index++) {
        if (norm((lines[index] ?? "").replace(/^\s{0,3}#{1,6}\s+/, "")) === wanted && wanted) {
          map.set(target.id, index);
          from = index + 1;
          break;
        }
      }
    }
    return map;
  }, [lines, targets]);
  usePaired(onPaired, lineOf.keys(), lineOf);
  const lineOfRef = useRef(lineOf);
  lineOfRef.current = lineOf;
  useEffect(() => {
    if (text === null) {
      onScrollPeer(null);
      return;
    }
    const peer: ScrollPeer = {
      metrics() {
        const node = scroller.current;
        if (!node) return null;
        return { top: node.scrollTop, max: Math.max(0, node.scrollHeight - node.clientHeight), height: node.clientHeight };
      },
      anchors() {
        const node = scroller.current;
        if (!node) return [];
        const base = node.scrollTop - node.getBoundingClientRect().top;
        const result: ScrollAnchor[] = [];
        for (const [id, line] of lineOfRef.current) {
          const el = node.querySelector<HTMLElement>(`[data-line="${line}"]`);
          if (!el) continue;
          result.push({ id, top: el.getBoundingClientRect().top + base });
        }
        return result;
      },
      scrollTo(top) {
        if (scroller.current) scroller.current.scrollTop = top;
      },
      subscribe(onScrollCb, onUserInput) {
        const node = scroller.current;
        if (!node) return () => undefined;
        node.addEventListener("scroll", onScrollCb, { passive: true });
        node.addEventListener("wheel", onUserInput, { passive: true });
        node.addEventListener("pointerdown", onUserInput, { passive: true });
        node.addEventListener("touchstart", onUserInput, { passive: true });
        node.addEventListener("keydown", onUserInput, { passive: true });
        return () => {
          node.removeEventListener("scroll", onScrollCb);
          node.removeEventListener("wheel", onUserInput);
          node.removeEventListener("pointerdown", onUserInput);
          node.removeEventListener("touchstart", onUserInput);
          node.removeEventListener("keydown", onUserInput);
        };
      },
    };
    onScrollPeer(peer);
    return () => onScrollPeer(null);
  }, [text, onScrollPeer]);
  const byLine = useMemo(() => new Map([...lineOf].map(([id, line]) => [line, id])), [lineOf]);
  const hot = hover ? lineOf.get(hover.id) : undefined;
  useEffect(() => {
    if (hot === undefined || hover?.source === "original" || !hover?.focus) return;
    document.querySelector(`.orig-text [data-line="${hot}"]`)?.scrollIntoView({ block: "center", behavior: scrollBehavior() });
  }, [hot, hover]);
  if (error) return <p class="pane-note line-error">{error instanceof RangeError ? t.originalTooLarge : describe(error).text}</p>;
  if (text === null) return <p class="pane-note">{t.loading}</p>;
  return (
    <div ref={scroller} class="orig-scroll" tabIndex={0} aria-label={t.original}>
      <pre class="orig-text">
        {lines.map((line, index) => {
          const id = byLine.get(index);
          return (
            <span
              key={index}
              data-line={index}
              class={hot === index ? "is-linked" : undefined}
              onMouseEnter={id ? () => onHover(id) : undefined}
              onMouseLeave={id ? () => onHover(null) : undefined}
              onClick={
                id
                  ? () => {
                      if (!window.getSelection()?.toString()) onActivate(id);
                    }
                  : undefined
              }
            >
              {line}
              {"\n"}
            </span>
          );
        })}
      </pre>
    </div>
  );
}
