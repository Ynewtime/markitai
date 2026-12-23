// In-document text search and highlighting for Preview and Compare panes.
//
// Architecture:
// - Builds block-scoped logical text streams across inline formatting nodes so
//   phrases spanning `<strong>`, `<a>`, syntax-highlighted spans, or diff marks
//   match cleanly without crossing block boundaries.
// - Maintains exact per-code-unit UTF-16 offset maps during Unicode case folding
//   (handling expanding letters such as `İ` -> `i\u0307`, Greek final sigma
//   `ς` -> `σ`, and astral surrogate pairs).
// - Uses CSS Custom Highlight API when available (zero DOM mutation everywhere).
// - When CSS Highlight API is unavailable, imperative containers (Rendered) use
//   reversible `<mark class="find-hit">` spans, while Preact-owned containers
//   (Source / Diff) render `<mark class="find-hit" data-find-idx="N">`
//   declaratively so Preact text-node identities are never detached.

export const MAX_FIND_MATCHES = 2000;
export const FIND_EVENT = "markitai:find";
export type FindAction = "open" | "next" | "prev";

export interface TextSegmentSlice {
  node: Text;
  start: number;
  end: number;
}

export interface TextMatch {
  startNode: Text;
  startOffset: number;
  endNode: Text;
  endOffset: number;
  segments: TextSegmentSlice[];
}

export interface FindResult {
  matches: TextMatch[];
  truncated: boolean;
}

export interface StringMatch {
  start: number;
  end: number;
}

interface HighlightRegistryLike {
  set(name: string, highlight: unknown): void;
  delete(name: string): boolean;
}

interface HighlightCtorLike {
  new (...ranges: AbstractRange[]): unknown;
}

const SKIP_SELECTOR =
  "script, style, noscript, template, [hidden], .katex-mathml, .find-bar, .table-cap, .print-head, .print-foot, .sr-only";

const BLOCK_BOUNDARY_SELECTOR =
  "p, li, td, th, h1, h2, h3, h4, h5, h6, pre, blockquote, dt, dd, figcaption, summary, div, section, article, tr, .diff-line, .dsplit-cell, .source-block";

export function dispatchFindEvent(action: FindAction): boolean {
  if (typeof window === "undefined") return false;
  const ev = new CustomEvent(FIND_EVENT, { detail: { action }, cancelable: true });
  window.dispatchEvent(ev);
  return ev.defaultPrevented;
}

function cssHighlights(): { registry: HighlightRegistryLike; Ctor: HighlightCtorLike } | null {
  const cssObj = (globalThis as { CSS?: { highlights?: HighlightRegistryLike } }).CSS;
  const Ctor = (globalThis as { Highlight?: HighlightCtorLike }).Highlight;
  if (cssObj?.highlights && typeof Ctor === "function" && typeof Range === "function") {
    return { registry: cssObj.highlights, Ctor };
  }
  return null;
}

export function supportsCssHighlights(): boolean {
  return cssHighlights() !== null;
}

function foldChar(piece: string, caseSensitive: boolean): string {
  if (caseSensitive) return piece;
  const lower = piece.toLowerCase();
  // Normalize Greek final sigma (`ς`) to medial sigma (`σ`) for consistent case-insensitive matching.
  return lower === "\u03c2" ? "\u03c3" : lower;
}

/** Fold `raw` with an exact mapping from every UTF-16 code unit in the folded
 * string back to its `[origStart, origEnd)` UTF-16 span in `raw`. */
function foldWithMap(
  raw: string,
  caseSensitive: boolean,
): { folded: string; origStart: number[]; origEnd: number[] } {
  if (caseSensitive) {
    return { folded: raw, origStart: [], origEnd: [] };
  }
  let folded = "";
  const origStart: number[] = [];
  const origEnd: number[] = [];
  for (let i = 0; i < raw.length; ) {
    const cp = raw.codePointAt(i) ?? 0;
    const step = cp > 0xffff ? 2 : 1;
    const piece = raw.slice(i, i + step);
    const f = foldChar(piece, false);
    for (let k = 0; k < f.length; k += 1) {
      origStart.push(i);
      origEnd.push(i + step);
    }
    folded += f;
    i += step;
  }
  return { folded, origStart, origEnd };
}

/** Match `query` against a plain string `raw`, returning exact UTF-16 offsets in `raw`. */
export function findStringMatches(
  raw: string,
  query: string,
  caseSensitive: boolean,
  limit = MAX_FIND_MATCHES,
): { matches: StringMatch[]; truncated: boolean } {
  if (!raw || !query || limit <= 0) return { matches: [], truncated: false };
  const needle = foldWithMap(query, caseSensitive).folded;
  if (!needle) return { matches: [], truncated: false };
  const { folded: hay, origStart, origEnd } = foldWithMap(raw, caseSensitive);

  const matches: StringMatch[] = [];
  let pos = 0;
  while (pos <= hay.length - needle.length) {
    const hit = hay.indexOf(needle, pos);
    if (hit < 0) break;
    if (matches.length >= limit) {
      return { matches, truncated: true };
    }
    const start = caseSensitive ? hit : (origStart[hit] ?? hit);
    const end = caseSensitive ? hit + needle.length : (origEnd[hit + needle.length - 1] ?? start + 1);
    matches.push({ start, end: Math.min(raw.length, Math.max(start + 1, end)) });
    pos = hit + needle.length;
  }
  return { matches, truncated: false };
}

function isAriaHiddenNonKatex(parent: Element): boolean {
  let cur: Element | null = parent;
  while (cur) {
    const hidden: Element | null = cur.closest('[aria-hidden="true"]');
    if (!hidden) return false;
    // KaTeX marks visible rendered math `.katex-html` as aria-hidden="true" while hiding
    // `.katex-mathml` off-screen; treat `.katex-html` itself as visible unless an outer ancestor is hidden.
    if (!hidden.classList?.contains("katex-html")) return true;
    cur = hidden.parentElement;
  }
  return false;
}

function isHiddenTextParent(parent: Element | null): boolean {
  if (!parent) return true;
  if (parent.closest(SKIP_SELECTOR)) return true;
  if (isAriaHiddenNonKatex(parent)) return true;
  const closedDetails = parent.closest("details:not([open])");
  if (closedDetails && !parent.closest("summary")) return true;
  return false;
}

interface BlockStream {
  raw: string;
  segments: { node: Text; offset: number; length: number }[];
}

function collectBlockStreams(root: HTMLElement): BlockStream[] {
  const doc = root.ownerDocument;
  if (!doc || typeof doc.createTreeWalker !== "function") return [];

  const streams: BlockStream[] = [];
  let currentBlock: Element | null = null;
  let current: BlockStream | null = null;

  const flush = () => {
    if (current && current.raw.length > 0) streams.push(current);
    current = null;
    currentBlock = null;
  };

  // Walk both elements (to detect `<br>` / `<hr>` line breaks) and text nodes in document order.
  const walker = doc.createTreeWalker(root, 5 /* NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT */);
  let node = walker.nextNode();
  while (node) {
    if (node.nodeType === 1) {
      const tag = (node as Element).tagName?.toUpperCase();
      if (tag === "BR" || tag === "HR") flush();
    } else if (node.nodeType === 3) {
      const textNode = node as Text;
      const raw = textNode.nodeValue ?? "";
      const parent = textNode.parentElement;
      if (raw.length > 0 && parent && !isHiddenTextParent(parent)) {
        const block = parent.closest(BLOCK_BOUNDARY_SELECTOR) ?? root;
        if (block !== currentBlock || !current) {
          flush();
          currentBlock = block;
          current = { raw: "", segments: [] };
        }
        current.segments.push({ node: textNode, offset: current.raw.length, length: raw.length });
        current.raw += raw;
      }
    }
    node = walker.nextNode();
  }
  flush();
  return streams;
}

function sliceBlockSegments(
  segments: readonly { node: Text; offset: number; length: number }[],
  rawStart: number,
  rawEnd: number,
): TextSegmentSlice[] {
  const slices: TextSegmentSlice[] = [];
  // Binary search for the first segment overlapping `rawStart`.
  let lo = 0;
  let hi = segments.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const seg = segments[mid]!;
    if (seg.offset + seg.length <= rawStart) lo = mid + 1;
    else hi = mid;
  }
  for (let i = lo; i < segments.length; i += 1) {
    const seg = segments[i]!;
    if (seg.offset >= rawEnd) break;
    const segStart = Math.max(0, rawStart - seg.offset);
    const segEnd = Math.min(seg.length, rawEnd - seg.offset);
    if (segEnd > segStart) {
      slices.push({ node: seg.node, start: segStart, end: segEnd });
    }
  }
  return slices;
}

/** Collect text matches under `root` in document order, spanning inline nodes
 * within each block while preserving block boundaries, up to `limit`. */
export function findTextMatches(
  root: HTMLElement,
  query: string,
  caseSensitive: boolean,
  limit = MAX_FIND_MATCHES,
): FindResult {
  if (!query || limit <= 0) return { matches: [], truncated: false };
  const streams = collectBlockStreams(root);
  if (streams.length === 0) return { matches: [], truncated: false };

  const matches: TextMatch[] = [];
  for (const stream of streams) {
    const remaining = limit - matches.length;
    if (remaining <= 0) {
      // Check if one more match exists in this stream to accurately set `truncated`.
      if (findStringMatches(stream.raw, query, caseSensitive, 1).matches.length > 0) {
        return { matches, truncated: true };
      }
      continue;
    }
    const found = findStringMatches(stream.raw, query, caseSensitive, remaining);
    for (const hit of found.matches) {
      const slices = sliceBlockSegments(stream.segments, hit.start, hit.end);
      const first = slices[0];
      const last = slices[slices.length - 1];
      if (!first || !last) continue;
      matches.push({
        startNode: first.node,
        startOffset: first.start,
        endNode: last.node,
        endOffset: last.end,
        segments: slices,
      });
    }
    if (found.truncated) {
      return { matches, truncated: true };
    }
  }
  return { matches, truncated: false };
}

function makeRange(match: TextMatch): Range | null {
  if (!match.startNode.isConnected || !match.endNode.isConnected) return null;
  const startLen = match.startNode.nodeValue?.length ?? 0;
  const endLen = match.endNode.nodeValue?.length ?? 0;
  if (match.startOffset < 0 || match.startOffset > startLen) return null;
  if (match.endOffset < 0 || match.endOffset > endLen) return null;
  if (match.startNode === match.endNode && match.startOffset >= match.endOffset) return null;
  try {
    const range = match.startNode.ownerDocument.createRange();
    range.setStart(match.startNode, match.startOffset);
    range.setEnd(match.endNode, match.endOffset);
    return range;
  } catch {
    return null;
  }
}

function isScrollableAxis(style: CSSStyleDeclaration, axis: "x" | "y"): boolean {
  const val = axis === "y" ? style.overflowY : style.overflowX;
  return val === "auto" || val === "scroll" || val === "overlay";
}

function revealInScrollContainer(container: HTMLElement, rect: DOMRect, centerY: boolean): void {
  const frame = container.getBoundingClientRect();
  if (container.scrollHeight > container.clientHeight + 2) {
    const marginY = Math.min(56, container.clientHeight * 0.18);
    if (rect.top < frame.top + marginY || rect.bottom > frame.bottom - marginY) {
      const targetOffset = centerY ? container.clientHeight * 0.38 : container.clientHeight * 0.32;
      const desired = container.scrollTop + (rect.top - frame.top) - targetOffset;
      const maxTop = Math.max(0, container.scrollHeight - container.clientHeight);
      container.scrollTop = Math.max(0, Math.min(maxTop, desired));
    }
  }
  if (container.scrollWidth > container.clientWidth + 2) {
    const marginX = Math.min(40, container.clientWidth * 0.12);
    if (rect.left < frame.left + marginX || rect.right > frame.right - marginX) {
      const desiredX = container.scrollLeft + (rect.left - frame.left) - container.clientWidth * 0.25;
      const maxLeft = Math.max(0, container.scrollWidth - container.clientWidth);
      container.scrollLeft = Math.max(0, Math.min(maxLeft, desiredX));
    }
  }
}

/** Manages find highlights (CSS Highlight API, imperative `<mark>` fallback,
 * or declarative `<mark data-find-idx>` tracking for Preact-owned panes). */
export class FindHighlighter {
  private ranges: Range[] = [];
  private markGroups: HTMLElement[][] = [];
  private declarativeRoot: HTMLElement | null = null;
  private activeIndex = -1;
  private mode: "none" | "css" | "mark" | "declarative" = "none";
  private settleFrame = 0;

  apply(
    matches: readonly TextMatch[],
    activeIndex: number,
    options?: { allowDomFallback?: boolean; declarativeRoot?: HTMLElement | null },
  ): void {
    this.clear();
    if (matches.length === 0) return;

    const api = cssHighlights();
    if (api) {
      const ranges: Range[] = [];
      for (const match of matches) {
        const range = makeRange(match);
        if (range) ranges.push(range);
      }
      if (ranges.length === 0) return;
      this.ranges = ranges;
      this.mode = "css";
      api.registry.set("markitai-find", new api.Ctor(...ranges));
      this.setActive(activeIndex);
      return;
    }

    if (options?.allowDomFallback === false) {
      this.mode = "declarative";
      this.declarativeRoot = options.declarativeRoot ?? null;
      this.activeIndex = activeIndex;
      return;
    }

    // Imperative fallback (Rendered DOM only): wrap each match's slices cleanly.
    const byNode = new Map<Text, { start: number; end: number; idx: number }[]>();
    matches.forEach((match, idx) => {
      for (const slice of match.segments) {
        if (!slice.node.isConnected) continue;
        const list = byNode.get(slice.node);
        if (list) list.push({ start: slice.start, end: slice.end, idx });
        else byNode.set(slice.node, [{ start: slice.start, end: slice.end, idx }]);
      }
    });

    const groups: HTMLElement[][] = matches.map(() => []);
    for (const [node, items] of byNode) {
      const parent = node.parentNode;
      if (!parent) continue;
      items.sort((a, b) => a.start - b.start);
      const text = node.nodeValue ?? "";
      const doc = node.ownerDocument;
      const frag = doc.createDocumentFragment();
      let cursor = 0;
      for (const item of items) {
        if (item.start < cursor || item.end > text.length) continue;
        if (item.start > cursor) frag.appendChild(doc.createTextNode(text.slice(cursor, item.start)));
        const mark = doc.createElement("mark");
        mark.className = "find-hit";
        mark.textContent = text.slice(item.start, item.end);
        frag.appendChild(mark);
        groups[item.idx]?.push(mark);
        cursor = item.end;
      }
      if (cursor < text.length) frag.appendChild(doc.createTextNode(text.slice(cursor)));
      parent.replaceChild(frag, node);
    }
    this.markGroups = groups;
    this.mode = "mark";
    this.setActive(activeIndex);
  }

  /** Track a declarative Preact-rendered fallback container without mutating DOM. */
  setDeclarativeActive(root: HTMLElement | null, activeIndex: number): void {
    this.clear();
    this.mode = "declarative";
    this.declarativeRoot = root;
    this.activeIndex = activeIndex;
  }

  setActive(index: number): void {
    if (this.mode === "css") {
      const api = cssHighlights();
      if (!api) return;
      const range = index >= 0 && index < this.ranges.length ? this.ranges[index] : null;
      if (range) api.registry.set("markitai-find-active", new api.Ctor(range));
      else api.registry.delete("markitai-find-active");
      this.activeIndex = index;
      return;
    }
    if (this.mode === "mark") {
      for (const mark of this.markGroups[this.activeIndex] ?? []) mark.classList.remove("is-active");
      for (const mark of this.markGroups[index] ?? []) mark.classList.add("is-active");
      this.activeIndex = index;
      return;
    }
    if (this.mode === "declarative") {
      this.activeIndex = index;
    }
  }

  scrollActiveIntoView(scroller: HTMLElement | null): void {
    this.cancelSettle();
    if (!scroller || this.activeIndex < 0) return;

    const resolveTarget = (): { el: Element | null; measure: () => DOMRect | null } | null => {
      if (this.mode === "css") {
        const range = this.ranges[this.activeIndex];
        if (!range) return null;
        const el =
          range.startContainer.nodeType === 1
            ? (range.startContainer as Element)
            : range.startContainer.parentElement;
        return { el, measure: () => range.getBoundingClientRect() };
      }
      if (this.mode === "mark") {
        const mark = this.markGroups[this.activeIndex]?.[0];
        if (!mark || !mark.isConnected) return null;
        return { el: mark, measure: () => mark.getBoundingClientRect() };
      }
      if (this.mode === "declarative") {
        const root = this.declarativeRoot ?? scroller;
        const mark = root.querySelector<HTMLElement>(`mark.find-hit[data-find-idx="${this.activeIndex}"]`);
        if (!mark || !mark.isConnected) return null;
        return { el: mark, measure: () => mark.getBoundingClientRect() };
      }
      return null;
    };

    const target = resolveTarget();
    if (!target) return;

    const place = () => {
      const cur = resolveTarget();
      if (!cur) return false;
      let rect = cur.measure();
      let wokeContentVisibility = false;
      if ((!rect || (rect.height === 0 && rect.width === 0)) && cur.el && typeof cur.el.scrollIntoView === "function") {
        cur.el.scrollIntoView({ block: "center", inline: "nearest", behavior: "auto" });
        rect = cur.measure();
        wokeContentVisibility = true;
      }
      if (!rect || (rect.height === 0 && rect.width === 0)) return wokeContentVisibility;

      // First reveal inside any nested scrollable ancestor (e.g. tall `.table-scroll` or horizontal `<pre>`).
      const view = scroller.ownerDocument?.defaultView;
      if (cur.el && view && typeof view.getComputedStyle === "function") {
        let anc = cur.el.parentElement;
        while (anc && anc !== scroller) {
          const style = view.getComputedStyle(anc);
          if (
            (isScrollableAxis(style, "y") && anc.scrollHeight > anc.clientHeight + 2) ||
            (isScrollableAxis(style, "x") && anc.scrollWidth > anc.clientWidth + 2)
          ) {
            revealInScrollContainer(anc, rect, false);
            rect = cur.measure();
            if (!rect) return wokeContentVisibility;
          }
          anc = anc.parentElement;
        }
      }
      revealInScrollContainer(scroller, rect, true);
      return wokeContentVisibility;
    };

    const woke = place();
    if (woke && typeof requestAnimationFrame === "function") {
      // Settle after `content-visibility: auto` finishes laying out the revealed block.
      this.settleFrame = requestAnimationFrame(() => {
        this.settleFrame = requestAnimationFrame(() => {
          this.settleFrame = 0;
          place();
        });
      });
    }
  }

  private cancelSettle(): void {
    if (this.settleFrame && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.settleFrame);
      this.settleFrame = 0;
    }
  }

  clear(): void {
    this.cancelSettle();
    if (this.mode === "css") {
      const api = cssHighlights();
      api?.registry.delete("markitai-find");
      api?.registry.delete("markitai-find-active");
    } else if (this.mode === "mark") {
      const touched = new Set<Node>();
      for (const group of this.markGroups) {
        for (const mark of group) {
          const parent = mark.parentNode;
          if (!parent) continue;
          touched.add(parent);
          parent.replaceChild(mark.ownerDocument.createTextNode(mark.textContent ?? ""), mark);
        }
      }
      for (const parent of touched) {
        if ("normalize" in parent && typeof parent.normalize === "function") parent.normalize();
      }
    }
    this.ranges = [];
    this.markGroups = [];
    this.declarativeRoot = null;
    this.activeIndex = -1;
    this.mode = "none";
  }
}
