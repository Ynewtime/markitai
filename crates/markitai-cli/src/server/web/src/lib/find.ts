// In-document text search and highlighting for Preview and Compare panes.
// Uses the CSS Custom Highlight API when available (zero DOM mutation, keeping
// KaTeX, Mermaid, syntax highlighting, and Compare block pairings intact) and
// falls back cleanly to reversible `<mark class="find-hit">` wrapping.

export const MAX_FIND_MATCHES = 2000;
export const FIND_EVENT = "markitai:find";
export type FindAction = "open" | "next" | "prev";

export interface TextMatch {
  node: Text;
  start: number;
  end: number;
}

export interface FindResult {
  matches: TextMatch[];
  truncated: boolean;
}

interface HighlightRegistryLike {
  set(name: string, highlight: unknown): void;
  delete(name: string): boolean;
}

interface HighlightCtorLike {
  new (...ranges: AbstractRange[]): unknown;
}

const SKIP_SELECTOR =
  'script, style, noscript, template, [hidden], [aria-hidden="true"], .find-bar, .table-cap, .print-head, .print-foot, .sr-only';

export function dispatchFindEvent(action: FindAction): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent(FIND_EVENT, { detail: { action } }));
}

function cssHighlights(): { registry: HighlightRegistryLike; Ctor: HighlightCtorLike } | null {
  const cssObj = (globalThis as { CSS?: { highlights?: HighlightRegistryLike } }).CSS;
  const Ctor = (globalThis as { Highlight?: HighlightCtorLike }).Highlight;
  if (cssObj?.highlights && typeof Ctor === "function" && typeof Range === "function") {
    return { registry: cssObj.highlights, Ctor };
  }
  return null;
}

function isHiddenTextParent(parent: Element | null): boolean {
  if (!parent) return true;
  if (parent.closest(SKIP_SELECTOR)) return true;
  const closedDetails = parent.closest("details:not([open])");
  if (closedDetails && !parent.closest("summary")) return true;
  return false;
}

/** Collect text matches under `root` in document order, up to `limit`. */
export function findTextMatches(
  root: HTMLElement,
  query: string,
  caseSensitive: boolean,
  limit = MAX_FIND_MATCHES,
): FindResult {
  if (!query || limit <= 0) return { matches: [], truncated: false };
  const doc = root.ownerDocument;
  if (!doc || typeof doc.createTreeWalker !== "function") return { matches: [], truncated: false };
  const needle = caseSensitive ? query : query.toLowerCase();
  if (!needle) return { matches: [], truncated: false };

  const matches: TextMatch[] = [];
  let truncated = false;
  const walker = doc.createTreeWalker(root, 4 /* NodeFilter.SHOW_TEXT */);
  let current = walker.nextNode();
  while (current) {
    const textNode = current as Text;
    const raw = textNode.nodeValue ?? "";
    if (raw.length > 0 && !isHiddenTextParent(textNode.parentElement)) {
      const hay = caseSensitive ? raw : raw.toLowerCase();
      // Guard rare Unicode case-folding length expansion (e.g. U+0130).
      const mapOffset =
        hay.length === raw.length
          ? (index: number) => index
          : (index: number) => Math.min(raw.length, Math.max(0, Math.round((index / hay.length) * raw.length)));
      let pos = 0;
      while (pos <= hay.length - needle.length) {
        const hit = hay.indexOf(needle, pos);
        if (hit < 0) break;
        const start = mapOffset(hit);
        const end = Math.max(start + 1, mapOffset(hit + needle.length));
        if (matches.length >= limit) {
          truncated = true;
          return { matches, truncated };
        }
        matches.push({ node: textNode, start, end: Math.min(raw.length, end) });
        pos = hit + needle.length;
      }
    }
    current = walker.nextNode();
  }
  return { matches, truncated };
}

function makeRange(match: TextMatch): Range | null {
  if (!match.node.isConnected) return null;
  const len = match.node.nodeValue?.length ?? 0;
  if (match.start < 0 || match.end > len || match.start >= match.end) return null;
  try {
    const range = match.node.ownerDocument.createRange();
    range.setStart(match.node, match.start);
    range.setEnd(match.node, match.end);
    return range;
  } catch {
    return null;
  }
}

/** Manages find highlights (CSS Highlight API or reversible `<mark>` fallback). */
export class FindHighlighter {
  private ranges: Range[] = [];
  private marks: HTMLElement[] = [];
  private activeIndex = -1;
  private mode: "none" | "css" | "mark" = "none";

  apply(matches: readonly TextMatch[], activeIndex: number): void {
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

    // Fallback: wrap each match in a reversible `<mark class="find-hit">`.
    const byNode = new Map<Text, { start: number; end: number; idx: number }[]>();
    matches.forEach((match, idx) => {
      if (!match.node.isConnected) return;
      const list = byNode.get(match.node);
      if (list) list.push({ start: match.start, end: match.end, idx });
      else byNode.set(match.node, [{ start: match.start, end: match.end, idx }]);
    });

    const marks: HTMLElement[] = new Array(matches.length);
    for (const [node, items] of byNode) {
      const parent = node.parentNode;
      if (!parent) continue;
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
        marks[item.idx] = mark;
        cursor = item.end;
      }
      if (cursor < text.length) frag.appendChild(doc.createTextNode(text.slice(cursor)));
      parent.replaceChild(frag, node);
    }
    this.marks = marks.filter(Boolean);
    this.mode = "mark";
    this.setActive(activeIndex);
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
      if (this.activeIndex >= 0 && this.activeIndex < this.marks.length) {
        this.marks[this.activeIndex]?.classList.remove("is-active");
      }
      if (index >= 0 && index < this.marks.length) {
        this.marks[index]?.classList.add("is-active");
      }
      this.activeIndex = index;
    }
  }

  scrollActiveIntoView(scroller: HTMLElement | null): void {
    if (!scroller || this.activeIndex < 0) return;
    let targetEl: Element | null = null;
    let measureRect: () => DOMRect | null;

    if (this.mode === "css") {
      const range = this.ranges[this.activeIndex];
      if (!range) return;
      targetEl =
        range.startContainer.nodeType === 1
          ? (range.startContainer as Element)
          : range.startContainer.parentElement;
      measureRect = () => range.getBoundingClientRect();
    } else if (this.mode === "mark") {
      const mark = this.marks[this.activeIndex];
      if (!mark || !mark.isConnected) return;
      targetEl = mark;
      measureRect = () => mark.getBoundingClientRect();
    } else {
      return;
    }

    let rect = measureRect();
    // Blocks using `content-visibility: auto` report an empty rect until scrolled near the viewport.
    if ((!rect || (rect.height === 0 && rect.width === 0)) && targetEl && typeof targetEl.scrollIntoView === "function") {
      targetEl.scrollIntoView({ block: "center", inline: "nearest", behavior: "auto" });
      rect = measureRect();
    }
    if (!rect || (rect.height === 0 && rect.width === 0)) return;

    const frame = scroller.getBoundingClientRect();
    const margin = Math.min(56, scroller.clientHeight * 0.18);
    if (rect.top >= frame.top + margin && rect.bottom <= frame.bottom - margin) return;

    const desired = scroller.scrollTop + (rect.top - frame.top) - scroller.clientHeight * 0.38;
    const maxTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    scroller.scrollTop = Math.max(0, Math.min(maxTop, desired));
  }

  clear(): void {
    if (this.mode === "css") {
      const api = cssHighlights();
      api?.registry.delete("markitai-find");
      api?.registry.delete("markitai-find-active");
    } else if (this.mode === "mark") {
      const touched = new Set<Node>();
      for (const mark of this.marks) {
        const parent = mark.parentNode;
        if (!parent) continue;
        touched.add(parent);
        parent.replaceChild(mark.ownerDocument.createTextNode(mark.textContent ?? ""), mark);
      }
      for (const parent of touched) {
        if ("normalize" in parent && typeof parent.normalize === "function") parent.normalize();
      }
    }
    this.ranges = [];
    this.marks = [];
    this.activeIndex = -1;
    this.mode = "none";
  }
}
