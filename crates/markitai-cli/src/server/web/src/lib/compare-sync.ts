// Bidirectional anchor-based scroll synchronization for Compare view.
// Given document-absolute Y positions of paired blocks on both sides, builds a
// monotonic piecewise-linear mapping from source scrollTop to destination
// scrollTop so scrolling either pane stays aligned content-for-content even
// when stripped headers, sidebars, or ads make the two sides different heights.

export interface ScrollMetrics {
  top: number;
  max: number;
  height: number;
}

export interface ScrollAnchor {
  id: string;
  top: number;
}

export interface ScrollPeer {
  /** Current scroll position, max scrollable distance, and viewport height. */
  metrics(): ScrollMetrics | null;
  /** Document-absolute Y tops of paired blocks in this pane. */
  anchors(): ScrollAnchor[];
  /** Jump directly to `top` without smooth animation (driven inside rAF). */
  scrollTo(top: number): void;
  /** Subscribe to scroll and direct user input events (wheel/pointer/touch/key). */
  subscribe(onScroll: () => void, onUserInput: () => void): () => void;
}

export interface ControlPoint {
  src: number;
  dst: number;
}

const clamp = (value: number, min: number, max: number) => (value < min ? min : value > max ? max : value);

/** Vertical reading line (px from viewport top) at which paired blocks align. */
export function focusOffset(viewportHeight: number): number {
  if (!Number.isFinite(viewportHeight) || viewportHeight <= 0) return 0;
  return Math.min(72, Math.round(viewportHeight * 0.12));
}

/** Longest non-decreasing subsequence on `dst` (O(n log n)), discarding isolated
 * out-of-order anchors (e.g. a sidebar/infobox element matched near the footer)
 * without collapsing the rest of the document's scroll map. */
function longestNonDecreasing(points: ControlPoint[]): ControlPoint[] {
  const n = points.length;
  if (n <= 1) return points;
  // `tails[len]` holds the index in `points` of the smallest `dst` ending a
  // non-decreasing subsequence of length `len + 1`.
  const tails: number[] = [];
  const prev = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const value = points[i]!.dst;
    let lo = 0;
    let hi = tails.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (points[tails[mid]!]!.dst <= value) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0) prev[i] = tails[lo - 1]!;
    tails[lo] = i;
  }
  const result: ControlPoint[] = new Array(tails.length);
  let k = tails[tails.length - 1]!;
  for (let i = tails.length - 1; i >= 0; i--) {
    result[i] = points[k]!;
    k = prev[k]!;
  }
  return result;
}

/** Build strictly monotonic control points from `(0, 0)` to `(srcMax, dstMax)`. */
export function buildControlPoints(
  srcAnchors: readonly ScrollAnchor[],
  dstAnchors: readonly ScrollAnchor[],
  src: Pick<ScrollMetrics, "max" | "height">,
  dst: Pick<ScrollMetrics, "max" | "height">,
): ControlPoint[] {
  const srcMax = Math.max(0, src.max);
  const dstMax = Math.max(0, dst.max);
  if (srcMax === 0 || dstMax === 0) return [{ src: 0, dst: 0 }];

  const dstById = new Map<string, number>();
  for (const anchor of dstAnchors) {
    if (Number.isFinite(anchor.top) && !dstById.has(anchor.id)) dstById.set(anchor.id, anchor.top);
  }

  const srcFocus = focusOffset(src.height);
  const dstFocus = focusOffset(dst.height);
  const raw: ControlPoint[] = [];
  for (const anchor of srcAnchors) {
    if (!Number.isFinite(anchor.top)) continue;
    const dstTop = dstById.get(anchor.id);
    if (dstTop === undefined) continue;
    raw.push({
      src: clamp(anchor.top - srcFocus, 0, srcMax),
      dst: clamp(dstTop - dstFocus, 0, dstMax),
    });
  }

  raw.sort((a, b) => a.src - b.src || a.dst - b.dst);
  const monotonic = longestNonDecreasing(raw);

  const points: ControlPoint[] = [{ src: 0, dst: 0 }];
  for (const pt of monotonic) {
    const last = points[points.length - 1]!;
    if (pt.src <= last.src + 1) continue;
    if (pt.src >= srcMax - 1) continue;
    points.push({ src: pt.src, dst: Math.max(last.dst, pt.dst) });
  }
  const tail = points[points.length - 1]!;
  if (tail.src < srcMax) {
    points.push({ src: srcMax, dst: dstMax });
  } else {
    tail.dst = dstMax;
  }
  return points;
}

/** Piecewise-linear interpolation along monotonic control points. */
export function mapScrollTop(srcTop: number, points: readonly ControlPoint[]): number {
  if (points.length === 0) return 0;
  const first = points[0]!;
  const last = points[points.length - 1]!;
  if (srcTop <= first.src + 1) return first.dst;
  if (srcTop >= last.src - 1) return last.dst;

  let lo = 0;
  let hi = points.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (points[mid]!.src <= srcTop) lo = mid;
    else hi = mid;
  }
  const a = points[lo]!;
  const b = points[lo + 1]!;
  const span = b.src - a.src;
  if (span <= 0) return a.dst;
  const ratio = (srcTop - a.src) / span;
  return a.dst + ratio * (b.dst - a.dst);
}

/** Spread `ids` belonging to a collapsed `<details>` across its visible `[top, bottom]`
 * vertical bounds so both the start and end of its expanded counterpart stay anchored. */
export function placeCollapsedGroup(ids: readonly string[], top: number, bottom: number): ScrollAnchor[] {
  const n = ids.length;
  if (n === 0) return [];
  if (n === 1) return [{ id: ids[0]!, top }];
  const span = Math.max(0, bottom - top);
  return ids.map((id, index) => ({
    id,
    top: top + (span * index) / (n - 1),
  }));
}

/** Build canonical strictly monotonic control points from `(0, 0)` to `(origMax, mdMax)`,
 * and transpose them for the reverse direction so reversing scroll direction never jumps
 * between tied LNDS chains. */
export function buildBidirectionalControlPoints(
  origAnchors: readonly ScrollAnchor[],
  mdAnchors: readonly ScrollAnchor[],
  orig: Pick<ScrollMetrics, "max" | "height">,
  md: Pick<ScrollMetrics, "max" | "height">,
  direction: "original" | "markdown",
): ControlPoint[] {
  const forward = buildControlPoints(origAnchors, mdAnchors, orig, md);
  if (direction === "original") return forward;
  const mdMax = Math.max(0, md.max);
  const origMax = Math.max(0, orig.max);
  if (mdMax === 0 || origMax === 0) return [{ src: 0, dst: 0 }];
  const points: ControlPoint[] = [{ src: 0, dst: 0 }];
  for (const pt of forward) {
    const src = pt.dst;
    const dst = pt.src;
    const last = points[points.length - 1]!;
    if (src <= last.src + 1) continue;
    if (src >= mdMax - 1) continue;
    points.push({ src, dst: Math.max(last.dst, dst) });
  }
  const tail = points[points.length - 1]!;
  if (tail.src < mdMax) {
    points.push({ src: mdMax, dst: origMax });
  } else {
    tail.dst = origMax;
  }
  return points;
}

/** Compute the destination scrollTop using one canonical anchor chain in both directions. */
export function syncBidirectionalScrollTop(
  direction: "original" | "markdown",
  origMetrics: ScrollMetrics,
  mdMetrics: ScrollMetrics,
  origAnchors: readonly ScrollAnchor[],
  mdAnchors: readonly ScrollAnchor[],
): number {
  const srcMetrics = direction === "original" ? origMetrics : mdMetrics;
  const dstMetrics = direction === "original" ? mdMetrics : origMetrics;
  const dstMax = Math.max(0, dstMetrics.max);
  if (dstMax === 0) return 0;
  if (srcMetrics.max <= 0) return 0;
  if (srcMetrics.top <= 1) return 0;
  if (srcMetrics.top >= srcMetrics.max - 1) return dstMax;
  const points = buildBidirectionalControlPoints(origAnchors, mdAnchors, origMetrics, mdMetrics, direction);
  return clamp(mapScrollTop(srcMetrics.top, points), 0, dstMax);
}

/** Compute the destination scrollTop corresponding to the source pane's current position. */
export function syncScrollTop(
  srcMetrics: ScrollMetrics,
  dstMetrics: ScrollMetrics,
  srcAnchors: readonly ScrollAnchor[],
  dstAnchors: readonly ScrollAnchor[],
): number {
  const dstMax = Math.max(0, dstMetrics.max);
  if (dstMax === 0) return 0;
  if (srcMetrics.max <= 0) return 0;
  if (srcMetrics.top <= 1) return 0;
  if (srcMetrics.top >= srcMetrics.max - 1) return dstMax;
  const points = buildControlPoints(srcAnchors, dstAnchors, srcMetrics, dstMetrics);
  return clamp(mapScrollTop(srcMetrics.top, points), 0, dstMax);
}
