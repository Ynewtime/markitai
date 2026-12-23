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

export interface ScrollRegion {
  /** Stable identity for an independent scrollable container (e.g. a DOM element). */
  key: object;
  /** Current scroll position, max scrollable distance, and viewport height. */
  metrics(): ScrollMetrics | null;
  /** Document-absolute Y tops of paired blocks owned by this container. */
  anchors(): ScrollAnchor[];
  /** Jump directly to `top` without smooth animation (driven inside rAF). */
  scrollTo(top: number): void;
}

export interface ScrollPeer {
  /** Current scroll position, max scrollable distance, and viewport height. */
  metrics(): ScrollMetrics | null;
  /** Document-absolute Y tops of paired blocks in this pane. */
  anchors(): ScrollAnchor[];
  /** Jump directly to `top` without smooth animation (driven inside rAF). */
  scrollTo(top: number): void;
  /** Optional multi-scroller regions for split-pane SPAs (e.g. Gemini Chat + Deep Research). */
  regions?(): ScrollRegion[];
  /** Active region most recently scrolled or interacted with by the user, if any. */
  activeRegion?(): ScrollRegion | null;
  /** Subscribe to scroll and direct user input events (wheel/pointer/touch/key). */
  subscribe(onScroll: () => void, onUserInput: () => void): () => void;
}

export interface ControlPointOptions {
  /** True when the source/destination scroller only owns a sub-range of the
   * document (one of multiple independent scrollers in a split-pane SPA).
   * In partition mode we never pin `(0, 0)` or `(origMax, mdMax)` across
   * sibling panes — we extrapolate locally around the region's own anchors. */
  partition?: boolean;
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

/** Estimate the local content height ratio `dDst / dSrc` near the tail of a
 * monotonic control-point chain, clamped to a safe range so asymmetric stripped
 * trailing chrome (Gemini Sources drawers, blog comments, huge footers) never
 * creates a runaway warp when extrapolating past the last paired anchor. */
function localTailSlope(points: readonly ControlPoint[]): number {
  const n = points.length;
  if (n < 2) return 1;
  const last = points[n - 1]!;
  // Walk back up to ~1500px along the chain (skipping synthetic (0,0) when
  // multiple real anchors exist) to measure the local density near the end.
  let base = points[n - 2]!;
  for (let i = n - 2; i >= 0; i--) {
    const candidate = points[i]!;
    if (i === 0 && n > 2 && candidate.src === 0 && candidate.dst === 0) break;
    base = candidate;
    if (last.src - candidate.src >= 1200) break;
  }
  const dSrc = last.src - base.src;
  const dDst = last.dst - base.dst;
  if (dSrc < 40 || dDst < 40) return 1;
  return clamp(dDst / dSrc, 0.55, 2.0);
}

/** Build strictly monotonic control points mapping `src` scrollTop to `dst` scrollTop.
 *
 * Unlike naive `(0,0) -> (srcMax, dstMax)` pinning, this detects massive
 * asymmetric stripped trailing chrome (such as Gemini Deep Research's 7,000px
 * Sources drawer or a site's comment section) and parks the counterpart at the
 * true content end rather than warping past the last paired section. */
export function buildControlPoints(
  srcAnchors: readonly ScrollAnchor[],
  dstAnchors: readonly ScrollAnchor[],
  src: Pick<ScrollMetrics, "max" | "height">,
  dst: Pick<ScrollMetrics, "max" | "height">,
  options: ControlPointOptions = {},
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

  if (monotonic.length === 0) {
    // In partition mode, empty correspondence means this sub-scroller has no
    // matched anchors (e.g. Source tab or unmatched sibling pane): return `[]`
    // so callers preserve the current scroll position instead of resetting to 0.
    return options.partition
      ? []
      : [
          { src: 0, dst: 0 },
          { src: srcMax, dst: dstMax },
        ];
  }

  // Deduplicate near-identical src points while keeping monotonic dst.
  const core: ControlPoint[] = [];
  for (const pt of monotonic) {
    const prev = core[core.length - 1];
    if (prev && pt.src <= prev.src + 1) continue;
    core.push({ src: pt.src, dst: prev ? Math.max(prev.dst, pt.dst) : pt.dst });
  }

  const first = core[0]!;
  const points: ControlPoint[] = [];
  if (options.partition) {
    // Partitioned scroller (e.g. Gemini Deep Research report panel beside chat):
    // when scrolled above its first paired anchor, extrapolate locally rather
    // than jumping to the sibling region's top (0).
    if (first.src > 1) {
      points.push({ src: 0, dst: clamp(first.dst - first.src, 0, first.dst) });
    }
    for (const pt of core) {
      const prev = points[points.length - 1];
      if (prev && pt.src <= prev.src + 1) continue;
      points.push({ src: pt.src, dst: prev ? Math.max(prev.dst, pt.dst) : pt.dst });
    }
  } else {
    points.push({ src: 0, dst: 0 });
    for (const pt of core) {
      const prev = points[points.length - 1]!;
      if (pt.src <= prev.src + 1) continue;
      points.push({ src: pt.src, dst: Math.max(prev.dst, pt.dst) });
    }
  }

  const last = points[points.length - 1]!;
  const srcTail = Math.max(0, srcMax - last.src);
  const dstTail = Math.max(0, dstMax - last.dst);
  const srcViewport = Math.max(240, src.height || 600);
  const dstViewport = Math.max(240, dst.height || 600);
  const slope = localTailSlope(points);

  if (options.partition) {
    // In partition mode, extend smoothly by local slope over the smaller real tail
    // and never warp past this scroller's paired region into a sibling pane.
    const dstEnd = clamp(last.dst + Math.round(srcTail * slope), last.dst, dstMax);
    const srcEnd = clamp(last.src + Math.round(dstTail / slope), last.src, srcMax);
    if (srcTail > 1 && dstEnd > last.dst + 1 && srcEnd >= srcMax - 1) {
      points.push({ src: srcMax, dst: dstEnd });
    } else if (srcEnd > last.src + 1 && srcEnd < srcMax - 1) {
      const mappedDst = clamp(last.dst + Math.round((srcEnd - last.src) * slope), last.dst, dstMax);
      points.push({ src: srcEnd, dst: mappedDst });
      points.push({ src: srcMax, dst: mappedDst });
    } else if (last.src < srcMax) {
      points.push({ src: srcMax, dst: dstEnd });
    }
    return points;
  }

  // Detect massive asymmetric trailing stripped chrome on either side.
  const srcHasStrippedTail = srcTail > Math.max(dstTail * 2.2 + 300, srcViewport * 1.25);
  const dstHasStrippedTail = dstTail > Math.max(srcTail * 2.2 + 300, dstViewport * 1.25);

  if (srcHasStrippedTail) {
    // Original (src) has a huge stripped trailing block (e.g. Gemini Sources list
    // or comment section) after the last paired block: finish advancing dst to
    // dstMax over the matching local tail, then hold dst at dstMax across the rest.
    const srcContentEnd = clamp(last.src + Math.round(dstTail / slope), last.src, srcMax);
    if (srcContentEnd > last.src + 1 && srcContentEnd < srcMax - 1) {
      points.push({ src: srcContentEnd, dst: dstMax });
      points.push({ src: srcMax, dst: dstMax });
    } else if (last.src < srcMax) {
      points.push({ src: srcMax, dst: dstMax });
    } else {
      last.dst = dstMax;
    }
  } else if (dstHasStrippedTail) {
    // Destination (dst) has a huge trailing block (e.g. long Sources appendix or
    // Gemini Sources drawer when mapping Markdown -> Original): advance dst only
    // by the local content tail so the last paired section stays side-by-side.
    const dstContentEnd = clamp(last.dst + Math.round(srcTail * slope), last.dst, dstMax);
    if (last.src < srcMax) {
      points.push({ src: srcMax, dst: dstContentEnd });
    } else {
      last.dst = dstContentEnd;
    }
  } else if (last.src < srcMax) {
    points.push({ src: srcMax, dst: dstMax });
  } else {
    last.dst = dstMax;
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

/** Build canonical strictly monotonic control points in the `original -> markdown`
 * frame and transpose them for `markdown -> original` so reversing direction never
 * jumps between tied LNDS chains and stripped trailing chrome on either side stays
 * safely clamped rather than overshooting. */
export function buildBidirectionalControlPoints(
  origAnchors: readonly ScrollAnchor[],
  mdAnchors: readonly ScrollAnchor[],
  orig: Pick<ScrollMetrics, "max" | "height">,
  md: Pick<ScrollMetrics, "max" | "height">,
  direction: "original" | "markdown",
  options: ControlPointOptions = {},
): ControlPoint[] {
  const forward = buildControlPoints(origAnchors, mdAnchors, orig, md, options);
  if (forward.length === 0) return [];
  if (direction === "original") return forward;
  const mdMax = Math.max(0, md.max);
  const origMax = Math.max(0, orig.max);
  if (mdMax === 0 || origMax === 0) return options.partition ? [] : [{ src: 0, dst: 0 }];

  const transposed: ControlPoint[] = [];
  for (const pt of forward) {
    const src = pt.dst;
    const dst = pt.src;
    const last = transposed[transposed.length - 1];
    // When forward flattened a stripped original tail (`(origContentEnd, mdMax)`
    // followed by `(origMax, mdMax)`), keep the FIRST occurrence (`origContentEnd`)
    // so scrolling Markdown to `mdMax` stops at the content end instead of
    // warping into the stripped trailing chrome!
    if (last && src <= last.src + 1) continue;
    transposed.push({ src, dst: last ? Math.max(last.dst, dst) : dst });
  }
  if (transposed.length === 0) {
    return options.partition ? [] : [{ src: 0, dst: 0 }];
  }

  if (options.partition) {
    // Partitioned scroller (one of multiple independent scrollers):
    // before this region's Markdown start, park at its first dst (typically 0);
    // after this region's Markdown end, park at its last dst (its content end).
    return transposed;
  }

  const points: ControlPoint[] = [];
  if (transposed[0]!.src > 1) {
    points.push({ src: 0, dst: 0 });
  }
  for (const pt of transposed) {
    const last = points[points.length - 1];
    if (last && pt.src <= last.src + 1) continue;
    points.push({ src: pt.src, dst: last ? Math.max(last.dst, pt.dst) : pt.dst });
  }
  const tail = points[points.length - 1]!;
  if (tail.src < mdMax) {
    // Forward already ended at `origMax` with `mdContentEnd < mdMax` (Markdown had
    // a stripped/extra trailing section such as a long Sources appendix): park
    // Original cleanly at `tail.dst` across the remaining Markdown tail.
    points.push({ src: mdMax, dst: tail.dst });
  }
  return points;
}

/** Compute the destination scrollTop using one canonical anchor chain in both directions.
 * Returns `null` in partition mode when no anchor correspondence exists (e.g. Source tab),
 * signaling callers to leave the counterpart's current scroll position untouched. */
export function syncBidirectionalScrollTop(
  direction: "original" | "markdown",
  origMetrics: ScrollMetrics,
  mdMetrics: ScrollMetrics,
  origAnchors: readonly ScrollAnchor[],
  mdAnchors: readonly ScrollAnchor[],
  options: ControlPointOptions = {},
): number | null {
  const srcMetrics = direction === "original" ? origMetrics : mdMetrics;
  const dstMetrics = direction === "original" ? mdMetrics : origMetrics;
  const dstMax = Math.max(0, dstMetrics.max);
  if (dstMax === 0 || srcMetrics.max <= 0) return options.partition ? null : 0;
  if (!options.partition && srcMetrics.top <= 1) return 0;
  const points = buildBidirectionalControlPoints(origAnchors, mdAnchors, origMetrics, mdMetrics, direction, options);
  if (points.length === 0) return null;
  return clamp(mapScrollTop(srcMetrics.top, points), 0, dstMax);
}

/** Compute the destination scrollTop corresponding to the source pane's current position. */
export function syncScrollTop(
  srcMetrics: ScrollMetrics,
  dstMetrics: ScrollMetrics,
  srcAnchors: readonly ScrollAnchor[],
  dstAnchors: readonly ScrollAnchor[],
  options: ControlPointOptions = {},
): number {
  const dstMax = Math.max(0, dstMetrics.max);
  if (dstMax === 0) return 0;
  if (srcMetrics.max <= 0) return 0;
  if (!options.partition && srcMetrics.top <= 1) return 0;
  const points = buildControlPoints(srcAnchors, dstAnchors, srcMetrics, dstMetrics, options);
  return clamp(mapScrollTop(srcMetrics.top, points), 0, dstMax);
}
