// Pure collision-safe floating popover positioning solver (P1).
// Defaults to `bottom-start`, clamps horizontally inside the viewport margin,
// avoids all protected `[data-overlay-avoid]` rects (KPI strip, Peek header,
// sticky toolbars, sibling metadata rows above), and caps max-height with
// scrolling rather than overlapping any protected region.

export interface Rect {
  top: number;
  bottom: number;
  left: number;
  right: number;
  width: number;
  height: number;
}

export interface PlaceBubbleInput {
  anchor: Rect;
  bubble: { width: number; height: number };
  viewport: { width: number; height: number };
  avoid?: readonly Rect[];
  preferred?: "bottom-start" | "top-start";
  gap?: number;
  margin?: number;
  cap?: number;
}

export interface PlacedBubble {
  left: number;
  top: number;
  maxHeight: number;
  placement: "bottom" | "top";
}

export function overlapArea(a: { left: number; right: number; top: number; bottom: number }, b: { left: number; right: number; top: number; bottom: number }): number {
  const x = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
  const y = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  return x * y;
}

export function placeBubble(input: PlaceBubbleInput): PlacedBubble {
  const gap = input.gap ?? 10;
  const margin = input.margin ?? 8;
  const cap = input.cap ?? 320;
  const preferred = input.preferred ?? "bottom-start";
  const avoid = input.avoid ?? [];
  const { anchor, bubble, viewport } = input;

  const bubbleWidth = Math.max(0, Math.min(bubble.width, Math.max(0, viewport.width - margin * 2)));
  const left = Math.max(margin, Math.min(anchor.left, viewport.width - margin - bubbleWidth));
  const right = left + bubbleWidth;

  // Vertical bands bounded by viewport edges AND non-overlapping with any horizontally-overlapping avoid rect.
  const bottomStart = anchor.bottom + gap;
  let bottomLimit = viewport.height - margin;
  const topEnd = anchor.top - gap;
  let topLimit = margin;

  for (const rect of avoid) {
    if (rect.width <= 0 || rect.height <= 0) continue;
    const hOverlap = Math.min(right, rect.right) - Math.max(left, rect.left) > 0;
    if (!hOverlap) continue;
    if (rect.top >= anchor.bottom) {
      bottomLimit = Math.min(bottomLimit, rect.top - gap);
    } else if (rect.bottom <= anchor.top) {
      topLimit = Math.max(topLimit, rect.bottom + gap);
    }
  }

  const safeBelow = Math.max(0, bottomLimit - bottomStart);
  const safeAbove = Math.max(0, topEnd - topLimit);
  const naturalHeight = Math.max(0, Math.min(bubble.height, cap));

  let placement: "bottom" | "top";
  if (preferred === "top-start") {
    placement = safeAbove >= naturalHeight || safeAbove >= safeBelow ? "top" : "bottom";
  } else {
    // Prefer bottom-start; flip upward ONLY if bottom cannot fit AND top offers strictly more safe height.
    placement = safeBelow >= naturalHeight || safeBelow >= safeAbove ? "bottom" : "top";
  }

  const avail = placement === "bottom" ? safeBelow : safeAbove;
  const maxHeight = Math.max(0, Math.min(cap, Math.floor(avail)));
  const renderedHeight = Math.min(bubble.height, maxHeight);
  const top =
    placement === "bottom"
      ? Math.max(margin, Math.min(bottomStart, Math.max(margin, bottomLimit - renderedHeight)))
      : Math.max(topLimit, topEnd - renderedHeight);

  return {
    left: Math.round(left),
    top: placement === "bottom" ? Math.ceil(top) : Math.floor(top),
    maxHeight,
    placement,
  };
}
