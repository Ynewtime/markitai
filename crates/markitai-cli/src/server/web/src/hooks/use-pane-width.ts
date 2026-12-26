// Measures a non-scrolling pane frame with ResizeObserver and returns whether
// split sub-panes (such as Compare) should stack vertically. Uses hysteresis
// (stack below 720px, unstack at >= 736px) so border widths or scrollbar toggles
// never oscillate, and avoids setting `container-type` on scrolling panes
// (which resets WebKit scroll positions on tab switches).
import type { RefObject } from "preact";
import { useEffect, useState } from "preact/hooks";

export const PANE_STACK_BELOW = 720;
export const PANE_UNSTACK_AT = 736;

export function nextStackedState(current: boolean, width: number, stackBelow = PANE_STACK_BELOW, unstackAt = PANE_UNSTACK_AT): boolean {
  if (width <= 0) return current;
  if (current) return width < unstackAt;
  return width < stackBelow;
}

export function usePaneStacked(
  ref: RefObject<HTMLElement | null>,
  { stackBelow = PANE_STACK_BELOW, unstackAt = PANE_UNSTACK_AT, initial = false }: { stackBelow?: number; unstackAt?: number; initial?: boolean } = {},
): boolean {
  const [stacked, setStacked] = useState(initial);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const measure = (width: number) => {
      if (width > 0) setStacked((prev) => nextStackedState(prev, width, stackBelow, unstackAt));
    };
    const initialWidth = node.clientWidth || node.getBoundingClientRect().width;
    if (initialWidth > 0) setStacked(initialWidth < stackBelow);
    if (typeof ResizeObserver !== "function") return;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      const width = entry?.contentRect?.width ?? node.clientWidth ?? node.getBoundingClientRect().width;
      measure(width);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref, stackBelow, unstackAt]);

  return stacked;
}
