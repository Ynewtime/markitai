// Compare's folded sections: unfolds the `<details>` of the original whose text the
// Markdown shows, once the page has its styles, and offers one switch to fold them again.
import { useEffect, useRef, useState } from "preact/hooks";
import { focusOffset } from "../lib/compare-sync.ts";
import { foldedIn, Folds, isHidden } from "../lib/compare-details.ts";

/** What the original's header shows: how many sections Compare unfolded, and the switch. */
export interface FoldSwitch {
  count: number;
  open: boolean;
  toggle: () => void;
}

/** The original's scrolling box, as the switch needs it to keep the reader's place. */
export interface FoldScroller {
  /** Top of the visible part, in the coordinates of `getBoundingClientRect`. */
  top: number;
  height: number;
  scrollBy: (delta: number) => void;
}

export function useFolds({
  root,
  ready,
  pairs,
  scroller,
  onSwitch,
  pauseSync,
  followMarkdown,
}: {
  /** The original's document body, or null while there is none. */
  root: Element | null;
  /** Its styles are in, so a menu can be told from a section. */
  ready: boolean;
  pairs: ReadonlyMap<string, Element>;
  scroller: () => FoldScroller | null;
  onSwitch: (value: FoldSwitch | null) => void;
  /** Keeps the panes from following each other while the switch moves the original. */
  pauseSync: () => void;
  /** Puts the original beside the Markdown; false when the panes scroll on their own. */
  followMarkdown: () => boolean;
}): (element: Element) => void {
  const folds = useRef<Folds | null>(null);
  const [open, setOpen] = useState(true);
  // The count last shown: folding all puts it back to none, and the switch still names it.
  const count = useRef(0);
  const latest = useRef({ pairs, scroller, pauseSync, followMarkdown });
  latest.current = { pairs, scroller, pauseSync, followMarkdown };

  useEffect(() => {
    if (!root) return;
    const current = new Folds(root, root.ownerDocument.defaultView);
    folds.current = current;
    count.current = 0;
    setOpen(true);
    return () => {
      current.disconnect();
      folds.current = null;
      onSwitch(null);
    };
  }, [root, onSwitch]);

  useEffect(() => {
    const current = folds.current;
    // No pairs: the Markdown is being drawn again. The switch stays as it was.
    if (!current || !ready || !pairs.size) return;
    if (open) {
      current.unfold(pairs.values());
      count.current = current.count;
    }
    const toggle = () => {
      const now = latest.current;
      now.pauseSync();
      const putBack = holdPlace(now.pairs.values(), now.scroller());
      current.set(!open, now.pairs.values());
      // The Markdown did not move, so it says best where the reader is.
      if (!now.followMarkdown()) putBack();
      setOpen(!open);
    };
    onSwitch(count.current ? { count: count.current, open, toggle } : null);
  }, [root, ready, pairs, open, onSwitch]);

  return useRef((element: Element) => folds.current?.reveal(element)).current;
}

/** Notes the block at the reading line; the returned call scrolls it (or the fold it is now in) back there. */
function holdPlace(elements: Iterable<Element>, scroller: FoldScroller | null): () => void {
  if (!scroller) return () => undefined;
  const line = scroller.top + focusOffset(scroller.height);
  let nearest: { element: Element; top: number } | null = null;
  for (const element of elements) {
    if (!element.isConnected || isHidden(element)) continue;
    const { top } = element.getBoundingClientRect();
    if (!nearest || Math.abs(top - line) < Math.abs(nearest.top - line)) nearest = { element, top };
  }
  const held = nearest;
  return () => {
    if (held) scroller.scrollBy((foldedIn(held.element) ?? held.element).getBoundingClientRect().top - held.top);
  };
}
