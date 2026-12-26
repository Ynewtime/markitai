// A collision-safe help bubble for one control (P1): opens `bottom-start` via
// `placeBubble` avoiding all `[data-overlay-avoid]` regions and sibling metadata
// rows above, supports hover + focus + click-to-pin (separate `open`/`pinned`
// states so WebKit click-without-focus and focusin->click both toggle cleanly
// and pinned bubbles never auto-hide), reacts to `content` changes & ResizeObserver,
// and registers with `LayerStack` (`kind: "popover"`) for unified Escape dismissal.
import type { ComponentChildren } from "preact";
import { createPortal } from "preact/compat";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { placeBubble, type Rect } from "../ui/floating-position.ts";
import { pushLayer, topModalHost } from "../ui/layer-stack.ts";
import { Icon } from "./icons.tsx";

const AUTO_HIDE_MS = 4000;
/** Reading time added per listed choice. */
const PER_ITEM_MS = 1500;
let serial = 0;

/** Keyboard focus is on the bubble's control: the bubble is its description and stays. */
const keyboardOn = (anchor: HTMLElement | null): boolean =>
  Boolean(anchor && (anchor.matches?.(":focus-visible") || anchor.querySelector?.(":focus-visible")));

/** Collect `[data-overlay-avoid]` rects + sibling metadata rows strictly above `anchor`. */
function collectAvoidRects(anchor: HTMLElement, anchorRect: Rect): Rect[] {
  const avoid: Rect[] = [];
  const scope = anchor.closest?.("[role='dialog'], main") ?? document.body;
  if (!scope || typeof scope.querySelectorAll !== "function") return avoid;
  for (const el of scope.querySelectorAll<HTMLElement>("[data-overlay-avoid]")) {
    if (el.contains(anchor) || anchor.contains(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) avoid.push(r);
  }
  const parentRow = anchor.closest?.(".insp-row");
  const rows = parentRow?.parentElement;
  if (parentRow && rows && typeof rows.querySelectorAll === "function") {
    for (const row of rows.querySelectorAll<HTMLElement>(".insp-row")) {
      if (row === parentRow) break;
      const r = row.getBoundingClientRect();
      if (r.width > 0 && r.height > 0 && r.bottom <= anchorRect.top + 4) avoid.push(r);
    }
  }
  return avoid;
}

/** One choice of a row: what it does and, when it is unavailable, why. */
export interface HelpItem {
  label: string;
  text: string;
  note?: string;
}

/** The plain-text form of one choice, for its accessible description. */
export const helpItemText = (item: HelpItem): string => (item.note ? `${item.text} ${item.note}` : item.text);

export function HelpTooltip({
  text,
  items,
  lines,
  content,
  placement = "bottom-start",
  disabled = false,
  children,
}: {
  text: string;
  items?: HelpItem[];
  /** Separate sentences shown as a list; `text` then is their plain form for assistive technology. */
  lines?: string[];
  /** Optional custom declarative content for the visual bubble; `text` remains the accessible description. */
  content?: ComponentChildren;
  /** Preferred side; defaults to `bottom-start` to prevent upward KPI/row occlusion. */
  placement?: "bottom-start" | "top-start";
  /** A disabled control cannot take focus; the wrapper then takes it instead. */
  disabled?: boolean;
  /** Renders the control, given the id of its description. */
  children: (describedBy: string) => ComponentChildren;
}) {
  const [id] = useState(() => `help-${++serial}`);
  const anchor = useRef<HTMLSpanElement>(null);
  const bubble = useRef<HTMLDivElement>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const hovered = useRef(false);
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const pinnedRef = useRef(false);
  pinnedRef.current = pinned;
  const cap = items?.length || content !== undefined ? 320 : 200;

  const cancelHide = () => {
    if (hideTimer.current) clearTimeout(hideTimer.current);
    hideTimer.current = null;
  };
  const close = () => {
    cancelHide();
    setPinned(false);
    setOpen(false);
  };
  const hideSoon = () => {
    cancelHide();
    if (pinnedRef.current) return;
    hideTimer.current = setTimeout(() => {
      if (!pinnedRef.current && !keyboardOn(anchor.current)) setOpen(false);
    }, 150);
  };
  const show = () => {
    cancelHide();
    window.dispatchEvent(new CustomEvent("markitai:help", { detail: id }));
    setOpen(true);
  };
  const togglePin = () => {
    cancelHide();
    if (pinnedRef.current) {
      setPinned(false);
      setOpen(false);
    } else {
      window.dispatchEvent(new CustomEvent("markitai:help", { detail: id }));
      setPinned(true);
      setOpen(true);
    }
  };

  useBubble({
    open,
    pinned,
    close,
    id,
    anchor,
    bubble,
    hovered,
    cap,
    placement,
    extraMs: (items?.length ?? 0) * PER_ITEM_MS,
    deps: [text, items, lines, content],
  });

  useEffect(() => cancelHide, []);

  return (
    <span
      ref={anchor}
      class="help-anchor"
      tabIndex={disabled ? 0 : undefined}
      aria-describedby={disabled ? id : undefined}
      onMouseEnter={() => {
        hovered.current = true;
        show();
      }}
      onMouseLeave={() => {
        hovered.current = false;
        hideSoon();
      }}
      onFocusIn={show}
      onFocusOut={(event) => {
        const next = event.relatedTarget as Node | null;
        if (next && (anchor.current?.contains(next) || bubble.current?.contains(next))) return;
        if (!pinnedRef.current) close();
      }}
      onClick={togglePin}
    >
      {children(id)}
      <span id={id} class="sr-only">
        {[text, ...(items ?? []).map((item) => `${item.label}: ${helpItemText(item)}`)].join(" ")}
      </span>
      {open &&
        createPortal(
          <div
            ref={bubble}
            class={`${items?.length ? "help-bubble is-list" : "help-bubble"}${pinned ? " is-pinned" : ""}`}
            role="tooltip"
            onMouseEnter={() => {
              hovered.current = true;
              cancelHide();
            }}
            onMouseLeave={() => {
              hovered.current = false;
              hideSoon();
            }}
            onClick={(event) => event.stopPropagation()}
          >
            {content !== undefined ? (
              content
            ) : lines?.length ? (
              <ul class="help-lines">
                {lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            ) : items?.length ? (
              <p class="help-lede">{text}</p>
            ) : (
              text
            )}
            {content === undefined && items?.length ? (
              <dl class="help-items">
                {items.map((item) => (
                  <div key={item.label} class="help-item">
                    <dt>{item.label}</dt>
                    <dd>
                      {item.text}
                      {item.note && <span class="help-note">{item.note}</span>}
                    </dd>
                  </div>
                ))}
              </dl>
            ) : null}
          </div>,
          topModalHost() ?? anchor.current?.closest?.("main") ?? document.body,
        )}
    </span>
  );
}

/** A small (i) beside a label or heading whose bubble holds what the page no
 * longer spells out: a button (keyboard focus opens it, as hover and tap do),
 * described by the text for screen readers. */
export function InfoTip({
  label,
  text,
  class: className = "opt-help",
  size = 13,
  placement = "bottom-start",
}: {
  label: string;
  text: string;
  class?: string;
  size?: number;
  placement?: "bottom-start" | "top-start";
}) {
  return (
    <HelpTooltip text={text} placement={placement}>
      {(describedBy) => (
        <button type="button" class={className} aria-label={label} aria-describedby={describedBy}>
          <Icon name="Info" size={size} />
        </button>
      )}
    </HelpTooltip>
  );
}

/** Places an open bubble beside its anchor using `placeBubble` and registers it with LayerStack. */
function useBubble({
  open,
  pinned,
  close,
  id,
  anchor,
  bubble,
  hovered,
  cap,
  placement,
  extraMs,
  deps,
}: {
  open: boolean;
  pinned: boolean;
  close: () => void;
  id: string;
  anchor: { current: HTMLElement | null };
  bubble: { current: HTMLDivElement | null };
  hovered: { current: boolean };
  cap: number;
  placement: "bottom-start" | "top-start";
  extraMs: number;
  deps: unknown[];
}) {
  const closeRef = useRef(close);
  closeRef.current = close;

  useLayoutEffect(() => {
    if (!open) return;
    const target = anchor.current;
    const card = bubble.current;
    if (!target || !card) return;
    const place = () => {
      const width = document.documentElement.clientWidth || window.innerWidth;
      const height = window.innerHeight;
      const anchorRect = target.getBoundingClientRect();
      card.style.maxHeight = `${Math.max(0, Math.min(cap, height - 16))}px`;
      const natural = card.getBoundingClientRect();
      const avoid = collectAvoidRects(target, anchorRect);
      const placed = placeBubble({
        anchor: anchorRect,
        bubble: { width: natural.width, height: natural.height },
        viewport: { width, height },
        avoid,
        preferred: placement,
        gap: 10,
        margin: 8,
        cap,
      });
      card.style.maxHeight = `${placed.maxHeight}px`;
      card.style.left = `${placed.left}px`;
      card.style.top = `${placed.top}px`;
      card.style.visibility = "visible";
      card.dataset.placement = placed.placement;
    };
    place();
    const ro = typeof ResizeObserver === "function" ? new ResizeObserver(place) : null;
    ro?.observe(target);
    ro?.observe(card);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open, cap, placement, ...deps]);

  useEffect(() => {
    if (!open) return;
    const pop = pushLayer({
      id: `tooltip-${id}`,
      kind: "popover",
      modal: false,
      getHost: () => bubble.current,
      dismiss: () => closeRef.current(),
    });
    const other = (event: Event) => {
      if ((event as CustomEvent<string>).detail !== id) closeRef.current();
    };
    const away = (event: PointerEvent) => {
      if (event.target instanceof Node && (bubble.current?.contains(event.target) || anchor.current?.contains(event.target))) return;
      closeRef.current();
    };
    window.addEventListener("markitai:help", other);
    window.addEventListener("pointerdown", away);
    const timer = pinned
      ? null
      : setTimeout(() => {
          if (!hovered.current && !keyboardOn(anchor.current)) closeRef.current();
        }, AUTO_HIDE_MS + extraMs);
    return () => {
      pop();
      if (timer !== null) clearTimeout(timer);
      window.removeEventListener("markitai:help", other);
      window.removeEventListener("pointerdown", away);
    };
  }, [open, pinned, id, extraMs]);
}
