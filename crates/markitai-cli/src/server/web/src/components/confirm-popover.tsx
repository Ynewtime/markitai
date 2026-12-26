// An anchored confirmation for a destructive action. The card portals into the
// topmost modal host (or <body>), flips above its trigger when the space below
// is short, and clamps height so actions remain reachable. Escape (handled by
// LayerStack) or a click elsewhere cancels unless an irreversible action is in
// flight; focus returns to the opener. Controlled mode returns `null` when
// closed so it never inserts a phantom flex child that shifts sibling gaps (P8).
import { createPortal } from "preact/compat";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { isTopLayer, pushLayer, topModalHost } from "../ui/layer-stack.ts";
import { Icon } from "./icons.tsx";

let cards = 0;

export function ConfirmPopover({
  triggerLabel,
  triggerText,
  title,
  description,
  confirmLabel,
  cancelLabel,
  busyLabel,
  disabled = false,
  anchor,
  open: openFromOutside,
  onClose,
  onConfirm,
}: {
  triggerLabel: string;
  /** A visible word instead of the trash icon, for a text-button row. */
  triggerText?: string;
  title: string;
  description: string;
  confirmLabel: string;
  cancelLabel: string;
  busyLabel: string;
  disabled?: boolean;
  /** The element the card anchors to when it is opened from outside. */
  anchor?: () => HTMLElement | null;
  /** Opened by its owner (a menu entry or keyboard shortcut) instead of its own trigger. */
  open?: boolean;
  onClose?: () => void;
  onConfirm: () => Promise<boolean>;
}) {
  const [id] = useState(() => `confirm-${++cards}`);
  const [ownOpen, setOwnOpen] = useState(false);
  const controlled = openFromOutside !== undefined;
  const open = controlled ? openFromOutside : ownOpen;
  const setOpen = (value: boolean | ((previous: boolean) => boolean)) => {
    const next = typeof value === "function" ? value(open) : value;
    if (controlled) {
      if (!next) onClose?.();
    } else setOwnOpen(next);
  };
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  busyRef.current = busy;
  const root = useRef<HTMLSpanElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const card = useRef<HTMLDivElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLElement | null>(null);

  const target = () => anchor?.() ?? trigger.current;
  const close = (returnFocus = true) => {
    setOpen(false);
    if (returnFocus) {
      const origin = opener.current;
      requestAnimationFrame(() => {
        const node = origin?.isConnected ? origin : target();
        if (node?.isConnected) node.focus();
      });
    }
  };
  const closeRef = useRef(close);
  closeRef.current = close;

  const place = useCallback(() => {
    const node = target();
    const box = card.current;
    if (!node || !box) return;
    const rect = node.getBoundingClientRect();
    const margin = 12;
    const gap = 8;
    const width = Math.min(320, window.innerWidth - margin * 2);
    const spaceBelow = window.innerHeight - rect.bottom - gap - margin;
    const spaceAbove = rect.top - gap - margin;
    box.style.maxHeight = "";
    const naturalHeight = box.offsetHeight || 140;
    const below = spaceBelow >= naturalHeight || spaceBelow >= spaceAbove;
    const avail = Math.max(120, Math.floor(below ? spaceBelow : spaceAbove));
    const height = Math.min(naturalHeight, avail);
    const top = below ? Math.min(window.innerHeight - height - margin, rect.bottom + gap) : Math.max(margin, rect.top - height - gap);
    const left = Math.min(window.innerWidth - width - margin, Math.max(margin, rect.right - width));
    box.classList.toggle("is-above", !below);
    box.style.top = `${top}px`;
    box.style.left = `${left}px`;
    box.style.maxHeight = `${avail}px`;
    box.style.visibility = "visible";
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    place();
    const frame = requestAnimationFrame(place);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open, place]);

  useEffect(() => {
    if (!open) return;
    const pop = pushLayer({
      id,
      kind: "popover",
      modal: false,
      getHost: () => card.current,
      isBusy: () => busyRef.current,
      dismiss: () => closeRef.current(),
    });
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : target();
    cancel.current?.focus();
    const away = (event: PointerEvent) => {
      if (busyRef.current) return;
      const anchorEl = target();
      if (event.target instanceof Node && (root.current?.contains(event.target) || card.current?.contains(event.target) || anchorEl?.contains(event.target))) return;
      closeRef.current(false);
    };
    const keys = (event: KeyboardEvent) => {
      // Tab stays inside the card while it is topmost, keeping focus on the card if busy disables both buttons.
      if (event.key === "Tab" && isTopLayer(id) && card.current) {
        const buttons = [...card.current.querySelectorAll<HTMLButtonElement>("button:not(:disabled)")];
        const first = buttons[0];
        const last = buttons[buttons.length - 1];
        if (!first || !last) {
          event.preventDefault();
          card.current.focus();
          return;
        }
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        } else if (!card.current.contains(document.activeElement)) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("pointerdown", away, true);
    document.addEventListener("keydown", keys, true);
    return () => {
      pop();
      document.removeEventListener("pointerdown", away, true);
      document.removeEventListener("keydown", keys, true);
    };
  }, [open, id]);

  const confirm = async () => {
    if (busyRef.current) return;
    setBusy(true);
    card.current?.focus();
    const done = await onConfirm();
    setBusy(false);
    if (done) close(false);
    else cancel.current?.focus();
  };

  const portal = open
    ? createPortal(
        <div
          ref={card}
          id={id}
          tabIndex={-1}
          class="confirm-card"
          role="alertdialog"
          aria-modal="false"
          aria-labelledby={`${id}-title`}
          aria-describedby={`${id}-text`}
          aria-busy={busy || undefined}
          onClick={(event) => event.stopPropagation()}
        >
          <div class="confirm-head">
            <span class="confirm-icon" aria-hidden="true">
              <Icon name="WarningFill" size={16} />
            </span>
            <strong id={`${id}-title`}>{title}</strong>
          </div>
          <p id={`${id}-text`} class="confirm-desc">
            {description}
          </p>
          <div class="confirm-actions">
            <button ref={cancel} type="button" class="btn" disabled={busy} onClick={() => close()}>
              {cancelLabel}
            </button>
            <button type="button" class="btn btn-danger" disabled={busy} onClick={() => void confirm()}>
              {busy ? busyLabel : confirmLabel}
            </button>
          </div>
        </div>,
        topModalHost() ?? document.body,
      )
    : null;

  // Controlled popovers mount no wrapper element so flex/grid parents never get a phantom gap.
  if (controlled) return portal;

  return (
    <span ref={root} class="confirm" onClick={(event) => event.stopPropagation()}>
      <button
        ref={trigger}
        type="button"
        class={triggerText ? "text-btn" : "row-icon is-danger"}
        aria-label={triggerLabel}
        title={triggerText ? undefined : triggerLabel}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        disabled={disabled || busy}
        onClick={() => setOpen((value) => !value)}
      >
        {triggerText ?? <Icon name="Trash" size={14} />}
      </button>
      {portal}
    </span>
  );
}
