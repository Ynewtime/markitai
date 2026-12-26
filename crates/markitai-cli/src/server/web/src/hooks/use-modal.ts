// Shared modal behaviour: locks page scroll behind the dialog, moves focus in,
// cycles Tab within the active modal (deferring to any topmost non-modal dialog
// like a confirmation card), and delegates Escape strictly to LayerStack.
import type { RefObject } from "preact";
import { useEffect, useRef } from "preact/hooks";
import { isTopModal, pushLayer, topRegisteredLayer } from "../ui/layer-stack.ts";

const FOCUSABLE = 'button, [href], input, select, textarea, summary, [tabindex]:not([tabindex="-1"])';
let modals = 0;

export function useModal(
  dialog: RefObject<HTMLElement | null>,
  onEscape: () => void,
  options?: { isBusy?: () => boolean },
): void {
  const escape = useRef(onEscape);
  escape.current = onEscape;
  const busy = useRef(options?.isBusy);
  busy.current = options?.isBusy;

  useEffect(() => {
    const id = `modal-${++modals}`;
    const pop = pushLayer({
      id,
      kind: "modal",
      modal: true,
      getHost: () => dialog.current,
      isBusy: () => Boolean(busy.current?.()),
      dismiss: () => escape.current(),
    });
    document.body.classList.add("has-modal");
    dialog.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || !isTopModal(id)) return;
      // If a non-modal dialog layer (e.g. ConfirmPopover or PdfExportCard) sits above
      // this modal, let it manage its own Tab trap instead of pulling focus back.
      const top = topRegisteredLayer();
      if (top && top.id !== id) {
        const host = top.getHost();
        if (host && (host.getAttribute("role") === "alertdialog" || host.getAttribute("role") === "dialog")) {
          return;
        }
      }
      const root = dialog.current;
      if (!root) return;
      const nodes = [...root.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (node) => !node.hasAttribute("disabled") && node.offsetParent !== null,
      );
      const first = nodes[0];
      const last = nodes[nodes.length - 1];
      const active = document.activeElement;
      if (!first || !last) {
        event.preventDefault();
        root.focus();
      } else if (!(active instanceof HTMLElement) || !root.contains(active)) {
        event.preventDefault();
        first.focus();
      } else if (event.shiftKey && (active === first || active === root)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      pop();
      document.removeEventListener("keydown", onKey, true);
      // The veil leaves the document after this cleanup; another may stay open.
      requestAnimationFrame(() => {
        if (!document.querySelector(".veil")) document.body.classList.remove("has-modal");
      });
    };
  }, [dialog]);
}
