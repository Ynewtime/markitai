// Shared modal behaviour: the page behind stops scrolling, focus moves into
// the dialog, Tab cycles inside it, and Escape closes it, unless a smaller
// layer (a confirmation, the PDF settings card, an open "⋯" menu or the
// contents sheet) is on top and owns both. Registers the modal with the shared
// LayerStack so nested popovers can mount inside the topmost modal host.
import type { RefObject } from "preact";
import { useEffect, useRef } from "preact/hooks";
import { isTopLayer, isTopModal, pushLayer } from "../ui/layer-stack.ts";

const FOCUSABLE = 'button, [href], input, select, textarea, summary, [tabindex]:not([tabindex="-1"])';
let modals = 0;

export const topLayer = (): HTMLElement | null =>
  document.querySelector<HTMLElement>(".confirm-card") ??
  document.querySelector<HTMLElement>(".pdf-card") ??
  document.querySelector<HTMLElement>(".menu") ??
  document.querySelector<HTMLElement>(".toc-sheet");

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
      const layer = topLayer();
      if (event.key === "Escape") {
        if (!isTopLayer(id) || layer !== null) return;
        event.preventDefault();
        event.stopPropagation();
        if (!busy.current?.()) escape.current();
        return;
      }
      if (event.key !== "Tab" || !isTopModal(id)) return;
      const root = layer ?? dialog.current;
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
