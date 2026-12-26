// Declarative Preact hook for registering an open overlay (popover, menu, sheet,
// or modal) with the shared LayerStack and optional outside-pointer dismissal.
import { useEffect, useId, useRef } from "preact/hooks";
import { pushLayer, type LayerKind } from "./layer-stack.ts";

export function useLayer({
  open,
  kind,
  modal = false,
  getHost,
  isBusy,
  onDismiss,
  onOutside,
  onOutsideDismiss,
}: {
  open: boolean;
  kind: LayerKind;
  modal?: boolean;
  getHost: () => HTMLElement | null;
  isBusy?: () => boolean;
  onDismiss: () => void;
  /** Optional predicate returning true when a pointerdown target is INSIDE the layer (kept open). */
  onOutside?: (target: Node) => boolean;
  /** Optional handler when dismissed by an outside pointer press (defaults to `onDismiss`). */
  onOutsideDismiss?: () => void;
}): string {
  const id = `layer-${kind}-${useId()}`;
  const hostRef = useRef(getHost);
  hostRef.current = getHost;
  const busyRef = useRef(isBusy);
  busyRef.current = isBusy;
  const dismissRef = useRef(onDismiss);
  dismissRef.current = onDismiss;
  const outsideRef = useRef(onOutside);
  outsideRef.current = onOutside;
  const outsideDismissRef = useRef(onOutsideDismiss);
  outsideDismissRef.current = onOutsideDismiss;

  useEffect(() => {
    if (!open) return;
    const pop = pushLayer({
      id,
      kind,
      modal,
      getHost: () => hostRef.current(),
      isBusy: () => Boolean(busyRef.current?.()),
      dismiss: () => dismissRef.current(),
    });
    const onPointerDown = (event: PointerEvent) => {
      if (!outsideRef.current || busyRef.current?.()) return;
      if (event.target instanceof Node && outsideRef.current(event.target)) return;
      if (outsideDismissRef.current) outsideDismissRef.current();
      else dismissRef.current();
    };
    if (outsideRef.current) {
      document.addEventListener("pointerdown", onPointerDown, true);
    }
    return () => {
      pop();
      document.removeEventListener("pointerdown", onPointerDown, true);
    };
  }, [open, id, kind, modal]);

  return id;
}
