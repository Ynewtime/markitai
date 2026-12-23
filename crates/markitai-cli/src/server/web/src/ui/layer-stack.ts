// Central document-level overlay stack (Stage 1 foundation for unified top-layer
// arbitration and nested portal hosts). Tracks open modals, popovers, menus, and
// sheets in push order so Escape, background shortcut suppression, and portal
// mounting inside modals all consult one authoritative registry.

export type LayerKind = "modal" | "popover" | "menu" | "sheet";

export interface LayerEntry {
  id: string;
  kind: LayerKind;
  modal: boolean;
  /** Element hosting this layer (for modals, nested popovers/tooltips can portal inside it). */
  getHost: () => HTMLElement | null;
  /** Whether an irreversible action is currently in flight (blocks Escape/outside dismiss). */
  isBusy?: () => boolean;
  /** Dismiss this layer (returns focus to its opener when appropriate). */
  dismiss?: () => void;
}

const stack: LayerEntry[] = [];
const listeners = new Set<() => void>();

function notify(): void {
  for (const listener of listeners) listener();
}

/** Register an open layer at the top of the stack; returns its unregister cleanup. */
export function pushLayer(entry: LayerEntry): () => void {
  const existing = stack.findIndex((item) => item.id === entry.id);
  if (existing >= 0) stack.splice(existing, 1);
  stack.push(entry);
  notify();
  return () => {
    const index = stack.findIndex((item) => item.id === entry.id);
    if (index >= 0) {
      stack.splice(index, 1);
      notify();
    }
  };
}

/** Snapshot of layers from bottom to top. */
export function activeLayers(): readonly LayerEntry[] {
  return stack;
}

/** Whether any layer (or any layer matching predicate) is currently open. */
export function hasOpenLayer(predicate?: (entry: LayerEntry) => boolean): boolean {
  return predicate ? stack.some(predicate) : stack.length > 0;
}

/** Topmost registered layer, or null when none are open. */
export function topRegisteredLayer(): LayerEntry | null {
  return stack.length > 0 ? (stack[stack.length - 1] ?? null) : null;
}

/** Whether the given layer ID is currently the topmost layer in the stack. */
export function isTopLayer(id: string): boolean {
  return topRegisteredLayer()?.id === id;
}

/** Whether the given layer ID is currently the topmost modal layer (even when non-modal popovers sit above it). */
export function isTopModal(id: string): boolean {
  for (let i = stack.length - 1; i >= 0; i -= 1) {
    const entry = stack[i];
    if (entry?.modal) return entry.id === id;
  }
  return false;
}

/** Topmost modal's portal host element (falls back to document.body when no modal is open). */
export function topModalHost(): HTMLElement | null {
  for (let i = stack.length - 1; i >= 0; i -= 1) {
    const entry = stack[i];
    if (entry?.modal) {
      const host = entry.getHost();
      if (host?.isConnected) return host;
    }
  }
  return typeof document !== "undefined" ? document.body : null;
}

/** Subscribe to stack changes (for reactive consumers / tests). */
export function onLayerChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Reset stack (tests only). */
export function resetLayersForTest(): void {
  stack.length = 0;
  notify();
}
