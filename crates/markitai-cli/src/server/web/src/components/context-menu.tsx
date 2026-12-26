// Floating context menu triggered by right-clicking a conversion row or batch header.
// Reuses `.menu` styling, viewport clamping, keyboard navigation, and LayerStack dismissal.
import { useEffect, useId, useLayoutEffect, useRef, useState } from "preact/hooks";
import { pushLayer } from "../ui/layer-stack.ts";
import type { MenuAction } from "./action-menu.tsx";
import { Icon } from "./icons.tsx";

export interface ContextMenuProps {
  x: number;
  y: number;
  label: string;
  actions: MenuAction[];
  danger?: { label: string; run: () => void } | null;
  onClose: () => void;
  /** Element to restore keyboard focus to when dismissed with Escape. */
  returnFocusTo?: () => HTMLElement | null;
}

export function ContextMenu({ x, y, label, actions, danger, onClose, returnFocusTo }: ContextMenuProps) {
  const layerId = useId();
  const root = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: x, top: y });

  useLayoutEffect(() => {
    const el = root.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pad = 8;
    const left = Math.max(pad, Math.min(x, window.innerWidth - rect.width - pad));
    const top = Math.max(pad, Math.min(y, window.innerHeight - rect.height - pad));
    setPos({ left, top });
  }, [x, y, actions.length, danger !== null && danger !== undefined]);

  const items = () => [...(root.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not(:disabled)') ?? [])];

  useEffect(() => {
    const pop = pushLayer({
      id: `context-menu-${layerId}`,
      kind: "menu",
      modal: false,
      getHost: () => root.current,
      dismiss: () => {
        const back = returnFocusTo?.() ?? null;
        onClose();
        if (back) requestAnimationFrame(() => back.focus({ preventScroll: true }));
      },
    });
    requestAnimationFrame(() => items()[0]?.focus({ preventScroll: true }));
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Element | null;
      if (!root.current?.contains(target)) onClose();
    };
    const onDismiss = () => onClose();
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("scroll", onDismiss, true);
    window.addEventListener("resize", onDismiss);
    return () => {
      pop();
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("scroll", onDismiss, true);
      window.removeEventListener("resize", onDismiss);
    };
  }, [layerId, onClose]);

  const onKeyDown = (event: KeyboardEvent) => {
    const list = items();
    const index = list.indexOf(document.activeElement as HTMLElement);
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      const back = returnFocusTo?.() ?? null;
      onClose();
      if (back) requestAnimationFrame(() => back.focus({ preventScroll: true }));
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (list.length) list[(index + (event.key === "ArrowDown" ? 1 : list.length - 1)) % list.length]?.focus();
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      if (list.length) list[event.key === "Home" ? 0 : list.length - 1]?.focus();
    } else if (event.key === "Tab") {
      onClose();
    }
  };

  if (!actions.length && !danger) return null;

  const grouped = actions.some((action) => action.group !== undefined);
  const groups: [string, MenuAction[]][] = [];
  for (const action of actions) {
    const group = action.group ?? "";
    const last = groups[groups.length - 1];
    if (last && last[0] === group) last[1].push(action);
    else groups.push([group, [action]]);
  }

  const choose = (run: () => void) => {
    onClose();
    run();
  };

  const renderEntry = (action: MenuAction) => {
    const mark = action.icon ? <Icon name={action.icon} size={15} /> : <span class="menu-gap" aria-hidden="true" />;
    return action.href !== undefined ? (
      <a
        key={action.key}
        role="menuitem"
        tabIndex={-1}
        href={action.href}
        target="_blank"
        rel="noopener noreferrer"
        onClick={(event) => {
          action.onClick?.(event);
          onClose();
        }}
      >
        {mark}
        {action.label}
        {action.hint && <span class="sr-only"> {action.hint}</span>}
      </a>
    ) : (
      <button key={action.key} type="button" role="menuitem" tabIndex={-1} disabled={action.disabled} onClick={() => choose(action.run)}>
        {mark}
        {action.label}
      </button>
    );
  };

  const dangerEntry = danger && (
    <button type="button" role="menuitem" tabIndex={-1} class="is-danger" onClick={() => choose(danger.run)}>
      <Icon name="Trash" size={15} />
      {danger.label}
    </button>
  );

  return (
    <div
      ref={root}
      class="menu context-menu"
      role="menu"
      aria-label={label}
      style={{ left: `${pos.left}px`, top: `${pos.top}px` }}
      onKeyDown={onKeyDown}
      onContextMenu={(event) => event.preventDefault()}
    >
      {grouped
        ? groups.map(([group, entries], at) => (
            <div key={`${group}-${at}`} role="group" class={at > 0 ? "menu-group" : undefined}>
              {entries.map(renderEntry)}
            </div>
          ))
        : actions.map(renderEntry)}
      {danger &&
        (grouped ? (
          <div role="group" class="menu-group">
            {dangerEntry}
          </div>
        ) : (
          dangerEntry
        ))}
    </div>
  );
}
