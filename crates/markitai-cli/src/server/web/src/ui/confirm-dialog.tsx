// Compact true modal AlertDialog (A1-a + H1) for multi-item irreversible deletions.
// Flush editorial header with close button, unified disclosure drawer listing every
// selected item with status mark, host/path formatting and consistent tabular
// timestamps, and a grounded footer with secondary Cancel initially focused and
// busy-state guards against Escape/backdrop dismissal.
import { createPortal } from "preact/compat";
import { useEffect, useId, useRef, useState } from "preact/hooks";
import { useModal } from "../hooks/use-modal.ts";
import { displayName, fmtDateTime } from "../lib/format.ts";
import { Icon } from "../components/icons.tsx";

export interface ConfirmDialogItem {
  key: string;
  name: string;
  kind: "file" | "url";
  status: "queued" | "running" | "done" | "error";
  timestamp: string | null;
}

function splitUrlDisplay(name: string): { host: string; path: string } | null {
  const shown = displayName(name);
  const slash = shown.indexOf("/");
  if (slash <= 0) return null;
  return { host: shown.slice(0, slash), path: shown.slice(slash) };
}

export function ConfirmDialog({
  open,
  title,
  description,
  inspectLabel,
  irreversibleLabel,
  closeLabel,
  confirmLabel,
  cancelLabel,
  busyLabel,
  items,
  onClose,
  onConfirm,
}: {
  open: boolean;
  title: string;
  description: string;
  inspectLabel: string;
  irreversibleLabel: string;
  closeLabel: string;
  confirmLabel: string;
  cancelLabel: string;
  busyLabel: string;
  items: readonly ConfirmDialogItem[];
  onClose: () => void;
  onConfirm: () => Promise<boolean>;
}) {
  const id = useId();
  const [busy, setBusy] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const busyRef = useRef(false);
  busyRef.current = busy;
  const dialog = useRef<HTMLDivElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLElement | null>(null);

  const close = (returnFocus = true) => {
    if (busyRef.current) return;
    setExpanded(false);
    onClose();
    if (returnFocus) {
      const origin = opener.current;
      requestAnimationFrame(() => {
        if (origin?.isConnected) origin.focus();
      });
    }
  };

  useEffect(() => {
    if (!open) return;
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setExpanded(false);
    requestAnimationFrame(() => cancel.current?.focus());
  }, [open]);

  if (!open) return null;

  return (
    <ConfirmDialogBody
      id={id}
      dialog={dialog}
      cancel={cancel}
      title={title}
      description={description}
      inspectLabel={inspectLabel}
      irreversibleLabel={irreversibleLabel}
      closeLabel={closeLabel}
      confirmLabel={confirmLabel}
      cancelLabel={cancelLabel}
      busyLabel={busyLabel}
      items={items}
      busy={busy}
      expanded={expanded}
      onToggleExpand={() => setExpanded((value) => !value)}
      onClose={() => close(true)}
      onConfirm={async () => {
        if (busyRef.current) return;
        setBusy(true);
        dialog.current?.focus();
        const done = await onConfirm();
        setBusy(false);
        if (done) {
          setExpanded(false);
          onClose();
        } else {
          cancel.current?.focus();
        }
      }}
    />
  );
}

function ConfirmDialogBody({
  id,
  dialog,
  cancel,
  title,
  description,
  inspectLabel,
  irreversibleLabel,
  closeLabel,
  confirmLabel,
  cancelLabel,
  busyLabel,
  items,
  busy,
  expanded,
  onToggleExpand,
  onClose,
  onConfirm,
}: {
  id: string;
  dialog: { current: HTMLDivElement | null };
  cancel: { current: HTMLButtonElement | null };
  title: string;
  description: string;
  inspectLabel: string;
  irreversibleLabel: string;
  closeLabel: string;
  confirmLabel: string;
  cancelLabel: string;
  busyLabel: string;
  items: readonly ConfirmDialogItem[];
  busy: boolean;
  expanded: boolean;
  onToggleExpand: () => void;
  onClose: () => void;
  onConfirm: () => Promise<void>;
}) {
  useModal(dialog, onClose, { isBusy: () => busy });

  return createPortal(
    <div
      class="veil"
      onPointerDown={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div
        ref={dialog}
        id={id}
        tabIndex={-1}
        class="dialog confirm-modal"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-text`}
        aria-busy={busy || undefined}
      >
        <div class="confirm-modal-body">
          <div class="confirm-modal-head">
            <div class="confirm-modal-title-row">
              <h2 id={`${id}-title`} class="confirm-modal-title">
                {title}
              </h2>
              <button type="button" class="icon-btn confirm-modal-close" aria-label={closeLabel} disabled={busy} onClick={onClose}>
                <Icon name="X" size={14} />
              </button>
            </div>
            <p id={`${id}-text`} class="confirm-modal-desc">
              {description}
            </p>
          </div>
          {items.length > 0 && (
            <div class="confirm-drawer">
              <button
                type="button"
                class="confirm-drawer-toggle"
                aria-expanded={expanded}
                disabled={busy}
                onClick={onToggleExpand}
              >
                <span>{inspectLabel}</span>
                <span class={expanded ? "confirm-drawer-caret is-open" : "confirm-drawer-caret"} aria-hidden="true">
                  <Icon name="CaretRight" size={13} />
                </span>
              </button>
              {expanded && (
                <ul class="confirm-inspect-list">
                  {items.map((item) => {
                    const urlParts = item.kind === "url" ? splitUrlDisplay(item.name) : null;
                    const stamp = fmtDateTime(item.timestamp);
                    return (
                      <li key={item.key} class="confirm-inspect-item">
                        <span
                          class={`confirm-inspect-mark${item.status === "error" ? " is-err" : item.status === "done" ? " is-ok" : ""}`}
                          aria-hidden="true"
                        >
                          <Icon name={item.status === "error" ? "X" : item.status === "done" ? "Check" : "Minus"} size={12} />
                        </span>
                        <span class="confirm-inspect-name" title={item.name}>
                          {urlParts ? (
                            <>
                              <span class="confirm-inspect-host">{urlParts.host}</span>
                              {urlParts.path}
                            </>
                          ) : (
                            item.name
                          )}
                        </span>
                        <span class="confirm-inspect-stamp">{stamp}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          )}
        </div>
        <div class="confirm-modal-foot">
          <span class="confirm-modal-note">{irreversibleLabel}</span>
          <div class="confirm-modal-actions">
            <button ref={cancel} type="button" class="btn btn-lg confirm-modal-cancel" disabled={busy} onClick={onClose}>
              {cancelLabel}
            </button>
            <button type="button" class="btn btn-danger btn-lg" disabled={busy} onClick={() => void onConfirm()}>
              {busy ? busyLabel : confirmLabel}
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body,
  );
}
