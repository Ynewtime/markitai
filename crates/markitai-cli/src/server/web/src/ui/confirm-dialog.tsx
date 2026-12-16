// Compact true modal AlertDialog for multi-item / ambiguous irreversible deletions.
// Shows clear consequence copy, an expandable list of the exact selected items
// (with completion timestamps for duplicate URLs/names), 32px action buttons
// with secondary Cancel initially focused, solid danger Confirm carrying the exact
// item count, and busy-state protection against Escape/backdrop dismissal.
import { createPortal } from "preact/compat";
import { useEffect, useId, useRef, useState } from "preact/hooks";
import { useModal } from "../hooks/use-modal.ts";
import { fmtClock } from "../lib/format.ts";
import type { Locale } from "../i18n/index.ts";
import { Icon } from "../components/icons.tsx";

export interface ConfirmDialogItem {
  key: string;
  name: string;
  finishedAt: string | null;
}

export function ConfirmDialog({
  open,
  locale,
  title,
  description,
  inspectLabel,
  confirmLabel,
  cancelLabel,
  busyLabel,
  items,
  onClose,
  onConfirm,
}: {
  open: boolean;
  locale: Locale;
  title: string;
  description: string;
  inspectLabel: string;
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
      locale={locale}
      dialog={dialog}
      cancel={cancel}
      title={title}
      description={description}
      inspectLabel={inspectLabel}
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
  locale,
  dialog,
  cancel,
  title,
  description,
  inspectLabel,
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
  locale: Locale;
  dialog: { current: HTMLDivElement | null };
  cancel: { current: HTMLButtonElement | null };
  title: string;
  description: string;
  inspectLabel: string;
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

  const nameCounts = new Map<string, number>();
  for (const item of items) nameCounts.set(item.name, (nameCounts.get(item.name) ?? 0) + 1);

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
        <div class="confirm-head">
          <span class="confirm-icon" aria-hidden="true">
            <Icon name="WarningFill" size={16} />
          </span>
          <strong id={`${id}-title`}>{title}</strong>
        </div>
        <p id={`${id}-text`} class="confirm-desc">
          {description}
        </p>
        {items.length > 0 && (
          <div class="confirm-inspect">
            <button
              type="button"
              class="confirm-inspect-toggle"
              aria-expanded={expanded}
              disabled={busy}
              onClick={onToggleExpand}
            >
              <Icon name={expanded ? "CaretDown" : "CaretRight"} size={13} />
              <span>{inspectLabel}</span>
            </button>
            {expanded && (
              <ul class="confirm-inspect-list">
                {items.map((item) => {
                  const dup = (nameCounts.get(item.name) ?? 0) > 1;
                  const stamp = dup && item.finishedAt ? fmtClock(item.finishedAt, locale) : null;
                  return (
                    <li key={item.key} class="confirm-inspect-item">
                      <span class="confirm-inspect-name" title={item.name}>
                        {item.name}
                      </span>
                      {stamp && <span class="confirm-inspect-stamp">{stamp}</span>}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}
        <div class="confirm-actions">
          <button ref={cancel} type="button" class="btn btn-lg" disabled={busy} onClick={onClose}>
            {cancelLabel}
          </button>
          <button type="button" class="btn btn-danger btn-lg" disabled={busy} onClick={() => void onConfirm()}>
            {busy ? busyLabel : confirmLabel}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
