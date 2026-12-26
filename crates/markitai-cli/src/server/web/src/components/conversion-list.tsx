// The conversions list (A3): a status glyph, the name and the time per row,
// nothing else. Actions live in the peek window, so rows hold no controls.
// It is an ARIA tree in its flat form: every row is a sibling, and a
// submission of several items is a level-1 row (what was submitted, preset,
// time) followed by its items at level 2; a one-item submission is a single
// level-1 row. Each row is named by its own text. Arrows walk the rows and
// Right/Left open and close a submission; a click, Enter or Space opens the
// window.
// Selection for deleting several (v1.13): every row and submission header has a
// box at its left edge (on phones only in Select mode). Each row then
// carries `aria-checked` (a header is "mixed" while part of its
// items are checked); Space checks the focused row, Shift extends from the last
// one checked, Ctrl/⌘+A checks everything listed, Escape clears and Delete asks
// to delete. Enter still opens. Items still converting cannot be checked.
// The filter row starts with a box over the boxes' column (SelectAll): it
// checks everything listed, or clears once everything is.
import { memo } from "preact/compat";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { normalizeJobLabel } from "../api/client.ts";
import type { Dict } from "../i18n/index.ts";
import { checkState, counts, deletable, isGroup, jobKey, navigationOrder, presetOf, submissionDurationMs, submissionLabel, type CheckState, type ConvJob, type Submission } from "../lib/conversions.ts";
import { fmtDateTime, timestampMs } from "../lib/format.ts";
import { isImeKey } from "../lib/keys.ts";
import { groupNotices, rowWarnings, rowEntries } from "../lib/notices.ts";
import type { SessionItem } from "../lib/session.ts";
import { NameText } from "./file-name.tsx";
import { Duration, glyphOf, StatusGlyph, statusWord, useElapsed } from "./item-bits.tsx";
import { HelpTooltip } from "./help-tooltip.tsx";
import { Icon } from "./icons.tsx";

export const rowId = (key: string): string => `row-${key.replace(/[^\w-]/g, "-")}`;

/** A row's box: null when nothing can be selected (a phone outside Select mode). */
export type Check = CheckState | null;

function CheckBox({ check, label }: { check: Check; label: string }) {
  if (check === null) return null;
  return (
    <span class={`row-check is-${check}`} aria-hidden="true" title={check === "locked" ? label : undefined}>
      {check === "on" && <Icon name="Check" size={11} />}
      {check === "mixed" && <span class="check-dash" />}
    </span>
  );
}

/** The box over the rows' boxes: a checkbox for everything listed, "mixed" while part of it is checked. */
export function SelectAll({ t, state, onToggle }: { t: Dict; state: CheckState; onToggle: () => void }) {
  const locked = state === "locked";
  return (
    <button
      type="button"
      role="checkbox"
      class={`row-check select-all is-${locked ? "off" : state}`}
      aria-checked={state === "mixed" ? "mixed" : state === "on"}
      aria-label={t.selectAllListed}
      title={t.selectAllListed}
      disabled={locked}
      onClick={onToggle}
    >
      {state === "on" && <Icon name="Check" size={11} />}
      {state === "mixed" && <span class="check-dash" />}
    </button>
  );
}

/** What a row's warning mark says on hover, focus or tap: its notices, in the words of the details view. */
function warningLines(t: Dict, item: SessionItem): string[] {
  const entries = rowEntries(item);
  return groupNotices(entries).map((group) => t.noticeTitle(group.kind, group.count, group.models, group.sample, group.pages));
}

function groupTimestamp(job: ConvJob, items: SessionItem[]): string | null {
  if (job.finishedAt) return job.finishedAt;
  let latest: string | null = null;
  let latestMs: number | null = null;
  for (const item of items) {
    const ms = timestampMs(item.finishedAt);
    if (ms !== null && (latestMs === null || ms > latestMs)) {
      latestMs = ms;
      latest = item.finishedAt;
    }
  }
  return latest ?? job.createdAt;
}

const Row = memo(function Row({
  t,
  item,
  fallbackAt,
  selected,
  contextActive,
  focusable,
  level,
  position,
  size,
  check,
}: {
  t: Dict;
  item: SessionItem;
  fallbackAt: string | null;
  selected: boolean;
  contextActive: boolean;
  focusable: boolean;
  level: number;
  position: number;
  size: number;
  check: Check;
}) {
  const glyph = glyphOf(item);
  const shown = rowWarnings(item.warnings);
  const warnings = useMemo(() => warningLines(t, item), [t, item.warnings]);
  const elapsed = useElapsed(item.status === "running" ? item.startedAt : null);
  const durText =
    glyph === "running"
      ? elapsed === null
        ? "-"
        : <Duration t={t} ms={elapsed} />
      : glyph === "done" || glyph === "retained"
        ? item.durationMs === null
          ? "-"
          : <Duration t={t} ms={item.durationMs} />
        : glyph === "failed"
          ? item.durationMs !== null
            ? <Duration t={t} ms={item.durationMs} />
            : statusWord(t, glyph)
          : statusWord(t, glyph);
  const durTitle =
    glyph === "queued" || glyph === "stopped" || glyph === "skipped" || (glyph === "failed" && item.durationMs === null)
      ? statusWord(t, glyph)
      : undefined;
  const timeText = item.status === "running" || item.status === "queued" ? "-" : fmtDateTime(item.finishedAt ?? fallbackAt);
  return (
    <li
      id={rowId(item.key)}
      role="treeitem"
      aria-level={level}
      aria-posinset={position}
      aria-setsize={size}
      aria-selected={selected}
      aria-checked={check === null || check === "locked" ? undefined : check === "on"}
      tabIndex={focusable ? 0 : -1}
      data-key={item.key}
      class={`row is-${glyph}${level > 1 ? " is-child" : ""}${selected ? " is-selected" : ""}${contextActive ? " is-context" : ""}${check === "on" ? " is-checked" : ""}${check !== null ? " has-check" : ""}`}
    >
      <CheckBox check={check} label={t.selectBusy} />
      <StatusGlyph glyph={glyph} label={statusWord(t, glyph)} />
      <span class="row-name">
        <NameText name={item.name} kind={item.kind} />
        {shown.length > 0 && (
          // A press here shows the warnings instead of opening or toggling the row.
          <span
            class="warn-wrap"
            onClick={(event) => event.stopPropagation()}
            onDblClick={(event) => event.stopPropagation()}
            onKeyDown={(event) => {
              if (event.key === " " || event.key === "Enter" || event.key === "Delete" || event.key === "Backspace") event.stopPropagation();
            }}
          >
            <HelpTooltip text={`${t.itemWarnings(shown.length)}: ${warnings.join(" ")}`} lines={warnings} disabled>
              {() => (
                <span class="warn-mark">
                  <Icon name="Warning" size={12} />
                  <span aria-hidden="true">{shown.length}</span>
                </span>
              )}
            </HelpTooltip>
          </span>
        )}
      </span>
      <span class="row-dur" title={durTitle}>{durText}</span>
      <span class="row-time">{timeText}</span>
    </li>
  );
});

export function ConversionList({
  t,
  list,
  collapsed,
  selected,
  contextKey = null,
  labelWords,
  onSelect,
  onToggle,
  onOpen,
  onContextMenu,
  renameRequest = null,
  checked,
  selecting,
  tapChecks,
  onCheck,
  onCheckAll,
  onClearChecks,
  onExitSelect,
  onDeleteChecked,
  onRenameGroup,
}: {
  t: Dict;
  list: Submission[];
  collapsed: ReadonlySet<string>;
  selected: string | null;
  /** Row currently targeted by the right-click context menu. */
  contextKey?: string | null;
  labelWords: Parameters<typeof submissionLabel>[2];
  onSelect: (key: string, from: "pointer" | "keyboard") => void;
  onToggle: (jobId: string, open?: boolean) => void;
  onOpen: (key: string) => void;
  /** Right-click on a conversion item or batch header row. */
  onContextMenu?: (key: string, event: MouseEvent) => void;
  /** External request (from context menu) to start inline rename for a batch. */
  renameRequest?: { jobId: string; seq: number } | null;
  /** Item keys checked for deleting. */
  checked: ReadonlySet<string>;
  /** Rows show their boxes. */
  selecting: boolean;
  /** A tap anywhere on a row checks it instead of opening it. */
  tapChecks: boolean;
  onCheck: (keys: string[], on: boolean) => void;
  onCheckAll: () => void;
  onClearChecks: () => void;
  onExitSelect?: () => void;
  onDeleteChecked: () => void;
  /** Set or clear a batch submission's display label (`PATCH /api/jobs/{id}`). */
  onRenameGroup?: (jobId: string, label: string | null) => Promise<boolean>;
}) {
  const root = useRef<HTMLUListElement>(null);
  const renameInput = useRef<HTMLInputElement>(null);
  const renameSettled = useRef(false);
  const renameEpoch = useRef(0);
  const [editingJob, setEditingJob] = useState<string | null>(null);
  const [draftLabel, setDraftLabel] = useState("");
  const [savingRename, setSavingRename] = useState(false);

  const startRename = (jobId: string, current: string | null) => {
    if (savingRename) return;
    renameEpoch.current += 1;
    renameSettled.current = false;
    setEditingJob(jobId);
    setDraftLabel(current ?? "");
    requestAnimationFrame(() => {
      const el = renameInput.current;
      el?.focus();
      el?.select();
    });
  };
  const cancelRename = (jobId?: string) => {
    renameEpoch.current += 1;
    renameSettled.current = true;
    setEditingJob(null);
    setDraftLabel("");
    if (jobId) requestAnimationFrame(() => document.getElementById(rowId(jobKey(jobId)))?.focus({ preventScroll: true }));
  };
  const commitRename = async (jobId: string, original: string | null, restoreFocus = true) => {
    if (!onRenameGroup || savingRename || renameSettled.current) return;
    const epoch = renameEpoch.current;
    renameSettled.current = true;
    const cleaned = normalizeJobLabel(draftLabel);
    if (cleaned === normalizeJobLabel(original)) {
      if (renameEpoch.current === epoch) {
        setEditingJob(null);
        setDraftLabel("");
        if (restoreFocus) requestAnimationFrame(() => document.getElementById(rowId(jobKey(jobId)))?.focus({ preventScroll: true }));
      }
      return;
    }
    setSavingRename(true);
    try {
      const ok = await onRenameGroup(jobId, cleaned);
      if (renameEpoch.current !== epoch) return;
      if (ok) {
        setEditingJob(null);
        setDraftLabel("");
        if (restoreFocus) requestAnimationFrame(() => document.getElementById(rowId(jobKey(jobId)))?.focus({ preventScroll: true }));
      } else {
        renameSettled.current = false;
      }
    } finally {
      setSavingRename(false);
    }
  };
  useEffect(() => {
    if (!renameRequest || !onRenameGroup) return;
    const target = list.find((s) => isGroup(s) && s.job.jobId === renameRequest.jobId);
    if (target) startRename(target.job.jobId, target.job.label);
  }, [renameRequest?.seq]);

  const order = navigationOrder(list, collapsed);
  const [cursor, setCursor] = useState<string | null>(null);
  const focusKey =
    cursor !== null && order.includes(cursor)
      ? cursor
      : selected !== null && order.includes(selected)
        ? selected
        : (order[0] ?? null);
  useEffect(() => {
    if (selected !== null) setCursor(selected);
  }, [selected]);

  // A selection made elsewhere (the preview's previous/next) keeps its row in view.
  useEffect(() => {
    if (selected === null) return;
    document.getElementById(rowId(selected))?.scrollIntoView?.({ block: "nearest" });
  }, [selected]);

  // The keys a row's box stands for: an item itself, or a submission's items that can be deleted.
  const itemsOf = (key: string): SessionItem[] => {
    if (key.startsWith("job:")) return list.find((submission) => isGroup(submission) && jobKey(submission.job.jobId) === key)?.shown ?? [];
    for (const submission of list) {
      const item = submission.shown.find((candidate) => candidate.key === key);
      if (item) return [item];
    }
    return [];
  };
  const checkOf = (items: SessionItem[]): Check => (selecting ? checkState(items, checked) : null);
  // Shift extends from the last row checked, over the rows in view order.
  const [anchor, setAnchor] = useState<string | null>(null);
  const toggle = (key: string, extend: boolean) => {
    const items = itemsOf(key).filter(deletable);
    if (!items.length) return;
    if (extend && anchor !== null && order.includes(anchor)) {
      const [from, to] = [order.indexOf(anchor), order.indexOf(key)].sort((a, b) => a - b);
      const span = order.slice(from, (to ?? from) + 1).flatMap((member) => itemsOf(member).filter(deletable));
      onCheck(
        span.map((item) => item.key),
        true,
      );
    } else {
      const state = checkOf(items);
      onCheck(
        items.map((item) => item.key),
        state !== "on",
      );
    }
    setAnchor(key);
  };

  const move = (key: string | undefined) => {
    if (key === undefined) return;
    setCursor(key);
    requestAnimationFrame(() => document.getElementById(rowId(key))?.focus({ preventScroll: false }));
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const origin = event.target as Element | null;
    if (origin?.closest?.(".warn-wrap, .group-rename-sizer, button, a, input, select, textarea")) return;
    const row = origin?.closest?.("[data-key]");
    const key = row?.getAttribute("data-key");
    if (!key || event.altKey) return;
    if (event.ctrlKey || event.metaKey) {
      if (selecting && event.key.toLowerCase() === "a" && !event.shiftKey) {
        event.preventDefault();
        onCheckAll();
      }
      return;
    }
    const index = order.indexOf(key);
    const group = key.startsWith("job:") ? key.slice(4) : null;
    const parent = list.find((submission) => isGroup(submission) && submission.shown.some((item) => item.key === key));
    switch (event.key) {
      case "ArrowDown":
        move(order[index + 1]);
        break;
      case "ArrowUp":
        move(order[index - 1]);
        break;
      case "Home":
        move(order[0]);
        break;
      case "End":
        move(order[order.length - 1]);
        break;
      case "ArrowRight":
        if (group === null) return;
        if (collapsed.has(group)) onToggle(group, true);
        else move(order[index + 1]);
        break;
      case "ArrowLeft":
        if (group !== null && !collapsed.has(group)) onToggle(group, false);
        else if (parent) move(jobKey(parent.job.jobId));
        else return;
        break;
      case "Enter":
        if (group !== null) onToggle(group);
        else onSelect(key, "keyboard");
        break;
      case " ":
        if (selecting) toggle(key, event.shiftKey);
        else onSelect(key, "keyboard");
        break;
      case "F2":
        if (group !== null && onRenameGroup) {
          const target = list.find((s) => isGroup(s) && s.job.jobId === group);
          if (target) startRename(group, target.job.label);
        } else return;
        break;
      case "Escape":
        if (checked.size > 0) onClearChecks();
        else if (selecting && onExitSelect) onExitSelect();
        else return;
        break;
      case "Delete":
      case "Backspace":
        if (!checked.size) return;
        onDeleteChecked();
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  return (
    <ul
      ref={root}
      class={selecting ? "conv-list is-selecting" : "conv-list"}
      role="tree"
      aria-label={t.itemsAria}
      onKeyDown={onKeyDown}
      onClick={(event) => {
        const target = event.target as Element | null;
        if (target?.closest?.(".group-rename-sizer") || target?.closest?.(".group-rename-btn")) return;
        const row = target?.closest?.("[data-key]");
        const key = row?.getAttribute("data-key");
        if (!key) return;
        if (selecting && (tapChecks || (event.target as Element).closest(".row-check"))) {
          if (tapChecks && key.startsWith("job:") && (event.target as Element).closest(".group-caret")) {
            onToggle(key.slice(4));
            return;
          }
          toggle(key, event.shiftKey);
          return;
        }
        // A click on a submission's header row selects it; its items handle their own.
        if (key.startsWith("job:")) {
          if ((event.target as Element).closest(".group-caret")) {
            onToggle(key.slice(4));
            return;
          }
        }
        onSelect(key, "pointer");
      }}
      onDblClick={(event) => {
        const target = event.target as Element | null;
        if (tapChecks || target?.closest?.(".row-check") || target?.closest?.(".group-rename-sizer") || target?.closest?.(".group-rename-btn")) return;
        const key = target?.closest?.("[data-key]")?.getAttribute("data-key");
        if (key && !key.startsWith("job:")) onOpen(key);
      }}
      onContextMenu={(event) => {
        if (!onContextMenu) return;
        const target = event.target as Element | null;
        if (target?.closest?.(".group-rename-sizer")) return;
        const key = target?.closest?.("[data-key]")?.getAttribute("data-key");
        if (!key) return;
        event.preventDefault();
        onContextMenu(key, event);
      }}
    >
      {list.map((submission, index) => {
        const position = index + 1;
        if (!isGroup(submission)) {
          const fallbackAt = submission.job.finishedAt ?? submission.job.createdAt;
          return submission.shown.map((item) => (
            <Row
              key={item.key}
              t={t}
              item={item}
              fallbackAt={fallbackAt}
              selected={selected === item.key}
              contextActive={contextKey === item.key}
              focusable={focusKey === item.key}
              level={1}
              position={position}
              size={list.length}
              check={checkOf([item])}
            />
          ));
        }
        const job = submission.job;
        const key = jobKey(job.jobId);
        const open = !collapsed.has(job.jobId);
        const label = submissionLabel(job, submission.items, labelWords);
        const preset = presetOf(job.options);
        const tally = counts(submission.items);
        const running = tally.running + tally.queued;
        const settled = submission.items.length - running;
        const failed = tally.failed;
        const durMs = running > 0 ? null : submissionDurationMs(job, submission.items);
        const groupAt = groupTimestamp(job, submission.items);
        const check = checkOf(submission.shown);
        return [
          <li
            key={key}
            id={rowId(key)}
            role="treeitem"
            aria-level={1}
            aria-posinset={position}
            aria-setsize={list.length}
            aria-expanded={open}
            aria-selected={selected === key}
            aria-checked={check === null || check === "locked" ? undefined : check === "mixed" ? "mixed" : check === "on"}
            tabIndex={focusKey === key ? 0 : -1}
            data-key={key}
            class={`group-head${open ? " is-open" : ""}${selected === key ? " is-selected" : ""}${contextKey === key ? " is-context" : ""}${check === "on" ? " is-checked" : ""}${check !== null ? " has-check" : ""}`}
          >
            <CheckBox check={check} label={t.selectBusy} />
            <span class="group-caret" aria-hidden="true">
              <Icon name={open ? "CaretDown" : "CaretRight"} size={14} />
            </span>
            <span class={editingJob === job.jobId ? "group-label is-editing" : "group-label"}>
              {editingJob === job.jobId ? (
                <>
                  {(() => {
                    const fallback = submissionLabel({ ...job, label: null }, submission.items, labelWords);
                    return (
                      <span
                        class="group-rename-sizer"
                        data-value={draftLabel || fallback}
                        onClick={(event) => event.stopPropagation()}
                        onMouseDown={(event) => event.stopPropagation()}
                      >
                        <input
                          ref={renameInput}
                          type="text"
                          class="group-rename-input"
                          value={draftLabel}
                          placeholder={fallback}
                          aria-label={t.batchNameAria}
                          disabled={savingRename}
                          onInput={(event) => {
                            const chars = Array.from(event.currentTarget.value);
                            setDraftLabel(chars.length > 120 ? chars.slice(0, 120).join("") : event.currentTarget.value);
                          }}
                          onBlur={() => void commitRename(job.jobId, job.label, false)}
                          onKeyDown={(event) => {
                            if (isImeKey(event)) return;
                            if (event.key === "Escape") {
                              event.preventDefault();
                              event.stopPropagation();
                              cancelRename(job.jobId);
                            } else if (event.key === "Enter") {
                              event.preventDefault();
                              event.stopPropagation();
                              void commitRename(job.jobId, job.label, true);
                            }
                          }}
                        />
                      </span>
                    );
                  })()}
                  {preset && <span class="group-meta"> · {t.presetName(preset)}</span>}
                </>
              ) : (
                <>
                  <b class="group-title-text">{label}</b>
                  {preset && <span class="group-meta"> · {t.presetName(preset)}</span>}
                  {failed > 0 && <span class="group-failed"> · {t.failedCount(failed)}</span>}
                  {onRenameGroup && (
                    <button
                      type="button"
                      class="group-rename-btn"
                      aria-label={t.renameBatch}
                      title={t.renameBatch}
                      onClick={(event) => {
                        event.stopPropagation();
                        startRename(job.jobId, job.label);
                      }}
                    >
                      <Icon name="PencilSimple" size={12} />
                    </button>
                  )}
                </>
              )}
              {running > 0 && <span class="sr-only"> · {t.groupProgress(settled, submission.items.length)}</span>}
            </span>
            <span class="group-dur">{running > 0 ? `${settled}/${submission.items.length}` : durMs !== null ? <Duration t={t} ms={durMs} /> : "-"}</span>
            <span class="group-time">{running > 0 ? "-" : fmtDateTime(groupAt)}</span>
          </li>,
          ...(open
            ? submission.shown.map((item, child) => (
                <Row
                  key={item.key}
                  t={t}
                  item={item}
                  fallbackAt={groupAt}
                  selected={selected === item.key}
                  contextActive={contextKey === item.key}
                  focusable={focusKey === item.key}
                  level={2}
                  position={child + 1}
                  size={submission.shown.length}
                  check={checkOf([item])}
                />
              ))
            : []),
        ];
      })}
    </ul>
  );
}
