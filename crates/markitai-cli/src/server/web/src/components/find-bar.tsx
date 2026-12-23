// Floating in-page Find bar for MarkdownView (Preview and Compare: Rendered, Source, Diff).
// Registers with LayerStack while open so Escape closes only the Find bar instead of the
// enclosing Peek modal.
import type { RefObject } from "preact";
import { useEffect, useId, useRef } from "preact/hooks";
import type { Dict } from "../i18n/index.ts";
import { isTopLayer, pushLayer } from "../ui/layer-stack.ts";
import { Icon } from "./icons.tsx";

export function FindBar({
  t,
  query,
  caseSensitive,
  count,
  truncated,
  activeIndex,
  inputRef,
  onQuery,
  onToggleCase,
  onPrev,
  onNext,
  onClose,
}: {
  t: Dict;
  query: string;
  caseSensitive: boolean;
  count: number;
  truncated: boolean;
  activeIndex: number;
  inputRef: RefObject<HTMLInputElement | null>;
  onQuery: (value: string) => void;
  onToggleCase: () => void;
  onPrev: () => void;
  onNext: () => void;
  onClose: () => void;
}) {
  const barRef = useRef<HTMLDivElement>(null);
  const layerId = `find-bar-${useId()}`;
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    const pop = pushLayer({
      id: layerId,
      kind: "popover",
      modal: false,
      getHost: () => barRef.current,
      dismiss: () => closeRef.current(),
    });
    const onEscape = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) return;
      if (event.key !== "Escape" || !isTopLayer(layerId)) return;
      event.preventDefault();
      event.stopPropagation();
      event.stopImmediatePropagation();
      closeRef.current();
    };
    document.addEventListener("keydown", onEscape, true);
    return () => {
      pop();
      document.removeEventListener("keydown", onEscape, true);
    };
  }, [layerId]);

  const hasQuery = query.length > 0;
  const empty = hasQuery && count === 0;
  const statusText = !hasQuery
    ? ""
    : count === 0
      ? t.findNoMatch
      : t.findCount(activeIndex + 1, count, truncated);

  return (
    <div ref={barRef} class="find-bar" role="search" aria-label={t.findInputLabel}>
      <span class="find-bar-icon" aria-hidden="true">
        <Icon name="MagnifyingGlass" size={14} />
      </span>
      <input
        ref={inputRef}
        type="text"
        class="find-input"
        value={query}
        placeholder={t.findPlaceholder}
        aria-label={t.findInputLabel}
        spellcheck={false}
        autoComplete="off"
        onInput={(event) => onQuery(event.currentTarget.value)}
        onKeyDown={(event) => {
          if (event.isComposing || event.keyCode === 229) return;
          if (event.key === "Enter") {
            event.preventDefault();
            if (event.shiftKey) onPrev();
            else onNext();
          } else if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            closeRef.current();
          }
        }}
      />
      {hasQuery && (
        <span class={empty ? "find-count is-empty" : "find-count"} aria-live="polite">
          {statusText}
        </span>
      )}
      <button
        type="button"
        class={caseSensitive ? "find-case is-on" : "find-case"}
        aria-pressed={caseSensitive}
        aria-label={t.findCaseSensitive}
        title={t.findCaseSensitive}
        onClick={onToggleCase}
      >
        Aa
      </button>
      <span class="find-sep" aria-hidden="true" />
      <button
        type="button"
        class="icon-btn find-btn"
        aria-label={t.findPrev}
        title={t.findPrev}
        disabled={count === 0}
        onClick={onPrev}
      >
        <Icon name="CaretUp" size={14} />
      </button>
      <button
        type="button"
        class="icon-btn find-btn"
        aria-label={t.findNext}
        title={t.findNext}
        disabled={count === 0}
        onClick={onNext}
      >
        <Icon name="CaretDown" size={14} />
      </button>
      <button
        type="button"
        class="icon-btn find-btn"
        aria-label={t.findClose}
        title={t.findClose}
        onClick={onClose}
      >
        <Icon name="X" size={14} />
      </button>
    </div>
  );
}
