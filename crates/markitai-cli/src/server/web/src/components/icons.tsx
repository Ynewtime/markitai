// One icon family (Phosphor, regular weight) on a 256 grid, drawn in the
// current text colour; the brand mark is drawn here by hand.
import { ICON_PATHS, type IconName } from "./icon-paths.ts";

export function Icon({ name, size = 14 }: { name: IconName; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 256 256" fill="currentColor" aria-hidden="true" focusable="false">
      {ICON_PATHS[name].map((d) => (
        <path key={d} d={d} />
      ))}
    </svg>
  );
}

/** Brand tile: a dark rounded square with a white zigzag M, identical in both themes. */
export function Logo({ size = 24 }: { size?: number }) {
  return (
    <svg class="logo" width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="8" fill="#18181b" />
      <rect class="logo-edge" x="0.5" y="0.5" width="31" height="31" rx="7.5" fill="none" stroke-width="1" />
      <path
        d="M8 23V9L13 17L16 11L19 17L24 9V23"
        stroke="#fff"
        stroke-width="2.5"
        stroke-linecap="round"
        stroke-linejoin="round"
        fill="none"
      />
    </svg>
  );
}

/** Selection-mode toggle glyph: rounded checkbox outline with an inner check mark. */
export function SelectModeIcon({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true" focusable="false">
      <rect x="2" y="2" width="12" height="12" rx="3" stroke="currentColor" stroke-width="1.4" />
      <path d="M5.2 8.2L7.1 10.1L11 6.1" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" />
    </svg>
  );
}

/** Bidirectional vertical scroll-sync glyph for Compare; adds a subtle slash when unlocked. */
export function SyncScrollIcon({ size = 15, synced = true }: { size?: number; synced?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true" focusable="false">
      <path
        d="M5.25 3.25V12.75M5.25 3.25L3.1 5.4M5.25 3.25L7.4 5.4M10.75 12.75V3.25M10.75 12.75L8.6 10.6M10.75 12.75L12.9 10.6"
        stroke="currentColor"
        stroke-width="1.35"
        stroke-linecap="round"
        stroke-linejoin="round"
        opacity={synced ? "1" : "0.55"}
      />
      {!synced && <path d="M2.6 13.4L13.4 2.6" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" />}
    </svg>
  );
}
