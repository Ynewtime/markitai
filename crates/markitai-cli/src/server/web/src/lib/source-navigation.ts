// Unified navigation helper for opening a conversion's source web page.
// Respects the user's global desktop preference ("in_app" right-side browser
// pane vs "system" default browser) while always keeping browsing strictly
// isolated from extraction / retry queues ("browse" intent only).
import { isDesktopRelayAvailable } from "./page-capture.ts";
import type { OpenWebPageMode } from "./relay-session.ts";

export type SourceOpenTarget = "in_app" | "system" | "blocked";

export interface SourceClickEventLike {
  metaKey?: boolean;
  ctrlKey?: boolean;
  shiftKey?: boolean;
  button?: number;
  preventDefault?: () => void;
}

export function isNavigableSourceUrl(url: string | null | undefined): url is string {
  if (typeof url !== "string") return false;
  const trimmed = url.trim();
  if (!trimmed || trimmed.includes("REDACTED")) return false;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export function resolveSourceOpenTarget(
  url: string | null | undefined,
  mode: OpenWebPageMode,
  opts: { relayAvailable: boolean; forceSystem?: boolean },
): SourceOpenTarget {
  if (!isNavigableSourceUrl(url)) return "blocked";
  if (opts.forceSystem) return "system";
  if (opts.relayAvailable && mode === "in_app") return "in_app";
  return "system";
}

export function isForceSystemModifier(event?: SourceClickEventLike | null): boolean {
  if (!event) return false;
  return Boolean(event.metaKey || event.ctrlKey || event.shiftKey || event.button === 1);
}

/**
 * Route a source-page open action according to `mode` and desktop availability.
 *
 * - When called from an `<a href target="_blank">` `onClick`: returns `"in_app"`
 *   after calling `event.preventDefault()` and `openInApp(url)`, or returns
 *   `"system"` WITHOUT preventing default so the anchor opens natively in the
 *   system browser.
 * - When called programmatically (no anchor `event`, e.g. from a menu action):
 *   invokes `openExternal(url)` (defaulting to `window.open`) for `"system"`.
 */
export function dispatchSourcePageOpen(
  url: string | null | undefined,
  mode: OpenWebPageMode,
  handlers: {
    openInApp: (safeUrl: string) => void;
    openExternal?: (safeUrl: string) => void;
    relayAvailable?: boolean;
  },
  event?: SourceClickEventLike | null,
): SourceOpenTarget {
  const relayAvailable = handlers.relayAvailable ?? isDesktopRelayAvailable();
  const target = resolveSourceOpenTarget(url, mode, {
    relayAvailable,
    forceSystem: isForceSystemModifier(event),
  });
  if (target === "blocked" || !isNavigableSourceUrl(url)) {
    event?.preventDefault?.();
    return "blocked";
  }
  const safeUrl = url.trim();
  if (target === "in_app") {
    event?.preventDefault?.();
    handlers.openInApp(safeUrl);
    return "in_app";
  }
  if (!event) {
    if (handlers.openExternal) {
      handlers.openExternal(safeUrl);
    } else if (typeof window !== "undefined") {
      window.open(safeUrl, "_blank", "noopener,noreferrer");
    }
  }
  return "system";
}
