// Desktop native update event handling (`markitai:check-updates`) and install trigger.
// In Desktop `--supervised` mode, the native host performs update checks and DMG installs
// and pushes phase events back onto `markitai:check-updates`.
import type { Note } from "../components/notes.tsx";
import type { Dict } from "../i18n/index.ts";
import { checkText, checkView, notesFor } from "./update.ts";

export interface DesktopUpdateWindow {
  webkit?: {
    messageHandlers?: {
      markitaiUpdate?: {
        postMessage: (message: { action: "check" } | { action: "install" | "restart"; version: string }) => void;
      };
    };
  };
  dispatchEvent?: (event: Event) => boolean;
}

/** Whether the native desktop WKWebView updater bridge is present. */
export function hasDesktopUpdateBridge(
  win: DesktopUpdateWindow | undefined = typeof window !== "undefined" ? (window as unknown as DesktopUpdateWindow) : undefined,
): boolean {
  return Boolean(win?.webkit?.messageHandlers?.markitaiUpdate);
}

/** Request a manual update check from the native desktop host. */
export function triggerDesktopCheck(
  win: DesktopUpdateWindow | undefined = typeof window !== "undefined" ? (window as unknown as DesktopUpdateWindow) : undefined,
): void {
  try {
    win?.webkit?.messageHandlers?.markitaiUpdate?.postMessage({ action: "check" });
  } catch {
    /* Non-WKWebView hosts listen for `markitai:request-update-check` below. */
  }
  if (typeof CustomEvent === "function" && win?.dispatchEvent) {
    win.dispatchEvent(new CustomEvent("markitai:request-update-check"));
  }
}

/** Invoke the native desktop updater for `version` (WKWebView message handler + CustomEvent fallback). */
export function triggerDesktopInstall(
  version: string,
  win: DesktopUpdateWindow | undefined = typeof window !== "undefined" ? (window as unknown as DesktopUpdateWindow) : undefined,
): void {
  try {
    win?.webkit?.messageHandlers?.markitaiUpdate?.postMessage({ action: "install", version });
  } catch {
    /* Non-WKWebView hosts listen for `markitai:install-update` below. */
  }
  if (typeof CustomEvent === "function" && win?.dispatchEvent) {
    win.dispatchEvent(new CustomEvent("markitai:install-update", { detail: { version } }));
  }
}

/** Confirm restart into the staged desktop update `version`. */
export function triggerDesktopRestart(
  version: string,
  win: DesktopUpdateWindow | undefined = typeof window !== "undefined" ? (window as unknown as DesktopUpdateWindow) : undefined,
): void {
  try {
    win?.webkit?.messageHandlers?.markitaiUpdate?.postMessage({ action: "restart", version });
  } catch {
    /* Non-WKWebView hosts listen for `markitai:restart-update` below. */
  }
  if (typeof CustomEvent === "function" && win?.dispatchEvent) {
    win.dispatchEvent(new CustomEvent("markitai:restart-update", { detail: { version } }));
  }
}

export type DesktopUpdateOutcome =
  | { kind: "note"; note: Note; armTimer: boolean }
  | { kind: "cancel" }
  | { kind: "ignore" };

const trimStr = (value: unknown): string => (typeof value === "string" ? value.trim() : "");

/** Translate a native desktop `markitai:check-updates` event payload into a toast state. */
export function resolveDesktopUpdateEvent(
  detail: Record<string, unknown>,
  ctx: {
    words: Dict;
    running: string;
    sourceUrl: string;
    compareSemver: (a: string, b: string) => number;
    onInstall: (version: string) => void;
    onRestart?: (version: string) => void;
    now?: number;
  },
): DesktopUpdateOutcome {
  const { words, sourceUrl, compareSemver, onInstall, onRestart } = ctx;
  const phase = detail.phase;
  const latest = trimStr(detail.latest);

  if (phase === "checking") {
    return {
      kind: "note",
      armTimer: true,
      note: { id: "update-check", tone: "progress", busy: true, line: true, text: words.updChecking },
    };
  }

  if (phase === "result") {
    const fallbackCurrent = trimStr(detail.current);
    const running = ctx.running || fallbackCurrent;
    const rawNotes = typeof detail.notesUrl === "string" ? detail.notesUrl : "";
    const safeNotes = /^https?:\/\//.test(rawNotes) ? rawNotes : latest ? notesFor(sourceUrl, latest) : sourceUrl;
    if (latest && (!running || compareSemver(latest, running) > 0)) {
      if (detail.canInstall === true) {
        return {
          kind: "note",
          armTimer: false,
          note: {
            id: "update-check",
            tone: "success",
            line: true,
            sticky: true,
            text: words.updAvailable(latest),
            action: { label: words.updNow, primary: true, run: () => onInstall(latest) },
            ...(safeNotes ? { secondaryAction: { label: words.updNotes, href: safeNotes } } : {}),
          },
        };
      }
      return {
        kind: "note",
        armTimer: false,
        note: {
          id: "update-check",
          tone: "success",
          line: true,
          sticky: true,
          text: words.updAvailable(latest),
          action: { label: words.updDownload, href: safeNotes },
        },
      };
    }
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "success", line: true, text: words.updLatest(running || latest) },
    };
  }

  if (phase === "downloading") {
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "progress", busy: true, line: true, text: words.updDesktopDownloading(latest) },
    };
  }

  if (phase === "verifying") {
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "progress", busy: true, line: true, text: words.updDesktopVerifying },
    };
  }

  if (phase === "installing") {
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "progress", busy: true, line: true, text: words.updDesktopInstalling },
    };
  }

  if (phase === "ready") {
    return {
      kind: "note",
      armTimer: false,
      note: {
        id: "update-check",
        tone: "success",
        line: true,
        sticky: true,
        text: words.updDesktopReady(latest),
        ...(onRestart ? { action: { label: words.updDesktopRestartNow, primary: true, run: () => onRestart(latest) } } : {}),
      },
    };
  }

  if (phase === "downloaded") {
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "success", sticky: true, text: words.updDesktopDownloaded(latest) },
    };
  }

  if (phase === "limited") {
    const retryAt = typeof detail.retryAt === "string" && detail.retryAt ? detail.retryAt : null;
    const limited = retryAt ? checkView({ kind: "limited", retryAt }, false, null, ctx.now ?? Date.now()) : { phase: "rest" as const };
    const text = checkText(words, limited) ?? words.updErrOffline("github.com");
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "warning", line: true, text },
    };
  }

  if (phase === "error") {
    const rawMessage = trimStr(detail.message);
    const rawDetail = trimStr(detail.detail);
    const rawError = trimStr(detail.error);
    if (rawMessage || rawDetail || rawError) {
      const text = rawMessage || rawError || rawDetail;
      const extraDetail = rawDetail && rawDetail !== text ? rawDetail : undefined;
      return {
        kind: "note",
        armTimer: false,
        note: { id: "update-check", tone: "error", line: !extraDetail, text, ...(extraDetail ? { detail: extraDetail } : {}) },
      };
    }
    const host = trimStr(detail.host) || "github.com";
    return {
      kind: "note",
      armTimer: false,
      note: { id: "update-check", tone: "error", line: true, text: words.updErrOffline(host) },
    };
  }

  if (phase === "cancel") {
    return { kind: "cancel" };
  }

  return { kind: "ignore" };
}
