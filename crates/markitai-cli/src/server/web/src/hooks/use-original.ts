// An item's original descriptor (`GET …/original`), read once per item and
// shared by Compare and Preview's Files. For URL items whose original was not
// kept, Compare can trigger on-demand capture (`POST …/original/capture`).
// Capture state (in-flight promises, settled descriptors, and errors) lives at
// module scope keyed by item + finishedAt so switching tabs or items while a
// capture is running never drops the loading state, never fires duplicate
// concurrent requests, and preserves failure messages until retried or rerun.
import { useCallback, useEffect, useState } from "preact/hooks";
import { captureOriginal, fetchOriginal } from "../api/client.ts";
import type { OriginalDescriptor } from "../api/types.ts";
import { shouldAutoCaptureOriginal } from "../lib/compare.ts";
import type { SessionItem } from "../lib/session.ts";

const descriptors = new Map<string, OriginalDescriptor>();
const captureAttempted = new Set<string>();
const captureErrors = new Map<string, unknown>();
const inFlightCaptures = new Map<string, Promise<OriginalDescriptor>>();
const listeners = new Map<string, Set<() => void>>();

function notify(key: string): void {
  const subs = listeners.get(key);
  if (!subs) return;
  for (const fn of subs) fn();
}

function subscribe(key: string, fn: () => void): () => void {
  let subs = listeners.get(key);
  if (!subs) {
    subs = new Set();
    listeners.set(key, subs);
  }
  subs.add(fn);
  return () => {
    subs.delete(fn);
    if (subs.size === 0) listeners.delete(key);
  };
}

/** Snapshot of cached original/capture state for `key` (also exported for tests). */
export function getOriginalSnapshot(key: string): {
  descriptor: OriginalDescriptor | null;
  capturing: boolean;
  captureError: unknown;
  attempted: boolean;
} {
  return {
    descriptor: descriptors.get(key) ?? null,
    capturing: inFlightCaptures.has(key),
    captureError: captureErrors.get(key) ?? null,
    attempted: captureAttempted.has(key),
  };
}

/** Start (or join) an on-demand original capture for `key`. Concurrent calls for
 * the same key reuse the active request without issuing a second POST. */
export function startOriginalCapture(
  targetKey: string,
  jobId: string,
  itemId: string,
  run: (jobId: string, itemId: string) => Promise<OriginalDescriptor> = captureOriginal,
): Promise<OriginalDescriptor> {
  const existing = inFlightCaptures.get(targetKey);
  if (existing) return existing;
  captureAttempted.add(targetKey);
  captureErrors.delete(targetKey);
  const promise = run(jobId, itemId).then(
    (fresh) => {
      inFlightCaptures.delete(targetKey);
      descriptors.set(targetKey, fresh);
      captureErrors.delete(targetKey);
      notify(targetKey);
      return fresh;
    },
    (captureError: unknown) => {
      inFlightCaptures.delete(targetKey);
      captureErrors.set(targetKey, captureError);
      notify(targetKey);
      throw captureError;
    },
  );
  inFlightCaptures.set(targetKey, promise);
  notify(targetKey);
  // Avoid unhandled rejections when callers fire-and-forget via UI handlers.
  promise.catch(() => undefined);
  return promise;
}

/** Clear module caches (for unit tests). */
export function resetOriginalStoreForTest(): void {
  descriptors.clear();
  captureAttempted.clear();
  captureErrors.clear();
  inFlightCaptures.clear();
  listeners.clear();
}

export interface OriginalState {
  descriptor: OriginalDescriptor | null;
  error: unknown;
  capturing: boolean;
  captureError: unknown;
  capture: () => void;
}

/** `enabled` false (the server keeps no originals) reads nothing.
 * `autoCapture` true allows Compare to capture a URL snapshot on demand when `not_kept`. */
export function useOriginal(item: SessionItem, enabled = true, autoCapture = false): OriginalState {
  // A rerun gives the item a new result, and may replace its original.
  const key = `${item.key}|${item.finishedAt ?? ""}`;
  const url = item.kind === "url" && /^https?:\/\//i.test(item.name) ? item.name : null;
  const [error, setError] = useState<unknown>(null);
  const [, setTick] = useState(0);

  useEffect(() => {
    setError(null);
    const unsubscribe = subscribe(key, () => setTick((n) => n + 1));
    const known = descriptors.get(key) ?? null;
    if (known) {
      if (shouldAutoCaptureOriginal(url, known, autoCapture, captureAttempted.has(key))) {
        void startOriginalCapture(key, item.jobId, item.itemId);
      }
      return unsubscribe;
    }
    if (!enabled) return unsubscribe;
    let stale = false;
    fetchOriginal(item.jobId, item.itemId).then(
      (value) => {
        descriptors.set(key, value);
        notify(key);
        if (stale) return;
        if (shouldAutoCaptureOriginal(url, value, autoCapture, captureAttempted.has(key))) {
          void startOriginalCapture(key, item.jobId, item.itemId);
        }
      },
      (fetchErr: unknown) => !stale && setError(fetchErr),
    );
    return () => {
      stale = true;
      unsubscribe();
    };
  }, [key, enabled, autoCapture, url, item.jobId, item.itemId]);

  const capture = useCallback(() => {
    if (url === null || inFlightCaptures.has(key)) return;
    void startOriginalCapture(key, item.jobId, item.itemId);
  }, [url, key, item.jobId, item.itemId]);

  const snap = getOriginalSnapshot(key);
  return {
    descriptor: snap.descriptor,
    error,
    capturing: snap.capturing,
    captureError: snap.captureError,
    capture,
  };
}
