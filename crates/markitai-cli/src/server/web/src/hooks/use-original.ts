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

const MAX_CACHE_ENTRIES = 256;

let storeGeneration = 0;
const descriptors = new Map<string, OriginalDescriptor>();
const captureAttempted = new Set<string>();
const captureErrors = new Map<string, unknown>();
const inFlightCaptures = new Map<string, Promise<OriginalDescriptor>>();
const inFlightFetches = new Map<string, Promise<OriginalDescriptor>>();
const listeners = new Map<string, Set<() => void>>();

function evictMapToLimit<V>(map: Map<string, V>, incomingKey: string): void {
  map.delete(incomingKey);
  while (map.size >= MAX_CACHE_ENTRIES) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

function addBounded(set: Set<string>, key: string): void {
  set.delete(key);
  while (set.size >= MAX_CACHE_ENTRIES) {
    const oldest = set.keys().next().value;
    if (oldest === undefined) break;
    set.delete(oldest);
  }
  set.add(key);
}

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

/** Fetch (or join an in-flight fetch of) an item's original descriptor without letting a late GET
 * overwrite a capture that started or finished while the GET was in flight. */
export function loadOriginalDescriptor(
  targetKey: string,
  jobId: string,
  itemId: string,
  run: (jobId: string, itemId: string) => Promise<OriginalDescriptor> = fetchOriginal,
): Promise<OriginalDescriptor> {
  const existing = inFlightFetches.get(targetKey);
  if (existing) return existing;
  const gen = storeGeneration;
  const promise = run(jobId, itemId).then(
    (value) => {
      if (gen !== storeGeneration) return value;
      inFlightFetches.delete(targetKey);
      // Never let a stale GET overwrite an active capture or an already-settled descriptor.
      if (!inFlightCaptures.has(targetKey) && !descriptors.has(targetKey)) {
        evictMapToLimit(descriptors, targetKey);
        descriptors.set(targetKey, value);
        notify(targetKey);
      }
      return descriptors.get(targetKey) ?? value;
    },
    (fetchErr: unknown) => {
      if (gen === storeGeneration) inFlightFetches.delete(targetKey);
      throw fetchErr;
    },
  );
  inFlightFetches.set(targetKey, promise);
  return promise;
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
  const gen = storeGeneration;
  addBounded(captureAttempted, targetKey);
  captureErrors.delete(targetKey);
  const promise = run(jobId, itemId).then(
    (fresh) => {
      if (gen !== storeGeneration) return fresh;
      inFlightCaptures.delete(targetKey);
      evictMapToLimit(descriptors, targetKey);
      descriptors.set(targetKey, fresh);
      captureErrors.delete(targetKey);
      notify(targetKey);
      return fresh;
    },
    (captureError: unknown) => {
      if (gen === storeGeneration) {
        inFlightCaptures.delete(targetKey);
        evictMapToLimit(captureErrors, targetKey);
        captureErrors.set(targetKey, captureError);
        notify(targetKey);
      }
      throw captureError;
    },
  );
  inFlightCaptures.set(targetKey, promise);
  notify(targetKey);
  // Avoid unhandled rejections when callers fire-and-forget via UI handlers.
  promise.catch(() => undefined);
  return promise;
}

/** Drop cached descriptors/errors across auth token changes and notify active views to re-fetch. */
export function invalidateOriginalStore(): void {
  storeGeneration += 1;
  descriptors.clear();
  captureAttempted.clear();
  captureErrors.clear();
  inFlightCaptures.clear();
  inFlightFetches.clear();
  for (const subs of listeners.values()) {
    for (const fn of subs) fn();
  }
}

/** Clear module caches (for unit tests). */
export function resetOriginalStoreForTest(): void {
  storeGeneration += 1;
  descriptors.clear();
  captureAttempted.clear();
  captureErrors.clear();
  inFlightCaptures.clear();
  inFlightFetches.clear();
  listeners.clear();
}

export interface OriginalState {
  descriptor: OriginalDescriptor | null;
  error: unknown;
  capturing: boolean;
  canAutoCapture: boolean;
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
  const gen = storeGeneration;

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
    loadOriginalDescriptor(key, item.jobId, item.itemId).then(
      (value) => {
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
  }, [key, enabled, autoCapture, url, item.jobId, item.itemId, gen]);

  const capture = useCallback(() => {
    if (!autoCapture || url === null || inFlightCaptures.has(key)) return;
    void startOriginalCapture(key, item.jobId, item.itemId);
  }, [autoCapture, url, key, item.jobId, item.itemId]);

  const snap = getOriginalSnapshot(key);
  return {
    descriptor: snap.descriptor,
    error,
    capturing: snap.capturing,
    canAutoCapture: shouldAutoCaptureOriginal(url, snap.descriptor, true, snap.attempted),
    captureError: snap.captureError,
    capture,
  };
}

/** Files counts only downloadable originals. A failed lookup leaves the outputs available. */
export function useFileOriginal(item: SessionItem, enabled: boolean, expectCapture = false) {
  const { descriptor, capturing, canAutoCapture, error } = useOriginal(item, enabled);
  return {
    kept: enabled && descriptor?.download ? descriptor : null,
    loading: enabled && !descriptor && !error,
    // The descriptor reaches subscribers just before Compare starts the capture.
    capturing: enabled && (capturing || (expectCapture && canAutoCapture)),
  };
}
