// An item's original descriptor (`GET …/original`), read once per item and
// shared by Compare and Preview's Files. For URL items whose original was not
// kept, Compare can trigger on-demand capture (`POST …/original/capture`).
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { captureOriginal, fetchOriginal } from "../api/client.ts";
import type { OriginalDescriptor } from "../api/types.ts";
import { shouldAutoCaptureOriginal } from "../lib/compare.ts";
import type { SessionItem } from "../lib/session.ts";

const descriptors = new Map<string, OriginalDescriptor>();
const captureAttempted = new Set<string>();
const captureErrors = new Map<string, unknown>();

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
  const [state, setState] = useState<{
    descriptor: OriginalDescriptor | null;
    error: unknown;
    capturing: boolean;
    captureError: unknown;
  }>(() => ({
    descriptor: descriptors.get(key) ?? null,
    error: null,
    capturing: false,
    captureError: captureErrors.get(key) ?? null,
  }));
  const activeKey = useRef(key);
  activeKey.current = key;
  const captureSeq = useRef(0);
  const capturingRef = useRef(false);

  const runCapture = useCallback(
    (targetKey: string, jobId: string, itemId: string) => {
      captureAttempted.add(targetKey);
      captureErrors.delete(targetKey);
      capturingRef.current = true;
      const seq = ++captureSeq.current;
      setState((previous) => ({ ...previous, capturing: true, captureError: null }));
      captureOriginal(jobId, itemId).then(
        (fresh) => {
          descriptors.set(targetKey, fresh);
          captureErrors.delete(targetKey);
          if (activeKey.current === targetKey && captureSeq.current === seq) {
            capturingRef.current = false;
            setState({ descriptor: fresh, error: null, capturing: false, captureError: null });
          }
        },
        (captureError: unknown) => {
          captureErrors.set(targetKey, captureError);
          if (activeKey.current === targetKey && captureSeq.current === seq) {
            capturingRef.current = false;
            setState((previous) => ({ ...previous, capturing: false, captureError }));
          }
        },
      );
    },
    [],
  );

  useEffect(() => {
    const known = descriptors.get(key) ?? null;
    captureSeq.current += 1;
    capturingRef.current = false;
    setState({ descriptor: known, error: null, capturing: false, captureError: captureErrors.get(key) ?? null });
    if (known) {
      if (shouldAutoCaptureOriginal(url, known, autoCapture, captureAttempted.has(key))) {
        runCapture(key, item.jobId, item.itemId);
      }
      return;
    }
    if (!enabled) return;
    let stale = false;
    fetchOriginal(item.jobId, item.itemId).then(
      (value) => {
        descriptors.set(key, value);
        if (stale) return;
        if (shouldAutoCaptureOriginal(url, value, autoCapture, captureAttempted.has(key))) {
          setState({ descriptor: value, error: null, capturing: true, captureError: null });
          runCapture(key, item.jobId, item.itemId);
        } else {
          setState({ descriptor: value, error: null, capturing: false, captureError: captureErrors.get(key) ?? null });
        }
      },
      (error: unknown) => !stale && setState({ descriptor: null, error, capturing: false, captureError: null }),
    );
    return () => {
      stale = true;
    };
  }, [key, enabled, autoCapture, url, item.jobId, item.itemId, runCapture]);

  const capture = useCallback(() => {
    if (url === null || capturingRef.current) return;
    runCapture(key, item.jobId, item.itemId);
  }, [url, key, item.jobId, item.itemId, runCapture]);

  return { ...state, capture };
}
