// Single serial built-in browser capture coordinator (`RelayRun`, P7):
// - Serializes ALL silent captures (auto-fallback, single manual retry, batch manual retry)
//   so only one silent WKWebView runs at a time and manual requests prioritize ahead of waiting auto.
// - Owns an AbortController for EVERY capture (both auto and manual), making every capture cancellable.
// - `cancelAll()` clears the waiting queue BEFORE aborting the active capture so no queued task starts.
// - `cancelAuto()` drops waiting auto tasks and aborts an active auto capture without touching manual work.
// - Emits a single progress snapshot (`1/N · domain`) powering the singleton neutral progress slot.
import type { JobOptions } from "../api/types.ts";
import { extractBaseDomain } from "./relay-session.ts";
import type { SessionItem } from "./session.ts";

export type RelayRunSource = "auto" | "manual";
export type RelayRunOutcome = "captured" | "verify" | "cancelled" | "failed" | "fallback";

export interface RelayRunRequest {
  item: SessionItem;
  options: JobOptions;
  source: RelayRunSource;
  alreadyAuthorized?: boolean;
}

export interface RelayRunSnapshot {
  /** Monotonic run batch identifier (used for `announceKey` deduplication). */
  runId: number;
  active: { itemKey: string; domain: string; source: RelayRunSource } | null;
  /** 1-based index of the active capture within the current run batch (0 when idle). */
  index: number;
  /** Total items in the current run batch (completed + active + waiting; 0 when idle). */
  total: number;
  /** Remaining queued items (excluding the active item). */
  queued: number;
  /** Whether the current run contains any auto-fallback work. */
  hasAuto: boolean;
}

interface InternalTask {
  req: RelayRunRequest;
  domain: string;
  resolve: (outcome: RelayRunOutcome) => void;
}

export type RelayRunExecutor = (
  req: RelayRunRequest,
  signal: AbortSignal,
  meta: { runId: number; index: number; total: number; openedVerifyInRun: boolean },
) => Promise<RelayRunOutcome>;

export interface RelayRunCoordinator {
  enqueue(req: RelayRunRequest): Promise<RelayRunOutcome>;
  cancelCurrent(): void;
  cancelAll(): void;
  cancelAuto(): void;
  snapshot(): RelayRunSnapshot;
  subscribe(listener: (snap: RelayRunSnapshot) => void): () => void;
}

export function createRelayRun(execute: RelayRunExecutor): RelayRunCoordinator {
  const queue: InternalTask[] = [];
  const listeners = new Set<(snap: RelayRunSnapshot) => void>();
  let activeTask: InternalTask | null = null;
  let activeAbort: AbortController | null = null;
  let draining = false;
  let runId = 0;
  let completedInRun = 0;
  let openedVerifyInRun = false;

  const currentSnapshot = (): RelayRunSnapshot => {
    if (!activeTask && queue.length === 0) {
      return { runId, active: null, index: 0, total: 0, queued: 0, hasAuto: false };
    }
    const total = completedInRun + (activeTask ? 1 : 0) + queue.length;
    const index = activeTask ? completedInRun + 1 : completedInRun;
    const hasAuto = activeTask?.req.source === "auto" || queue.some((entry) => entry.req.source === "auto");
    return {
      runId,
      active: activeTask
        ? { itemKey: activeTask.req.item.key, domain: activeTask.domain, source: activeTask.req.source }
        : null,
      index,
      total,
      queued: queue.length,
      hasAuto,
    };
  };

  const emit = () => {
    const snap = currentSnapshot();
    for (const listener of listeners) listener(snap);
  };

  const drain = async () => {
    if (draining) return;
    draining = true;
    try {
      while (queue.length > 0) {
        const next = queue.shift()!;
        activeTask = next;
        const ac = new AbortController();
        activeAbort = ac;
        const total = completedInRun + 1 + queue.length;
        const index = completedInRun + 1;
        emit();
        let outcome: RelayRunOutcome = "failed";
        try {
          outcome = await execute(next.req, ac.signal, { runId, index, total, openedVerifyInRun });
          if (outcome === "verify") openedVerifyInRun = true;
        } catch {
          outcome = ac.signal.aborted ? "cancelled" : "failed";
        } finally {
          if (activeAbort === ac) activeAbort = null;
          activeTask = null;
          completedInRun += 1;
          next.resolve(outcome);
          if (queue.length === 0) {
            completedInRun = 0;
            openedVerifyInRun = false;
          }
          emit();
        }
      }
    } finally {
      draining = false;
      if (queue.length === 0 && !activeTask) {
        completedInRun = 0;
        openedVerifyInRun = false;
        emit();
      }
    }
  };

  const enqueue = (req: RelayRunRequest): Promise<RelayRunOutcome> => {
    // Deduplicate identical waiting item keys; upgrade waiting auto -> manual if requested manually.
    const existingIdx = queue.findIndex((entry) => entry.req.item.key === req.item.key);
    if (existingIdx >= 0) {
      const existing = queue[existingIdx]!;
      if (req.source === "manual" && existing.req.source === "auto") {
        queue.splice(existingIdx, 1);
        existing.resolve("cancelled");
      } else {
        return Promise.resolve("cancelled");
      }
    }
    if (activeTask?.req.item.key === req.item.key) {
      return Promise.resolve("cancelled");
    }

    if (!activeTask && queue.length === 0) {
      runId += 1;
      completedInRun = 0;
      openedVerifyInRun = false;
    }

    return new Promise<RelayRunOutcome>((resolve) => {
      const task: InternalTask = {
        req,
        domain: extractBaseDomain(req.item.name) ?? req.item.name,
        resolve,
      };
      if (req.source === "manual") {
        // Prioritize manual captures ahead of any waiting auto-fallback items.
        const firstAuto = queue.findIndex((entry) => entry.req.source === "auto");
        if (firstAuto < 0) queue.push(task);
        else queue.splice(firstAuto, 0, task);
      } else {
        queue.push(task);
      }
      emit();
      void drain();
    });
  };

  const cancelCurrent = () => {
    activeAbort?.abort();
  };

  const cancelAll = () => {
    // Clear waiting queue BEFORE aborting active capture so drain() exits cleanly without starting another item.
    const dropped = queue.splice(0, queue.length);
    for (const task of dropped) task.resolve("cancelled");
    activeAbort?.abort();
    emit();
  };

  const cancelAuto = () => {
    for (let i = queue.length - 1; i >= 0; i -= 1) {
      if (queue[i]?.req.source === "auto") {
        const [removed] = queue.splice(i, 1);
        removed?.resolve("cancelled");
      }
    }
    if (activeTask?.req.source === "auto") {
      activeAbort?.abort();
    }
    emit();
  };

  return {
    enqueue,
    cancelCurrent,
    cancelAll,
    cancelAuto,
    snapshot: currentSnapshot,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
