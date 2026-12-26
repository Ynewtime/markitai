// Identity-bound desktop browser relay protocol and retry lifecycle state machine.
//
// Invariants enforced here:
// 1. Every interactive retry opens/extracts under an explicit `operationId` bound to a
//    specific `(itemKey, jobId, itemId, expectedFinishedAt, options)` — NEVER matched by domain.
// 2. Browsing (`intent === "browse"`) never mutates or triggers any queued retry operation.
// 3. Deleted items or items whose revision changed since the operation started are never overwritten.
// 4. In-place terminal reporting distinguishes real success from `rerun_failure` (prior done kept).
// 5. Mixed retry batches authorize the full batch BEFORE dispatching any browser or server request.

import type { JobOptions } from "../api/types.ts";
import type { RetryBatchEntry } from "./retry-batch.ts";
import type { SessionItem } from "./session.ts";
import { extractBaseDomain } from "./relay-session.ts";

export type RelayIntent = "browse" | "retry" | "stage";
export type RelayCloseReason = "user" | "extracted" | "replaced" | "programmatic";
export type RelayStatePhase = "opened" | "navigating" | "loaded" | "failed" | "extracting" | "closed";
export type RelayErrorCode =
  | "invalid_url"
  | "extract_failed"
  | "empty"
  | "too_large"
  | "navigation_failed"
  | "timeout"
  | "cancelled"
  | "probe_failed"
  | "verification_required";

export interface RelayPendingOp {
  operationId: string;
  intent: "retry";
  itemKey: string;
  jobId: string;
  itemId: string;
  requestedUrl: string;
  requestedDomain: string;
  expectedFinishedAt: string | null;
  expectedRerunSig: string | null;
  options: JobOptions;
}

export interface RelayCaptureDetail {
  operationId?: string;
  intent?: RelayIntent;
  url: string;
  title?: string;
  html: string;
  navGen?: number;
}

export interface RelayStateDetail {
  operationId?: string;
  intent?: RelayIntent;
  phase: RelayStatePhase;
  url?: string;
  closeReason?: RelayCloseReason;
  error?: string;
  code?: RelayErrorCode | string;
  navGen?: number;
}

export interface InPlaceRetryTracker {
  itemKey: string;
  domain: string;
  prevFinishedAt: string | null;
  prevRerunSig: string | null;
  sawActive: boolean;
}

export type InPlaceTerminalOutcome =
  | { kind: "active" }
  | { kind: "pending" }
  | { kind: "done" }
  | { kind: "error"; error: string | null; errorCode: string | null }
  | { kind: "rerun_failed_kept_prior"; error: string; errorCode: string };

export function rerunFailureSignature(item: Pick<SessionItem, "rerunFailure">): string | null {
  const rf = item.rerunFailure;
  if (!rf) return null;
  return `${rf.operation}:${rf.error_code ?? ""}:${rf.failed_at ?? ""}:${rf.error}`;
}

/** Classify whether a tracked in-place retry has reached a genuine terminal outcome.
 * Distinguishes a real new success from a failed retry where the server preserved a
 * previous successful result (`status === "done"` with a new `rerunFailure`). */
export function classifyInPlaceTerminal(
  live: Pick<SessionItem, "status" | "finishedAt" | "error" | "errorCode" | "rerunFailure">,
  tracker: InPlaceRetryTracker,
): InPlaceTerminalOutcome {
  if (live.status === "queued" || live.status === "running") {
    tracker.sawActive = true;
    return { kind: "active" };
  }
  const currentRerunSig = rerunFailureSignature(live);
  if (!tracker.sawActive && live.finishedAt === tracker.prevFinishedAt && currentRerunSig === tracker.prevRerunSig) {
    return { kind: "pending" };
  }
  if (live.status === "error") {
    return { kind: "error", error: live.error, errorCode: live.errorCode };
  }
  if (live.status === "done" && live.rerunFailure !== null && currentRerunSig !== tracker.prevRerunSig) {
    return {
      kind: "rerun_failed_kept_prior",
      error: live.rerunFailure.error,
      errorCode: live.rerunFailure.error_code ?? "rerun_failed",
    };
  }
  return { kind: "done" };
}

export type CaptureResolution =
  | { action: "retry_item"; op: RelayPendingOp; liveItem: SessionItem; nextOp: RelayPendingOp | null }
  | { action: "rejected"; reason: "item_deleted" | "stale_revision"; op: RelayPendingOp; nextOp: RelayPendingOp | null }
  | { action: "stage" };

export interface RelayOperationCoordinator {
  openForItem(item: SessionItem, options: JobOptions): RelayPendingOp;
  enqueueForItem(item: SessionItem, options: JobOptions): { op: RelayPendingOp; openNow: boolean };
  openBrowse(url: string): { operationId: string; url: string; intent: "browse" };
  resolveCapture(
    detail: { operationId?: string; intent?: RelayIntent; url: string; navGen?: number },
    findLiveItem: (key: string) => SessionItem | undefined,
  ): CaptureResolution;
  handleStateEvent(detail: RelayStateDetail): void;
  activeOperationId(): string | null;
  pendingOperations(): readonly RelayPendingOp[];
  clearAll(): void;
}

/** Pure coordinator managing identity-bound interactive browser relay operations.
 * Guarantees that extracting page B can NEVER overwrite task A even on the same domain,
 * that stale `navGen` captures from an earlier navigation or closed pane are ignored,
 * and that closing the pane programmatically or replacing operations never drops queued items. */
export function createRelayOperationCoordinator(
  nextId: () => string = (() => {
    let seq = 0;
    return () => `op-${Date.now().toString(36)}-${++seq}`;
  })(),
): RelayOperationCoordinator {
  let queue: RelayPendingOp[] = [];
  let activeOpId: string | null = null;
  let activeBrowseId: string | null = null;
  const opNavGen = new Map<string, number>();
  const closedNavGen = new Map<string, number>();
  let lastStateSig = "";

  const makeOp = (item: SessionItem, options: JobOptions): RelayPendingOp => ({
    operationId: nextId(),
    intent: "retry",
    itemKey: item.key,
    jobId: item.jobId,
    itemId: item.itemId,
    requestedUrl: item.name,
    requestedDomain: extractBaseDomain(item.name) ?? "",
    expectedFinishedAt: item.finishedAt,
    expectedRerunSig: rerunFailureSignature(item),
    options,
  });

  const openForItem = (item: SessionItem, options: JobOptions): RelayPendingOp => {
    const op = makeOp(item, options);
    queue = queue.filter((entry) => entry.itemKey !== item.key);
    queue.unshift(op);
    activeOpId = op.operationId;
    activeBrowseId = null;
    return op;
  };

  const enqueueForItem = (item: SessionItem, options: JobOptions): { op: RelayPendingOp; openNow: boolean } => {
    const existingActive = queue.find((entry) => entry.operationId === activeOpId);
    const op = makeOp(item, options);
    const wasActive = existingActive?.itemKey === item.key;
    queue = queue.filter((entry) => entry.itemKey !== item.key);
    if (!activeOpId || wasActive) {
      queue.unshift(op);
      activeOpId = op.operationId;
      activeBrowseId = null;
      return { op, openNow: true };
    }
    queue.push(op);
    return { op, openNow: false };
  };

  const openBrowse = (url: string): { operationId: string; url: string; intent: "browse" } => {
    const operationId = nextId();
    activeBrowseId = operationId;
    activeOpId = null;
    return { operationId, url, intent: "browse" };
  };

  const resolveCapture = (
    detail: { operationId?: string; intent?: RelayIntent; url: string; navGen?: number },
    findLiveItem: (key: string) => SessionItem | undefined,
  ): CaptureResolution => {
    if (detail.intent === "browse" || detail.intent === "stage") {
      return { action: "stage" };
    }
    const opId = typeof detail.operationId === "string" && detail.operationId.trim() ? detail.operationId.trim() : "";
    if (!opId) {
      // Never guess target item by domain when an operationId is missing.
      return { action: "stage" };
    }
    if (activeBrowseId && opId === activeBrowseId) {
      return { action: "stage" };
    }
    if (typeof detail.navGen === "number") {
      const closedAt = closedNavGen.get(opId);
      const latestAt = opNavGen.get(opId);
      if ((closedAt !== undefined && detail.navGen <= closedAt) || (latestAt !== undefined && detail.navGen < latestAt)) {
        return { action: "stage" };
      }
    }
    const idx = queue.findIndex((entry) => entry.operationId === opId);
    if (idx < 0) {
      return { action: "stage" };
    }
    const [op] = queue.splice(idx, 1);
    if (!op) return { action: "stage" };
    if (activeOpId === op.operationId) {
      activeOpId = queue[0]?.operationId ?? null;
    }
    const nextOp = queue[0] ?? null;
    const liveItem = findLiveItem(op.itemKey);
    if (!liveItem) {
      return { action: "rejected", reason: "item_deleted", op, nextOp };
    }
    const busy = liveItem.status === "queued" || liveItem.status === "running";
    const revisionMoved =
      liveItem.finishedAt !== op.expectedFinishedAt || rerunFailureSignature(liveItem) !== op.expectedRerunSig;
    if (busy || revisionMoved) {
      return { action: "rejected", reason: "stale_revision", op, nextOp };
    }
    return { action: "retry_item", op, liveItem, nextOp };
  };

  const handleStateEvent = (detail: RelayStateDetail): void => {
    const sig = `${detail.phase}|${detail.operationId ?? ""}|${detail.closeReason ?? ""}|${detail.navGen ?? ""}|${detail.code ?? ""}`;
    if (sig === lastStateSig && detail.phase === "closed") return;
    lastStateSig = sig;

    const opId = typeof detail.operationId === "string" && detail.operationId.trim() ? detail.operationId.trim() : "";
    if (opId && typeof detail.navGen === "number") {
      const prev = opNavGen.get(opId);
      if (prev === undefined || detail.navGen >= prev) opNavGen.set(opId, detail.navGen);
    }

    if (detail.phase === "closed") {
      if (opId && typeof detail.navGen === "number" && detail.closeReason !== "extracted") {
        closedNavGen.set(opId, Math.max(closedNavGen.get(opId) ?? -1, detail.navGen));
      }
      if (detail.closeReason === "user") {
        // Explicit user dismissal cancels all remaining interactive retry prompts.
        queue = [];
        activeOpId = null;
        activeBrowseId = null;
      } else if (detail.closeReason === "replaced" && opId && activeOpId === opId) {
        // User navigated to a manually typed URL in the address bar: detach this retry op
        // so browsing page B can never overwrite task A.
        queue = queue.filter((entry) => entry.operationId !== opId);
        activeOpId = queue[0]?.operationId ?? null;
      } else if (detail.closeReason === "programmatic" && opId && opId === activeBrowseId) {
        activeBrowseId = null;
      }
      // On `extracted`, preserve queued follow-up operations without any grace timer.
    }
  };

  return {
    openForItem,
    enqueueForItem,
    openBrowse,
    resolveCapture,
    handleStateEvent,
    activeOperationId: () => activeOpId,
    pendingOperations: () => [...queue],
    clearAll: () => {
      queue = [];
      activeOpId = null;
      activeBrowseId = null;
      opNavGen.clear();
      closedNavGen.clear();
      lastStateSig = "";
    },
  };
}

export interface MixedRetryBatchPlanResult {
  cancelled: boolean;
  browserEntries: Array<{ item: SessionItem; options: JobOptions }>;
  serverEntries: Array<{ item: SessionItem; options: JobOptions }>;
}

/** Authorize a full retry batch BEFORE splitting or dispatching ANY browser capture or
 * server retry request, guaranteeing zero side effects when the user cancels. */
export async function planAuthorizedRetryBatch(
  batch: readonly RetryBatchEntry[],
  authorizeBatch: (
    requests: readonly { options: JobOptions; sources: { name: string; kind: SessionItem["kind"] }[] }[],
    retry: boolean,
  ) => Promise<JobOptions[] | null>,
  useBrowser: (item: SessionItem) => boolean,
): Promise<MixedRetryBatchPlanResult> {
  if (!batch.length) {
    return { cancelled: false, browserEntries: [], serverEntries: [] };
  }
  const authorized = await authorizeBatch(
    batch.map(({ item, options }) => ({
      options,
      sources: [{ name: item.name, kind: item.kind }],
    })),
    true,
  );
  if (authorized === null) {
    return { cancelled: true, browserEntries: [], serverEntries: [] };
  }
  const browserEntries: Array<{ item: SessionItem; options: JobOptions }> = [];
  const serverEntries: Array<{ item: SessionItem; options: JobOptions }> = [];
  for (let i = 0; i < batch.length; i += 1) {
    const entry = batch[i];
    const options = authorized[i];
    if (!entry || !options) continue;
    if (useBrowser(entry.item)) {
      browserEntries.push({ item: entry.item, options });
    } else {
      serverEntries.push({ item: entry.item, options });
    }
  }
  return { cancelled: false, browserEntries, serverEntries };
}

/** Shared silent-probe page classifier (mirrors native `MWSilentProbeJS` rules so both
 * native and unit tests enforce the exact same false-positive protections). */
export interface SilentProbeSignals {
  readyState: string;
  textLen: number;
  title: string;
  bodySample: string;
  hasRichContent: boolean;
  hasActiveChallengeShell: boolean;
  hasChallengeWidget: boolean;
  httpStatus: number;
}

export function classifySilentProbe(signals: SilentProbeSignals): "verification_required" | "ready" | "wait" {
  const lowerTitle = signals.title.trim().toLowerCase();
  const lowerBody = signals.bodySample.slice(0, 2000).toLowerCase();
  const challengeTitle =
    lowerTitle.includes("just a moment") ||
    lowerTitle.includes("attention required") ||
    signals.title.includes("\u9a8c\u8bc1\u7801") ||
    signals.title.includes("\u5b89\u5168\u9a8c\u8bc1");
  const challengeCopy =
    lowerBody.includes("verify you are human") ||
    lowerBody.includes("checking your browser") ||
    lowerBody.includes("enable javascript and cookies to continue");
  const httpBlocked =
    (signals.httpStatus === 403 || signals.httpStatus === 429 || signals.httpStatus === 503) && signals.textLen < 800;

  // Long rich articles that merely quote verification copy or embed a footer widget are NOT challenges.
  const looksLikeArticle = (signals.hasRichContent && signals.textLen >= 500) || signals.textLen >= 1200;
  const challengeGate =
    signals.hasActiveChallengeShell ||
    challengeTitle ||
    httpBlocked ||
    (!looksLikeArticle && (signals.hasChallengeWidget || challengeCopy));

  if (challengeGate) return "verification_required";
  if (signals.readyState === "complete" && ((signals.hasRichContent && signals.textLen >= 120) || signals.textLen >= 400)) {
    return "ready";
  }
  return "wait";
}
