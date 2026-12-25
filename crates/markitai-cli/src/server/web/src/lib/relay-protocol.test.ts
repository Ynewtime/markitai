// Behavioral regression tests for the identity-bound relay protocol, mixed retry batch
// cancellation, terminal outcome classification, and silent probe classification (R01–R12).
import assert from "node:assert/strict";
import test from "node:test";
import type { JobOptions } from "../api/types.ts";
import { emptyOptions } from "./options.ts";
import {
  classifyInPlaceTerminal,
  classifySilentProbe,
  createRelayOperationCoordinator,
  planAuthorizedRetryBatch,
  rerunFailureSignature,
  type InPlaceRetryTracker,
} from "./relay-protocol.ts";
import { shouldUseBrowserRetry } from "./relay-session.ts";
import type { RetryBatchEntry } from "./retry-batch.ts";
import type { SessionItem } from "./session.ts";

const MINIMAL_OPTS: JobOptions = { ...emptyOptions(), preset: "minimal", llm: false };

function makeUrlItem(overrides: Partial<SessionItem> = {}): SessionItem {
  return {
    key: "j1/i1",
    jobId: "j1",
    itemId: "i1",
    name: "https://news.example/article-a",
    kind: "url",
    status: "error",
    operation: "convert",
    startedAt: 1735000000000,
    finishedAt: "2026-12-24T01:00:02Z",
    durationMs: 2000,
    output: null,
    sizeBytes: null,
    warnings: [],
    diagnostics: null,
    retryable: true,
    error: "HTTP 403",
    errorCode: "fetch_failed",
    skipped: false,
    skipReason: null,
    llmEnhanced: false,
    models: [],
    costUsd: null,
    pricing: null,
    rerunFailure: null,
    options: MINIMAL_OPTS,
    settings: undefined,
    ...overrides,
  };
}

test("R01: same-domain reverse-order extraction binds strictly by operationId and never overwrites article A with B", () => {
  let seq = 0;
  const coord = createRelayOperationCoordinator(() => `op-${++seq}`);
  const itemA = makeUrlItem({ key: "j1/i1", itemId: "i1", name: "https://news.example/article-a" });
  const itemB = makeUrlItem({ key: "j1/i2", itemId: "i2", name: "https://news.example/article-b" });
  const items = new Map<string, SessionItem>([
    [itemA.key, itemA],
    [itemB.key, itemB],
  ]);

  const opA = coord.openForItem(itemA, MINIMAL_OPTS);
  const opB = coord.openForItem(itemB, MINIMAL_OPTS);
  assert.notEqual(opA.operationId, opB.operationId);

  // Extract page B first (same domain as A): MUST bind to itemB, leaving itemA queued next!
  const resB = coord.resolveCapture(
    { operationId: opB.operationId, intent: "retry", url: "https://news.example/article-b" },
    (key) => items.get(key),
  );
  assert.equal(resB.action, "retry_item");
  if (resB.action === "retry_item") {
    assert.equal(resB.liveItem.key, itemB.key);
    assert.equal(resB.nextOp?.itemKey, itemA.key);
  }

  // Extracting without an operationId MUST NOT guess itemA by domain — it stages safely instead.
  const noOpRes = coord.resolveCapture(
    { url: "https://news.example/article-c" },
    (key) => items.get(key),
  );
  assert.equal(noOpRes.action, "stage");
  assert.equal(coord.pendingOperations().length, 1);

  // Extracting with opA updates itemA cleanly.
  const resA = coord.resolveCapture(
    { operationId: opA.operationId, intent: "retry", url: "https://news.example/article-a" },
    (key) => items.get(key),
  );
  assert.equal(resA.action, "retry_item");
  if (resA.action === "retry_item") {
    assert.equal(resA.liveItem.key, itemA.key);
    assert.equal(resA.nextOp, null);
  }
});

test("R02 & R03: deleted item or newer revision during browsing rejects stale overwrite safely", () => {
  let seq = 0;
  const coord = createRelayOperationCoordinator(() => `op-${++seq}`);
  const itemA = makeUrlItem({ key: "j1/i1", finishedAt: "2026-12-24T01:00:02Z" });
  const itemB = makeUrlItem({ key: "j1/i2", itemId: "i2", name: "https://news.example/b", finishedAt: "2026-12-24T01:00:02Z" });

  const opA = coord.openForItem(itemA, MINIMAL_OPTS);
  const opB = coord.enqueueForItem(itemB, MINIMAL_OPTS).op;

  // R02: itemA was deleted before user clicked Extract.
  const deleted = coord.resolveCapture(
    { operationId: opA.operationId, intent: "retry", url: itemA.name },
    (key) => (key === itemB.key ? itemB : undefined),
  );
  assert.equal(deleted.action, "rejected");
  if (deleted.action === "rejected") {
    assert.equal(deleted.reason, "item_deleted");
    assert.equal(deleted.nextOp?.operationId, opB.operationId);
  }

  // R03: itemB already completed a newer retry with a new finishedAt before Extract fired.
  const newerB = { ...itemB, status: "done" as const, finishedAt: "2026-12-24T01:05:00Z" };
  const stale = coord.resolveCapture(
    { operationId: opB.operationId, intent: "retry", url: itemB.name },
    (key) => (key === itemB.key ? newerB : undefined),
  );
  assert.equal(stale.action, "rejected");
  if (stale.action === "rejected") {
    assert.equal(stale.reason, "stale_revision");
  }
});

test("R22-proto: browse intent and explicit closeReason semantics avoid magic grace timers", () => {
  let seq = 0;
  const coord = createRelayOperationCoordinator(() => `op-${++seq}`);
  const itemA = makeUrlItem({ key: "j1/i1" });
  const itemB = makeUrlItem({ key: "j1/i2", itemId: "i2", name: "https://other.example/b" });

  const opA = coord.openForItem(itemA, MINIMAL_OPTS);
  const opB = coord.enqueueForItem(itemB, MINIMAL_OPTS).op;

  // Programmatic / extracted close MUST preserve queued follow-up opB (no 1200ms timer needed).
  coord.handleStateEvent({ phase: "closed", closeReason: "extracted", operationId: opA.operationId });
  assert.equal(coord.pendingOperations().length, 2);

  // Browsing a source URL MUST NEVER bind to queued retry ops.
  const browse = coord.openBrowse("https://news.example/article-a");
  const browseCapture = coord.resolveCapture(
    { operationId: browse.operationId, intent: "browse", url: "https://news.example/article-a" },
    () => itemA,
  );
  assert.equal(browseCapture.action, "stage");

  // Explicit user dismissal clears remaining queued interactive retry prompts.
  coord.handleStateEvent({ phase: "closed", closeReason: "user", operationId: opB.operationId });
  assert.equal(coord.pendingOperations().length, 0);
});

test("R07: cancelling mixed retry batch authorization dispatches zero browser captures and zero server retries", async () => {
  const itemBrowser = makeUrlItem({ key: "j1/i1", name: "https://medium.com/@a/post" });
  const itemServer = makeUrlItem({ key: "j1/i2", itemId: "i2", name: "https://zh.wikipedia.org/wiki/Test" });
  const batch: RetryBatchEntry[] = [
    { item: itemBrowser, options: MINIMAL_OPTS },
    { item: itemServer, options: { ...MINIMAL_OPTS, strategy: "cloudflare" } },
  ];

  let authCalls = 0;
  const cancelledPlan = await planAuthorizedRetryBatch(
    batch,
    async (requests) => {
      authCalls += 1;
      assert.equal(requests.length, 2);
      return null;
    },
    (item) => item.key === itemBrowser.key,
  );
  assert.equal(authCalls, 1);
  assert.equal(cancelledPlan.cancelled, true);
  assert.equal(cancelledPlan.browserEntries.length, 0);
  assert.equal(cancelledPlan.serverEntries.length, 0);

  // Approved plan preserves exact per-item authorized options across both partitions.
  const approvedPlan = await planAuthorizedRetryBatch(
    batch,
    async (requests) => requests.map((req): JobOptions => ({ ...req.options, remote_processing: "cloudflare" })),
    (item) => item.key === itemBrowser.key,
  );
  assert.equal(approvedPlan.cancelled, false);
  assert.equal(approvedPlan.browserEntries.length, 1);
  assert.equal(approvedPlan.serverEntries.length, 1);
  assert.equal(approvedPlan.browserEntries[0]?.item.key, itemBrowser.key);
  assert.equal(approvedPlan.serverEntries[0]?.options.remote_processing, "cloudflare");

  // With built-in browser auto-fallback disabled, all retry entries stay on the server retry path.
  const serverOnlyPlan = await planAuthorizedRetryBatch(
    batch,
    async (requests) => requests.map((req) => req.options),
    (item) => shouldUseBrowserRetry(item, ["medium.com"], true, false),
  );
  assert.equal(serverOnlyPlan.cancelled, false);
  assert.equal(serverOnlyPlan.browserEntries.length, 0);
  assert.equal(serverOnlyPlan.serverEntries.length, 2);
});

test("R08 & R09: classifyInPlaceTerminal reports rerun_failure on preserved done items and finishes cleanly after SSE reconnect", () => {
  const priorDone = makeUrlItem({
    status: "done",
    finishedAt: "2026-12-24T01:00:02Z",
    output: "article.md",
    rerunFailure: null,
  });
  const tracker: InPlaceRetryTracker = {
    itemKey: priorDone.key,
    domain: "news.example",
    prevFinishedAt: priorDone.finishedAt,
    prevRerunSig: rerunFailureSignature(priorDone),
    sawActive: false,
  };

  // Pre-requeue snapshot stays pending.
  assert.equal(classifyInPlaceTerminal(priorDone, tracker).kind, "pending");

  // Retry fails on a previously done item: server keeps status="done" + sets rerunFailure!
  // MUST classify as `rerun_failed_kept_prior`, NEVER `done`!
  const keptWithFailure = {
    ...priorDone,
    rerunFailure: {
      operation: "retry" as const,
      error: "Conversion failed",
      error_code: "internal_error",
      failed_at: "2026-12-24T01:01:00Z",
    },
  };
  const failedOutcome = classifyInPlaceTerminal(keptWithFailure, tracker);
  assert.equal(failedOutcome.kind, "rerun_failed_kept_prior");
  if (failedOutcome.kind === "rerun_failed_kept_prior") {
    assert.equal(failedOutcome.error, "Conversion failed");
  }

  // R09: SSE reconnect skips intermediate `running` and jumps straight to a fresh `done` timestamp.
  const tracker2: InPlaceRetryTracker = {
    itemKey: "j1/i2",
    domain: "news.example",
    prevFinishedAt: "2026-12-24T01:00:02Z",
    prevRerunSig: null,
    sawActive: false,
  };
  const jumpedDone = makeUrlItem({ status: "done", finishedAt: "2026-12-24T01:00:09Z", output: "ok.md" });
  assert.equal(classifyInPlaceTerminal(jumpedDone, tracker2).kind, "done");
});

test("R10 & R11: classifySilentProbe avoids false positives on long articles quoting challenge text while immediately halting real challenges", () => {
  // R10: Long article quoting "verify you are human" or embedding a footer captcha widget.
  const articleQuotingCaptcha = classifySilentProbe({
    readyState: "complete",
    textLen: 1400,
    title: "What is Cloudflare?",
    bodySample: "Cloudflare displays a 'verify you are human' banner when checking your browser.",
    hasRichContent: true,
    hasActiveChallengeShell: false,
    hasChallengeWidget: true,
    httpStatus: 200,
  });
  assert.equal(articleQuotingCaptcha, "ready");

  // R11: Active Cloudflare / GeeTest challenge page MUST return verification_required immediately.
  const realChallenge = classifySilentProbe({
    readyState: "complete",
    textLen: 180,
    title: "Just a moment...",
    bodySample: "Checking your browser before accessing medium.com",
    hasRichContent: false,
    hasActiveChallengeShell: true,
    hasChallengeWidget: true,
    httpStatus: 403,
  });
  assert.equal(realChallenge, "verification_required");

  // Short HTTP 403 challenge without shell markers still stops immediately.
  const shortBlocked = classifySilentProbe({
    readyState: "complete",
    textLen: 90,
    title: "Access Denied",
    bodySample: "Forbidden",
    hasRichContent: false,
    hasActiveChallengeShell: false,
    hasChallengeWidget: false,
    httpStatus: 403,
  });
  assert.equal(shortBlocked, "verification_required");
});
