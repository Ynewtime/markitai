import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type { Deployment, ProviderCard, SettingsView } from "../api/types.ts";
import {
  batchProviderGroups,
  batchReasoningEffortOptions,
  buildBatchPatches,
  deploymentProvider,
  EMPTY_BATCH_DRAFT,
  executeBatchDelete,
  executeBatchUpdate,
} from "./model-batch.ts";

const dep = (id: string, model: string, extra: Partial<Deployment> = {}): Deployment => ({
  deployment_id: id,
  routing_group: "default",
  model,
  weight: 1,
  api_key_configured: true,
  api_base_configured: false,
  api_base: null,
  persisted: true,
  share: "private",
  ...extra,
});

const card = (provider: string, extra: Partial<ProviderCard> = {}): ProviderCard => ({
  id: `common:${provider}`,
  provider,
  label: provider,
  kind: "common",
  status: "ready",
  source: "built_in",
  supports_discovery: true,
  ...extra,
});

const viewOf = (revision: string, deployments: Deployment[] = []): SettingsView => ({
  configured: deployments.length > 0,
  routable: deployments.length > 0,
  source: "config",
  config_path: "/tmp/markitai.json",
  config_origin: "user",
  revision,
  deployments,
  detected: [],
  batch_remove: true,
});

test("batchProviderGroups groups only persisted models by provider in appearance order", () => {
  assert.equal(deploymentProvider("openai/gpt-5"), "openai");
  assert.equal(deploymentProvider("gpt-5"), "openai");
  assert.equal(deploymentProvider("AGY/gemini-4-neon"), "agy");

  const list = [
    dep("d1", "openai/gpt-5"),
    dep("d2", "deepseek/deepseek-chat"),
    dep("d3", "openai/o3"),
    dep("d4", "anthropic/claude-opus-5", { persisted: false }),
  ];
  assert.deepEqual(batchProviderGroups(list), [
    { provider: "openai", ids: ["d1", "d3"] },
    { provider: "deepseek", ids: ["d2"] },
  ]);
});

test("batchReasoningEffortOptions intersects supported efforts and hides when none support effort", () => {
  const providers = [
    card("agy", { reasoning_efforts: ["low", "medium", "high", "xhigh"] }),
    card("claude-agent", { reasoning_efforts: ["low", "medium", "high"] }),
    card("deepseek", { reasoning_efforts: [] }),
    card("anthropic", { reasoning_efforts: [] }),
  ];
  assert.deepEqual(
    batchReasoningEffortOptions([dep("d1", "agy/gemini-4-neon"), dep("d2", "claude-agent/opus")], providers),
    ["low", "medium", "high"],
  );
  assert.equal(
    batchReasoningEffortOptions([dep("d3", "deepseek/deepseek-chat"), dep("d4", "anthropic/claude-opus-5")], providers),
    null,
  );
});

test("buildBatchPatches computes minimal PATCH bodies, skips unsupported efforts, and validates weights", () => {
  const providers = [
    card("openai", { reasoning_efforts: ["low", "medium", "high", "xhigh"] }),
    card("deepseek", { reasoning_efforts: [] }),
  ];
  const d1 = dep("d1", "openai/gpt-5", { routing_group: "default", weight: 1, share: "private", reasoning_effort: "low" });
  const d2 = dep("d2", "deepseek/deepseek-chat", { routing_group: "fast", weight: 50, share: "shared" });

  // Invalid weight blocks execution.
  const bad = buildBatchPatches([d1, d2], { ...EMPTY_BATCH_DRAFT, weight: "101" }, { user: false, canShare: true, providers });
  assert.equal(bad.weightInvalid, true);
  assert.equal(bad.patches.length, 0);

  // Combined group + weight + share + effort skips no-op fields and never sends effort to DeepSeek ([]).
  const plan = buildBatchPatches(
    [d1, d2],
    { group: "fast", weight: "50", share: "shared", effort: "high" },
    { user: false, canShare: true, providers },
  );
  assert.equal(plan.weightInvalid, false);
  assert.equal(plan.hasChanges, true);
  assert.equal(plan.patches.length, 1);
  assert.equal(plan.patches[0]?.deployment.deployment_id, "d1");
  assert.deepEqual(plan.patches[0]?.body, {
    model_name: "fast",
    weight: 50,
    share: "shared",
    reasoning_effort: "high",
  });
  // d2 already had group=fast, weight=50, share=shared and does not support effort -> counted as skipped.
  assert.equal(plan.skipped, 1);

  // Clearing reasoning effort to Default sends null only for deployments that currently set one.
  const clear = buildBatchPatches([d1, d2], { ...EMPTY_BATCH_DRAFT, effort: "__default__" }, { user: false, canShare: true, providers });
  assert.equal(clear.patches.length, 1);
  assert.deepEqual(clear.patches[0]?.body, { reasoning_effort: null });

  // User scope ignores group and share.
  const userPlan = buildBatchPatches(
    [d1],
    { group: "ignored", weight: "20", share: "shared", effort: "" },
    { user: true, canShare: false, providers },
  );
  assert.deepEqual(userPlan.patches[0]?.body, { weight: 20 });
});

test("executeBatchUpdate chains server revisions and preserves partial progress on error", async () => {
  const d1 = dep("d1", "openai/gpt-5");
  const d2 = dep("d2", "openai/o3");
  const plan = buildBatchPatches([d1, d2], { ...EMPTY_BATCH_DRAFT, weight: "25" }, { user: false, canShare: false, providers: [] });
  const calls: { id: string; rev: unknown; weight: unknown }[] = [];
  const ok = await executeBatchUpdate(plan, "rev-0", async (id, body) => {
    calls.push({ id, rev: body.expected_revision, weight: body.weight });
    return viewOf(`rev-${calls.length}`);
  });
  assert.equal(ok.error, null);
  assert.equal(ok.updated, 2);
  assert.equal(ok.lastView?.revision, "rev-2");
  assert.deepEqual(calls, [
    { id: "d1", rev: "rev-0", weight: 25 },
    { id: "d2", rev: "rev-1", weight: 25 },
  ]);

  // Mid-batch failure still returns lastView from first successful write so local revision stays current.
  let step = 0;
  const partial = await executeBatchUpdate(plan, "rev-0", async () => {
    step += 1;
    if (step === 1) return viewOf("rev-1");
    throw new Error("boom");
  });
  assert.equal(partial.updated, 1);
  assert.equal(partial.lastView?.revision, "rev-1");
  assert.ok(partial.error instanceof Error);
});

test("executeBatchDelete uses ONE atomic batch call when supported and falls back sequentially otherwise", async () => {
  const atomicCalls: { rev: string; remove: string[] }[] = [];
  const atomic = await executeBatchDelete(["d1", "d2", "d3"], "rev-a", true, {
    batchRemove: async (rev, remove) => {
      atomicCalls.push({ rev, remove });
      return viewOf("rev-b");
    },
    deleteOne: async () => {
      throw new Error("should not call deleteOne");
    },
  });
  assert.equal(atomic.error, null);
  assert.equal(atomic.deleted, 3);
  assert.equal(atomic.lastView?.revision, "rev-b");
  assert.deepEqual(atomicCalls, [{ rev: "rev-a", remove: ["d1", "d2", "d3"] }]);

  const seqCalls: { id: string; rev: string }[] = [];
  const seq = await executeBatchDelete(["d1", "d2"], "rev-0", false, {
    batchRemove: async () => {
      throw new Error("should not call batchRemove");
    },
    deleteOne: async (id, rev) => {
      seqCalls.push({ id, rev });
      return viewOf(`rev-${seqCalls.length}`);
    },
  });
  assert.equal(seq.error, null);
  assert.equal(seq.deleted, 2);
  assert.deepEqual(seqCalls, [
    { id: "d1", rev: "rev-0" },
    { id: "d2", rev: "rev-1" },
  ]);

  // Verify settings-models.tsx exposes Batch edit when >= 2 persisted models exist.
  const src = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  assert.match(src, /const canBatchEdit = editableDeployments\.length >= 2;/);
  assert.match(src, /\{t\.batchEdit\}/);
  assert.match(src, /executeBatchUpdate\(/);
  assert.match(src, /executeBatchDelete\(/);
});
