import assert from "node:assert/strict";
import test from "node:test";
import type { ItemPayload } from "../api/types.ts";
import { planBatchDelete, remainingChecked, settleBatchDelete } from "./delete-batch.ts";
import { itemFromPayload, type SessionItem } from "./session.ts";

function makeItem(jobId: string, itemId: string, name: string): SessionItem {
  const payload: ItemPayload = {
    item_id: itemId,
    name,
    kind: "url",
    status: "done",
    error: null,
    output: `${itemId}.md`,
    output_name: null,
    duration_ms: 1100,
    finished_at: "2026-12-16T14:14:00Z",
    cost_usd: null,
    llm_enhanced: false,
    operation: "convert",
    skipped: false,
    skip_reason: null,
    retryable: true,
    warnings: [],
  };
  return itemFromPayload(jobId, payload, 0);
}

test("whole-group failure expands across every member item instead of counting as 1", () => {
  // Five selected items: 3 in one submission (group-a) + 2 standalone items (single-b, single-c).
  const a1 = makeItem("group-a", "i1", "https://arxiv.org/pdf/1705.08807");
  const a2 = makeItem("group-a", "i2", "https://arxiv.org/pdf/1705.08807");
  const a3 = makeItem("group-a", "i3", "https://example.com/third");
  const b1 = makeItem("single-b", "i1", "https://x.com/user/1");
  const c1 = makeItem("single-c", "i1", "https://x.com/user/2");
  const all = [a1, a2, a3, b1, c1];

  const plan = planBatchDelete(all, all);
  assert.deepEqual(plan.jobIds.sort(), ["group-a", "single-b", "single-c"]);
  assert.equal(plan.singles.length, 0);

  const err = new Error("conflict");
  const result = settleBatchDelete(
    all,
    plan.singles,
    [
      { jobId: "group-a", error: err },
      { jobId: "single-b", error: null },
      { jobId: "single-c", error: null },
    ],
    [],
  );

  assert.equal(result.removed, 2);
  assert.equal(result.failed.length, 3);
  assert.deepEqual(
    result.failed.map((entry) => entry.item.key),
    [a1.key, a2.key, a3.key],
  );
  assert.deepEqual([...result.deletedKeys].sort(), [b1.key, c1.key].sort());
  assert.deepEqual([...result.emptiedJobs].sort(), ["single-b", "single-c"]);

  // Selection retains only the 3 failed items so the user can inspect or retry immediately.
  const checked = new Set(all.map((item) => item.key));
  const kept = remainingChecked(checked, result.deletedKeys);
  assert.deepEqual([...kept].sort(), [a1.key, a2.key, a3.key].sort());
});

test("partial submission delete keeps non-empty submission and drops only deleted single keys", () => {
  const a1 = makeItem("group-a", "i1", "one.pdf");
  const a2 = makeItem("group-a", "i2", "two.pdf");
  const all = [a1, a2];

  const plan = planBatchDelete(all, [a1]);
  assert.deepEqual(plan.jobIds, []);
  assert.deepEqual(plan.singles.map((i) => i.key), [a1.key]);

  const result = settleBatchDelete(all, plan.singles, [], [{ item: a1, error: null }]);
  assert.equal(result.removed, 1);
  assert.equal(result.failed.length, 0);
  assert.deepEqual([...result.deletedKeys], [a1.key]);
  assert.equal(result.emptiedJobs.size, 0);
});

test("chunk network failure reports every member of failed jobs and singles", () => {
  const a1 = makeItem("group-a", "i1", "one.pdf");
  const a2 = makeItem("group-a", "i2", "two.pdf");
  const b1 = makeItem("group-b", "i1", "three.pdf");
  const b2 = makeItem("group-b", "i2", "four.pdf");
  const all = [a1, a2, b1, b2];

  const plan = planBatchDelete(all, [a1, a2, b1]);
  assert.deepEqual(plan.jobIds, ["group-a"]);
  assert.deepEqual(plan.singles.map((i) => i.key), [b1.key]);

  const netErr = new Error("network");
  const result = settleBatchDelete(
    all,
    plan.singles,
    [{ jobId: "group-a", error: netErr }],
    [{ item: b1, error: netErr }],
  );
  assert.equal(result.removed, 0);
  assert.equal(result.failed.length, 3);
  assert.equal(result.deletedKeys.size, 0);
  assert.equal(result.emptiedJobs.size, 0);
});
