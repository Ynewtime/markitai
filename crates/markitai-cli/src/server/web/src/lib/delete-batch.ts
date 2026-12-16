// Pure batch-deletion planning and settlement: groups whole-submission deletes
// for the wire while expanding both successes and failures back to item keys so
// counts match what the user selected and failed items remain checked for retry.
import type { SessionItem } from "./session.ts";

export interface BatchDeletePlan {
  jobIds: string[];
  singles: SessionItem[];
}

export interface JobDeleteOutcome {
  jobId: string;
  error: unknown;
}

export interface ItemDeleteOutcome {
  item: SessionItem;
  error: unknown;
}

export interface BatchDeleteFailure {
  item: SessionItem;
  error: unknown;
}

export interface BatchDeleteSettlement {
  /** Conversions (items) removed, counting those that were already gone. */
  removed: number;
  /** Every conversion item that failed to delete, expanded across failed whole-job requests. */
  failed: BatchDeleteFailure[];
  /** Item keys confirmed removed (so callers can drop only these from the selection). */
  deletedKeys: Set<string>;
  /** Submission IDs whose every member is now gone. */
  emptiedJobs: Set<string>;
}

/** Collapse whole-submission selections into jobIds while leaving partial selections as singles. */
export function planBatchDelete(allItems: readonly SessionItem[], chosen: readonly SessionItem[]): BatchDeletePlan {
  const byJob = new Map<string, SessionItem[]>();
  for (const item of chosen) {
    const group = byJob.get(item.jobId);
    if (group) group.push(item);
    else byJob.set(item.jobId, [item]);
  }
  const jobIds: string[] = [];
  const singles: SessionItem[] = [];
  for (const [jobId, members] of byJob) {
    const totalInJob = allItems.filter((item) => item.jobId === jobId).length;
    if (totalInJob > 0 && totalInJob === members.length) jobIds.push(jobId);
    else singles.push(...members);
  }
  return { jobIds, singles };
}

/** Reconcile job-level and item-level outcomes back to per-item counts, keys, and failures. */
export function settleBatchDelete(
  allItems: readonly SessionItem[],
  chosenSingles: readonly SessionItem[],
  jobOutcomes: readonly JobDeleteOutcome[],
  itemOutcomes: readonly ItemDeleteOutcome[],
): BatchDeleteSettlement {
  let removed = 0;
  const failed: BatchDeleteFailure[] = [];
  const deletedKeys = new Set<string>();
  const deletedJobs = new Set<string>();

  for (const { jobId, error } of jobOutcomes) {
    const members = allItems.filter((item) => item.jobId === jobId);
    if (error === null) {
      deletedJobs.add(jobId);
      for (const member of members) deletedKeys.add(member.key);
      removed += members.length;
    } else {
      for (const member of members) failed.push({ item: member, error });
    }
  }

  for (const { item, error } of itemOutcomes) {
    if (error === null) {
      deletedKeys.add(item.key);
      removed += 1;
    } else {
      failed.push({ item, error });
    }
  }

  const emptiedJobs = new Set(deletedJobs);
  for (const jobId of new Set(chosenSingles.map((item) => item.jobId))) {
    if (!allItems.some((item) => item.jobId === jobId && !deletedKeys.has(item.key))) {
      emptiedJobs.add(jobId);
    }
  }

  return { removed, failed, deletedKeys, emptiedJobs };
}

/** Remove only confirmed-deleted keys from a checked selection set, preserving failed items. */
export function remainingChecked(checked: ReadonlySet<string>, deletedKeys: ReadonlySet<string>): Set<string> {
  const next = new Set<string>();
  for (const key of checked) {
    if (!deletedKeys.has(key)) next.add(key);
  }
  return next;
}
