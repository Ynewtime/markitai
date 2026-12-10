// Pure helpers for Batch Edit Mode on the Models settings page: grouping saved
// deployments by provider, resolving valid reasoning efforts for a selection,
// building minimal PATCH payloads, and applying batch updates / deletions cleanly.
import type { Deployment, ModelShare, ProviderCard, ReasoningEffort, SettingsView, UserModelsView } from "../api/types.ts";
import { parseWeight } from "./models.ts";
import { modelSupportsEffort, reasoningEffortOptions } from "./provider-catalog.ts";

export type BatchEffortChoice = "" | "__default__" | ReasoningEffort;
export type BatchShareChoice = "" | ModelShare;

export interface BatchDraft {
  group: string;
  weight: string;
  share: BatchShareChoice;
  effort: BatchEffortChoice;
}

export const EMPTY_BATCH_DRAFT: BatchDraft = {
  group: "",
  weight: "",
  share: "",
  effort: "",
};

/** Extract the provider prefix of a deployment's model identifier. */
export function deploymentProvider(model: string): string {
  const slash = model.indexOf("/");
  return slash > 0 ? model.slice(0, slash).toLowerCase() : "openai";
}

/** Find the provider card matching a deployment, used for provider-level `reasoning_efforts`. */
export function providerCardFor(deployment: Deployment, providers: readonly ProviderCard[]): ProviderCard | undefined {
  const name = deploymentProvider(deployment.model);
  const matches = providers.filter((card) => card.provider === name);
  return (
    matches.find((card) => card.api_base != null && card.api_base === deployment.api_base) ??
    matches.find((card) => card.kind === "configured") ??
    matches[0]
  );
}

/** Distinct providers present among persisted deployments, preserving appearance order. */
export function batchProviderGroups(deployments: readonly Deployment[]): { provider: string; ids: string[] }[] {
  const groups = new Map<string, string[]>();
  for (const deployment of deployments) {
    if (!deployment.persisted) continue;
    const provider = deploymentProvider(deployment.model);
    const list = groups.get(provider);
    if (list) list.push(deployment.deployment_id);
    else groups.set(provider, [deployment.deployment_id]);
  }
  return [...groups.entries()].map(([provider, ids]) => ({ provider, ids }));
}

/** Resolve the reasoning effort options supported by the given deployments.
 * Intersects non-empty effort lists across deployments that support effort,
 * returning null when none of the deployments support reasoning effort. */
export function batchReasoningEffortOptions(
  deployments: readonly Deployment[],
  providers: readonly ProviderCard[],
): readonly ReasoningEffort[] | null {
  const nonEmpty: (readonly ReasoningEffort[])[] = [];
  for (const deployment of deployments) {
    const provider = deploymentProvider(deployment.model);
    const card = providerCardFor(deployment, providers);
    const options = reasoningEffortOptions(provider, [deployment.model], {
      providerEfforts: card?.reasoning_efforts,
    });
    if (options && options.length > 0) nonEmpty.push(options);
  }
  if (nonEmpty.length === 0) return null;
  const [first, ...rest] = nonEmpty;
  const sets = rest.map((list) => new Set(list));
  const common = (first ?? []).filter((level) => sets.every((set) => set.has(level)));
  return common.length > 0 ? common : null;
}

export interface BatchPatchItem {
  deployment: Deployment;
  body: Record<string, unknown>;
}

export interface BatchPlan {
  patches: BatchPatchItem[];
  skipped: number;
  weightInvalid: boolean;
  hasChanges: boolean;
}

/** Build the minimal per-deployment PATCH bodies for a batch edit action. */
export function buildBatchPatches(
  selected: readonly Deployment[],
  draft: BatchDraft,
  options: { user: boolean; canShare: boolean; providers: readonly ProviderCard[] },
): BatchPlan {
  const nextGroup = !options.user ? draft.group.trim() : "";
  const rawWeight = draft.weight.trim();
  const parsedWeight = rawWeight === "" ? null : parseWeight(rawWeight);
  const weightInvalid = rawWeight !== "" && parsedWeight === null;
  const nextShare: ModelShare | null = !options.user && options.canShare && draft.share !== "" ? draft.share : null;
  const hasChanges = nextGroup !== "" || rawWeight !== "" || nextShare !== null || draft.effort !== "";

  if (!hasChanges || weightInvalid || selected.length === 0) {
    return { patches: [], skipped: 0, weightInvalid, hasChanges };
  }

  const patches: BatchPatchItem[] = [];
  let skipped = 0;

  for (const deployment of selected) {
    if (!deployment.persisted) continue;
    const body: Record<string, unknown> = {};
    if (nextGroup !== "" && deployment.routing_group !== nextGroup) {
      body.model_name = nextGroup;
    }
    if (parsedWeight !== null && deployment.weight !== parsedWeight) {
      body.weight = parsedWeight;
    }
    if (nextShare !== null) {
      const currentShare: ModelShare = deployment.share === "shared" ? "shared" : "private";
      if (currentShare !== nextShare) body.share = nextShare;
    }
    let effortUnsupported = false;
    if (draft.effort === "__default__") {
      if (deployment.reasoning_effort != null) body.reasoning_effort = null;
    } else if (draft.effort !== "") {
      const provider = deploymentProvider(deployment.model);
      const card = providerCardFor(deployment, options.providers);
      if (modelSupportsEffort(provider, deployment.model, draft.effort, { providerEfforts: card?.reasoning_efforts })) {
        if (deployment.reasoning_effort !== draft.effort) body.reasoning_effort = draft.effort;
      } else {
        effortUnsupported = true;
      }
    }

    if (Object.keys(body).length > 0) {
      patches.push({ deployment, body });
    } else if (effortUnsupported) {
      skipped += 1;
    }
  }

  return { patches, skipped, weightInvalid, hasChanges };
}

export type AnyModelsView = SettingsView | UserModelsView;

export interface BatchUpdateResult {
  updated: number;
  skipped: number;
  lastView: AnyModelsView | null;
  error: unknown;
}

/** Apply planned PATCHes sequentially, chaining each server-returned revision so
 * the entire batch behaves cleanly and never leaves the local revision stale. */
export async function executeBatchUpdate(
  plan: BatchPlan,
  revision: string,
  updateDeployment: (id: string, body: Record<string, unknown>) => Promise<AnyModelsView>,
): Promise<BatchUpdateResult> {
  let currentRevision = revision;
  let lastView: AnyModelsView | null = null;
  let updated = 0;
  for (const patch of plan.patches) {
    try {
      const next = await updateDeployment(patch.deployment.deployment_id, {
        expected_revision: currentRevision,
        ...patch.body,
      });
      lastView = next;
      currentRevision = next.revision;
      updated += 1;
    } catch (error: unknown) {
      return { updated, skipped: plan.skipped, lastView, error };
    }
  }
  return { updated, skipped: plan.skipped, lastView, error: null };
}

export interface BatchDeleteResult {
  deleted: number;
  lastView: AnyModelsView | null;
  error: unknown;
}

/** Delete multiple deployments in ONE atomic `deployments/batch` call when the
 * backend supports `batch_remove`, falling back to sequential DELETEs otherwise. */
export async function executeBatchDelete(
  ids: readonly string[],
  revision: string,
  batchRemoveSupported: boolean,
  ops: {
    batchRemove: (revision: string, remove: string[]) => Promise<AnyModelsView>;
    deleteOne: (id: string, revision: string) => Promise<AnyModelsView>;
  },
): Promise<BatchDeleteResult> {
  if (ids.length === 0) return { deleted: 0, lastView: null, error: null };
  if (batchRemoveSupported) {
    try {
      const next = await ops.batchRemove(revision, [...ids]);
      return { deleted: ids.length, lastView: next, error: null };
    } catch (error: unknown) {
      return { deleted: 0, lastView: null, error };
    }
  }
  let currentRevision = revision;
  let lastView: AnyModelsView | null = null;
  let deleted = 0;
  for (const id of ids) {
    try {
      const next = await ops.deleteOne(id, currentRevision);
      lastView = next;
      currentRevision = next.revision;
      deleted += 1;
    } catch (error: unknown) {
      return { deleted, lastView, error };
    }
  }
  return { deleted, lastView, error: null };
}
