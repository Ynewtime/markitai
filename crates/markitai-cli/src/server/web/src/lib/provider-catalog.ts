// How the provider picker arranges the server's provider cards: saved
// connections, the common eight, then every other provider by name under a
// group filter. A provider appears once among the saved rows: the server's
// environment key folds into the provider's connection at its own endpoint,
// and a provider with a saved row is marked as added in Common and All, where
// choosing it opens that connection (contract v1.11). A server that sends no `group` (Python 1.3.0) still works:
// Common is inferred from the eight names and everything else is listed
// under All providers without a filter.
import type { DefaultSource, Deployment, DiscoveryResult, ModelCandidate, ProviderCard, ReasoningEffort } from "../api/types.ts";
import type { Dict } from "../i18n/index.ts";
import { isKimiCard } from "./kimi.ts";
import { aliasTarget, modelName, sameEndpoint } from "./models.ts";

/** A card's name in the interface. */
export function providerLabel(t: Dict, card: { id?: string; provider: string; label: string }): string {
  if (card.provider === "custom") return t.providerCustom;
  // Moonshot's open platform is Kimi's now (platform.kimi.com / platform.kimi.ai), beside Kimi Code.
  if (card.provider === "moonshot" && !isKimiCard(card)) return t.kimiPlatform;
  if (!card.label || card.label === "Unknown provider") {
    if (card.provider === "cursor-agent") return t.providerCursorCli;
    if (card.provider === "agy") return t.providerAgyCli;
    return card.provider ? `${t.providerUnknown} (${card.provider})` : t.providerUnknown;
  }
  return card.label;
}

/** The common providers, in the order the picker shows them. */
export const COMMON_PROVIDERS = ["openai", "anthropic", "gemini", "deepseek", "openrouter", "azure", "ollama", "mistral"];

/** The filter over All providers, in its order; `all` shows every group. */
export const PROVIDER_FILTERS = ["all", "clouds", "inference", "gateways", "local", "subscriptions", "makers"] as const;
export type ProviderFilter = (typeof PROVIDER_FILTERS)[number];

const SUBSCRIPTIONS = new Set(["claude-agent", "copilot", "chatgpt", "cursor-agent", "agy"]);
/** Clouds that sign requests with the server's own cloud credentials. */
const OWN_CREDENTIALS = new Set(["bedrock", "vertex_ai"]);

/** A subscription runtime signs in by itself: no key, no address. */
export const isSubscription = (card: Pick<ProviderCard, "provider" | "group">): boolean =>
  card.group === "subscriptions" || SUBSCRIPTIONS.has(card.provider);

/** Whether a model identifier belongs to a local subscription CLI (`chatgpt/`, `claude-agent/`, `copilot/`, `cursor-agent/`, `agy/`). */
export const isSubscriptionModel = (model: string): boolean => {
  const slash = model.indexOf("/");
  return slash > 0 && SUBSCRIPTIONS.has(model.slice(0, slash).toLowerCase());
};

/** Valid reasoning effort levels accepted by Markitai deployments and subscription CLIs. */
export const REASONING_EFFORTS: readonly ReasoningEffort[] = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"];

/** Legacy fallback levels for older backends that do not report `reasoning_efforts`. */
export const LEGACY_REASONING_EFFORTS: readonly ReasoningEffort[] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/** Per-subscription CLI allow-lists for older backends that omit `reasoning_efforts`. */
const SUBSCRIPTION_EFFORTS: Record<string, readonly ReasoningEffort[]> = {
  "claude-agent": ["low", "medium", "high", "xhigh", "max"],
  chatgpt: ["none", "minimal", "low", "medium", "high", "xhigh"],
  copilot: ["low", "medium", "high", "xhigh"],
  "cursor-agent": ["low", "medium", "high", "xhigh", "max"],
  agy: ["none", "low", "medium", "high", "xhigh", "max"],
};

/** Providers using the Anthropic Messages protocol (reject reasoning_effort != "none"). */
const NO_REASONING_EFFORT_PROVIDERS = new Set(["anthropic", "kimi_code", "bedrock"]);

/** Dynamic `reasoning_efforts` metadata reported by newer backends. */
export interface ReasoningEffortContext {
  candidates?: readonly Pick<ModelCandidate, "model" | "reasoning_efforts">[];
  discoveryEfforts?: readonly string[] | null;
  providerEfforts?: readonly string[] | null;
}

/** Normalize an API-provided effort array (`undefined`/`null` = unspecified; `[]` = explicitly unsupported). */
function normalizeEffortList(raw: readonly string[] | null | undefined): ReasoningEffort[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const seen = new Set<ReasoningEffort>();
  const out: ReasoningEffort[] = [];
  for (const item of raw) {
    const level = parseReasoningEffort(item, REASONING_EFFORTS);
    if (level && !seen.has(level)) {
      seen.add(level);
      out.push(level);
    }
  }
  return out;
}

function intersectEfforts(lists: readonly (readonly ReasoningEffort[])[]): ReasoningEffort[] {
  if (lists.length === 0) return [];
  const [first, ...rest] = lists;
  const sets = rest.map((list) => new Set(list));
  return (first ?? []).filter((level) => sets.every((set) => set.has(level)));
}

/** Whether a deployment uses the Anthropic Messages protocol and rejects reasoning_effort != "none". */
export function isAnthropicProtocolModel(provider: string, model: string): boolean {
  const normalized = provider.trim().toLowerCase();
  if (NO_REASONING_EFFORT_PROVIDERS.has(normalized)) return true;
  const bare = modelName(model).toLowerCase();
  if (normalized === "azure_ai") return bare.includes("claude");
  if (normalized === "vertex_ai" || normalized === "vertex_ai_beta") return bare.startsWith("claude");
  return false;
}

function legacyReasoningEffortOptions(normalized: string, selectedModels: readonly string[]): readonly ReasoningEffort[] | null {
  if (!normalized || NO_REASONING_EFFORT_PROVIDERS.has(normalized)) return null;
  const subscription = SUBSCRIPTION_EFFORTS[normalized];
  if (subscription) return subscription;
  if (selectedModels.length > 0 && selectedModels.every((model) => isAnthropicProtocolModel(normalized, model))) return null;
  return LEGACY_REASONING_EFFORTS;
}

/** Allowed reasoning effort values for a provider (and selected models), or null when the selector should be hidden.
 * Prefers server-supplied per-model `reasoning_efforts`, falling back to discovery-level, provider-level,
 * and finally legacy static rules for older backends. An explicit `[]` hides the selector. */
export function reasoningEffortOptions(
  provider: string,
  selectedModels: readonly string[] = [],
  context?: ReasoningEffortContext,
): readonly ReasoningEffort[] | null {
  const normalized = provider.trim().toLowerCase();
  if (!normalized) return null;

  const discoveryList = normalizeEffortList(context?.discoveryEfforts);
  const providerList = normalizeEffortList(context?.providerEfforts);
  const byModel = new Map<string, ReasoningEffort[]>();
  if (context?.candidates) {
    for (const candidate of context.candidates) {
      const list = normalizeEffortList(candidate.reasoning_efforts);
      if (list !== undefined) byModel.set(candidate.model.toLowerCase(), list);
    }
  }

  if (selectedModels.length > 0 && (byModel.size > 0 || discoveryList !== undefined || providerList !== undefined)) {
    const nonEmpty: (readonly ReasoningEffort[])[] = [];
    let resolvedAny = false;
    for (const model of selectedModels) {
      const explicit = byModel.get(model.toLowerCase()) ?? discoveryList ?? providerList;
      if (explicit !== undefined) {
        resolvedAny = true;
        if (explicit.length > 0) nonEmpty.push(explicit);
      } else {
        const legacy = legacyReasoningEffortOptions(normalized, [model]);
        if (legacy && legacy.length > 0) nonEmpty.push(legacy);
      }
    }
    if (resolvedAny) {
      if (nonEmpty.length === 0) return null;
      const common = intersectEfforts(nonEmpty);
      return common.length > 0 ? common : null;
    }
  }

  if (discoveryList !== undefined) return discoveryList.length > 0 ? discoveryList : null;
  if (providerList !== undefined) return providerList.length > 0 ? providerList : null;
  return legacyReasoningEffortOptions(normalized, selectedModels);
}

/** Whether a specific model accepts the given reasoning effort level. */
export function modelSupportsEffort(
  provider: string,
  model: string,
  effort: ReasoningEffort,
  context?: ReasoningEffortContext,
): boolean {
  const options = reasoningEffortOptions(provider, [model], context);
  return options !== null && options.includes(effort);
}

/** Validate a reasoning effort string strictly against `REASONING_EFFORTS` (or a provider-specific subset). */
export function parseReasoningEffort(
  value: string | null | undefined,
  allowed: readonly ReasoningEffort[] = REASONING_EFFORTS,
): ReasoningEffort | null {
  if (!value) return null;
  const normalized = value.trim().toLowerCase();
  return allowed.find((level) => level === normalized) ?? null;
}

/** Prefill state derived from a provider discovery response (local CLI config or runtime flagship default). */
export interface DiscoveryPrefill {
  /** Model ID to pre-select in the picker, or null when absent or already configured for this group/endpoint. */
  model: string | null;
  /** Synthetic candidate row when `default_model` is valid (e.g. `copilot/auto`) but not in `result.models`. */
  extraCandidate: ModelCandidate | null;
  /** Default reasoning effort to prefill, or null when unset or unsupported by this provider. */
  effort: ReasoningEffort | null;
  /** Where the default came from (`local_config` or `runtime_default`). */
  source: DefaultSource | null;
}

/** Compute the Add Model form prefill from a provider discovery response without duplicating configured models. */
export function prefillDiscovery(
  result: Pick<DiscoveryResult, "status" | "models" | "default_model" | "default_effort" | "default_source" | "reasoning_efforts"> & { provider?: string },
  deployments: readonly Deployment[],
  group: string,
  endpoint: string,
  defaultBase?: string | null,
  providerEfforts?: readonly string[] | null,
): DiscoveryPrefill {
  if (result.status === "unavailable") {
    return { model: null, extraCandidate: null, effort: null, source: null };
  }
  const source: DefaultSource | null =
    result.default_source === "local_config" || result.default_source === "runtime_default" ? result.default_source : null;
  const rawDefault = result.default_model?.trim() || "";
  const listed = result.models.map((candidate) => candidate.model);
  const resolved = rawDefault ? (listed.includes(rawDefault) ? rawDefault : (aliasTarget(rawDefault, listed) ?? rawDefault)) : "";
  const allowed = result.provider
    ? reasoningEffortOptions(result.provider, resolved ? [resolved] : [], {
        candidates: result.models,
        discoveryEfforts: result.reasoning_efforts,
        providerEfforts,
      })
    : REASONING_EFFORTS;
  const effort = allowed ? parseReasoningEffort(result.default_effort, allowed) : null;
  if (!rawDefault) {
    return { model: null, extraCandidate: null, effort, source };
  }
  const extraCandidate: ModelCandidate | null = listed.includes(resolved)
    ? null
    : { model: resolved, label: modelName(resolved), supports_vision: false };
  const here = deployments.filter(
    (deployment) => deployment.routing_group === group.trim() && sameEndpoint(deployment.api_base, endpoint, defaultBase),
  );
  const alreadyConfigured = here.some(
    (deployment) => deployment.model === resolved || deployment.model === rawDefault || aliasTarget(deployment.model, listed) === resolved,
  );
  return {
    model: alreadyConfigured ? null : resolved,
    extraCandidate,
    effort,
    source,
  };
}

/** Session-detected models shown on the Models page: local subscription CLIs
 * are probed only on demand when the user opens that provider under Add models,
 * never surfaced uninvited as session-detected rows (even against older backends). */
export const visibleDetected = <T extends { model: string }>(detected: readonly T[]): T[] =>
  detected.filter((item) => !isSubscriptionModel(item.model));

/** Bedrock and Vertex AI read the server's cloud credentials and need no address. */
export const usesCloudCredentials = (card: Pick<ProviderCard, "provider">): boolean => OWN_CREDENTIALS.has(card.provider);

/** Providers that sign in with the server's own login whatever key an entry
 * carries, so the settings API refuses them an address (contract v1.9): they
 * take none here, and the page names the login instead. `google` is the
 * Google login; the others are the token variable. Bedrock is not here: with an
 * address it sends no server credential, so its optional address stays. */
const OWN_ENDPOINT_LOGIN: Record<string, string> = {
  vertex_ai: "google",
  vertex_ai_beta: "google",
  watsonx: "WATSONX_TOKEN",
  watsonx_text: "WATSONX_TOKEN",
  gigachat: "GIGACHAT_ACCESS_TOKEN",
};

/** The server login a provider always uses at its own endpoint, or null when it may take an address. */
export const ownEndpointLogin = (card: Pick<ProviderCard, "provider">): string | null => OWN_ENDPOINT_LOGIN[card.provider] ?? null;

/** Providers that publish no model list, by both backends' catalogues. A
 * saved connection's card may still claim a list (Python 1.3.0 sends
 * `supports_discovery: true` for every saved connection), so the page knows
 * these by name and offers model IDs by hand instead of a failed load. A
 * provider one backend still lists by hand (Python 1.3.0: Perplexity, Z.ai,
 * Fireworks AI) answers a load with `source: "manual"`, which the page takes
 * the same way. */
const NO_MODEL_LIST = new Set(["bedrock", "vertex_ai", "vertex_ai_beta"]);

/** Whether the page can load a provider's model list. */
export const listsModels = (card: Pick<ProviderCard, "provider" | "supports_discovery">): boolean =>
  card.supports_discovery !== false && !NO_MODEL_LIST.has(card.provider);

/** The brand mark a card names; a server that names none (Python 1.3.0) gets
 * the mark whose key is the provider's prefix, when there is one. */
export const iconKey = (card: Pick<ProviderCard, "provider" | "icon">): string | null =>
  card.icon === undefined ? card.provider : card.icon;

/** A card that offers a provider to connect, rather than a connection. */
const builtIn = (card: ProviderCard): boolean => card.kind !== "configured" && card.kind !== "environment";

/** One provider in the Common grid or the All list: the card selecting it opens. */
export interface ProviderChoice {
  provider: string;
  label: string;
  group: string | null;
  icon: string | null;
  card: ProviderCard;
  /** The provider has a saved row; choosing it opens that connection. */
  added: boolean;
}

/** How a saved row authenticates: the server's key variable, a key saved in
 * the connection, none, or nothing to say (subscriptions, local servers, clouds). */
export type SavedAuth = { kind: "environment"; variable: string } | { kind: "key" } | { kind: "none" } | null;

const variableOf = (credential: string | undefined): string | null => (credential?.trim().startsWith("env:") ? credential.trim().slice(4).trim() || null : null);

const originOf = (value: string | null | undefined): string | null => {
  if (!value) return null;
  try {
    return new URL(value).origin;
  } catch {
    return value;
  }
};

/** A connection at its provider's own endpoint (no address, or the default one). */
export const atOwnEndpoint = (card: Pick<ProviderCard, "api_base" | "default_base">): boolean =>
  !card.api_base || (card.default_base != null && originOf(card.api_base) === originOf(card.default_base));

/** What a saved row says about its key; `environment` is the server's key card folded into it. */
export function savedAuth(card: ProviderCard, environment: ProviderCard | null = null, served: string | null = null): SavedAuth {
  if (card.kind === "environment") return { kind: "environment", variable: variableOf(card.credential) ?? card.source };
  const variable = variableOf(card.credential);
  if (variable) return { kind: "environment", variable };
  if (card.api_key_configured) return { kind: "key" };
  if (environment) return { kind: "environment", variable: variableOf(environment.credential) ?? environment.source };
  // A model written by hand without a key (a `legacy:` connection) uses the
  // server's key variable wherever it points, as conversions do.
  if (served && card.provider_id?.startsWith("legacy:")) return { kind: "environment", variable: served };
  if (card.key_optional || isSubscription(card) || card.provider === "custom") return null;
  return card.kind === "configured" ? { kind: "none" } : null;
}

export interface ProviderArrangement {
  /** Saved connections and server environment credentials, as the server lists them,
   * an environment card folded into its provider's connection at its own endpoint. */
  saved: ProviderCard[];
  /** The environment card folded into a saved row, by the row's card id. */
  folded: Map<string, ProviderCard>;
  /** The server's key variable for each provider that has one. */
  variables: Map<string, string>;
  common: ProviderChoice[];
  /** Every other provider, by label, within the filter. */
  all: ProviderChoice[];
  /** The filters with at least one provider; only `all` when the server sends no groups. */
  filters: ProviderFilter[];
  /** Providers offered in Common and All before searching or filtering. */
  total: number;
}

const fold = (text: string) => text.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();

/** Whether a card matches a search: by name, model prefix or alias. */
export function matches(card: Pick<ProviderCard, "provider" | "label" | "aliases">, label: string, query: string): boolean {
  const words = fold(query).split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const haystack = [label, card.provider, ...(card.aliases ?? [])].map(fold).join(" \u0000 ");
  // Prefixes are written with underscores; a search may use spaces or hyphens.
  const loose = haystack.replace(/[_-]/g, " ");
  return words.every((word) => haystack.includes(word) || loose.includes(word.replace(/[_-]/g, " ")));
}

export function arrangeProviders(
  cards: ProviderCard[],
  options: { query: string; filter: ProviderFilter; label: (card: ProviderCard) => string },
): ProviderArrangement {
  const listed = cards.filter((card) => !builtIn(card));
  // The server's key for a provider and the provider's connection at its own
  // endpoint are one row: the connection, which says it uses the key.
  const folded = new Map<string, ProviderCard>();
  const absorbed = new Set<ProviderCard>();
  for (const environment of listed.filter((card) => card.kind === "environment")) {
    const variable = variableOf(environment.credential) ?? environment.source;
    const own = listed.filter((card) => card.kind === "configured" && card.provider === environment.provider && atOwnEndpoint(card) && !folded.has(card.id));
    const host =
      own.find((card) => variableOf(card.credential) === variable) ?? own.find((card) => !card.api_key_configured && !variableOf(card.credential)) ?? own[0];
    if (!host) continue;
    folded.set(host.id, environment);
    absorbed.add(environment);
  }
  const saved = listed.filter((card) => !absorbed.has(card));
  const variables = new Map<string, string>();
  for (const card of listed) if (card.kind === "environment") variables.set(card.provider, variableOf(card.credential) ?? card.source);
  // Every provider but the OpenAI-compatible endpoint (each one is another server) is added once saved.
  const savedRow = new Map<string, ProviderCard>();
  for (const card of saved) if (card.provider !== "custom" && !savedRow.has(card.provider)) savedRow.set(card.provider, card);
  const grouped = cards.some((card) => typeof card.group === "string");
  // The Kimi card stands for both Kimi services (see kimi.ts): it opens a saved
  // connection only when both have one, else it asks for another key.
  const kimi = cards.some(isKimiCard);
  const kimiRow = savedRow.has("moonshot") && savedRow.has("kimi_code") ? savedRow.get("moonshot") : undefined;
  // One choice per provider: its built-in card, else the first saved or
  // environment connection (whose provider the server no longer offers).
  const choices = new Map<string, ProviderChoice>();
  for (const card of [...cards.filter(builtIn), ...saved]) {
    if (choices.has(card.provider) || (kimi && card.provider === "kimi_code")) continue;
    if (!builtIn(card) && !(grouped ? card.group : COMMON_PROVIDERS.includes(card.provider))) continue;
    const common = grouped ? card.group === "common" : COMMON_PROVIDERS.includes(card.provider);
    const row = isKimiCard(card) ? kimiRow : savedRow.get(card.provider);
    choices.set(card.provider, {
      provider: card.provider,
      label: options.label(card),
      group: common ? "common" : grouped ? (card.group ?? null) : null,
      icon: iconKey(card),
      card: row ?? card,
      added: row !== undefined,
    });
  }
  const offered = [...choices.values()];
  const rank = (choice: ProviderChoice) => {
    const index = COMMON_PROVIDERS.indexOf(choice.provider);
    return index < 0 ? COMMON_PROVIDERS.length : index;
  };
  const common = offered.filter((choice) => choice.group === "common").sort((a, b) => rank(a) - rank(b));
  const rest = offered
    .filter((choice) => choice.group !== "common")
    .sort((a, b) => a.label.localeCompare(b.label, "en", { sensitivity: "base" }) || a.provider.localeCompare(b.provider));
  const filters = PROVIDER_FILTERS.filter((filter) => filter === "all" || rest.some((choice) => choice.group === filter));
  const filter = filters.includes(options.filter) ? options.filter : "all";
  const found = (choice: ProviderChoice) => matches(choice.card, choice.label, options.query);
  return {
    saved: saved.filter((card) => matches(card, options.label(card), options.query)),
    folded,
    variables,
    common: common.filter(found),
    all: rest.filter((choice) => (filter === "all" || choice.group === filter) && found(choice)),
    filters,
    total: offered.length,
  };
}

/** One or two letters for a provider without a brand mark: the initials of
 * its first two words, without generic ones ("AI", "Labs", …). */
export function monogram(label: string): string {
  const words = label
    .split(/[\s/._-]+/)
    .filter((word) => word && !/^(ai|labs?|api|inc|cloud|inference)$/i.test(word));
  const letters = (words.length ? words : [label]).slice(0, 2).map((word) => [...word][0] ?? "");
  return letters.join("").toUpperCase();
}
