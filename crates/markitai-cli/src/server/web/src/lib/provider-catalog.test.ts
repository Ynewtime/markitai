import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type { ProviderCard } from "../api/types.ts";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { arrangeProviders, iconKey, isAnthropicProtocolModel, isSubscription, isSubscriptionModel, LEGACY_REASONING_EFFORTS, listsModels, matches, modelSupportsEffort, monogram, ownEndpointLogin, parseReasoningEffort, prefillDiscovery, providerLabel, REASONING_EFFORTS, reasoningEffortOptions, usesCloudCredentials, visibleDetected } from "./provider-catalog.ts";

const card = (provider: string, label: string, extra: Partial<ProviderCard> = {}): ProviderCard => ({
  id: `common:${provider}`,
  provider,
  label,
  kind: "common",
  status: "needs_credentials",
  source: "built_in",
  supports_discovery: true,
  ...extra,
});
const label = (item: ProviderCard) => item.label;
const names = (choices: { provider: string }[]) => choices.map((choice) => choice.provider);

// As the Rust server sends them: a group, an icon key (null for a monogram) and aliases.
const rust: ProviderCard[] = [
  card("openai", "OpenAI", { group: "common", icon: "openai", aliases: [] }),
  card("anthropic", "Anthropic", { group: "common", icon: "anthropic", aliases: ["claude"] }),
  card("mistral", "Mistral AI", { group: "common", icon: "mistral", kind: "compatible", aliases: [] }),
  card("ollama", "Ollama", { group: "common", icon: "ollama", aliases: ["ollama_chat"] }),
  card("groq", "Groq", { group: "inference", icon: "groq", kind: "compatible", aliases: [] }),
  card("bedrock", "Amazon Bedrock", { group: "clouds", icon: "bedrock", aliases: ["aws"] }),
  card("databricks", "Databricks", { group: "clouds", icon: null, kind: "compatible", aliases: [] }),
  card("copilot", "GitHub Copilot", { group: "subscriptions", icon: "githubcopilot", aliases: ["github"] }),
  card("custom", "OpenAI-compatible endpoint", { group: "local", icon: null, aliases: ["openai_like"] }),
  card("hosted_vllm", "vLLM", { group: "local", icon: "vllm", kind: "compatible", aliases: [] }),
];

test("the common eight come first in their order; the rest by name under a group filter", () => {
  const view = arrangeProviders(rust, { query: "", filter: "all", label });
  assert.deepEqual(names(view.common), ["openai", "anthropic", "ollama", "mistral"]);
  assert.deepEqual(names(view.all), ["bedrock", "databricks", "copilot", "groq", "custom", "hosted_vllm"]);
  assert.deepEqual(view.filters, ["all", "clouds", "inference", "local", "subscriptions"]);
  assert.equal(view.total, rust.length);
  const clouds = arrangeProviders(rust, { query: "", filter: "clouds", label });
  assert.deepEqual(names(clouds.all), ["bedrock", "databricks"]);
  // A filter that names no group of this server shows everything.
  assert.deepEqual(names(arrangeProviders(rust, { query: "", filter: "makers", label }).all), names(view.all));
});

test("search reads names, prefixes and aliases, and narrows every section", () => {
  const search = (query: string, filter: "all" | "local" = "all") => arrangeProviders(rust, { query, filter, label });
  assert.deepEqual(names(search("claude").common), ["anthropic"]);
  assert.deepEqual(names(search("OLLAMA chat").common), ["ollama"]);
  assert.deepEqual(names(search("hosted vllm").all), ["hosted_vllm"]);
  assert.deepEqual(names(search("openai_like").all), ["custom"]);
  assert.deepEqual(names(search("aws").all), ["bedrock"]);
  assert.deepEqual(names(search("v", "local").all), ["hosted_vllm"]);
  const none = search("watsonx");
  assert.equal(none.common.length + none.all.length + none.saved.length, 0);
  assert.ok(matches(card("veniceai", "Venice AI"), "Venice AI", "venice ai"));
});

test("a saved connection is a row, and its provider stays offered through it", () => {
  const saved = card("anthropic", "Anthropic", { id: "provider:p1", provider_id: "p1", kind: "configured", group: "common", icon: "anthropic", model_count: 2 });
  const environment = card("groq", "Groq", { id: "env:groq", kind: "environment", source: "GROQ_API_KEY", group: "inference", icon: "groq" });
  // The server hides a provider's built-in card once a connection exists.
  const cards = [...rust.filter((item) => item.provider !== "anthropic" && item.provider !== "groq"), saved, environment];
  const view = arrangeProviders(cards, { query: "", filter: "all", label });
  assert.deepEqual(view.saved.map((item) => item.id), ["provider:p1", "env:groq"]);
  assert.equal(view.common.find((choice) => choice.provider === "anthropic")?.card, saved);
  assert.equal(view.all.find((choice) => choice.provider === "groq")?.card, environment);
  assert.deepEqual(names(arrangeProviders(cards, { query: "groq", filter: "all", label }).all), ["groq"]);
});

test("without groups (Python 1.3.0) Common is inferred from the eight names and the rest has no filter", () => {
  const python = [
    card("openai", "OpenAI"),
    card("anthropic", "Anthropic"),
    card("gemini", "Gemini"),
    card("ollama", "Ollama"),
    card("deepseek", "DeepSeek"),
    card("openrouter", "OpenRouter"),
    card("azure", "Azure OpenAI"),
    card("custom", "OpenAI-compatible endpoint"),
    card("xai", "xAI", { kind: "compatible" }),
    card("openai", "OpenAI", { id: "provider:p2", provider_id: "p2", kind: "configured" }),
  ];
  const view = arrangeProviders(python, { query: "", filter: "clouds", label });
  assert.deepEqual(names(view.common), ["openai", "anthropic", "gemini", "deepseek", "openrouter", "azure", "ollama"]);
  assert.deepEqual(names(view.all), ["custom", "xai"]);
  assert.deepEqual(view.filters, ["all"]);
  assert.deepEqual(view.saved.map((item) => item.id), ["provider:p2"]);
  // Without an icon key, a mark named like the prefix is tried.
  assert.equal(iconKey(python[0]!), "openai");
  assert.equal(iconKey(rust[6]!), null);
});

test("subscriptions and the clouds with their own credentials are recognised with or without groups", () => {
  assert.ok(isSubscription(card("chatgpt", "ChatGPT")));
  assert.ok(isSubscription(card("copilot", "GitHub Copilot", { group: "subscriptions" })));
  assert.ok(isSubscription(card("cursor-agent", "Cursor CLI")));
  assert.ok(isSubscription(card("agy", "Antigravity CLI")));
  assert.ok(!isSubscription(card("openai", "OpenAI", { group: "common" })));
  assert.ok(usesCloudCredentials(card("vertex_ai", "Vertex AI")) && !usesCloudCredentials(card("azure_ai", "Azure AI Foundry")));
});

test("a monogram is one or two initials without generic words", () => {
  assert.equal(monogram("Databricks"), "D");
  assert.equal(monogram("Sarvam AI"), "S");
  assert.equal(monogram("Docker Model Runner"), "DM");
  assert.equal(monogram("text-generation-webui"), "TG");
  assert.equal(monogram("AI/ML API"), "M");
  assert.equal(monogram("SCX.ai"), "S");
  assert.equal(monogram("W&B Inference"), "W");
});

test("a provider the server refuses an address names its login instead; Bedrock keeps its address", () => {
  // Contract v1.9: Vertex AI (and watsonx, GigaChat) sign in with the server's
  // own login at any address, so the page offers them none.
  assert.equal(ownEndpointLogin(card("vertex_ai", "Vertex AI")), "google");
  assert.equal(ownEndpointLogin(card("vertex_ai_beta", "Vertex AI")), "google");
  assert.equal(ownEndpointLogin(card("watsonx", "watsonx")), "WATSONX_TOKEN");
  assert.equal(ownEndpointLogin(card("gigachat", "GigaChat")), "GIGACHAT_ACCESS_TOKEN");
  for (const provider of ["bedrock", "openai", "azure", "custom", "ollama"]) assert.equal(ownEndpointLogin(card(provider, provider)), null, provider);
  assert.equal(en.ownEndpointNote("Vertex AI", en.googleLogin), "Uses this server's Google login at Vertex AI's own endpoint.");
  assert.equal(zh.ownEndpointNote("Vertex AI", zh.googleLogin), "使用这台服务器的 Google 登录，只连接 Vertex AI 自己的接口。");
  assert.equal(ja.ownEndpointNote("Vertex AI", ja.googleLogin), "このサーバーの Google ログインで、Vertex AI 自身のエンドポイントに接続します。");
  assert.equal(ja.ownEndpointNote("watsonx", "WATSONX_TOKEN"), "このサーバーの WATSONX_TOKEN で、watsonx 自身のエンドポイントに接続します。");
});

test("the add form sends no address for a provider that takes none", () => {
  // The page passes an empty address for these, whatever the draft held.
  const source = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  assert.match(source, /deploymentCredentials\(target, draftKey, login === null && !atDefault \? draftBase : "", found\)/);
  assert.match(source, /discoveryRequest\(from, draftKey, login === null \? draftBase : "", refresh\)/);
  assert.match(source, /baseOptional = [^;]*login === null;/);
});

test("a provider without a model list takes model IDs by hand, even when a saved card claims a list", () => {
  // Python 1.3.0 sends `supports_discovery: true` for every saved connection.
  const saved = { kind: "configured" as const, provider_id: "p1", supports_discovery: true };
  for (const provider of ["vertex_ai", "vertex_ai_beta", "bedrock"]) {
    assert.equal(listsModels(card(provider, provider, saved)), false, provider);
  }
  for (const provider of ["openai", "copilot", "groq", "ollama", "perplexity", "zai", "fireworks_ai"]) {
    assert.equal(listsModels(card(provider, provider, saved)), true, provider);
  }
  assert.equal(listsModels(card("cohere", "Cohere", { supports_discovery: false })), false);
});

test("a saved login or subscription connection offers no key and no address", () => {
  const source = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  assert.match(source, /const takesKey = login === null && !subscription;/);
  assert.match(source, /\{takesKey && \(\s*<button/);
  assert.match(source, /\{login === null && !subscription && \(\s*<span class="text-actions">/);
  // A backend that still enters a provider's models by hand answers a load with `source: "manual"`.
  assert.match(source, /const manualOnly = provider !== null && \(!listsModels\(provider\) \|\| discovery\?\.source === "manual"\);/);
});

test("subscription session models are hidden on the Models page and probed on demand per provider", () => {
  for (const model of [
    "chatgpt/gpt-6-luna",
    "claude-agent/sonnet",
    "copilot/gpt-5",
    "cursor-agent/claude-opus-4-8",
    "agy/gemini-4-hydrogen",
    "CHATGPT/o3",
    "AGY/gemini-4-hydrogen",
  ]) {
    assert.equal(isSubscriptionModel(model), true, model);
  }
  for (const model of ["openai/gpt-5", "anthropic/claude-sonnet-4", "ollama/llama3", "gpt-5"]) {
    assert.equal(isSubscriptionModel(model), false, model);
  }
  assert.deepEqual(
    visibleDetected([
      { model: "chatgpt/gpt-6-luna" },
      { model: "claude-agent/sonnet" },
      { model: "copilot/gpt-5" },
      { model: "cursor-agent/claude-opus-4-8" },
      { model: "agy/gemini-4-hydrogen" },
      { model: "openai/gpt-5" },
    ]).map((item) => item.model),
    ["openai/gpt-5"],
  );
  const source = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  assert.match(source, /const detected = visibleDetected\(settings\.detected\);/);
  // Switching providers cancels any in-flight discovery request from the previous provider.
  assert.match(source, /const discoveryRequestId = useRef\(0\);/);
  assert.match(source, /if \(request !== discoveryRequestId\.current\) return;/);
});

test("composer input box keeps equal top and bottom whitespace around the single-line placeholder", () => {
  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  // Desktop: .source-row padding-top (8px) + .url-box padding-top (8px) = 16px,
  // matching .url-box padding-bottom (8px) + .url-row gap (8px) = 16px, with min-height = 8+20+8 = 36px.
  assert.match(css, /\.source-row \{\s*padding: 8px;\s*\}/);
  assert.match(css, /\.url-row \{\s*display: flex;\s*flex-direction: column;\s*gap: 8px;\s*min-width: 0;\s*\}/);
  assert.match(css, /\.url-box \{\s*display: block;\s*width: 100%;\s*min-height: 36px;\s*padding: 8px;[\s\S]*?line-height: 20px;/);
  // Mobile (<=760px): 6+6 = 12px above and below, with min-height = 6+22+6 = 34px.
  assert.match(css, /\.source-row \{\s*padding: 6px;\s*\}\s*\.url-row \{\s*gap: 6px;\s*\}\s*\.url-box \{\s*min-height: 34px;\s*padding: 6px;\s*font-size: var\(--text-md\);\s*line-height: 22px;\s*\}/);
});

test("discovery prefills default model and reasoning effort from local CLI config or runtime flagship", () => {
  assert.equal(parseReasoningEffort("high"), "high");
  assert.equal(parseReasoningEffort(" XHIGH "), "xhigh");
  assert.equal(parseReasoningEffort("ultra"), "ultra");
  assert.equal(parseReasoningEffort("turbo"), null);
  assert.equal(parseReasoningEffort(null), null);

  // Tier 2 flagship model + effort present in catalog.
  const codex = prefillDiscovery(
    {
      status: "ok",
      models: [
        { model: "chatgpt/gpt-6.2-sol", label: "GPT-6.2-Sol", supports_vision: true },
        { model: "chatgpt/gpt-6-luna", label: "GPT-6-Luna", supports_vision: true },
      ],
      default_model: "chatgpt/gpt-6.2-sol",
      default_effort: "low",
      default_source: "runtime_default",
    },
    [],
    "default",
    "",
  );
  assert.equal(codex.model, "chatgpt/gpt-6.2-sol");
  assert.equal(codex.extraCandidate, null);
  assert.equal(codex.effort, "low");
  assert.equal(codex.source, "runtime_default");

  // Default model not in concrete list (e.g. copilot/auto) synthesizes a selectable candidate.
  const copilot = prefillDiscovery(
    {
      status: "ok",
      models: [{ model: "copilot/gpt-5", label: "GPT-5", supports_vision: true }],
      default_model: "copilot/auto",
      default_effort: "medium",
      default_source: "local_config",
    },
    [],
    "default",
    "",
  );
  assert.equal(copilot.model, "copilot/auto");
  assert.deepEqual(copilot.extraCandidate, { model: "copilot/auto", label: "auto", supports_vision: false });
  assert.equal(copilot.effort, "medium");
  assert.equal(copilot.source, "local_config");

  // Already-configured default model is not duplicated into `selected`.
  const existing = prefillDiscovery(
    {
      status: "ok",
      models: [{ model: "chatgpt/gpt-6.2-sol", label: "GPT-6.2-Sol", supports_vision: true }],
      default_model: "chatgpt/gpt-6.2-sol",
      default_effort: "high",
      default_source: "local_config",
    },
    [
      {
        deployment_id: "d1",
        routing_group: "default",
        model: "chatgpt/gpt-6.2-sol",
        weight: 1,
        api_key_configured: false,
        api_base_configured: false,
        api_base: null,
        persisted: true,
      },
    ],
    "default",
    "",
  );
  assert.equal(existing.model, null);
  assert.equal(existing.effort, "high");

  // Unavailable discovery prefills nothing.
  const unavailable = prefillDiscovery(
    { status: "unavailable", models: [], default_model: "chatgpt/gpt-6.2-sol", default_effort: "low" },
    [],
    "default",
    "",
  );
  assert.deepEqual(unavailable, { model: null, extraCandidate: null, effort: null, source: null });

  // Unsupported default_effort for a specific provider is filtered out.
  const codexMax = prefillDiscovery(
    {
      provider: "chatgpt",
      status: "ok",
      models: [{ model: "chatgpt/gpt-6.2-sol", label: "GPT-6.2-Sol", supports_vision: true }],
      default_model: "chatgpt/gpt-6.2-sol",
      default_effort: "max",
      default_source: "local_config",
    },
    [],
    "default",
    "",
  );
  assert.equal(codexMax.effort, null);

  assert.equal(en.reasoningEffort, "Reasoning effort");
  assert.equal(zh.reasoningEffort, "推理强度");
  assert.equal(ja.reasoningEffort, "推論レベル");
  assert.equal(en.reasoningEffortLevel("xhigh"), "Extra high");
  assert.equal(zh.reasoningEffortLevel("xhigh"), "极高");
  assert.equal(ja.reasoningEffortLevel("xhigh"), "非常に高い");
  assert.equal(en.reasoningEffortLevel("ultra"), "Ultra");
  assert.equal(zh.reasoningEffortLevel("ultra"), "极限");
  assert.equal(ja.reasoningEffortLevel("ultra"), "ウルトラ");
  assert.equal(providerLabel(en, { provider: "cursor-agent", label: "" }), "Cursor CLI");
  assert.equal(providerLabel(zh, { provider: "agy", label: "Unknown provider" }), "Antigravity CLI");
});

test("reasoningEffortOptions matches backend per-provider allow-lists and hides Anthropic/Claude", () => {
  assert.equal(reasoningEffortOptions("anthropic"), null);
  assert.equal(reasoningEffortOptions("kimi_code"), null);
  assert.equal(reasoningEffortOptions("bedrock"), null);
  assert.equal(reasoningEffortOptions("azure_ai", ["azure_ai/Claude-Sonnet-5-5"]), null);
  assert.deepEqual(reasoningEffortOptions("azure_ai", ["azure_ai/gpt-5"]), LEGACY_REASONING_EFFORTS);
  assert.equal(reasoningEffortOptions("vertex_ai", ["vertex_ai/claude-sonnet-5-5"]), null);
  assert.deepEqual(reasoningEffortOptions("vertex_ai", ["vertex_ai/gemini-3.5-pro"]), LEGACY_REASONING_EFFORTS);
  assert.equal(isAnthropicProtocolModel("azure_ai", "azure_ai/my-claude-deployment"), true);
  assert.equal(isAnthropicProtocolModel("azure_ai", "azure_ai/gpt-5"), false);

  assert.deepEqual(reasoningEffortOptions("claude-agent"), ["low", "medium", "high", "xhigh", "max"]);
  assert.deepEqual(reasoningEffortOptions("chatgpt"), ["none", "minimal", "low", "medium", "high", "xhigh"]);
  assert.deepEqual(reasoningEffortOptions("copilot"), ["low", "medium", "high", "xhigh"]);
  assert.deepEqual(reasoningEffortOptions("cursor-agent"), ["low", "medium", "high", "xhigh", "max"]);
  assert.deepEqual(reasoningEffortOptions("agy"), ["none", "low", "medium", "high", "xhigh", "max"]);
  assert.deepEqual(reasoningEffortOptions("openai"), LEGACY_REASONING_EFFORTS);
  assert.deepEqual(reasoningEffortOptions("deepseek"), LEGACY_REASONING_EFFORTS);
  assert.ok(REASONING_EFFORTS.includes("ultra"));

  const settingsSrc = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  assert.match(settingsSrc, /onReasoningEffort=\{effortOptions \? setReasoningEffort : undefined\}/);
  assert.match(settingsSrc, /!isAnthropicProtocolModel\(target\.provider, model\)/);
});

test("dynamic server reasoning_efforts drive per-model options, intersection, empty hiding, and ultra prefill", () => {
  const candidates = [
    { model: "agy/gemini-4-neon", reasoning_efforts: ["low", "medium", "high", "xhigh"] },
    { model: "agy/claude-opus-5-5", reasoning_efforts: ["low", "medium", "high"] },
    { model: "agy/gemini-pro-orchestrator", reasoning_efforts: [] },
  ];
  const ctx = {
    candidates,
    discoveryEfforts: ["low", "medium", "high", "xhigh"],
    providerEfforts: ["low", "medium", "high", "xhigh"],
  };
  // Single reasoning model shows its exact supported list.
  assert.deepEqual(reasoningEffortOptions("agy", ["agy/gemini-4-neon"], ctx), ["low", "medium", "high", "xhigh"]);
  // Multiple reasoning models intersect their supported arrays.
  assert.deepEqual(
    reasoningEffortOptions("agy", ["agy/gemini-4-neon", "agy/claude-opus-5-5"], ctx),
    ["low", "medium", "high"],
  );
  // Explicitly empty [] on selected model hides the control completely.
  assert.equal(reasoningEffortOptions("agy", ["agy/gemini-pro-orchestrator"], ctx), null);
  // Mixed selection keeps options for the reasoning model, while per-model guard filters out the orchestrator.
  assert.deepEqual(
    reasoningEffortOptions("agy", ["agy/gemini-4-neon", "agy/gemini-pro-orchestrator"], ctx),
    ["low", "medium", "high", "xhigh"],
  );
  assert.equal(modelSupportsEffort("agy", "agy/gemini-4-neon", "xhigh", ctx), true);
  assert.equal(modelSupportsEffort("agy", "agy/gemini-pro-orchestrator", "high", ctx), false);

  // Explicit [] at response or provider level hides the control (e.g. DeepSeek non-effort models).
  assert.equal(reasoningEffortOptions("deepseek", [], { discoveryEfforts: [], providerEfforts: [] }), null);
  assert.equal(reasoningEffortOptions("deepseek", ["deepseek/deepseek-chat"], { providerEfforts: [] }), null);

  // Fallback chain: per-model -> discovery-level -> provider-level.
  assert.deepEqual(
    reasoningEffortOptions("chatgpt", ["chatgpt/gpt-6.2-sol"], {
      candidates: [{ model: "chatgpt/gpt-6.2-sol", reasoning_efforts: ["low", "medium", "high", "xhigh", "max", "ultra"] }],
    }),
    ["low", "medium", "high", "xhigh", "max", "ultra"],
  );
  assert.deepEqual(
    reasoningEffortOptions("openai", [], { providerEfforts: ["low", "medium", "high"] }),
    ["low", "medium", "high"],
  );

  // prefillDiscovery accepts "ultra" when model advertises it, and drops effort when model reports [].
  const codexUltra = prefillDiscovery(
    {
      provider: "chatgpt",
      status: "ok",
      models: [{ model: "chatgpt/gpt-6.2-sol", label: "GPT-6.2-Sol", supports_vision: true, reasoning_efforts: ["low", "medium", "high", "xhigh", "max", "ultra"] }],
      default_model: "chatgpt/gpt-6.2-sol",
      default_effort: "ultra",
      default_source: "local_config",
    },
    [],
    "default",
    "",
  );
  assert.equal(codexUltra.effort, "ultra");
  const orch = prefillDiscovery(
    {
      provider: "agy",
      status: "ok",
      models: [{ model: "agy/gemini-pro-orchestrator", label: "Orchestrator", supports_vision: false, reasoning_efforts: [] }],
      default_model: "agy/gemini-pro-orchestrator",
      default_effort: "high",
      default_source: "local_config",
    },
    [],
    "default",
    "",
  );
  assert.equal(orch.effort, null);
});

test("toast details toggle wires aria-controls and app.tsx guards update busy toasts and semver prereleases", () => {
  const notesSrc = readFileSync(new URL("../components/notes.tsx", import.meta.url), "utf8");
  assert.match(notesSrc, /aria-controls=\{detailId\}/);
  assert.match(notesSrc, /<p id=\{detailId\} class="toast-detail-body"/);

  const appSrc = readFileSync(new URL("../app.tsx", import.meta.url), "utf8");
  assert.match(appSrc, /const CHECK_TIMEOUT_MS = 15_000;/);
  assert.match(appSrc, /armMenuUpdateTimer\(\)/);
  assert.match(appSrc, /event\.preventDefault\(\)/);
  // Verify numeric prerelease comparison logic directly.
  assert.match(appSrc, /const aNum = \/\^\\d\+\$\/\.test\(ai\);/);
});
