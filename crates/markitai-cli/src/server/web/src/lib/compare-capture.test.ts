import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { captureOriginal } from "../api/client.ts";
import { setToken } from "../api/token.ts";
import type { OriginalDescriptor } from "../api/types.ts";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { shouldAutoCaptureOriginal } from "./compare.ts";

test("shouldAutoCaptureOriginal triggers only once for URL items whose original was not_kept when supported", () => {
  const notKept = { kind: "none" as const, reason: "not_kept" };
  assert.equal(shouldAutoCaptureOriginal("https://example.com", notKept, true, false), true);
  // Already attempted for this item key: never loop automatically.
  assert.equal(shouldAutoCaptureOriginal("https://example.com", notKept, true, true), false);
  // Server does not advertise original_capture: do not auto-fire POST.
  assert.equal(shouldAutoCaptureOriginal("https://example.com", notKept, false, false), false);
  // Local files (url === null) never auto-capture.
  assert.equal(shouldAutoCaptureOriginal(null, notKept, true, false), false);
  // Other reasons or already-available descriptors never auto-capture.
  assert.equal(shouldAutoCaptureOriginal("https://example.com", { kind: "none", reason: "too_large" }, true, false), false);
  assert.equal(shouldAutoCaptureOriginal("https://example.com", { kind: "html", reason: null }, true, false), false);
  assert.equal(shouldAutoCaptureOriginal("https://example.com", null, true, false), false);
});

test("captureOriginal posts to /original/capture with Bearer auth and parses OriginalDescriptor", async () => {
  const originalFetch = globalThis.fetch;
  const originalLocation = globalThis.location;
  Object.defineProperty(globalThis, "location", { value: new URL("http://127.0.0.1:8787/jobs"), configurable: true });
  setToken("tok-capture", null);
  const calls: { url: string; method: string; auth: string | null }[] = [];
  const sample: OriginalDescriptor = {
    kind: "html",
    name: "https://example.com",
    media_type: "text/html",
    size: 2048,
    download: "/api/jobs/j1/items/i1/original/file",
    view: "/api/jobs/j1/items/i1/original/view",
    pages: [],
    page_count: 0,
    text_layer: false,
    reason: null,
  };
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const headers = new Headers(init?.headers);
    calls.push({ url: String(input), method: init?.method ?? "GET", auth: headers.get("authorization") });
    return new Response(JSON.stringify(sample), { status: 200, headers: { "Content-Type": "application/json" } });
  }) as typeof fetch;
  try {
    const result = await captureOriginal("j1", "i1");
    assert.deepEqual(result, sample);
    assert.deepEqual(calls, [
      {
        url: "http://127.0.0.1:8787/api/jobs/j1/items/i1/original/capture",
        method: "POST",
        auth: "Bearer tok-capture",
      },
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    Object.defineProperty(globalThis, "location", { value: originalLocation, configurable: true });
    setToken("", null);
  }
});

test("CompareView wires web preview loading, honest fallback with Retry + Open page, and original_capture flag", () => {
  for (const dict of [en, zh, ja]) {
    assert.ok(dict.urlPreviewLoading.length > 0);
    assert.ok(dict.urlPreviewUnavailable.length > 0);
    assert.ok(dict.retryPreview.length > 0);
  }
  assert.equal(zh.urlPreviewLoading, "正在加载网页预览…");
  assert.equal(zh.retryPreview, "重试预览");
  assert.ok(!zh.urlPreviewUnavailable.includes("此服务器没有保留原件"));

  const view = readFileSync(new URL("../components/compare-view.tsx", import.meta.url), "utf8");
  assert.match(view, /useOriginal\(item, true, originalCapture\)/);
  assert.match(view, /\{t\.urlPreviewLoading\}/);
  assert.match(view, /<UrlPreviewUnavailable/);
  assert.match(view, /\{t\.retryPreview\}[\s\S]*\{t\.openPage\}/);

  const hook = readFileSync(new URL("../hooks/use-original.ts", import.meta.url), "utf8");
  assert.match(hook, /shouldAutoCaptureOriginal\(/);
  assert.match(hook, /descriptors\.set\(targetKey, fresh\)/);

  const app = readFileSync(new URL("../app.tsx", import.meta.url), "utf8");
  assert.match(app, /originalCapture=\{features\?\.original_capture === true\}/);

  // URL PDF originals keep .pdf naming and document tag instead of HTML web snapshot wording.
  const mdView = readFileSync(new URL("../components/markdown-view.tsx", import.meta.url), "utf8");
  assert.match(mdView, /kept\?\.kind === "pdf"/);
  assert.match(mdView, /original\.kind !== "pdf"/);
  assert.match(hook, /captureErrors/);
});
