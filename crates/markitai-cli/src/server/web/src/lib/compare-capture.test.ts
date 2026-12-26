import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { captureOriginal } from "../api/client.ts";
import { setToken } from "../api/token.ts";
import type { OriginalDescriptor } from "../api/types.ts";
import { en } from "../i18n/en.ts";
import { apiErrorText, captureErrorText, registerMessages } from "../i18n/errors.ts";
import { ja as jaErrors } from "../i18n/errors-ja.ts";
import { zh as zhErrors } from "../i18n/errors-zh.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import {
  getOriginalSnapshot,
  invalidateOriginalStore,
  loadOriginalDescriptor,
  resetOriginalStoreForTest,
  startOriginalCapture,
} from "../hooks/use-original.ts";
import { shouldAutoCaptureOriginal } from "./compare.ts";

registerMessages("zh", zhErrors);
registerMessages("ja", jaErrors);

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
  const originalLocationDesc = Object.getOwnPropertyDescriptor(globalThis, "location");
  Object.defineProperty(globalThis, "location", {
    value: new URL("http://127.0.0.1:8787/jobs"),
    writable: true,
    configurable: true,
  });
  setToken("tok-capture", null);
  const calls: { url: string; method: string; auth: string | null }[] = [];
  const sample: OriginalDescriptor = {
    kind: "html",
    name: "https://example.com",
    media_type: "text/html",
    size: 2048,
    download: null,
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
    if (originalLocationDesc) Object.defineProperty(globalThis, "location", originalLocationDesc);
    else delete (globalThis as { location?: unknown }).location;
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
  assert.match(view, /onRetry=\{originalCapture \? capture : null\}/);
  assert.match(view, /\{t\.retryPreview\}[\s\S]*\{t\.openPage\}/);

  const hook = readFileSync(new URL("../hooks/use-original.ts", import.meta.url), "utf8");
  assert.match(hook, /shouldAutoCaptureOriginal\(/);
  assert.match(hook, /descriptors\.set\(targetKey, fresh\)/);

  const app = readFileSync(new URL("../app.tsx", import.meta.url), "utf8");
  assert.match(app, /originalCapture=\{features\?\.original_capture === true\}/);
  assert.match(app, /invalidateOriginalStore\(\)/);

  // URL PDF originals keep .pdf naming and document tag instead of HTML web snapshot wording.
  const mdView = readFileSync(new URL("../components/markdown-view.tsx", import.meta.url), "utf8");
  assert.match(mdView, /kept\?\.kind === "pdf"/);
  assert.match(mdView, /original\.kind !== "pdf"/);
  assert.match(mdView, /\/\\\.html\?\$\/i\.test\(docName\)/);
  // On-demand Compare captures are preview-only and never inject placeholder rows into Files.
  assert.ok(!/capturing && !kept/.test(mdView));
  assert.match(view, /<UrlUnsupportedFormat/);
  assert.match(view, /orig-frame-loading/);
  assert.match(hook, /captureErrors/);
  assert.match(hook, /kept: enabled && descriptor\?\.download \? descriptor : null/);
  assert.ok(!/expectCapture/.test(hook));
});

test("startOriginalCapture deduplicates concurrent requests and persists errors until retried or rerun", async () => {
  resetOriginalStoreForTest();
  const key = "j1/i1|2026-01-01T00:00:00Z";
  let calls = 0;
  let rejectFirst!: (reason: unknown) => void;
  const firstRun = () => {
    calls += 1;
    return new Promise<OriginalDescriptor>((_resolve, reject) => {
      rejectFirst = reject;
    });
  };

  // Two concurrent calls share a single in-flight request (no duplicate POST).
  const p1 = startOriginalCapture(key, "j1", "i1", firstRun);
  const p2 = startOriginalCapture(key, "j1", "i1", firstRun);
  assert.equal(p1, p2);
  assert.equal(calls, 1);
  assert.equal(getOriginalSnapshot(key).capturing, true);
  assert.equal(getOriginalSnapshot(key).attempted, true);
  assert.equal(getOriginalSnapshot(key).captureError, null);

  // Failure clears in-flight state and persists captureError across remounts/tab switches.
  const err403 = { status: 422, body: { reason: "render_failed", detail: "HTTP 403 Forbidden" } };
  rejectFirst(err403);
  await assert.rejects(p1);
  const afterFail = getOriginalSnapshot(key);
  assert.equal(afterFail.capturing, false);
  assert.equal(afterFail.attempted, true);
  assert.equal(afterFail.captureError, err403);
  assert.equal(afterFail.descriptor, null);

  // A rerun gets a fresh finishedAt key with clean state.
  const rerunKey = "j1/i1|2026-01-01T00:05:00Z";
  assert.equal(getOriginalSnapshot(rerunKey).captureError, null);
  assert.equal(getOriginalSnapshot(rerunKey).attempted, false);

  // Retrying the original key clears the persisted error and stores the fresh descriptor.
  const okDescriptor: OriginalDescriptor = {
    kind: "pdf",
    name: "https://example.com/paper.pdf",
    media_type: "application/pdf",
    size: 4096,
    download: "/api/jobs/j1/items/i1/original/file",
    view: null,
    pages: [{ width: 612, height: 792 }],
    page_count: 1,
    text_layer: true,
    reason: null,
  };
  const retried = await startOriginalCapture(key, "j1", "i1", async () => {
    calls += 1;
    return okDescriptor;
  });
  assert.equal(calls, 2);
  assert.deepEqual(retried, okDescriptor);
  const afterOk = getOriginalSnapshot(key);
  assert.equal(afterOk.capturing, false);
  assert.equal(afterOk.captureError, null);
  assert.deepEqual(afterOk.descriptor, okDescriptor);
  resetOriginalStoreForTest();
});

test("captureErrorText and urlUnsupportedFormat localize URL capture failures accurately across locales", () => {
  const describe = (locale: "en" | "zh" | "ja") => (e: unknown) => apiErrorText(locale, e) ?? { text: "", detail: "" };
  // HTTP 403 wrapped in render_failed surfaces the access-denied cause, never "cannot draw page".
  const err403 = { status: 422, body: { reason: "render_failed", detail: "HTTP 403 Forbidden" } };
  const zh403 = captureErrorText("zh", err403, describe("zh"));
  assert.equal(zh403.unsupported, false);
  assert.match(zh403.text ?? "", /403/);
  assert.ok(!(zh403.text ?? "").includes("绘制原件的这一页"));
  const en403 = captureErrorText("en", err403, describe("en"));
  assert.equal(en403.unsupported, false);
  assert.match(en403.text ?? "", /403/);
  assert.ok(!(en403.text ?? "").includes("could not be drawn"));
  const ja403 = captureErrorText("ja", err403, describe("ja"));
  assert.equal(ja403.unsupported, false);
  assert.match(ja403.text ?? "", /403/);

  // 422 unsupported_format surfaces the localized unsupported-original message with unsupported=true.
  const errUnsupported = {
    status: 422,
    body: { reason: "unsupported_format", detail: "Unsupported URL content type: application/octet-stream" },
  };
  assert.deepEqual(captureErrorText("en", errUnsupported, describe("en")), {
    text: "This link does not serve a previewable web page or PDF.",
    unsupported: true,
  });
  assert.deepEqual(captureErrorText("zh", errUnsupported, describe("zh")), {
    text: "该链接返回的不是可预览的网页或 PDF 内容。",
    unsupported: true,
  });
  assert.deepEqual(captureErrorText("ja", errUnsupported, describe("ja")), {
    text: "このリンクはプレビュー可能なウェブページまたは PDF ではありません。",
    unsupported: true,
  });

  // Unknown raw-English render_failed detail never leaks English into zh; empty detail returns null.
  const errGeneric = { status: 422, body: { reason: "render_failed", detail: "unexpected custom upstream fault" } };
  assert.deepEqual(captureErrorText("zh", errGeneric, describe("zh")), {
    text: "无法抓取此网页。",
    unsupported: false,
  });
  assert.deepEqual(captureErrorText("en", errGeneric, describe("en")), {
    text: "unexpected custom upstream fault",
    unsupported: false,
  });
  const errEmpty = { status: 422, body: { reason: "render_failed", detail: "" } };
  assert.deepEqual(captureErrorText("zh", errEmpty, describe("zh")), {
    text: null,
    unsupported: false,
  });

  // urlUnsupportedFormat strips query/fragment when displaying non-previewable document types.
  for (const dict of [en, zh, ja]) {
    assert.match(dict.urlUnsupportedFormat("DOCX"), /DOCX/);
    assert.ok(dict.urlUnsupportedFormat("").length > 0);
  }
  assert.equal(zh.urlUnsupportedFormat("DOCX"), "浏览器无法直接预览 DOCX 文件。请打开原链接查看或下载。");
  assert.match(en.originalUnavailable("unsupported_format", "https://example.com/demo.docx?download=1#top"), /DOCX/);

  // A generic render_failed with empty-snapshot detail stays retryable (unsupported: false).
  const errRetryable = {
    status: 422,
    body: { reason: "render_failed", detail: "no web page snapshot could be captured for this URL" },
  };
  assert.equal(captureErrorText("en", errRetryable, describe("en")).unsupported, false);
});

test("loadOriginalDescriptor cannot clobber a newer capture and invalidateOriginalStore drops stale completions", async () => {
  resetOriginalStoreForTest();
  const key = "j2/i1|2026-01-01T00:00:00Z";
  const notKept: OriginalDescriptor = {
    kind: "none",
    name: "https://example.com",
    media_type: null,
    size: null,
    download: null,
    view: null,
    pages: [],
    page_count: 0,
    text_layer: false,
    reason: "not_kept",
  };
  const captured: OriginalDescriptor = {
    kind: "pdf",
    name: "https://example.com/paper.pdf",
    media_type: "application/pdf",
    size: 2048,
    download: "/api/jobs/j2/items/i1/original/file",
    view: null,
    pages: [{ width: 612, height: 792 }],
    page_count: 1,
    text_layer: true,
    reason: null,
  };

  // Slow GET starts before capture completes; late GET resolution must not overwrite captured PDF.
  let resolveGet!: (d: OriginalDescriptor) => void;
  const getPromise = loadOriginalDescriptor(
    key,
    "j2",
    "i1",
    () => new Promise<OriginalDescriptor>((resolve) => { resolveGet = resolve; }),
  );
  await startOriginalCapture(key, "j2", "i1", async () => captured);
  resolveGet(notKept);
  const settled = await getPromise;
  assert.deepEqual(settled, captured);
  assert.deepEqual(getOriginalSnapshot(key).descriptor, captured);

  // Token switch invalidates cached descriptors and ignores pre-invalidation in-flight completions.
  let resolveOldCapture!: (d: OriginalDescriptor) => void;
  const key2 = "j3/i1|2026-01-01T00:00:00Z";
  const oldCapture = startOriginalCapture(
    key2,
    "j3",
    "i1",
    () => new Promise<OriginalDescriptor>((resolve) => { resolveOldCapture = resolve; }),
  );
  invalidateOriginalStore();
  assert.equal(getOriginalSnapshot(key).descriptor, null);
  assert.equal(getOriginalSnapshot(key2).capturing, false);
  resolveOldCapture(captured);
  await oldCapture;
  assert.equal(getOriginalSnapshot(key2).descriptor, null);
  resetOriginalStoreForTest();
});
