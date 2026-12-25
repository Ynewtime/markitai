import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { sortSubmissions, type ConvJob, type Submission } from "./conversions.ts";
import type { SessionItem } from "./session.ts";
import {
  addRelayDomains,
  decideSilentCaptureAction,
  extractBaseDomain,
  hostMatchesDomain,
  loadDesktopPrefs,
  matchesRelayDomain,
  normalizeDomainList,
  readRelayAutoFallback,
  readRelayDomains,
  RELAY_AUTO_FALLBACK_KEY,
  RELAY_DOMAINS_KEY,
  removeRelayDomain,
  shouldUseBrowserRetry,
  silentRelayCapture,
  writeRelayAutoFallback,
} from "./relay-session.ts";

test("extractBaseDomain normalizes URLs, leading dots, and common multipart TLDs", () => {
  assert.equal(extractBaseDomain("https://www.bilibili.com/opus/1278577056406306839"), "bilibili.com");
  assert.equal(extractBaseDomain(".passport.bilibili.com."), "bilibili.com");
  assert.equal(extractBaseDomain("news.sina.com.cn"), "sina.com.cn");
  assert.equal(extractBaseDomain("www.bbc.co.uk"), "bbc.co.uk");
  assert.equal(extractBaseDomain("mp.weixin.qq.com"), "qq.com");
  assert.equal(extractBaseDomain("127.0.0.1"), "127.0.0.1");
  assert.equal(extractBaseDomain(""), null);
});

test("hostMatchesDomain and matchesRelayDomain isolate exact/subdomains and exclude local or redacted URLs", () => {
  assert.equal(hostMatchesDomain("www.bilibili.com", "bilibili.com"), true);
  assert.equal(hostMatchesDomain("bilibili.com", "bilibili.com"), true);
  assert.equal(hostMatchesDomain("notbilibili.com", "bilibili.com"), false);

  const domains = ["bilibili.com", "zhihu.com"];
  assert.equal(matchesRelayDomain("https://www.bilibili.com/opus/123", domains), true);
  assert.equal(matchesRelayDomain("https://zhuanlan.zhihu.com/p/456", domains), true);
  assert.equal(matchesRelayDomain("https://zh.wikipedia.org/wiki/Test", domains), false);
  assert.equal(matchesRelayDomain("https://www.bilibili.com/opus/REDACTED", domains), false);
  assert.equal(matchesRelayDomain("http://127.0.0.1:8080/test", ["127.0.0.1"]), false);
  assert.equal(matchesRelayDomain("http://localhost/test", ["localhost"]), false);
  assert.equal(matchesRelayDomain("javascript:alert(1)", domains), false);
});

test("normalizeDomainList deduplicates, sorts, and drops local/private entries", () => {
  assert.deepEqual(
    normalizeDomainList(["www.bilibili.com", ".bilibili.com", "localhost", "192.168.1.2", "https://zhuanlan.zhihu.com/p/1"]),
    ["bilibili.com", "zhihu.com"],
  );
});

test("relay domain storage adds, deduplicates, and removes cleanly", () => {
  const store = new Map<string, string>();
  const orig = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
    },
  });
  try {
    assert.deepEqual(readRelayDomains(), []);
    assert.deepEqual(addRelayDomains(["www.bilibili.com", "zhihu.com"]), ["bilibili.com", "zhihu.com"]);
    assert.deepEqual(readRelayDomains(), ["bilibili.com", "zhihu.com"]);
    assert.deepEqual(removeRelayDomain("bilibili.com"), ["zhihu.com"]);
    assert.deepEqual(removeRelayDomain("zhihu.com"), []);
    assert.equal(store.has(RELAY_DOMAINS_KEY), false);
  } finally {
    if (orig) Object.defineProperty(globalThis, "localStorage", orig);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
});

test("workbench UI fixes: slogan window titles, unified peek controls, distinct menu icons, sticky tasks header, and fixed recent timestamps", () => {
  assert.equal(zh.titleHome, "万物皆可 Markdown · Markitai");
  assert.equal(en.titleHome, "Everything, ready in Markdown · Markitai");
  assert.equal(ja.titleHome, "すべてを、美しい Markdown に · Markitai");

  const boot = readFileSync(new URL("../../public/boot.js", import.meta.url), "utf8");
  assert.ok(boot.includes("万物皆可 Markdown · Markitai"));
  assert.ok(boot.includes("すべてを、美しい Markdown に · Markitai"));

  const inspector = readFileSync(new URL("../components/inspector.tsx", import.meta.url), "utf8");
  assert.match(inspector, /key:\s*"live-browser"[^}]*icon:\s*"PlugsConnected"/);
  assert.match(inspector, /key:\s*"reconvert"[^}]*icon:\s*"Sliders"/);
  assert.match(inspector, /key:\s*"relay"[^}]*icon:\s*"Globe"/);
  assert.match(inspector, /key:\s*"cookie-import"[^}]*icon:\s*"Key"/);

  const peek = readFileSync(new URL("../components/peek.tsx", import.meta.url), "utf8");
  assert.ok(!peek.includes('act.primary ? "btn btn-primary" : "btn"'));

  const conversionsPage = readFileSync(new URL("../components/conversions-page.tsx", import.meta.url), "utf8");
  assert.ok(conversionsPage.includes("conv-sticky"));
  assert.ok(conversionsPage.includes("conv-cols"));
  assert.ok(conversionsPage.includes("t.colTask"));
  assert.ok(conversionsPage.includes("t.colDuration"));
  assert.ok(conversionsPage.includes("t.colCompleted"));

  const conversionList = readFileSync(new URL("../components/conversion-list.tsx", import.meta.url), "utf8");
  assert.ok(conversionList.includes("fmtDateTime"));
  assert.ok(conversionList.includes("row-dur"));
  assert.ok(conversionList.includes("row-time"));
  assert.ok(conversionList.includes("group-dur"));
  assert.ok(conversionList.includes("group-time"));
  assert.ok(conversionList.includes("group-failed"));
  assert.ok(!conversionList.includes("row-stamp"));

  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  const block = (selector: string) => new RegExp(`\\n${selector.replace(/[.]/g, "\\.")} \\{\\n([^}]*)\\}`).exec(css)?.[1] ?? "";
  const columns = (selector: string) => /grid-template-columns: ([^;]+);/.exec(block(selector))?.[1];
  assert.equal(columns(".conv-cols"), columns(".row"));
  assert.equal(columns(".conv-cols.has-check"), columns(".row.has-check"));
  assert.equal(columns(".group-head"), columns(".row"));
  assert.equal(columns(".group-head.has-check"), columns(".row.has-check"));

  const convertPage = readFileSync(new URL("../components/convert-page.tsx", import.meta.url), "utf8");
  assert.ok(convertPage.includes("recent-failed"));
  assert.ok(convertPage.includes("recent-time"));
  assert.ok(convertPage.includes("fmtDateTime"));

  // Round 2 real-user feedback assertions: sorting, context menu, cookie dialog polish, copy & build format
  assert.equal(zh.openRelayAction, "在内置浏览器提取");
  assert.notEqual(zh.indexConfigDesc, "直接编辑原始 JSON 配置");
  assert.ok(conversionsPage.includes("conv-col-sort"));
  assert.ok(conversionsPage.includes("ContextMenu"));
  const cookieDialog = readFileSync(new URL("../components/cookie-import-dialog.tsx", import.meta.url), "utf8");
  assert.ok(cookieDialog.includes("cookie-site-toolbar"));
  assert.ok(cookieDialog.includes("cookie-select-all"));
  assert.ok(cookieDialog.indexOf('type="search"') < cookieDialog.indexOf('name="MagnifyingGlass"'));
});

test("sortSubmissions orders by duration and completed time while keeping running jobs pinned first", () => {
  const mkJob = (jobId: string, status: ConvJob["status"], finishedAt: string | null, durationMs: number | null): ConvJob => ({
    jobId,
    status,
    createdAt: finishedAt ?? "2026-12-24T00:00:00Z",
    finishedAt,
    options: null,
    settings: null,
    label: null,
    origin: "web",
    persistenceError: null,
    durationMs,
    costUsd: null,
    pricing: null,
  });
  const mkItem = (jobId: string, id: string, status: SessionItem["status"], finishedAt: string | null, durationMs: number | null): SessionItem => ({
    key: `${jobId}/${id}`,
    jobId,
    itemId: id,
    name: `${id}.html`,
    kind: "file",
    status,
    operation: "convert",
    startedAt: null,
    finishedAt,
    durationMs,
    output: null,
    sizeBytes: null,
    warnings: [],
    diagnostics: null,
    retryable: true,
    error: null,
    errorCode: null,
    skipped: false,
    skipReason: null,
    llmEnhanced: false,
    models: [],
    costUsd: null,
    pricing: null,
    rerunFailure: null,
    options: undefined,
    settings: undefined,
  });

  const subFast: Submission = {
    job: mkJob("j-fast", "done", "2026-12-24T01:00:00Z", 50),
    items: [mkItem("j-fast", "i1", "done", "2026-12-24T01:00:00Z", 50)],
    shown: [mkItem("j-fast", "i1", "done", "2026-12-24T01:00:00Z", 50)],
  };
  const subSlow: Submission = {
    job: mkJob("j-slow", "done", "2026-12-23T12:00:00Z", 8500),
    items: [
      mkItem("j-slow", "i1", "done", "2026-12-23T12:00:00Z", 300),
      mkItem("j-slow", "i2", "error", "2026-12-23T12:00:05Z", 8200),
    ],
    shown: [
      mkItem("j-slow", "i1", "done", "2026-12-23T12:00:00Z", 300),
      mkItem("j-slow", "i2", "error", "2026-12-23T12:00:05Z", 8200),
    ],
  };
  const subRun: Submission = {
    job: mkJob("j-run", "running", null, null),
    items: [mkItem("j-run", "i1", "running", null, null)],
    shown: [mkItem("j-run", "i1", "running", null, null)],
  };
  const input = [subFast, subSlow, subRun];

  const byDurDesc = sortSubmissions(input, "duration", "desc");
  assert.deepEqual(byDurDesc.map((s) => s.job.jobId), ["j-run", "j-slow", "j-fast"]);
  assert.deepEqual(byDurDesc[1]!.shown.map((i) => i.itemId), ["i2", "i1"]);

  const byDurAsc = sortSubmissions(input, "duration", "asc");
  assert.deepEqual(byDurAsc.map((s) => s.job.jobId), ["j-run", "j-fast", "j-slow"]);
  assert.deepEqual(byDurAsc[2]!.shown.map((i) => i.itemId), ["i1", "i2"]);

  const byTimeAsc = sortSubmissions(input, "completed", "asc");
  assert.deepEqual(byTimeAsc.map((s) => s.job.jobId), ["j-run", "j-slow", "j-fast"]);

  const byTimeDesc = sortSubmissions(input, "completed", "desc");
  assert.deepEqual(byTimeDesc.map((s) => s.job.jobId), ["j-run", "j-fast", "j-slow"]);
});

test("shouldUseBrowserRetry routes site-refusal or known-domain URLs while respecting static override and privacy guards", () => {
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://medium.com/@a/post" }, [], true), true);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://www.bilibili.com/opus/123" }, ["bilibili.com"], false), true);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://zh.wikipedia.org/wiki/Test" }, ["bilibili.com"], false), false);
  // Explicit static strategy, files, local hosts, redacted URLs, and disabled auto-fallback stay off the browser path.
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://medium.com/@a/post", options: { strategy: "static" } }, ["medium.com"], true), false);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://medium.com/@a/post" }, ["medium.com"], true, false), false);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://www.bilibili.com/opus/123" }, ["bilibili.com"], false, false), false);
  assert.equal(shouldUseBrowserRetry({ kind: "file", name: "notes.html" }, ["medium.com"], true), false);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "http://127.0.0.1:8080/x" }, ["127.0.0.1"], true), false);
  assert.equal(shouldUseBrowserRetry({ kind: "url", name: "https://medium.com/REDACTED" }, ["medium.com"], true), false);

  const client = readFileSync(new URL("../api/client.ts", import.meta.url), "utf8");
  assert.ok(client.includes("body.captured_html = capturedHtml"));
  const hook = readFileSync(new URL("../hooks/use-conversions.ts", import.meta.url), "utf8");
  assert.ok(hook.includes("retry: (item, options, capturedHtml) => rerun(item, options, capturedHtml)"));
  const app = readFileSync(new URL("../app.tsx", import.meta.url), "utf8");
  assert.ok(app.includes("captured_html_retry"));
  assert.ok(app.includes("captureAndRetryItem"));
  assert.ok(app.includes("drainAutoFallback"));
  assert.ok(app.includes("pendingInPlaceToasts"));

  // Round 3 real-user feedback: context menu copy/order & narrow peek alignment
  assert.equal(zh.reconvert, "配置参数重新转换");
  assert.equal(zh.importCookiesAction, "导入 Cookie");
  const conversionsPage = readFileSync(new URL("../components/conversions-page.tsx", import.meta.url), "utf8");
  const retryIdx = conversionsPage.indexOf('key: "retry",\n              label: t.contextRetry');
  const reconvertIdx = conversionsPage.indexOf('key: "reconvert",\n              label: t.reconvert');
  const relayIdx = conversionsPage.indexOf('key: "relay",\n              label: t.openRelayAction');
  assert.ok(retryIdx > 0 && reconvertIdx > retryIdx && relayIdx > reconvertIdx);
});

test("R13-PSL: multi-tenant hosting suffixes stay strictly isolated across subdomains", () => {
  assert.equal(extractBaseDomain("a.github.io"), "a.github.io");
  assert.equal(extractBaseDomain("b.github.io"), "b.github.io");
  assert.equal(extractBaseDomain("sub.a.github.io"), "a.github.io");
  assert.equal(extractBaseDomain("my-site.pages.dev"), "my-site.pages.dev");
  assert.equal(extractBaseDomain("app.vercel.app"), "app.vercel.app");
  assert.equal(hostMatchesDomain("b.github.io", "a.github.io"), false);
  assert.equal(matchesRelayDomain("https://b.github.io/post", ["a.github.io"]), false);
  assert.equal(matchesRelayDomain("https://sub.a.github.io/post", ["a.github.io"]), true);
});

test("relayAutoFallback defaults to true, persists to localStorage and native bridge, and hydrates via loadDesktopPrefs", async () => {
  const store = new Map<string, string>();
  const posted: Array<{ method: string; args: unknown[] }> = [];
  const listeners = new Map<string, Set<(ev: unknown) => void>>();

  const origStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const origDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const origWin = Object.getOwnPropertyDescriptor(globalThis, "window");

  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
    },
  });
  Object.defineProperty(globalThis, "document", {
    configurable: true,
    value: { documentElement: { dataset: { shell: "macos", relay: "1" } } },
  });
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      __mwPost: (method: string, args: unknown[]) => {
        posted.push({ method, args });
        if (method === "GetDesktopPrefs") {
          const reqId = args[0];
          const detail = { requestId: reqId, ok: true, relayDomains: ["medium.com"], openWebPageMode: "system", relayAutoFallback: false };
          for (const fn of [...(listeners.get("markitai:desktop-prefs-result") ?? [])]) {
            fn({ detail });
          }
        }
      },
      addEventListener: (type: string, fn: (ev: unknown) => void) => {
        let set = listeners.get(type);
        if (!set) {
          set = new Set();
          listeners.set(type, set);
        }
        set.add(fn);
      },
      removeEventListener: (type: string, fn: (ev: unknown) => void) => {
        listeners.get(type)?.delete(fn);
      },
      setTimeout,
      clearTimeout,
    },
  });

  try {
    // Default when unset is true
    assert.equal(readRelayAutoFallback(), true);

    // Turning off writes localStorage and sends SetDesktopPref
    assert.equal(writeRelayAutoFallback(false), false);
    assert.equal(store.get(RELAY_AUTO_FALLBACK_KEY), "false");
    assert.equal(readRelayAutoFallback(), false);
    assert.deepEqual(posted[0], { method: "SetDesktopPref", args: ["relayAutoFallback", false] });

    // Turning back on restores true
    assert.equal(writeRelayAutoFallback(true), true);
    assert.equal(store.get(RELAY_AUTO_FALLBACK_KEY), "true");
    assert.equal(readRelayAutoFallback(), true);
    assert.deepEqual(posted[1], { method: "SetDesktopPref", args: ["relayAutoFallback", true] });

    // loadDesktopPrefs hydrates relayAutoFallback from native NSUserDefaults
    const hydrated = await loadDesktopPrefs();
    assert.equal(hydrated.ok, true);
    assert.equal(hydrated.relayAutoFallback, false);
    assert.equal(hydrated.openWebPageMode, "system");
    assert.deepEqual(hydrated.relayDomains, ["medium.com"]);
    assert.equal(store.get(RELAY_AUTO_FALLBACK_KEY), "false");

    // Aborting an in-flight silentRelayCapture cancels the native capture immediately
    const ac = new AbortController();
    const pending = silentRelayCapture("https://medium.com/@author/post", ac.signal);
    const startMsg = posted[posted.length - 1];
    assert.equal(startMsg?.method, "SilentRelayCapture");
    const reqId = startMsg?.args[0];
    ac.abort();
    const cancelled = await pending;
    assert.equal(cancelled.ok, false);
    assert.equal(cancelled.reason, "cancelled");
    assert.deepEqual(posted[posted.length - 1], { method: "CancelSilentRelayCapture", args: [reqId] });
  } finally {
    if (origStorage) Object.defineProperty(globalThis, "localStorage", origStorage);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
    if (origDoc) Object.defineProperty(globalThis, "document", origDoc);
    else delete (globalThis as { document?: unknown }).document;
    if (origWin) Object.defineProperty(globalThis, "window", origWin);
    else delete (globalThis as { window?: unknown }).window;
  }
});

test("decideSilentCaptureAction drops late auto-fallback captures if auto-fallback was disabled mid-flight", () => {
  const htmlRes = { ok: true, url: "https://medium.com/@a/p", title: "Post", html: "<html><body>ok</body></html>" };
  const verifyRes = { ok: false, url: "https://medium.com/@a/p", reason: "verification_required" };

  // Auto-fallback turned off mid-flight: must drop both HTML retry and verify-pane handoff.
  assert.equal(decideSilentCaptureAction(htmlRes, { isAuto: true, autoFallbackEnabled: false }), "fallback");
  assert.equal(decideSilentCaptureAction(verifyRes, { isAuto: true, autoFallbackEnabled: false }), "fallback");

  // Auto-fallback still enabled: proceeds normally.
  assert.equal(decideSilentCaptureAction(htmlRes, { isAuto: true, autoFallbackEnabled: true }), "retry_html");
  assert.equal(decideSilentCaptureAction(verifyRes, { isAuto: true, autoFallbackEnabled: true }), "open_verify");

  // Explicit non-auto capture continues regardless of auto-fallback setting.
  assert.equal(decideSilentCaptureAction(htmlRes, { isAuto: false, autoFallbackEnabled: false }), "retry_html");
  assert.equal(decideSilentCaptureAction(verifyRes, { isAuto: false, autoFallbackEnabled: false }), "open_verify");
});
