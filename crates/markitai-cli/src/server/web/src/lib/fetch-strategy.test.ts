// Behavioral tests for URL fetch strategy resolution, localized attempt reasons,
// ItemInspector + StrategyFact / inline StrategyStepsList rendering, and ConfigSettings browser cards.
import assert from "node:assert/strict";
import test from "node:test";
import { h, render } from "preact";
import { withStubDom } from "../../tests/helpers/dom.ts";
import { ItemInspector, type InspectorContext, type ItemActionsApi } from "../components/inspector.tsx";
import { ConfigSettings } from "../components/settings-config.tsx";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import type { Locale } from "../i18n/locale.ts";
import { zh } from "../i18n/zh.ts";
import {
  formatAttemptReason,
  resolveItemStrategy,
  strategyDisplayName,
  strategyInlineTitle,
  strategySteps,
} from "./fetch-strategy.ts";
import { itemFromPayload, type SessionItem } from "./session.ts";

function makeUrlItem(overrides: Partial<SessionItem> = {}): SessionItem {
  return {
    ...itemFromPayload(
      "job-1",
      {
        item_id: "item-1",
        name: "https://www.bilibili.com/opus/12345",
        kind: "url",
        status: "done",
        error: null,
        output: "bilibili.md",
        output_name: "bilibili.md",
        duration_ms: 1200,
        finished_at: "2026-12-25T10:00:00Z",
        cost_usd: null,
        llm_enhanced: false,
        operation: "convert",
        skipped: false,
        skip_reason: null,
        retryable: true,
        warnings: [],
      },
      0,
    ),
    ...overrides,
  };
}

test("formatAttemptReason maps backend reasons to crisp en/zh/ja labels with zero dashes and caps unknown text", () => {
  const cases: Array<[string, Record<Locale, string>]> = [
    [
      "Page requires JavaScript rendering (empty shell)",
      { en: "Requires JS", zh: "需要 JS 渲染", ja: "JS レンダリング必要" },
    ],
    [
      "HTTP 403 Forbidden: Cloudflare bot check",
      { en: "Cloudflare blocked (403)", zh: "Cloudflare 拦截 (403)", ja: "Cloudflare ブロック (403)" },
    ],
    [
      "cf-mitigated: challenge",
      { en: "Cloudflare blocked", zh: "Cloudflare 拦截", ja: "Cloudflare ブロック" },
    ],
    [
      "The site served a verification page instead of the content",
      { en: "Verification challenge", zh: "人机验证拦截", ja: "認証チャレンジでブロック" },
    ],
    [
      "HTTP 401 Unauthorized",
      { en: "Login required (401)", zh: "需要登录 (401)", ja: "ログイン必要 (401)" },
    ],
    [
      "The site served a login page instead of the content",
      { en: "Login required", zh: "需要登录", ja: "ログイン必要" },
    ],
    [
      "Browser navigation returned HTTP 403",
      { en: "HTTP 403 Forbidden", zh: "HTTP 403 拒绝访问", ja: "HTTP 403 アクセス拒否" },
    ],
    [
      "HTTP 429 Too Many Requests",
      { en: "HTTP 429 Rate limited", zh: "HTTP 429 请求限流", ja: "HTTP 429 レート制限" },
    ],
    [
      "HTTP 404 Not Found",
      { en: "HTTP 404", zh: "HTTP 404", ja: "HTTP 404" },
    ],
    [
      "HTTP 503 Service Unavailable",
      { en: "HTTP 503 Server error", zh: "HTTP 503 服务端错误", ja: "HTTP 503 サーバーエラー" },
    ],
    [
      "HTTP 5xx upstream failure",
      { en: "HTTP 5xx Server error", zh: "HTTP 5xx 服务端错误", ja: "HTTP 5xx サーバーエラー" },
    ],
    [
      "Browser navigation timed out after 30s",
      { en: "Timed out", zh: "请求超时", ja: "タイムアウト" },
    ],
    [
      "error sending request: connection refused",
      { en: "Connection failed", zh: "网络连接失败", ja: "接続失敗" },
    ],
    [
      "The page needs JavaScript, and no local browser was found",
      { en: "Browser unavailable", zh: "浏览器不可用", ja: "ブラウザー利用不可" },
    ],
    [
      "Failed to launch browser: permission denied",
      { en: "Browser unavailable", zh: "浏览器不可用", ja: "ブラウザー利用不可" },
    ],
    [
      "Page returned no extractable content",
      { en: "No extractable content", zh: "无可提取内容", ja: "抽出可能な内容なし" },
    ],
  ];

  for (const [raw, expected] of cases) {
    for (const locale of ["en", "zh", "ja"] as const) {
      const formatted = formatAttemptReason(locale, raw);
      assert.equal(formatted, expected[locale], `${locale}: ${raw}`);
      assert.ok(formatted && !/[–—]/.test(formatted), `${locale} dash-free: ${formatted}`);
    }
  }

  // Fallback trims prefix/whitespace and caps cleanly at 80 chars in English;
  // in zh/ja, raw untranslated English falls back to a localized label (zero raw English leak).
  assert.equal(formatAttemptReason("en", "Fetch failed:   Custom upstream   policy rejection  "), "Custom upstream policy rejection");
  const longReason = "Unexpected parser refusal " + "x".repeat(120);
  const cappedEn = formatAttemptReason("en", longReason)!;
  assert.equal(cappedEn.length, 80);
  assert.ok(cappedEn.endsWith("…"));
  assert.equal(formatAttemptReason("zh", longReason), "抓取失败");
  assert.equal(formatAttemptReason("ja", longReason), "取得失敗");

  assert.equal(formatAttemptReason("en", null), null);
  assert.equal(formatAttemptReason("en", "   \n  "), null);
});

test("resolveItemStrategy handles explicit fetchAttempts, legacy fetchChain synthesis, JS-shell-kept retries, failures, frontmatter, and files", () => {
  // 1. Explicit fetchAttempts with per-step failure reasons
  const withAttempts = resolveItemStrategy(
    makeUrlItem({
      fetchStrategy: "builtin_browser",
      fetchChain: ["static", "playwright", "builtin_browser"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
        { strategy: "builtin_browser", outcome: "ok", reason: null },
      ],
    }),
  );
  assert.deepEqual(withAttempts, {
    finalStrategy: "builtin_browser",
    chain: ["static", "playwright", "builtin_browser"],
    attempts: [
      { strategy: "static", outcome: "failed", code: null, reason: "Page requires JavaScript rendering (empty shell)" },
      { strategy: "playwright", outcome: "failed", code: null, reason: "HTTP 403 Forbidden: Cloudflare bot check" },
      { strategy: "builtin_browser", outcome: "ok", code: null, reason: null },
    ],
    hadFallback: true,
    failed: false,
    fromFrontmatter: false,
  });

  // 2. Direct static hit (legacy backend without fetchAttempts)
  const direct = resolveItemStrategy(makeUrlItem({ fetchStrategy: "static", fetchChain: ["static"] }));
  assert.deepEqual(direct, {
    finalStrategy: "static",
    chain: ["static"],
    attempts: [{ strategy: "static", outcome: "ok", code: null, reason: null }],
    hadFallback: false,
    failed: false,
    fromFrontmatter: false,
  });

  // 3. Fallback chain without fetchAttempts synthesizes prior failed steps and final ok step
  const legacyFallback = resolveItemStrategy(
    makeUrlItem({ fetchStrategy: "playwright", fetchChain: ["static", "playwright"], fetchAttempts: [] }),
  );
  assert.deepEqual(legacyFallback, {
    finalStrategy: "playwright",
    chain: ["static", "playwright"],
    attempts: [
      { strategy: "static", outcome: "failed", code: null, reason: null },
      { strategy: "playwright", outcome: "ok", code: null, reason: null },
    ],
    hadFallback: true,
    failed: false,
    fromFrontmatter: false,
  });

  // 4. JS-shell-kept fallback: static(failed) -> playwright(failed) -> static(ok)
  const kept = resolveItemStrategy(
    makeUrlItem({
      fetchStrategy: "static",
      fetchChain: ["static", "playwright", "static"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "failed", reason: "Browser navigation timed out" },
        { strategy: "static", outcome: "ok", reason: null },
      ],
    }),
  );
  assert.equal(kept?.finalStrategy, "static");
  assert.equal(kept?.hadFallback, true);
  assert.equal(kept?.failed, false);
  assert.deepEqual(kept?.attempts.map((a) => a.outcome), ["failed", "failed", "ok"]);

  // 5. Server sends fetch_strategy without fetch_chain or fetch_attempts
  const strategyOnly = resolveItemStrategy(makeUrlItem({ fetchStrategy: "jina", fetchChain: [], fetchAttempts: [] }));
  assert.deepEqual(strategyOnly, {
    finalStrategy: "jina",
    chain: ["jina"],
    attempts: [{ strategy: "jina", outcome: "ok", code: null, reason: null }],
    hadFallback: false,
    failed: false,
    fromFrontmatter: false,
  });

  // 6. Legacy failed URL item with fetchChain only maps item.error onto the final failed step
  const failedLegacy = resolveItemStrategy(
    makeUrlItem({
      status: "error",
      error: "HTTP 403 Forbidden",
      fetchStrategy: null,
      fetchChain: ["static", "playwright"],
      fetchAttempts: [],
    }),
  );
  assert.deepEqual(failedLegacy, {
    finalStrategy: "playwright",
    chain: ["static", "playwright"],
    attempts: [
      { strategy: "static", outcome: "failed", code: null, reason: null },
      { strategy: "playwright", outcome: "failed", code: null, reason: "HTTP 403 Forbidden" },
    ],
    hadFallback: true,
    failed: true,
    fromFrontmatter: false,
  });

  // 7. Legacy backend / history: fallback to parsed Markdown frontmatter on done URL item
  const legacyFm = resolveItemStrategy(makeUrlItem({ fetchStrategy: null, fetchChain: [], fetchAttempts: [] }), "playwright");
  assert.deepEqual(legacyFm, {
    finalStrategy: "playwright",
    chain: ["playwright"],
    attempts: [{ strategy: "playwright", outcome: "ok", code: null, reason: null }],
    hadFallback: false,
    failed: false,
    fromFrontmatter: true,
  });

  // 8. Local file with no fetch metadata omits strategy row
  const localFile = resolveItemStrategy(
    makeUrlItem({ kind: "file", name: "report.pdf", fetchStrategy: null, fetchChain: [], fetchAttempts: [] }),
    "static",
  );
  assert.equal(localFile, null);
});

test("strategyDisplayName, strategySteps, and strategyInlineTitle emit localized per-step reasons and single-line title", () => {
  for (const dict of [en, zh, ja]) {
    assert.notEqual(strategyDisplayName(dict, "builtin_browser"), "builtin_browser");
    assert.notEqual(strategyDisplayName(dict, "attach"), "attach");
    assert.notEqual(strategyDisplayName(dict, "vxtwitter"), "vxtwitter");
    assert.equal(strategyDisplayName(dict, "custom_engine"), "custom_engine");
  }

  const twoStep = resolveItemStrategy(
    makeUrlItem({
      fetchStrategy: "playwright",
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "ok", reason: null },
      ],
    }),
  )!;

  const zhSteps = strategySteps("zh", twoStep);
  assert.deepEqual(zhSteps, [
    { strategy: "static", outcome: "failed", code: null, tone: "failed", reason: "需要 JS 渲染" },
    { strategy: "playwright", outcome: "ok", code: null, tone: "ok", reason: null },
  ]);
  assert.equal(strategyInlineTitle(zh, zhSteps), "静态 (需要 JS 渲染) → Playwright");

  const enSteps = strategySteps("en", twoStep);
  assert.deepEqual(enSteps, [
    { strategy: "static", outcome: "failed", code: null, tone: "failed", reason: "Requires JS" },
    { strategy: "playwright", outcome: "ok", code: null, tone: "ok", reason: null },
  ]);
  assert.equal(strategyInlineTitle(en, enSteps), "Static (Requires JS) → Playwright");

  const jaSteps = strategySteps("ja", twoStep);
  assert.equal(strategyInlineTitle(ja, jaSteps), "静的 (JS レンダリング必要) → Playwright");

  const threeStep = resolveItemStrategy(
    makeUrlItem({
      fetchStrategy: "builtin_browser",
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
        { strategy: "builtin_browser", outcome: "ok", reason: null },
      ],
    }),
  )!;
  assert.equal(
    strategyInlineTitle(zh, strategySteps("zh", threeStep)),
    "静态 (需要 JS 渲染) → Playwright (Cloudflare 拦截 (403)) → 内置浏览器",
  );

  const legacyFallback = resolveItemStrategy(
    makeUrlItem({ fetchStrategy: "playwright", fetchChain: ["static", "playwright"], fetchAttempts: [] }),
  )!;
  assert.equal(strategyInlineTitle(zh, strategySteps("zh", legacyFallback)), "静态 → Playwright");

  const failed = resolveItemStrategy(
    makeUrlItem({
      status: "error",
      fetchStrategy: null,
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
        { strategy: "playwright", outcome: "failed", reason: "Browser navigation timed out" },
      ],
    }),
  )!;
  assert.deepEqual(strategySteps("zh", failed), [
    { strategy: "static", outcome: "failed", code: null, tone: "failed", reason: "Cloudflare 拦截 (403)" },
    { strategy: "playwright", outcome: "failed", code: null, tone: "failed", reason: "请求超时" },
  ]);
});

const dummyCtx: InspectorContext = {
  t: zh,
  locale: "zh",
  llmReady: false,
  excerpts: false,
  documentJson: false,
  compare: false,
  cancel: false,
  retentionDays: 7,
  admin: true,
  docsUrl: "https://markitai.dev",
  busy: new Set(),
  labelWords: { files: zh.nFiles, pages: zh.nPages, filesAndPages: zh.filesAndPages },
  describe: () => ({ text: "", detail: "" }),
  failure: null,
};

const dummyActions: ItemActionsApi = {
  preview() {},
  compare() {},
  download() {},
  downloadJson() {},
  archive: () => null,
  copyFailed() {},
  retry() {},
  retryPlain() {},
  retryWithOcr() {},
  reconvert() {},
  remove: async () => true,
  openModels() {},
};

test("ItemInspector renders plain direct strategy, single-line inline fallback trail (zero popover/button), inline failed ledger, and omits strategy for files", async () => {
  await withStubDom(async ({ host, body, flush }) => {
    // 1. Direct 1-step static URL: renders plain text (zero inline trail, zero tooltip/button)
    const directItem = makeUrlItem({
      output: null,
      fetchStrategy: "static",
      fetchChain: ["static"],
      fetchAttempts: [{ strategy: "static", outcome: "ok", reason: null }],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: directItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();
    const directCell = host.querySelector(".insp-val-strategy")!;
    assert.equal(directCell.querySelectorAll("button").length, 0);
    assert.equal(host.querySelectorAll(".help-anchor").length, 0);
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0);
    assert.equal(host.querySelectorAll(".strategy-inline").length, 0);
    const plain = host.querySelectorAll(".insp-strategy-plain");
    assert.equal(plain.length, 1);
    assert.equal(plain[0]!.textContent, strategyDisplayName(zh, "static"));

    // 2. 2-step fallback URL (`static → playwright`): inline single-line trail, zero popover/button
    const twoStepItem = makeUrlItem({
      output: null,
      fetchStrategy: "playwright",
      fetchChain: ["static", "playwright"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "ok", reason: null },
      ],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: twoStepItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    const twoStepCell = host.querySelector(".insp-val-strategy")!;
    assert.equal(twoStepCell.querySelectorAll("button").length, 0, "no clickable chip button for fallback");
    assert.equal(host.querySelectorAll(".help-anchor").length, 0, "no HelpTooltip wrapper for fallback");
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0, "no tooltip portal rendered");
    const twoInline = twoStepCell.querySelector(".strategy-inline")!;
    assert.ok(twoInline);
    assert.equal(twoInline.getAttribute("title"), "静态 (需要 JS 渲染) → Playwright");
    assert.equal(twoInline.querySelectorAll(".strategy-inline-arrow").length, 1);
    assert.equal(twoInline.querySelector(".strategy-inline-arrow")!.textContent, "→");
    const twoSteps = twoInline.querySelectorAll(".strategy-inline-step");
    assert.equal(twoSteps.length, 2);
    assert.ok(twoSteps[0]!.classList.contains("is-failed"));
    assert.ok(twoSteps[0]!.classList.contains("has-reason"));
    assert.equal(twoSteps[0]!.querySelector(".strategy-inline-name")!.textContent, "静态");
    assert.ok(twoSteps[0]!.querySelector(".strategy-inline-reason")!.textContent.includes("需要 JS 渲染"));
    assert.ok(twoSteps[1]!.classList.contains("is-ok"));
    assert.equal(twoSteps[1]!.querySelector(".strategy-inline-name")!.textContent, "Playwright");
    assert.equal(twoSteps[1]!.querySelector(".strategy-inline-reason"), null);

    // 3. 3-step fallback URL (`static → playwright → builtin_browser`): single-line inline trail, zero popover/button
    const threeStepItem = makeUrlItem({
      output: null,
      models: ["openai/gpt-4o"],
      fetchStrategy: "builtin_browser",
      fetchChain: ["static", "playwright", "builtin_browser"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
        { strategy: "builtin_browser", outcome: "ok", reason: null },
      ],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: threeStepItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    // Row ordering & cleanup: Strategy is last, strictly after Finished.
    const rowLabels = host.queryAll((el) => el.tagName === "DT").map((dt) => dt.textContent);
    assert.deepEqual(rowLabels, [zh.factSource, zh.factModels, zh.factFinished, zh.factStrategy]);

    const threeStepCell = host.querySelector(".insp-val-strategy")!;
    assert.equal(threeStepCell.querySelectorAll("button").length, 0);
    assert.equal(host.querySelectorAll(".help-anchor").length, 0);
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0);
    const threeInline = threeStepCell.querySelector(".strategy-inline")!;
    assert.equal(threeInline.getAttribute("title"), "静态 (需要 JS 渲染) → Playwright (Cloudflare 拦截 (403)) → 内置浏览器");
    assert.equal(threeInline.querySelectorAll(".strategy-inline-arrow").length, 2);

    const threeSteps = threeInline.querySelectorAll(".strategy-inline-step");
    assert.equal(threeSteps.length, 3);
    assert.ok(threeSteps[0]!.classList.contains("is-failed"));
    assert.equal(threeSteps[0]!.querySelector(".strategy-inline-name")!.textContent, strategyDisplayName(zh, "static"));
    assert.ok(threeSteps[0]!.querySelector(".strategy-inline-reason")!.textContent.includes("需要 JS 渲染"));
    assert.ok(threeSteps[1]!.classList.contains("is-failed"));
    assert.equal(threeSteps[1]!.querySelector(".strategy-inline-name")!.textContent, strategyDisplayName(zh, "playwright"));
    assert.ok(threeSteps[1]!.querySelector(".strategy-inline-reason")!.textContent.includes("Cloudflare 拦截 (403)"));
    assert.ok(threeSteps[2]!.classList.contains("is-ok"));
    assert.equal(threeSteps[2]!.querySelector(".strategy-inline-name")!.textContent, strategyDisplayName(zh, "builtin_browser"));
    assert.equal(threeSteps[2]!.querySelector(".strategy-inline-reason"), null);

    // 4. 1-step partial_text warning also renders inline (zero popover/button)
    const partialItem = makeUrlItem({
      output: null,
      fetchStrategy: "static",
      fetchChain: ["static"],
      fetchAttempts: [{ strategy: "static", outcome: "ok", code: "partial_text", reason: null }],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: partialItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();
    assert.equal(host.querySelector(".insp-val-strategy")!.querySelectorAll("button").length, 0);
    assert.equal(host.querySelectorAll(".help-anchor").length, 0);
    const partialInline = host.querySelector(".strategy-inline")!;
    assert.equal(partialInline.getAttribute("title"), "静态 (仅保留静态文本)");
    assert.ok(partialInline.querySelector(".strategy-inline-step")!.classList.contains("is-warn"));

    // 5. Failed URL item renders concise failed status in metadata row and INLINE attempt ledger inside .insp-diag
    const failedItem = makeUrlItem({
      status: "error",
      output: null,
      error: "Browser navigation timed out",
      fetchStrategy: null,
      fetchChain: ["static", "playwright"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "HTTP 403 Forbidden" },
        { strategy: "playwright", outcome: "failed", reason: "Browser navigation timed out" },
      ],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: failedItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    // Concise status in metadata row, zero popover/button, zero inline fallback trail
    assert.equal(host.querySelector(".insp-val-strategy")!.querySelectorAll("button").length, 0);
    assert.equal(host.querySelectorAll(".strategy-inline").length, 0);
    const failedPlain = host.querySelectorAll(".insp-strategy-plain")[0]!;
    assert.ok(failedPlain.classList.contains("is-failed"));
    assert.ok(failedPlain.textContent.includes(strategyDisplayName(zh, "playwright")));
    assert.ok(failedPlain.textContent.includes("失败"));

    // Attempt ledger is rendered inline inside .insp-diag (immediately readable without hovering!)
    const diag = host.queryAll((el) => el.className.includes("insp-diag") && el.className.includes("is-error"))[0]!;
    const ledger = diag.queryAll((el) => el.className.includes("strategy-steps") && el.className.includes("is-ledger"))[0]!;
    assert.ok(ledger.textContent.includes("已尝试方式"));
    assert.ok(ledger.textContent.includes("HTTP 403 拒绝访问"));
    assert.ok(ledger.textContent.includes("请求超时"));

    // 6. Local file omits Strategy row
    const fileItem = makeUrlItem({
      kind: "file",
      name: "notes.pdf",
      output: null,
      fetchStrategy: null,
      fetchChain: [],
      fetchAttempts: [],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: fileItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();
    assert.equal(host.querySelectorAll(".strategy-inline").length, 0);
    assert.equal(host.querySelectorAll(".insp-strategy-plain").length, 0);
    assert.deepEqual(host.queryAll((el) => el.tagName === "DT").map((dt) => dt.textContent), [zh.factSource, zh.factFinished]);
  });
});

test("ConfigSettings hides relay empty hint when 0 domains, hides attach diagnostics when off, and shows attach diagnostics when fallback/always", async () => {
  const origFetch = Object.getOwnPropertyDescriptor(globalThis, "fetch");
  let mockConfigText = "{}\n";
  let mockBrowserStatus: Record<string, unknown> = {
    platform: "macos",
    available: true,
    source: "managed",
    executable: "/opt/chrome",
    configured_path: null,
    configured_source: null,
    managed_installed: true,
    managed_path: "/opt/chrome",
    is_app_bundle: false,
    app_management_required: false,
    can_install_managed: false,
    can_open_app_management: false,
    can_open_full_disk_access: true,
    installing: false,
    detected_apps: [],
    live_browsers: [],
    attach_permission_blocked: [],
    attach_port_open: false,
    attach_mode: "off",
    problem: null,
  };

  Object.defineProperty(globalThis, "fetch", {
    configurable: true,
    value: async (input: unknown) => {
      const url = String(input);
      if (url.includes("/api/settings/browser")) {
        return new Response(JSON.stringify(mockBrowserStatus), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          path: "/tmp/markitai.json",
          origin: "config",
          exists: true,
          revision: "rev-1",
          text: mockConfigText,
          masked: 0,
          problem: null,
          read_only: false,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    },
  });

  try {
    await withStubDom(async ({ host, flush }) => {
      document.documentElement.dataset.relay = "1";
      const stubLoc = {
        origin: "http://127.0.0.1:8787",
        href: "http://127.0.0.1:8787/settings/config",
        pathname: "/settings/config",
      };
      (window as unknown as { location?: typeof stubLoc }).location = stubLoc;
      const origLoc = Object.getOwnPropertyDescriptor(globalThis, "location");
      const origStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
      const storage = new Map<string, string>();
      Object.defineProperty(globalThis, "localStorage", {
        configurable: true,
        value: {
          getItem: (k: string) => storage.get(k) ?? null,
          setItem: (k: string, v: string) => void storage.set(k, v),
          removeItem: (k: string) => void storage.delete(k),
        },
      });
      Object.defineProperty(globalThis, "location", {
        configurable: true,
        value: stubLoc,
      });
      try {
        const changes: boolean[] = [];

        // 1. Default config (attach="off") + 0 relay domains:
        //    - auto-fallback Switch renders and dispatches changes
        //    - relay section renders NO empty-state hint and NO .config-relay-box
        //    - attach section renders NO status/diagnostic box even if live_browsers or permission blocks exist
        mockBrowserStatus = {
          ...mockBrowserStatus,
          live_browsers: [{ name: "Google Chrome", port: 9222, user_data_dir: "/tmp/chrome" }],
        };
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: true,
            clipInbox: false,
            relayDomains: [],
            relayAutoFallback: true,
            onRelayAutoFallbackChange: (enabled: boolean) => changes.push(enabled),
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await flush(60);

        assert.equal(host.queryAll((el) => el.className.includes("config-relay-empty")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-relay-box")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-attach-status")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-auth")).length, 0);

        // Verify auto-fallback Switch works
        const switches = host.queryAll(
          (el) => el.getAttribute("role") === "switch" && el.getAttribute("aria-labelledby") === "config-relay-autofallback-label",
        );
        assert.equal(switches.length, 1);
        assert.equal(switches[0]!.getAttribute("aria-checked"), "true");
        switches[0]!.dispatch("click");
        assert.deepEqual(changes, [false]);

        // 2. attach="fallback" with no live browser + saved relay domain:
        //    - attach section shows not-found diagnostic box
        //    - relay section shows .config-relay-box with the saved domain
        render(null, host as unknown as Element);
        await flush();
        mockConfigText = JSON.stringify({ fetch: { playwright: { attach: "fallback" } } }) + "\n";
        mockBrowserStatus = { ...mockBrowserStatus, live_browsers: [], attach_permission_blocked: [] };
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: true,
            clipInbox: false,
            relayDomains: ["bilibili.com"],
            relayAutoFallback: false,
            onRelayAutoFallbackChange: (enabled: boolean) => changes.push(enabled),
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await flush(60);

        const attachStatuses = host.queryAll((el) => el.className.includes("config-browser-attach-status"));
        assert.equal(attachStatuses.length, 1);
        assert.ok(attachStatuses[0]!.textContent.includes(zh.configBrowserAttachNotFound));
        const relayBoxes = host.queryAll((el) => el.className.includes("config-relay-box"));
        assert.equal(relayBoxes.length, 1);
        assert.ok(relayBoxes[0]!.textContent.includes("bilibili.com"));

        const switchAfter = host.queryAll(
          (el) => el.getAttribute("role") === "switch" && el.getAttribute("aria-labelledby") === "config-relay-autofallback-label",
        )[0]!;
        assert.equal(switchAfter.getAttribute("aria-checked"), "false");
        switchAfter.dispatch("click");
        assert.deepEqual(changes, [false, true]);

        // 3. attach="always" with detected live browser renders detected status box
        render(null, host as unknown as Element);
        await flush();
        mockConfigText = JSON.stringify({ fetch: { playwright: { attach: "always" } } }) + "\n";
        mockBrowserStatus = {
          ...mockBrowserStatus,
          live_browsers: [{ name: "Google Chrome", port: 9222, user_data_dir: "/tmp/chrome" }],
        };
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: true,
            clipInbox: false,
            relayDomains: [],
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await new Promise<void>((resolve) => setTimeout(resolve, 60));

        const detectedBoxes = host.queryAll((el) => el.className.includes("config-browser-attach-status"));
        assert.equal(detectedBoxes.length, 1);
        assert.ok(detectedBoxes[0]!.textContent.includes("Google Chrome (:9222)"));

        // 4. attach="fallback" with attach_permission_blocked renders permission diagnostic card
        render(null, host as unknown as Element);
        await flush();
        mockConfigText = JSON.stringify({ fetch: { playwright: { attach: "fallback" } } }) + "\n";
        mockBrowserStatus = {
          ...mockBrowserStatus,
          live_browsers: [],
          attach_permission_blocked: ["Google Chrome"],
        };
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: true,
            clipInbox: false,
            relayDomains: [],
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await new Promise<void>((resolve) => setTimeout(resolve, 60));
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-auth is-warn")).length, 1);
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-attach-status")).length, 0);
      } finally {
        if (origLoc) Object.defineProperty(globalThis, "location", origLoc);
        else delete (globalThis as { location?: unknown }).location;
        if (origStorage) Object.defineProperty(globalThis, "localStorage", origStorage);
        else delete (globalThis as { localStorage?: unknown }).localStorage;
      }
    });
  } finally {
    if (origFetch) Object.defineProperty(globalThis, "fetch", origFetch);
    else delete (globalThis as { fetch?: unknown }).fetch;
  }
});
