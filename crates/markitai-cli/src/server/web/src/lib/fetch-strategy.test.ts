// Behavioral tests for URL fetch strategy resolution, localized attempt reasons,
// ItemInspector + HelpTooltip timeline rendering, and ConfigSettings browser section polish.
import assert from "node:assert/strict";
import test from "node:test";
import { h, render } from "preact";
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
  strategyTooltipSummary,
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

  // Fallback trims prefix/whitespace and caps cleanly at 80 chars with ellipsis.
  assert.equal(formatAttemptReason("en", "Fetch failed:   Custom upstream   policy rejection  "), "Custom upstream policy rejection");
  const longReason = "Unexpected parser refusal " + "x".repeat(120);
  const capped = formatAttemptReason("zh", longReason)!;
  assert.equal(capped.length, 80);
  assert.ok(capped.endsWith("…"));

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
      { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
      { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
      { strategy: "builtin_browser", outcome: "ok", reason: null },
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
    attempts: [{ strategy: "static", outcome: "ok", reason: null }],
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
      { strategy: "static", outcome: "failed", reason: null },
      { strategy: "playwright", outcome: "ok", reason: null },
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
    attempts: [{ strategy: "jina", outcome: "ok", reason: null }],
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
      { strategy: "static", outcome: "failed", reason: null },
      { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden" },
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
    attempts: [{ strategy: "playwright", outcome: "ok", reason: null }],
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

test("strategyDisplayName and strategyTooltipSummary emit minimal headers and per-step reasons without filler copy", () => {
  for (const dict of [en, zh, ja]) {
    assert.notEqual(strategyDisplayName(dict, "builtin_browser"), "builtin_browser");
    assert.notEqual(strategyDisplayName(dict, "attach"), "attach");
    assert.notEqual(strategyDisplayName(dict, "vxtwitter"), "vxtwitter");
    assert.equal(strategyDisplayName(dict, "custom_engine"), "custom_engine");
  }

  const fallback = resolveItemStrategy(
    makeUrlItem({
      fetchStrategy: "playwright",
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "ok", reason: null },
      ],
    }),
  )!;

  const zhTip = strategyTooltipSummary(zh, "zh", fallback);
  assert.equal(zhTip.heading, "回退链");
  assert.deepEqual(zhTip.steps, [
    { strategy: "static", outcome: "failed", reason: "需要 JS 渲染" },
    { strategy: "playwright", outcome: "ok", reason: null },
  ]);
  assert.equal(zhTip.srText, "回退链: static (失败: 需要 JS 渲染) → playwright");
  assert.ok(!/最终策略|未触发回退|均未成功/.test(zhTip.srText));

  const enTip = strategyTooltipSummary(en, "en", fallback);
  assert.equal(enTip.heading, "Fallback chain");
  assert.deepEqual(enTip.steps, [
    { strategy: "static", outcome: "failed", reason: "Requires JS" },
    { strategy: "playwright", outcome: "ok", reason: null },
  ]);
  assert.equal(enTip.srText, "Fallback chain: static (failed: Requires JS) → playwright");

  const direct = resolveItemStrategy(makeUrlItem({ fetchStrategy: "static", fetchChain: ["static"] }))!;
  assert.equal(strategyTooltipSummary(en, "en", direct).heading, "Fetch strategy");
  assert.equal(strategyTooltipSummary(zh, "zh", direct).heading, "转换策略");
  assert.equal(strategyTooltipSummary(ja, "ja", direct).heading, "変換方式");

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
  const failedTip = strategyTooltipSummary(zh, "zh", failed);
  assert.equal(failedTip.heading, "已尝试策略");
  assert.deepEqual(failedTip.steps, [
    { strategy: "static", outcome: "failed", reason: "Cloudflare 拦截 (403)" },
    { strategy: "playwright", outcome: "failed", reason: "请求超时" },
  ]);
  assert.equal(failedTip.srText, "已尝试策略: static (失败: Cloudflare 拦截 (403)) → playwright (失败: 请求超时)");
});

// Minimal DOM harness so Preact renders real ItemInspector + HelpTooltip + ConfigSettings + portals.
class StubNode {
  nodeType: number;
  parentNode: StubElement | null = null;
  childNodes: StubNode[] = [];
  constructor(nodeType: number) {
    this.nodeType = nodeType;
  }
  get firstChild(): StubNode | null {
    return this.childNodes[0] ?? null;
  }
  get nextSibling(): StubNode | null {
    if (!this.parentNode) return null;
    const i = this.parentNode.childNodes.indexOf(this);
    return i >= 0 ? (this.parentNode.childNodes[i + 1] ?? null) : null;
  }
  get textContent(): string {
    return this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(v: string) {
    this.childNodes = [];
    if (v) this.appendChild(new StubText(v));
  }
  appendChild(node: StubNode): StubNode {
    if (node.parentNode) node.parentNode.removeChild(node);
    node.parentNode = this as unknown as StubElement;
    this.childNodes.push(node);
    return node;
  }
  insertBefore(node: StubNode, ref: StubNode | null): StubNode {
    if (!ref) return this.appendChild(node);
    if (node.parentNode) node.parentNode.removeChild(node);
    node.parentNode = this as unknown as StubElement;
    const idx = this.childNodes.indexOf(ref);
    if (idx < 0) this.childNodes.push(node);
    else this.childNodes.splice(idx, 0, node);
    return node;
  }
  removeChild(node: StubNode): StubNode {
    const idx = this.childNodes.indexOf(node);
    if (idx >= 0) this.childNodes.splice(idx, 1);
    node.parentNode = null;
    return node;
  }
  remove(): void {
    this.parentNode?.removeChild(this);
  }
  contains(other: StubNode | null): boolean {
    let cur: StubNode | null = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }
}

class StubText extends StubNode {
  data: string;
  constructor(data: string) {
    super(3);
    this.data = data;
  }
  override get textContent(): string {
    return this.data;
  }
  override set textContent(v: string) {
    this.data = v;
  }
}

class StubElement extends StubNode {
  tagName: string;
  attributes = new Map<string, string>();
  listeners = new Map<string, Set<(ev: unknown) => void>>();
  style: Record<string, string> = {};
  constructor(tag: string) {
    super(1);
    this.tagName = tag.toUpperCase();
  }
  get className(): string {
    return this.attributes.get("class") ?? "";
  }
  set className(v: string) {
    this.attributes.set("class", v);
  }
  setAttribute(name: string, value: string): void {
    this.attributes.set(name, String(value));
  }
  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }
  removeAttribute(name: string): void {
    this.attributes.delete(name);
  }
  addEventListener(type: string, fn: (ev: unknown) => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(fn);
  }
  removeEventListener(type: string, fn: (ev: unknown) => void): void {
    this.listeners.get(type)?.delete(fn);
  }
  dispatch(type: string, ev: Record<string, unknown> = {}): void {
    const event = { type, target: this, currentTarget: this, preventDefault() {}, stopPropagation() {}, ...ev };
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn.call(this, event);
  }
  matches(): boolean {
    return false;
  }
  closest(selector: string): StubElement | null {
    let cur: StubElement | null = this;
    const wanted = selector.toUpperCase();
    while (cur) {
      if (cur.tagName === wanted) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  getBoundingClientRect() {
    return { top: 100, bottom: 124, left: 80, right: 200, width: 120, height: 24 };
  }
  queryAll(pred: (el: StubElement) => boolean, out: StubElement[] = []): StubElement[] {
    for (const child of this.childNodes) {
      if (child instanceof StubElement) {
        if (pred(child)) out.push(child);
        child.queryAll(pred, out);
      }
    }
    return out;
  }
}

function withStubDom<T>(
  fn: (env: { host: StubElement; body: StubElement; dispatchWindow: (type: string, ev: Record<string, unknown>) => void }) => Promise<T> | T,
): Promise<T> {
  const origDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const origWin = Object.getOwnPropertyDescriptor(globalThis, "window");
  const origNode = Object.getOwnPropertyDescriptor(globalThis, "Node");
  const origCustomEvent = Object.getOwnPropertyDescriptor(globalThis, "CustomEvent");
  const origRaf = Object.getOwnPropertyDescriptor(globalThis, "requestAnimationFrame");
  const origCancelRaf = Object.getOwnPropertyDescriptor(globalThis, "cancelAnimationFrame");

  const body = new StubElement("body");
  const main = new StubElement("main");
  const host = new StubElement("div");
  main.appendChild(host);
  body.appendChild(main);

  const winListeners = new Map<string, Set<(ev: unknown) => void>>();
  const stubWin = {
    innerWidth: 1280,
    innerHeight: 800,
    addEventListener(type: string, fn: (ev: unknown) => void) {
      let set = winListeners.get(type);
      if (!set) {
        set = new Set();
        winListeners.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type: string, fn: (ev: unknown) => void) {
      winListeners.get(type)?.delete(fn);
    },
    dispatchEvent(ev: { type: string; [key: string]: unknown }) {
      for (const fn of [...(winListeners.get(ev.type) ?? [])]) fn(ev);
      return true;
    },
    setTimeout,
    clearTimeout,
  };
  const stubDoc = {
    body,
    documentElement: { clientWidth: 1280, dataset: {} },
    createElement: (tag: string) => new StubElement(tag),
    createElementNS: (_ns: string, tag: string) => new StubElement(tag),
    createTextNode: (text: string) => new StubText(text),
    querySelector: () => null,
  };
  class StubCustomEvent {
    type: string;
    detail: unknown;
    constructor(type: string, init?: { detail?: unknown }) {
      this.type = type;
      this.detail = init?.detail;
    }
  }

  Object.defineProperty(globalThis, "document", { configurable: true, value: stubDoc });
  Object.defineProperty(globalThis, "window", { configurable: true, value: stubWin });
  Object.defineProperty(globalThis, "Node", { configurable: true, value: StubNode });
  Object.defineProperty(globalThis, "CustomEvent", { configurable: true, value: StubCustomEvent });
  Object.defineProperty(globalThis, "requestAnimationFrame", {
    configurable: true,
    value: (cb: () => void) => setTimeout(cb, 0),
  });
  Object.defineProperty(globalThis, "cancelAnimationFrame", {
    configurable: true,
    value: (id: ReturnType<typeof setTimeout>) => clearTimeout(id),
  });

  const restore = async () => {
    try {
      render(null, host as unknown as Element);
      // Flush Preact's scheduled effect cleanups while stub window/document are still installed.
      await new Promise<void>((resolve) => setTimeout(resolve, 60));
    } finally {
      if (origDoc) Object.defineProperty(globalThis, "document", origDoc);
      else delete (globalThis as { document?: unknown }).document;
      if (origWin) Object.defineProperty(globalThis, "window", origWin);
      else delete (globalThis as { window?: unknown }).window;
      if (origNode) Object.defineProperty(globalThis, "Node", origNode);
      else delete (globalThis as { Node?: unknown }).Node;
      if (origCustomEvent) Object.defineProperty(globalThis, "CustomEvent", origCustomEvent);
      else delete (globalThis as { CustomEvent?: unknown }).CustomEvent;
      if (origRaf) Object.defineProperty(globalThis, "requestAnimationFrame", origRaf);
      else delete (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame;
      if (origCancelRaf) Object.defineProperty(globalThis, "cancelAnimationFrame", origCancelRaf);
      else delete (globalThis as { cancelAnimationFrame?: unknown }).cancelAnimationFrame;
    }
  };

  return Promise.resolve()
    .then(() =>
      fn({
        host,
        body,
        dispatchWindow(type, ev) {
          stubWin.dispatchEvent({ type, preventDefault() {}, stopImmediatePropagation() {}, ...ev });
        },
      }),
    )
    .finally(restore);
}

const flush = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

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

test("ItemInspector omits Output/Also rows, places Strategy last after Finished, renders per-step failure reasons without filler, and closes on Escape", async () => {
  await withStubDom(async ({ host, body, dispatchWindow }) => {
    // 1. URL item with 3-step fallback chain + per-step reasons
    const fallbackItem = makeUrlItem({
      output: null, // avoid excerpt fetch in unit test (still verify row cleanup separately below)
      models: ["openai/gpt-4o"],
      fetchStrategy: "builtin_browser",
      fetchChain: ["static", "playwright", "builtin_browser"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare bot check" },
        { strategy: "builtin_browser", outcome: "ok", reason: null },
      ],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: fallbackItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    // Row ordering & cleanup: no Output / Also rows; Strategy is last, strictly after Finished.
    const rowLabels = host.queryAll((el) => el.tagName === "DT").map((dt) => dt.textContent);
    assert.deepEqual(rowLabels, [zh.factSource, zh.factModels, zh.factFinished, zh.factStrategy]);
    assert.equal(rowLabels.includes(zh.factOutput), false);
    assert.equal(rowLabels.includes(zh.factAlso), false);

    const chips = host.queryAll((el) => el.className.includes("insp-strategy-chip"));
    assert.equal(chips.length, 1);
    const chip = chips[0]!;
    assert.ok(chip.className.includes("has-fallback"));
    assert.ok(chip.textContent.includes("builtin_browser"));
    assert.ok(chip.textContent.includes("3 步"));
    assert.ok(chip.getAttribute("aria-describedby")?.startsWith("help-"));

    // Hover the HelpTooltip anchor: portal bubble opens showing vertical stepped timeline + reasons, zero filler.
    const anchor = host.queryAll((el) => el.className === "help-anchor")[0]!;
    anchor.dispatch("mouseenter");
    await new Promise<void>((resolve) => setTimeout(resolve, 60));

    const bubbles = body.queryAll((el) => el.getAttribute("role") === "tooltip");
    assert.equal(bubbles.length, 1);
    const bubble = bubbles[0]!;
    assert.equal(bubble.queryAll((el) => el.className.includes("strategy-tip-note")).length, 0);
    assert.ok(!/最终策略|未触发回退|均未成功/.test(bubble.textContent));
    assert.equal(bubble.queryAll((el) => el.tagName === "OL" && el.className.includes("strategy-tip-steps")).length, 1);

    const stepRows = bubble.queryAll((el) => el.className.includes("strategy-tip-row"));
    assert.equal(stepRows.length, 3);
    assert.ok(stepRows[0]!.className.includes("is-failed"));
    assert.ok(stepRows[0]!.textContent.includes("static"));
    assert.ok(stepRows[0]!.textContent.includes("需要 JS 渲染"));
    assert.ok(stepRows[1]!.className.includes("is-failed"));
    assert.ok(stepRows[1]!.textContent.includes("playwright"));
    assert.ok(stepRows[1]!.textContent.includes("Cloudflare 拦截 (403)"));
    assert.ok(stepRows[2]!.className.includes("is-ok"));
    assert.ok(stepRows[2]!.textContent.includes("builtin_browser"));
    assert.equal(stepRows[2]!.queryAll((el) => el.className.includes("strategy-tip-reason")).length, 0);

    // Escape closes the tooltip bubble cleanly without propagating
    let stopped = false;
    dispatchWindow("keydown", {
      key: "Escape",
      stopImmediatePropagation() {
        stopped = true;
      },
    });
    await flush();
    assert.equal(stopped, true);
    assert.equal(body.queryAll((el) => el.getAttribute("role") === "tooltip").length, 0);

    // 2. Failed URL item with per-step failure reasons renders failed chip and attempted steps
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

    const failedChip = host.queryAll((el) => el.className.includes("insp-strategy-chip"))[0]!;
    assert.ok(failedChip.className.includes("is-failed"));
    assert.ok(failedChip.textContent.includes("playwright"));
    assert.ok(failedChip.textContent.includes("失败"));
    assert.ok(failedChip.textContent.includes("2 步"));

    host.queryAll((el) => el.className === "help-anchor")[0]!.dispatch("mouseenter");
    await new Promise<void>((resolve) => setTimeout(resolve, 60));
    const failedBubble = body.queryAll((el) => el.getAttribute("role") === "tooltip")[0]!;
    assert.ok(failedBubble.textContent.includes("已尝试策略"));
    assert.ok(failedBubble.textContent.includes("HTTP 403 拒绝访问"));
    assert.ok(failedBubble.textContent.includes("请求超时"));
    dispatchWindow("keydown", { key: "Escape", stopImmediatePropagation() {} });
    await flush();

    // 3. Local file omits Output/Also rows AND omits Strategy row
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
    assert.equal(host.queryAll((el) => el.className.includes("insp-strategy-chip")).length, 0);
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
    await withStubDom(async ({ host }) => {
      (document.documentElement as unknown as { dataset: Record<string, string> }).dataset.relay = "1";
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
        //    - auto-fallback toggle renders and dispatches changes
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
        await new Promise<void>((resolve) => setTimeout(resolve, 60));

        assert.equal(host.queryAll((el) => el.className.includes("config-relay-empty")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-relay-box")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-attach-status")).length, 0);
        assert.equal(host.queryAll((el) => el.className.includes("config-browser-auth")).length, 0);

        // Verify auto-fallback toggle still works
        const groups = host.queryAll((el) => el.getAttribute("aria-labelledby") === "config-relay-autofallback-label");
        assert.equal(groups.length, 1);
        const radios = groups[0]!.queryAll((el) => el.getAttribute("role") === "radio");
        assert.equal(radios.length, 2);
        assert.equal(radios[0]!.getAttribute("aria-checked"), "true");
        assert.equal(radios[1]!.getAttribute("aria-checked"), "false");
        radios[1]!.dispatch("click");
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
        await new Promise<void>((resolve) => setTimeout(resolve, 60));

        const attachStatuses = host.queryAll((el) => el.className.includes("config-browser-attach-status"));
        assert.equal(attachStatuses.length, 1);
        assert.ok(attachStatuses[0]!.textContent.includes(zh.configBrowserAttachNotFound));
        const relayBoxes = host.queryAll((el) => el.className.includes("config-relay-box"));
        assert.equal(relayBoxes.length, 1);
        assert.ok(relayBoxes[0]!.textContent.includes("bilibili.com"));

        const radiosAfter = host
          .queryAll((el) => el.getAttribute("aria-labelledby") === "config-relay-autofallback-label")[0]!
          .queryAll((el) => el.getAttribute("role") === "radio");
        assert.equal(radiosAfter[0]!.getAttribute("aria-checked"), "false");
        assert.equal(radiosAfter[1]!.getAttribute("aria-checked"), "true");
        radiosAfter[0]!.dispatch("click");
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
