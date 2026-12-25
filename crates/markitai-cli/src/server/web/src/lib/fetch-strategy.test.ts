// Behavioral tests for URL fetch strategy resolution, fallback-chain formatting,
// and ItemInspector + HelpTooltip rendering across component boundaries.
import assert from "node:assert/strict";
import test from "node:test";
import { h, render } from "preact";
import { ItemInspector, type InspectorContext, type ItemActionsApi } from "../components/inspector.tsx";
import { ConfigSettings } from "../components/settings-config.tsx";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { resolveItemStrategy, strategyDisplayName, strategyTooltipSummary } from "./fetch-strategy.ts";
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

test("resolveItemStrategy handles direct hits, fallback chains, JS-shell-kept retries, failures, legacy frontmatter, and files", () => {
  // Direct static hit
  const direct = resolveItemStrategy(makeUrlItem({ fetchStrategy: "static", fetchChain: ["static"] }));
  assert.deepEqual(direct, {
    finalStrategy: "static",
    chain: ["static"],
    hadFallback: false,
    failed: false,
    fromFrontmatter: false,
  });

  // Fallback chain static -> playwright -> builtin_browser
  const fallback = resolveItemStrategy(
    makeUrlItem({ fetchStrategy: "builtin_browser", fetchChain: ["static", "playwright", "builtin_browser"] }),
  );
  assert.deepEqual(fallback, {
    finalStrategy: "builtin_browser",
    chain: ["static", "playwright", "builtin_browser"],
    hadFallback: true,
    failed: false,
    fromFrontmatter: false,
  });

  // JS-shell-kept fallback: static -> playwright -> static (final is static, hadFallback true)
  const kept = resolveItemStrategy(
    makeUrlItem({ fetchStrategy: "static", fetchChain: ["static", "playwright", "static"] }),
  );
  assert.deepEqual(kept, {
    finalStrategy: "static",
    chain: ["static", "playwright", "static"],
    hadFallback: true,
    failed: false,
    fromFrontmatter: false,
  });

  // Server sends fetch_strategy without fetch_chain
  const strategyOnly = resolveItemStrategy(makeUrlItem({ fetchStrategy: "jina", fetchChain: [] }));
  assert.deepEqual(strategyOnly, {
    finalStrategy: "jina",
    chain: ["jina"],
    hadFallback: false,
    failed: false,
    fromFrontmatter: false,
  });

  // Failed URL item with attempted chain and no winning strategy
  const failed = resolveItemStrategy(
    makeUrlItem({ status: "error", fetchStrategy: null, fetchChain: ["static", "playwright"] }),
  );
  assert.deepEqual(failed, {
    finalStrategy: "playwright",
    chain: ["static", "playwright"],
    hadFallback: true,
    failed: true,
    fromFrontmatter: false,
  });

  // Legacy backend / history: fallback to parsed Markdown frontmatter on done URL item
  const legacy = resolveItemStrategy(makeUrlItem({ fetchStrategy: null, fetchChain: [] }), "playwright");
  assert.deepEqual(legacy, {
    finalStrategy: "playwright",
    chain: ["playwright"],
    hadFallback: false,
    failed: false,
    fromFrontmatter: true,
  });

  // Local file with no fetch metadata omits strategy row
  const localFile = resolveItemStrategy(
    makeUrlItem({ kind: "file", name: "report.pdf", fetchStrategy: null, fetchChain: [] }),
    "static",
  );
  assert.equal(localFile, null);
});

test("strategyDisplayName and strategyTooltipSummary localize across en, zh, and ja without dashes", () => {
  for (const dict of [en, zh, ja]) {
    assert.notEqual(strategyDisplayName(dict, "builtin_browser"), "builtin_browser");
    assert.notEqual(strategyDisplayName(dict, "attach"), "attach");
    assert.notEqual(strategyDisplayName(dict, "vxtwitter"), "vxtwitter");
    assert.equal(strategyDisplayName(dict, "custom_engine"), "custom_engine");
  }

  const fallback = resolveItemStrategy(makeUrlItem({ fetchStrategy: "playwright", fetchChain: ["static", "playwright"] }))!;
  const zhTip = strategyTooltipSummary(zh, fallback);
  assert.equal(zhTip.heading, "回退链");
  assert.equal(zhTip.chainText, "static → playwright");
  assert.match(zhTip.note, /Playwright/);
  assert.match(zhTip.srText, /static → playwright/);

  const enTip = strategyTooltipSummary(en, fallback);
  assert.equal(enTip.heading, "Fallback chain");
  assert.equal(enTip.chainText, "static → playwright");
  assert.match(enTip.note, /1 fallback/);

  const failed = resolveItemStrategy(
    makeUrlItem({ status: "error", fetchStrategy: null, fetchChain: ["static", "playwright"] }),
  )!;
  const failedTip = strategyTooltipSummary(zh, failed);
  assert.equal(failedTip.heading, "已尝试策略链");
  assert.equal(failedTip.chainText, "static → playwright");
  assert.match(failedTip.note, /2/);

  const legacy = resolveItemStrategy(makeUrlItem({ fetchStrategy: null, fetchChain: [] }), "static")!;
  const legacyTip = strategyTooltipSummary(en, legacy);
  assert.match(legacyTip.note, /not recorded/);
});

// Minimal DOM harness so Preact renders real ItemInspector + HelpTooltip + portal + event handlers.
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

function withStubDom<T>(fn: (env: { host: StubElement; body: StubElement; dispatchWindow: (type: string, ev: Record<string, unknown>) => void }) => Promise<T> | T): Promise<T> {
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

  const restore = () => {
    try {
      render(null, host as unknown as Element);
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

test("ItemInspector renders final strategy chip, opens fallback-chain tooltip on hover/tap, closes on Escape, and omits local files", async () => {
  await withStubDom(async ({ host, body, dispatchWindow }) => {
    // 1. URL item with fallback chain: static -> playwright
    const fallbackItem = makeUrlItem({
      output: null, // avoid excerpt fetch in unit test
      fetchStrategy: "playwright",
      fetchChain: ["static", "playwright"],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: fallbackItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    const chips = host.queryAll((el) => el.className.includes("insp-strategy-chip"));
    assert.equal(chips.length, 1);
    const chip = chips[0]!;
    assert.ok(chip.className.includes("has-fallback"));
    assert.ok(chip.textContent.includes("playwright"));
    assert.ok(chip.textContent.includes("2 步"));
    assert.ok(chip.getAttribute("aria-describedby")?.startsWith("help-"));

    // Hover the HelpTooltip anchor: portal bubble opens showing static -> playwright
    // Preact schedules useEffect via a 35ms fallback timer when requestAnimationFrame is absent at import time.
    const anchor = host.queryAll((el) => el.className === "help-anchor")[0]!;
    anchor.dispatch("mouseenter");
    await new Promise<void>((resolve) => setTimeout(resolve, 60));

    const bubbles = body.queryAll((el) => el.getAttribute("role") === "tooltip");
    assert.equal(bubbles.length, 1);
    assert.ok(bubbles[0]!.textContent.includes("回退链"));
    assert.ok(bubbles[0]!.textContent.includes("static"));
    assert.ok(bubbles[0]!.textContent.includes("→"));
    assert.ok(bubbles[0]!.textContent.includes("playwright"));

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

    // 2. Failed URL item with attempted chain renders failed badge and attempted chain
    const failedItem = makeUrlItem({
      status: "error",
      output: null,
      error: "HTTP 403",
      fetchStrategy: null,
      fetchChain: ["static", "playwright"],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: failedItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();

    const failedChip = host.queryAll((el) => el.className.includes("insp-strategy-chip"))[0]!;
    assert.ok(failedChip.className.includes("is-failed"));
    assert.ok(failedChip.textContent.includes("playwright"));
    assert.ok(failedChip.textContent.includes("失败"));

    // 3. Local file omits strategy row entirely
    const fileItem = makeUrlItem({
      kind: "file",
      name: "notes.pdf",
      output: null,
      fetchStrategy: null,
      fetchChain: [],
    });
    render(h(ItemInspector, { ctx: dummyCtx, item: fileItem, job: undefined, actions: dummyActions, peek: true }), host as unknown as Element);
    await flush();
    assert.equal(host.queryAll((el) => el.className.includes("insp-strategy-chip")).length, 0);
  });
});

test("ConfigSettings renders built-in browser auto-fallback toggle in Desktop relay mode and dispatches changes", async () => {
  const origFetch = Object.getOwnPropertyDescriptor(globalThis, "fetch");
  const mockDoc = {
    path: "/tmp/markitai.json",
    origin: "config",
    exists: true,
    revision: "rev-1",
    text: "{}\n",
    masked: 0,
    problem: null,
    read_only: false,
  };
  Object.defineProperty(globalThis, "fetch", {
    configurable: true,
    value: async () =>
      new Response(JSON.stringify(mockDoc), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
  });

  try {
    await withStubDom(async ({ host }) => {
      // Enable desktop relay flag so Web browser section renders built-in browser controls.
      (document.documentElement as unknown as { dataset: Record<string, string> }).dataset.relay = "1";
      (window as unknown as { location?: { origin: string; href: string; pathname: string } }).location = {
        origin: "http://127.0.0.1:8787",
        href: "http://127.0.0.1:8787/settings/config",
        pathname: "/settings/config",
      };
      const origLoc = Object.getOwnPropertyDescriptor(globalThis, "location");
      Object.defineProperty(globalThis, "location", {
        configurable: true,
        value: { origin: "http://127.0.0.1:8787", href: "http://127.0.0.1:8787/settings/config", pathname: "/settings/config" },
      });
      try {
        const changes: boolean[] = [];
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: false,
            clipInbox: false,
            relayAutoFallback: true,
            onRelayAutoFallbackChange: (enabled: boolean) => changes.push(enabled),
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await flush();
        await flush();

        const groups = host.queryAll((el) => el.getAttribute("aria-labelledby") === "config-relay-autofallback-label");
        assert.equal(groups.length, 1);
        const radios = groups[0]!.queryAll((el) => el.getAttribute("role") === "radio");
        assert.equal(radios.length, 2);
        assert.equal(radios[0]!.getAttribute("aria-checked"), "true");
        assert.equal(radios[1]!.getAttribute("aria-checked"), "false");

        // Click "关闭" radio button -> callback receives false
        radios[1]!.dispatch("click");
        assert.deepEqual(changes, [false]);

        // Re-render with relayAutoFallback=false and click "开启" -> callback receives true
        render(
          h(ConfigSettings, {
            t: zh,
            scope: "admin",
            retentionEditable: true,
            browserEditable: false,
            clipInbox: false,
            relayAutoFallback: false,
            onRelayAutoFallbackChange: (enabled: boolean) => changes.push(enabled),
            describe: () => ({ text: "", detail: "" }),
            onSaved: () => {},
          }),
          host as unknown as Element,
        );
        await flush();
        const radiosAfter = host
          .queryAll((el) => el.getAttribute("aria-labelledby") === "config-relay-autofallback-label")[0]!
          .queryAll((el) => el.getAttribute("role") === "radio");
        assert.equal(radiosAfter[0]!.getAttribute("aria-checked"), "false");
        assert.equal(radiosAfter[1]!.getAttribute("aria-checked"), "true");
        radiosAfter[0]!.dispatch("click");
        assert.deepEqual(changes, [false, true]);
      } finally {
        if (origLoc) Object.defineProperty(globalThis, "location", origLoc);
        else delete (globalThis as { location?: unknown }).location;
      }
    });
  } finally {
    if (origFetch) Object.defineProperty(globalThis, "fetch", origFetch);
    else delete (globalThis as { fetch?: unknown }).fetch;
  }
});
