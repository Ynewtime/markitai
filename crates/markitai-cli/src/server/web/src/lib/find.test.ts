import assert from "node:assert/strict";
import test from "node:test";
import { isTopLayer, isTopModal, pushLayer, resetLayersForTest } from "../ui/layer-stack.ts";
import { FindHighlighter, findStringMatches, findTextMatches } from "./find.ts";

class MockNode {
  nodeType: number;
  parentNode: MockElement | null = null;
  ownerDocument: MockDocument;
  constructor(doc: MockDocument, nodeType: number) {
    this.ownerDocument = doc;
    this.nodeType = nodeType;
  }
  get isConnected(): boolean {
    return this.parentNode !== null;
  }
  get parentElement(): MockElement | null {
    return this.parentNode;
  }
}

class MockText extends MockNode {
  nodeValue: string;
  constructor(doc: MockDocument, value: string) {
    super(doc, 3);
    this.nodeValue = value;
  }
  get textContent(): string {
    return this.nodeValue;
  }
}

class MockFragment {
  children: MockNode[] = [];
  appendChild(node: MockNode): MockNode {
    this.children.push(node);
    return node;
  }
}

class MockElement extends MockNode {
  tagName: string;
  attrs: Record<string, string>;
  classes = new Set<string>();
  childNodes: MockNode[] = [];
  classList: {
    add: (name: string) => void;
    remove: (name: string) => void;
    contains: (name: string) => boolean;
  };
  constructor(doc: MockDocument, tag: string, attrs: Record<string, string> = {}) {
    super(doc, 1);
    this.tagName = tag.toUpperCase();
    this.attrs = { ...attrs };
    if (attrs.class) {
      for (const c of attrs.class.split(/\s+/).filter(Boolean)) this.classes.add(c);
    }
    this.classList = {
      add: (name: string) => {
        this.classes.add(name);
      },
      remove: (name: string) => {
        this.classes.delete(name);
      },
      contains: (name: string) => this.classes.has(name),
    };
  }
  set className(value: string) {
    this.classes = new Set(value.split(/\s+/).filter(Boolean));
  }
  get className(): string {
    return [...this.classes].join(" ");
  }
  get textContent(): string {
    return this.childNodes.map((n) => (n instanceof MockText ? n.nodeValue : (n as MockElement).textContent)).join("");
  }
  set textContent(value: string) {
    this.childNodes = [];
    if (value) this.appendChild(new MockText(this.ownerDocument, value));
  }
  appendChild(node: MockNode): MockNode {
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  replaceChild(replacement: MockNode | MockFragment, oldChild: MockNode): void {
    const idx = this.childNodes.indexOf(oldChild);
    if (idx < 0) return;
    oldChild.parentNode = null;
    if (replacement instanceof MockFragment) {
      for (const child of replacement.children) child.parentNode = this;
      this.childNodes.splice(idx, 1, ...replacement.children);
    } else {
      replacement.parentNode = this;
      this.childNodes.splice(idx, 1, replacement);
    }
  }
  normalize(): void {
    const merged: MockNode[] = [];
    for (const child of this.childNodes) {
      const prev = merged[merged.length - 1];
      if (child instanceof MockText && prev instanceof MockText) {
        prev.nodeValue += child.nodeValue;
      } else {
        merged.push(child);
      }
    }
    this.childNodes = merged;
  }
  matchesOne(selector: string): boolean {
    const s = selector.trim();
    if (s === "details:not([open])") return this.tagName === "DETAILS" && !("open" in this.attrs);
    if (s === "[hidden]") return "hidden" in this.attrs;
    if (s === '[aria-hidden="true"]') return this.attrs["aria-hidden"] === "true";
    if (s.startsWith(".")) return this.classes.has(s.slice(1));
    return this.tagName.toLowerCase() === s.toLowerCase();
  }
  closest(selectorList: string): MockElement | null {
    const parts = selectorList.split(",").map((s) => s.trim());
    let cur: MockElement | null = this;
    while (cur) {
      if (parts.some((p) => cur!.matchesOne(p))) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  queryMarks(): MockElement[] {
    const out: MockElement[] = [];
    const walk = (el: MockElement) => {
      for (const child of el.childNodes) {
        if (child instanceof MockElement) {
          if (child.tagName === "MARK" && child.classes.has("find-hit")) out.push(child);
          walk(child);
        }
      }
    };
    walk(this);
    return out;
  }
}

class MockDocument {
  createElement(tag: string): MockElement {
    return new MockElement(this, tag);
  }
  createTextNode(value: string): MockText {
    return new MockText(this, value);
  }
  createDocumentFragment(): MockFragment {
    return new MockFragment();
  }
  createRange(): { setStart: (n: unknown, o: number) => void; setEnd: (n: unknown, o: number) => void } {
    return { setStart() {}, setEnd() {} };
  }
  createTreeWalker(root: MockElement, whatToShow: number): { nextNode: () => MockNode | null } {
    const list: MockNode[] = [];
    const walk = (el: MockElement) => {
      for (const child of el.childNodes) {
        if (child instanceof MockElement) {
          if (whatToShow & 1) list.push(child);
          walk(child);
        } else if (child instanceof MockText && (whatToShow & 4)) {
          list.push(child);
        }
      }
    };
    walk(root);
    let idx = 0;
    return { nextNode: () => (idx < list.length ? list[idx++]! : null) };
  }
}

function el(
  doc: MockDocument,
  tag: string,
  attrs: Record<string, string>,
  ...children: (string | MockElement)[]
): MockElement {
  const node = new MockElement(doc, tag, attrs);
  for (const child of children) {
    node.appendChild(typeof child === "string" ? doc.createTextNode(child) : child);
  }
  return node;
}

test("findTextMatches locates CJK/Latin, spans inline markup, respects block boundaries, and handles KaTeX once", () => {
  const doc = new MockDocument();
  const root = el(
    doc,
    "div",
    { id: "root" },
    el(doc, "div", { class: "print-head" }, "Markitai 黄金"),
    el(doc, "p", {}, "黄金价格预测：2026年黄金走势与 Gold / gold 分析。"),
    el(doc, "p", {}, "full ", el(doc, "strong", {}, "disk"), " access"),
    el(doc, "p", {}, "blockOne"),
    el(doc, "p", {}, "blockTwo"),
    el(
      doc,
      "span",
      { class: "katex" },
      el(doc, "span", { class: "katex-mathml" }, el(doc, "math", {}, "x+1"), el(doc, "annotation", {}, "x+1")),
      el(doc, "span", { class: "katex-html", "aria-hidden": "true" }, "x+1"),
    ),
    el(doc, "p", { "aria-hidden": "true" }, "隐藏黄金文本"),
    el(doc, "p", { hidden: "" }, "不可见黄金"),
    el(doc, "script", {}, 'const x = "黄金";'),
    el(doc, "details", {}, el(doc, "summary", {}, "展开黄金摘要"), el(doc, "p", {}, "折叠内部的黄金细节")),
    el(doc, "details", { open: "" }, el(doc, "summary", {}, "已展开"), el(doc, "p", {}, "可见的黄金细节")),
    el(doc, "span", { class: "sr-only" }, "屏幕阅读器黄金"),
  );

  const zh = findTextMatches(root as unknown as HTMLElement, "黄金", false);
  assert.equal(zh.truncated, false);
  assert.equal(zh.matches.length, 4);

  // Cross-node inline match (`full <strong>disk</strong> access`) succeeds.
  const cross = findTextMatches(root as unknown as HTMLElement, "full disk access", false);
  assert.equal(cross.matches.length, 1);
  assert.equal(cross.matches[0]?.segments.length, 3);

  // Adjacent blocks never merge across block boundaries.
  assert.equal(findTextMatches(root as unknown as HTMLElement, "blockOneblockTwo", false).matches.length, 0);

  // KaTeX counts visible `.katex-html` ONCE and excludes clipped `.katex-mathml` + `<annotation>`.
  const katex = findTextMatches(root as unknown as HTMLElement, "x+1", false);
  assert.equal(katex.matches.length, 1);

  assert.equal(findTextMatches(root as unknown as HTMLElement, "gold", false).matches.length, 2);
  assert.equal(findTextMatches(root as unknown as HTMLElement, "Gold", true).matches.length, 1);

  const limited = findTextMatches(root as unknown as HTMLElement, "黄金", false, 2);
  assert.equal(limited.matches.length, 2);
  assert.equal(limited.truncated, true);
});

test("findStringMatches preserves exact UTF-16 offsets across expanding Unicode letters, Greek sigma, and astral emoji", () => {
  const dotted = "İabcde";
  const hitA = findStringMatches(dotted, "a", false).matches;
  assert.equal(hitA.length, 1);
  assert.equal(dotted.slice(hitA[0]!.start, hitA[0]!.end), "a");

  const hitB = findStringMatches(dotted, "b", false).matches;
  assert.equal(dotted.slice(hitB[0]!.start, hitB[0]!.end), "b");

  const trailingDotted = "xxabcİ";
  const hitC = findStringMatches(trailingDotted, "c", false).matches;
  assert.equal(trailingDotted.slice(hitC[0]!.start, hitC[0]!.end), "c");

  // Greek final/medial sigma case-insensitive parity (`ΟΣ` matches inside `ΟΣΑ`).
  const greek = "ΟΣΑ";
  const hitSigma = findStringMatches(greek, "ΟΣ", false).matches;
  assert.equal(hitSigma.length, 1);
  assert.equal(greek.slice(hitSigma[0]!.start, hitSigma[0]!.end), "ΟΣ");

  // Astral surrogate pair (2 UTF-16 code units) keeps exact character offsets after it.
  const astral = "🚀alpha";
  const hitAlpha = findStringMatches(astral, "alpha", false).matches;
  assert.equal(hitAlpha.length, 1);
  assert.equal(astral.slice(hitAlpha[0]!.start, hitAlpha[0]!.end), "alpha");
});

test("FindHighlighter fallback supports incremental typing when cleared before re-searching, cross-node wraps, and clean restore", () => {
  const doc = new MockDocument();
  const para = el(doc, "p", {}, "alpha ", el(doc, "strong", {}, "beta"), " alpha gamma");
  const root = el(doc, "div", {}, para);
  const highlighter = new FindHighlighter();

  // Simulate progressive typing (`a` -> `al` -> `alp` -> `alpha`) with clear-before-search.
  for (const [query, expected] of [
    ["a", 7],
    ["al", 2],
    ["alp", 2],
    ["alpha", 2],
    ["alpha beta", 1],
  ] as const) {
    highlighter.clear();
    const res = findTextMatches(root as unknown as HTMLElement, query, false);
    assert.equal(res.matches.length, expected, `query="${query}"`);
    highlighter.apply(res.matches, 0);
  }

  // Active stepping works across multi-segment cross-node matches.
  assert.equal(root.queryMarks().length, 2); // "alpha " + "beta"
  assert.equal(root.queryMarks().every((m) => m.classList.contains("is-active")), true);

  highlighter.clear();
  assert.equal(root.queryMarks().length, 0);
  assert.equal(para.textContent, "alpha beta alpha gamma");
});

test("FindHighlighter uses CSS Custom Highlight API when supported without mutating DOM", () => {
  const doc = new MockDocument();
  const para = el(doc, "p", {}, "hello ", el(doc, "em", {}, "world"), " hello");
  const root = el(doc, "div", {}, para);
  const result = findTextMatches(root as unknown as HTMLElement, "hello world", false);
  assert.equal(result.matches.length, 1);

  const store = new Map<string, unknown>();
  class FakeHighlight {
    ranges: unknown[];
    constructor(...ranges: unknown[]) {
      this.ranges = ranges;
    }
  }
  const origCSS = (globalThis as { CSS?: unknown }).CSS;
  const origHighlight = (globalThis as { Highlight?: unknown }).Highlight;
  const origRange = (globalThis as { Range?: unknown }).Range;
  try {
    (globalThis as { CSS?: unknown }).CSS = { highlights: store };
    (globalThis as { Highlight?: unknown }).Highlight = FakeHighlight;
    (globalThis as { Range?: unknown }).Range = function FakeRange() {};

    const highlighter = new FindHighlighter();
    highlighter.apply(result.matches, 0);
    assert.equal(para.childNodes.length, 3);
    assert.equal(root.queryMarks().length, 0);
    assert.equal((store.get("markitai-find") as FakeHighlight).ranges.length, 1);
    assert.equal((store.get("markitai-find-active") as FakeHighlight).ranges.length, 1);

    highlighter.clear();
    assert.equal(store.size, 0);
  } finally {
    (globalThis as { CSS?: unknown }).CSS = origCSS;
    (globalThis as { Highlight?: unknown }).Highlight = origHighlight;
    (globalThis as { Range?: unknown }).Range = origRange;
  }
});

test("LayerStack keeps enclosing modal as top modal for Tab trapping while non-modal FindBar owns Escape", () => {
  resetLayersForTest();
  const popModal = pushLayer({ id: "peek-modal", kind: "modal", modal: true, getHost: () => null });
  const popFind = pushLayer({ id: "find-bar", kind: "popover", modal: false, getHost: () => null });
  assert.equal(isTopLayer("find-bar"), true);
  assert.equal(isTopLayer("peek-modal"), false);
  assert.equal(isTopModal("peek-modal"), true);
  const popSheet = pushLayer({ id: "toc-sheet", kind: "sheet", modal: true, getHost: () => null });
  assert.equal(isTopLayer("toc-sheet"), true);
  assert.equal(isTopModal("toc-sheet"), true);
  assert.equal(isTopModal("peek-modal"), false);
  popSheet();
  assert.equal(isTopLayer("find-bar"), true);
  assert.equal(isTopModal("peek-modal"), true);
  popFind();
  popModal();
});

test("declarative fallback mode leaves Preact-owned Source text nodes untouched across version switches", () => {
  const doc = new MockDocument();
  const block = el(doc, "span", { class: "source-block" }, "LLM first");
  const pre = el(doc, "pre", { class: "source" }, block);
  const originalTextNode = block.childNodes[0] as MockText;

  // Declarative fallback (`allowDomFallback: false`) never mutates or detaches Preact's Text node.
  const highlighter = new FindHighlighter();
  const res = findTextMatches(pre as unknown as HTMLElement, "LLM", false);
  assert.equal(res.matches.length, 1);
  highlighter.apply(res.matches, 0, { allowDomFallback: false, declarativeRoot: pre as unknown as HTMLElement });
  assert.equal(originalTextNode.isConnected, true);
  assert.equal(pre.queryMarks().length, 0);

  highlighter.clear();
  assert.equal(originalTextNode.isConnected, true);
  // Simulating Preact updating the keyed Text node when switching LLM -> Base updates visible text cleanly.
  originalTextNode.nodeValue = "Base second";
  assert.equal(block.textContent, "Base second");
});
