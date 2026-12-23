import assert from "node:assert/strict";
import test from "node:test";
import { FindHighlighter, findTextMatches } from "./find.ts";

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
        if (child instanceof MockText && whatToShow === 4) list.push(child);
        else if (child instanceof MockElement) walk(child);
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

test("findTextMatches locates case-insensitive, case-sensitive, CJK, and skips hidden/chrome regions", () => {
  const doc = new MockDocument();
  const root = el(
    doc,
    "div",
    { id: "root" },
    el(doc, "div", { class: "print-head" }, "Markitai 黄金"),
    el(doc, "p", {}, "黄金价格预测：2026年黄金走势与 Gold / gold 分析。"),
    el(doc, "p", { "aria-hidden": "true" }, "隐藏黄金文本"),
    el(doc, "p", { hidden: "" }, "不可见黄金"),
    el(doc, "script", {}, 'const x = "黄金";'),
    el(doc, "details", {}, el(doc, "summary", {}, "展开黄金摘要"), el(doc, "p", {}, "折叠内部的黄金细节")),
    el(doc, "details", { open: "" }, el(doc, "summary", {}, "已展开"), el(doc, "p", {}, "可见的黄金细节")),
    el(doc, "span", { class: "sr-only" }, "屏幕阅读器黄金"),
  );

  const zh = findTextMatches(root as unknown as HTMLElement, "黄金", false);
  assert.equal(zh.truncated, false);
  // 2 hits in main <p> + 1 in collapsed <summary> + 1 in open <details><p> = 4
  assert.equal(zh.matches.length, 4);

  const ci = findTextMatches(root as unknown as HTMLElement, "gold", false);
  assert.equal(ci.matches.length, 2);

  const cs = findTextMatches(root as unknown as HTMLElement, "Gold", true);
  assert.equal(cs.matches.length, 1);

  const limited = findTextMatches(root as unknown as HTMLElement, "黄金", false, 2);
  assert.equal(limited.matches.length, 2);
  assert.equal(limited.truncated, true);
});

test("FindHighlighter fallback wraps matches, steps active index, and restores clean DOM on clear", () => {
  const doc = new MockDocument();
  const span = el(doc, "span", {}, "alpha beta alpha gamma");
  const root = el(doc, "pre", { class: "source" }, span);
  const result = findTextMatches(root as unknown as HTMLElement, "alpha", false);
  assert.equal(result.matches.length, 2);

  const highlighter = new FindHighlighter();
  highlighter.apply(result.matches, 0);
  const marks = root.queryMarks();
  assert.equal(marks.length, 2);
  assert.equal(marks[0]?.classList.contains("is-active"), true);
  assert.equal(marks[1]?.classList.contains("is-active"), false);
  assert.equal(span.textContent, "alpha beta alpha gamma");

  highlighter.setActive(1);
  assert.equal(marks[0]?.classList.contains("is-active"), false);
  assert.equal(marks[1]?.classList.contains("is-active"), true);

  highlighter.clear();
  assert.equal(root.queryMarks().length, 0);
  assert.equal(span.childNodes.length, 1);
  assert.equal(span.textContent, "alpha beta alpha gamma");
});

test("FindHighlighter uses CSS Custom Highlight API when supported without mutating DOM", () => {
  const doc = new MockDocument();
  const para = el(doc, "p", {}, "hello world hello");
  const root = el(doc, "div", {}, para);
  const result = findTextMatches(root as unknown as HTMLElement, "hello", false);
  assert.equal(result.matches.length, 2);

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
    assert.equal(para.childNodes.length, 1);
    assert.equal(root.queryMarks().length, 0);
    assert.equal((store.get("markitai-find") as FakeHighlight).ranges.length, 2);
    assert.equal((store.get("markitai-find-active") as FakeHighlight).ranges.length, 1);

    highlighter.setActive(1);
    assert.equal((store.get("markitai-find-active") as FakeHighlight).ranges.length, 1);

    highlighter.clear();
    assert.equal(store.size, 0);
  } finally {
    (globalThis as { CSS?: unknown }).CSS = origCSS;
    (globalThis as { Highlight?: unknown }).Highlight = origHighlight;
    (globalThis as { Range?: unknown }).Range = origRange;
  }
});
