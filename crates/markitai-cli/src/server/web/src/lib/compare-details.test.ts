// Folded `<details>` in Compare: which sections hide a block, which are menus, what the reader
// set by hand, and a layout cell's bare text (a small stand-in for the DOM: tags, attributes, tree).
import assert from "node:assert/strict";
import test from "node:test";
import { Folds, foldedIn, isPopup, sectionsAround, sectionsToShow, summaryOf } from "./compare-details.ts";
import { pageBlocks, pairBlocks, type Target } from "./compare.ts";

type Child = Node_ | string;

class Node_ {
  readonly nodeType = 1;
  readonly tagName: string;
  parentElement: Node_ | null = null;
  readonly childNodes: (Node_ | { nodeType: 3; nodeValue: string; textContent: string })[];
  readonly attributes: Record<string, string>;
  constructor(tag: string, attributes: Record<string, string>, children: Child[]) {
    this.tagName = tag.toUpperCase();
    this.attributes = attributes;
    this.childNodes = children.map((child) => (typeof child === "string" ? { nodeType: 3 as const, nodeValue: child, textContent: child } : child));
    for (const child of this.children) child.parentElement = this;
  }
  get children(): Node_[] {
    return this.childNodes.filter((node): node is Node_ => node.nodeType === 1);
  }
  get textContent(): string {
    return this.childNodes.map((node) => node.textContent).join("");
  }
  get open(): boolean {
    return "open" in this.attributes;
  }
  set open(value: boolean) {
    if (value === this.open) return;
    if (value) this.attributes.open = "";
    else delete this.attributes.open;
    records.push({ target: this });
  }
  getAttribute(name: string) {
    return this.attributes[name] ?? null;
  }
  hasAttribute(name: string) {
    return name in this.attributes;
  }
  setAttribute(name: string, value: string) {
    this.attributes[name] = value;
  }
  removeAttribute(name: string) {
    delete this.attributes[name];
  }
  /** Lists of tags and bare attributes: all that the code under test asks for. */
  matches(selector: string): boolean {
    return selector.split(",").some((part) => {
      const one = part.trim();
      return one.startsWith("[") ? one.slice(1, -1) in this.attributes : one.toUpperCase() === this.tagName;
    });
  }
  closest(selector: string): Node_ | null {
    return this.matches(selector) ? this : (this.parentElement?.closest(selector) ?? null);
  }
  querySelectorAll(selector: string): Node_[] {
    return this.children.flatMap((child) => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
  querySelector(selector: string): Node_ | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
  compareDocumentPosition(other: Node_): number {
    let top: Node_ = this;
    while (top.parentElement) top = top.parentElement;
    const order = [top, ...top.querySelectorAll(ANY)];
    return order.indexOf(other) > order.indexOf(this) ? 4 : 2;
  }
}

const ANY = "body, table, td, h2, h3, p, a, details, summary, div, ul";
const el = (tag: string, ...children: Child[]) => new Node_(tag, {}, children);
const at = (tag: string, attributes: Record<string, string>, ...children: Child[]) => new Node_(tag, { ...attributes }, children);
const dom = (node: Node_) => node as unknown as Element;
const view = { getComputedStyle: (node: Element) => ({ position: (node as unknown as Node_).attributes["data-position"] ?? "static" }) as CSSStyleDeclaration };

let records: { target: Node_ }[] = [];
class Observer {
  observe() {}
  disconnect() {}
  takeRecords() {
    return records.splice(0);
  }
}

test("a fold hides its body, not its first summary or what the summary holds", () => {
  const title = el("h3", "Title");
  const body = el("p", "Body");
  const second = el("summary", "Second");
  const inner = el("details", el("summary", "Inner"), body);
  const outer = el("details", el("summary", title), second, inner);
  assert.equal(foldedIn(dom(title)), null);
  assert.equal(foldedIn(dom(second)), outer, "only the first summary shows");
  assert.equal(foldedIn(dom(body)), outer, "the outermost fold is the line on screen");
  assert.deepEqual(sectionsAround(dom(body)), [inner, outer]);
  outer.open = true;
  assert.equal(foldedIn(dom(body)), inner);
  assert.equal(foldedIn(dom(summaryOf(dom(inner)) as unknown as Node_)), null);
  inner.open = true;
  assert.equal(foldedIn(dom(body)), null);
});

test("menus and dialogs built on <details> are told from sections, with all they hold", () => {
  const section = el("details", el("summary", "Log"), el("p", "text"));
  assert.equal(isPopup(dom(section), view), false);
  const menus = [
    el("details", el("summary", "Menu"), at("div", { "data-position": "absolute" }, el("p", "text"))),
    el("details", el("summary", "Menu"), at("div", { role: "menu" }, el("p", "text"))),
    el("details", at("summary", { "aria-haspopup": "menu" }), el("div", el("p", "text"))),
    el("details", el("summary", "Menu"), el("details-menu", el("p", "text"))),
  ];
  for (const menu of menus) assert.equal(isPopup(dom(menu), view), true);
  const inMenu = el("p", "text");
  const nested = el("details", el("summary", "More"), inMenu);
  el("details", el("summary", "Menu"), at("div", { role: "menu" }, nested));
  assert.deepEqual(sectionsToShow([dom(inMenu), dom(section.children[1]!)], view), [section]);
});

test("unfolding keeps what the reader folded, opens same-named sections together and puts all back", () => {
  const original = globalThis.MutationObserver;
  globalThis.MutationObserver = Observer as unknown as typeof MutationObserver;
  try {
    records = [];
    const texts = [el("p", "a"), el("p", "b"), el("p", "c"), el("p", "d")];
    const inner = at("details", { name: "g" }, el("summary"), texts[0]!);
    const outer = at("details", { name: "g" }, el("summary"), inner);
    const other = at("details", { name: "g" }, el("summary"), texts[1]!);
    const plain = el("details", el("summary"), texts[2]!);
    const late = el("details", el("summary"), at("div", {}, texts[3]!));
    const already = at("details", { open: "" }, el("summary"), el("p", "e"));
    const root = el("body", outer, other, plain, late, already);
    const all = [...texts, already.children[1]!].map(dom);
    // A menu that is positioned only while it is open.
    const lateView = { getComputedStyle: (node: Element) => ({ position: late.open && (node as unknown as Node_) === late.children[1] ? "absolute" : "static" }) as CSSStyleDeclaration };
    const folds = new Folds(root as unknown as Node, lateView);

    folds.unfold(all);
    assert.deepEqual([outer, inner, other, plain, late].map((node) => node.open), [true, true, true, true, false]);
    assert.equal(folds.count, 4);

    plain.open = false; // by hand
    folds.unfold(all);
    assert.equal(plain.open, false, "the reader's fold stays when the Markdown is paired again");
    folds.reveal(dom(texts[2]!));
    assert.equal(plain.open, true, "a click on its Markdown opens it");

    folds.set(false, all);
    assert.deepEqual([outer, inner, other, plain].map((node) => node.open), [false, false, false, false]);
    assert.equal(already.open, true, "what the page had open stays open");
    assert.deepEqual([outer, inner, other].map((node) => node.getAttribute("name")), ["g", "g", "g"]);
    assert.equal(folds.count, 0);
    folds.set(true, all);
    assert.equal(folds.count, 4);
  } finally {
    globalThis.MutationObserver = original;
  }
});

test("a layout cell's bare text is a block, so a repeated line pairs with its own copy", () => {
  // GitHub's comments: a one-cell table each. The first ends in a bare "Commit: 457a385" after its
  // </details>; the third says the same in a paragraph.
  const commit = (id: string) => el("a", id);
  const bare = commit("457a385");
  const first = el("table", el("td", el("h2", "Stats"), el("details", el("summary", "Bundles"), el("p", "323 bytes")), "Commit: ", bare));
  const second = el("table", el("td", el("h2", "Failing test suites"), el("p", "Commit: ", commit("29d0165")), el("p", "should detect the changes to pages")));
  const third = el("table", el("td", el("h2", "Failing test suites"), el("p", "Commit: ", commit("457a385")), el("p", "should render the document")));
  const blocks = pageBlocks(dom(el("body", first, second, third)) as unknown as ParentNode);
  const run = blocks.findIndex(({ element }) => element === dom(bare));
  assert.equal(blocks[run]?.block.text, "Commit: 457a385");
  assert.equal(blocks[run - 1]?.block.text, "323 bytes", "it stands in document order");

  const target = (id: string, kind: Target["kind"], text: string): Target => ({ id, kind, text: [text] });
  const pairs = pairBlocks(
    [
      target("stats", "heading", "Stats"),
      target("commit1", "block", "Commit: 457a385"),
      target("suites2", "heading", "Failing test suites"),
      target("commit2", "block", "Commit: 29d0165"),
      target("test2", "block", "should detect the changes to pages"),
      target("suites3", "heading", "Failing test suites"),
      target("commit3", "block", "Commit: 457a385"),
    ],
    blocks.map(({ block }) => block),
  );
  assert.equal(pairs.get("commit1"), run);
  const order = [...pairs.values()];
  assert.equal(order.length, 7);
  assert.deepEqual(order, [...order].sort((a, b) => a - b));
});
