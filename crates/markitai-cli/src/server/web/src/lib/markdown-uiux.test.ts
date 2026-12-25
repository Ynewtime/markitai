// UI/UX compatibility unit tests: GFM task lists, spanned HTML tables,
// callouts, table counting, and frontmatter `modified` localization.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Marked } from "../../../../../../../vendor/web/marked.js";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { configureMarked, countTableRows, planTokens, rewrite, type RenderContext, type Token } from "./markdown.ts";
import { markNumericColumns } from "./tables.ts";

interface MiniNode {
  nodeType: number;
  tagName?: string;
  nodeValue?: string | null;
  parentNode: MiniNode | null;
  childNodes: MiniNode[];
  attrs: Map<string, string>;
  classes: Set<string>;
  className: string;
  tabIndex: number;
  classList: {
    add: (...names: string[]) => void;
    contains: (name: string) => boolean;
  };
  readonly firstChild: MiniNode | null;
  readonly firstElementChild: MiniNode | null;
  textContent: string;
  getAttribute(name: string): string | null;
  setAttribute(name: string, value: string): void;
  removeAttribute(name: string): void;
  hasAttribute(name: string): boolean;
  append(...nodes: (MiniNode | string)[]): void;
  remove(): void;
  replaceWith(node: MiniNode): void;
  closest(selector: string): MiniNode | null;
  querySelector(selector: string): MiniNode | null;
  querySelectorAll(selector: string): MiniNode[];
}

function makeText(value: string): MiniNode {
  const node: MiniNode = {
    nodeType: 3,
    nodeValue: value,
    parentNode: null,
    childNodes: [],
    attrs: new Map(),
    classes: new Set(),
    className: "",
    tabIndex: -1,
    classList: { add: () => undefined, contains: () => false },
    get firstChild() {
      return null;
    },
    get firstElementChild() {
      return null;
    },
    get textContent() {
      return node.nodeValue ?? "";
    },
    set textContent(v: string) {
      node.nodeValue = v;
    },
    getAttribute: () => null,
    setAttribute: () => undefined,
    removeAttribute: () => undefined,
    hasAttribute: () => false,
    append: () => undefined,
    remove() {
      if (!node.parentNode) return;
      const idx = node.parentNode.childNodes.indexOf(node);
      if (idx >= 0) node.parentNode.childNodes.splice(idx, 1);
      node.parentNode = null;
    },
    replaceWith(replacement: MiniNode) {
      if (!node.parentNode) return;
      const parent = node.parentNode;
      const idx = parent.childNodes.indexOf(node);
      if (idx < 0) return;
      replacement.remove();
      replacement.parentNode = parent;
      parent.childNodes.splice(idx, 1, replacement);
      node.parentNode = null;
    },
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  return node;
}

function matchesSimple(el: MiniNode, selector: string): boolean {
  if (el.nodeType !== 1) return false;
  for (const part of selector.split(",").map((s) => s.trim())) {
    if (part.includes(".")) {
      const [tag, cls] = part.split(".");
      if ((!tag || el.tagName === tag.toUpperCase()) && cls && el.classes.has(cls)) return true;
    } else if (part.includes("[")) {
      const [tag, attrPart] = part.split("[");
      const attr = attrPart?.replace(/\]$/, "") ?? "";
      if ((!tag || el.tagName === tag.toUpperCase()) && el.attrs.has(attr)) return true;
    } else if (el.tagName === part.toUpperCase()) {
      return true;
    }
  }
  return false;
}

function makeEl(tag: string, attrs: Record<string, string> = {}, children: (MiniNode | string)[] = []): MiniNode {
  const attrMap = new Map(Object.entries(attrs));
  const classes = new Set((attrs.class ?? "").split(/\s+/).filter(Boolean));
  const node: MiniNode = {
    nodeType: tag === "#fragment" ? 11 : 1,
    tagName: tag === "#fragment" ? undefined : tag.toUpperCase(),
    parentNode: null,
    childNodes: [],
    attrs: attrMap,
    classes,
    get className() {
      return [...classes].join(" ");
    },
    set className(value: string) {
      classes.clear();
      for (const name of value.split(/\s+/).filter(Boolean)) classes.add(name);
      attrMap.set("class", value);
    },
    tabIndex: -1,
    classList: {
      add(...names: string[]) {
        for (const name of names) classes.add(name);
        attrMap.set("class", [...classes].join(" "));
      },
      contains: (name: string) => classes.has(name),
    },
    get firstChild() {
      return node.childNodes[0] ?? null;
    },
    get firstElementChild() {
      return node.childNodes.find((c) => c.nodeType === 1) ?? null;
    },
    get textContent() {
      return node.childNodes.map((c) => c.textContent).join("");
    },
    set textContent(v: string) {
      for (const c of node.childNodes) c.parentNode = null;
      node.childNodes = v ? [makeText(v)] : [];
      if (node.childNodes[0]) node.childNodes[0].parentNode = node;
    },
    getAttribute(name: string) {
      if (name === "class") return classes.size ? [...classes].join(" ") : attrMap.get("class") ?? null;
      return attrMap.get(name) ?? null;
    },
    setAttribute(name: string, value: string) {
      attrMap.set(name, value);
      if (name === "class") {
        classes.clear();
        for (const item of value.split(/\s+/).filter(Boolean)) classes.add(item);
      }
    },
    removeAttribute(name: string) {
      attrMap.delete(name);
      if (name === "class") classes.clear();
    },
    hasAttribute: (name: string) => attrMap.has(name),
    append(...items: (MiniNode | string)[]) {
      for (const item of items) {
        const child = typeof item === "string" ? makeText(item) : item;
        child.remove();
        child.parentNode = node;
        node.childNodes.push(child);
      }
    },
    remove() {
      if (!node.parentNode) return;
      const idx = node.parentNode.childNodes.indexOf(node);
      if (idx >= 0) node.parentNode.childNodes.splice(idx, 1);
      node.parentNode = null;
    },
    replaceWith(replacement: MiniNode) {
      if (!node.parentNode) return;
      const parent = node.parentNode;
      const idx = parent.childNodes.indexOf(node);
      if (idx < 0) return;
      replacement.remove();
      replacement.parentNode = parent;
      parent.childNodes.splice(idx, 1, replacement);
      node.parentNode = null;
    },
    closest(selector: string) {
      let cur: MiniNode | null = node;
      while (cur) {
        if (matchesSimple(cur, selector)) return cur;
        cur = cur.parentNode;
      }
      return null;
    },
    querySelector(selector: string) {
      return node.querySelectorAll(selector)[0] ?? null;
    },
    querySelectorAll(selector: string) {
      const out: MiniNode[] = [];
      const walk = (cur: MiniNode) => {
        for (const child of cur.childNodes) {
          if (matchesSimple(child, selector)) out.push(child);
          walk(child);
        }
      };
      walk(node);
      return out;
    },
  };
  node.append(...children);
  return node;
}

const fakeDoc = {
  createElement: (tag: string) => makeEl(tag),
  createElementNS: (_ns: string, tag: string) => makeEl(tag),
  createTextNode: (text: string) => makeText(text),
};

function makeFragment(children: MiniNode[]) {
  const frag = makeEl("#fragment", {}, children);
  return Object.assign(frag, { ownerDocument: fakeDoc });
}

function baseContext(overrides: Partial<RenderContext> = {}): RenderContext {
  return {
    documentPath: "doc.md",
    artifacts: [],
    imageURL: () => null,
    fileURL: (p) => p,
    placeholder: (alt) => `[${alt}]`,
    fallbackAlt: "figure",
    tableLabel: "Table",
    codeLabel: "Code",
    ...overrides,
  };
}

test("GFM task-list checkboxes render non-interactive spans without allowing <input>", () => {
  const parser = new Marked({ gfm: true });
  configureMarked(parser);
  const tight = parser.parse("* [ ] Pending review\n* [x] Signed off\n* Regular bullet\n", { async: false, gfm: true }) as string;
  assert.ok(!tight.includes("<input"), "must never emit <input> elements");
  assert.match(tight, /<li class="task-item"><span class="task-box"><\/span>Pending review<\/li>/);
  assert.match(tight, /<li class="task-item"><span class="task-box is-checked"><\/span>Signed off<\/li>/);
  assert.match(tight, /<li>Regular bullet<\/li>/);

  const loose = parser.parse("* [ ] First\n\n* [X] Second\n", { async: false, gfm: true }) as string;
  assert.ok(!loose.includes("<input"));
  assert.match(loose, /<li class="task-item"><p><span class="task-box"><\/span>First<\/p>\s*<\/li>/);
  assert.match(loose, /<li class="task-item"><p><span class="task-box is-checked"><\/span>Second<\/p>\s*<\/li>/);

  // FORBID_TAGS keeps "input" strictly forbidden.
  const source = readFileSync(new URL("./markdown.ts", import.meta.url), "utf8");
  assert.match(source, /const FORBID_TAGS = \[[\s\S]*?"input"/);

  // rewrite adds role="img", localized aria-label, and ensures parent li has .task-item.
  const unchecked = makeEl("span", { class: "task-box" });
  const checked = makeEl("span", { class: "task-box is-checked" });
  const li1 = makeEl("li", {}, [unchecked, "Pending"]);
  const li2 = makeEl("li", {}, [checked, "Done"]);
  const frag = makeFragment([makeEl("ul", {}, [li1, li2])]);
  rewrite(frag as never, baseContext({ taskCheckedLabel: zh.taskChecked, taskUncheckedLabel: zh.taskUnchecked }));
  assert.equal(unchecked.getAttribute("role"), "img");
  assert.equal(unchecked.getAttribute("aria-label"), zh.taskUnchecked);
  assert.equal(checked.getAttribute("role"), "img");
  assert.equal(checked.getAttribute("aria-label"), zh.taskChecked);
  assert.equal(li1.classList.contains("task-item"), true);
  assert.equal(li2.classList.contains("task-item"), true);
});

test("markNumericColumns tracks visual grid columns across rowspan and colspan", () => {
  const cell = (tag: "th" | "td", text: string, opts: { colspan?: number; rowspan?: number } = {}) => {
    const classes = new Set<string>();
    const attrs = new Map<string, string>();
    if (opts.colspan) attrs.set("colspan", String(opts.colspan));
    if (opts.rowspan) attrs.set("rowspan", String(opts.rowspan));
    return {
      tagName: tag.toUpperCase(),
      textContent: text,
      colSpan: opts.colspan ?? 1,
      rowSpan: opts.rowspan ?? 1,
      getAttribute: (name: string) => attrs.get(name) ?? null,
      classList: {
        add: (name: string) => void classes.add(name),
        contains: (name: string) => classes.has(name),
      },
    };
  };

  // Case 1: 02-construct-matrix spanned table (rowspan=2 on Region/APAC, colspan=2 on Revenue/Total).
  const region = cell("th", "Region", { rowspan: 2 });
  const revenue = cell("th", "Revenue ($M)", { colspan: 2 });
  const q1 = cell("th", "Q1");
  const q2 = cell("th", "Q2");
  const apac = cell("td", "APAC", { rowspan: 2 });
  const c120 = cell("td", "120");
  const c145 = cell("td", "145");
  const c130 = cell("td", "130");
  const c160 = cell("td", "160");
  const total = cell("td", "Total", { colspan: 2 });
  const c555 = cell("td", "555");
  const spanned = {
    tHead: { rows: [{ cells: [region, revenue] }, { cells: [q1, q2] }] },
    tBodies: [{ rows: [{ cells: [apac, c120, c145] }, { cells: [c130, c160] }, { cells: [total, c555] }] }],
    tFoot: null,
  };
  markNumericColumns(spanned as never);
  assert.equal(region.classList.contains("num"), false);
  assert.equal(revenue.classList.contains("num"), true, "all spanned cols (Q1, Q2) are numeric");
  assert.equal(q1.classList.contains("num"), true);
  assert.equal(q2.classList.contains("num"), true);
  assert.equal(apac.classList.contains("num"), false);
  assert.equal(c120.classList.contains("num"), true);
  assert.equal(c145.classList.contains("num"), true);
  assert.equal(c130.classList.contains("num"), true, "rowspan-shifted cell aligns with col 1");
  assert.equal(c160.classList.contains("num"), true, "rowspan-shifted cell aligns with col 2");
  assert.equal(total.classList.contains("num"), false, "colspan across text + numeric cols stays left");
  assert.equal(c555.classList.contains("num"), true, "colspan-shifted cell aligns with col 2");

  // Case 2: Group header spanning a text column + numeric column must NOT get .num.
  const mixedHead = cell("th", "Mixed Group", { colspan: 2 });
  const hName = cell("th", "Name");
  const hVal = cell("th", "Val");
  const dName = cell("td", "Alpha");
  const dVal = cell("td", "42");
  markNumericColumns({
    tHead: { rows: [{ cells: [mixedHead] }, { cells: [hName, hVal] }] },
    tBodies: [{ rows: [{ cells: [dName, dVal] }] }],
    tFoot: null,
  } as never);
  assert.equal(mixedHead.classList.contains("num"), false);
  assert.equal(hName.classList.contains("num"), false);
  assert.equal(hVal.classList.contains("num"), true);

  // Case 3: Headerless TeX spanned table (07-tex-spanned.tex) keeps consistent alignment across cols 1 and 2.
  const model = cell("td", "Model", { rowspan: 2 });
  const score = cell("td", "Score", { colspan: 2 });
  const hEn = cell("td", "EN");
  const hZh = cell("td", "ZH");
  const rowA = [cell("td", "A"), cell("td", "91.2"), cell("td", "89.5")];
  const rowB = [cell("td", "B"), cell("td", "93.4"), cell("td", "92.1")];
  markNumericColumns({
    tHead: null,
    tBodies: [{ rows: [{ cells: [model, score] }, { cells: [hEn, hZh] }, { cells: rowA }, { cells: rowB }] }],
    tFoot: null,
  } as never);
  assert.equal(rowA[1]!.classList.contains("num"), rowA[2]!.classList.contains("num"), "col 1 and col 2 align consistently");
  assert.equal(rowB[1]!.classList.contains("num"), rowB[2]!.classList.contains("num"));
});

test("countTableRows and planTokens count both pipe tables and HTML <table> blocks outside code", () => {
  const md = [
    "| A | B |",
    "| - | - |",
    "| 1 | 2 |",
    "",
    "<table><thead><tr><th>X</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>",
    "",
    "Inline `<table>` code is ignored.",
    "",
    "```html",
    "<table><tr><td>inside fence</td></tr></table>",
    "```",
    "",
    "~~~",
    "| x |",
    "|---|",
    "~~~",
  ].join("\n");
  assert.equal(countTableRows(md), 2);
  const parser = new Marked({ gfm: true });
  const tokens = parser.lexer(md, { gfm: true }) as unknown as Token[] & { links?: unknown };
  assert.equal(planTokens(tokens).tables, 2);
});

test("callout blockquotes transform all 10 types with custom titles, multiline bodies, nesting, and localization", () => {
  const single = makeEl("blockquote", {}, [makeEl("p", {}, ["[!NOTE]\nStandard GFM body."])]);
  const custom = makeEl("blockquote", {}, [
    makeEl("p", {}, ["[!tip] Use ", makeEl("code", {}, ["markitai"]), "\nWith fast builds."]),
  ]);
  const multi = makeEl("blockquote", {}, [
    makeEl("p", {}, ["[!WARNING] Custom Warning"]),
    makeEl("p", {}, ["First paragraph."]),
    makeEl("p", {}, ["Second paragraph."]),
  ]);
  const nested = makeEl("blockquote", {}, [
    makeEl("p", {}, ["[!details]- Outer Summary"]),
    makeEl("blockquote", {}, [
      makeEl("p", {}, ["[!danger] Inner Danger"]),
      makeEl("p", {}, ["Watch out."]),
    ]),
  ]);
  const plain = makeEl("blockquote", {}, [makeEl("p", {}, ["Plain quote mentioning [!NOTE] mid-line."])]);
  const unknown = makeEl("blockquote", {}, [makeEl("p", {}, ["[!CUSTOM] Unknown stays blockquote."])]);
  const codeStart = makeEl("blockquote", {}, [makeEl("p", {}, [makeEl("code", {}, ["[!NOTE]"]), " in code"])]);

  const frag = makeFragment([single, custom, multi, nested, plain, unknown, codeStart]);
  rewrite(frag as never, baseContext({ calloutTitle: zh.calloutTitle }));

  const callouts = frag.querySelectorAll("div.callout");
  assert.equal(callouts.length, 5);
  assert.equal(callouts[0]!.getAttribute("data-callout"), "note");
  assert.equal(callouts[0]!.querySelector("span.callout-title-text")?.textContent, zh.calloutTitle("note"));
  assert.equal(callouts[0]!.querySelector("div.callout-body")?.textContent, "Standard GFM body.");

  assert.equal(callouts[1]!.getAttribute("data-callout"), "tip");
  assert.equal(callouts[1]!.querySelector("span.callout-title-text")?.textContent, "Use markitai");
  assert.equal(callouts[1]!.querySelector("div.callout-body")?.textContent, "With fast builds.");

  assert.equal(callouts[2]!.getAttribute("data-callout"), "warning");
  assert.equal(callouts[2]!.querySelector("span.callout-title-text")?.textContent, "Custom Warning");
  assert.equal(callouts[2]!.querySelectorAll("p").length, 2);

  assert.equal(callouts[3]!.getAttribute("data-callout"), "details");
  assert.equal(callouts[3]!.querySelector("span.callout-title-text")?.textContent, "Outer Summary");
  const inner = callouts[3]!.querySelector("div.callout-danger");
  assert.ok(inner, "nested callout transformed inside outer callout");
  assert.equal(inner?.querySelector("span.callout-title-text")?.textContent, "Inner Danger");

  // Non-callout blockquotes remain plain blockquotes.
  assert.equal(frag.querySelectorAll("blockquote").length, 3);

  // All 10 supported callout kinds have localized defaults in en, zh, ja without em/en dashes.
  const kinds = ["note", "tip", "important", "warning", "caution", "danger", "info", "details", "deprecated", "experimental"];
  for (const kind of kinds) {
    for (const dict of [en, zh, ja]) {
      const label = dict.calloutTitle(kind);
      assert.ok(label.length > 0 && label !== kind, `${kind} localized`);
      assert.ok(!/[–—]/.test(label), `${kind} no dash separator`);
    }
  }
});

test("frontmatter modified key is localized in en, zh, and ja", () => {
  assert.equal(en.frontKey("modified"), "Modified");
  assert.equal(zh.frontKey("modified"), "修改时间");
  assert.equal(ja.frontKey("modified"), "更新日");
});
