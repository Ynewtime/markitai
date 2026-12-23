// Compare table & cell linking tests: headerless horizontal-rule tables (such as arXiv Table S4),
// multi-page tables spanning consecutive pages (such as arXiv Table S5), merged adjacent columns,
// and bidirectional scroll / outline sync invariants.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { imagePages, locate, pageBlocks, pairBlocks, pairElements, targetsOf, textWithoutFootnotes, type PageLines, type Target } from "./compare.ts";
import { splitPreWrapParagraphs } from "../components/compare-view.tsx";

test("headerless horizontal-rule tables match every wrapped cell without cross-column bleed", () => {
  // Layout modelled on arXiv 1705.08807 page 13 Table S4:
  // - option labels sit vertically above col 0 question lines
  // - row 1 tests adjacent short numeric tokens "(41-60%)" vs "(21-40%)" on the same baseline
  // - row 2 tests two adjacent columns merged onto one PDF line ("Much less valuable Less valuable")
  const pages: PageLines[] = [
    {
      page: 13,
      lines: [
        { text: "S4: Survey responses on AI progress, intelligence explosions, and AI", bbox: [85, 83, 510, 95] },
        { text: "Safety", bbox: [85, 97, 121, 109] },
        { text: "Three of the questions below concern Stuart Russell's argument.", bbox: [85, 117, 480, 127] },
        // Row 0: col 5 top at y=192, col 0 starts lower at y=215
        { text: "Extremely bad", bbox: [441, 192, 483, 198] },
        { text: "On balance", bbox: [305, 199, 339, 205] },
        { text: "On balance", bbox: [398, 199, 432, 205] },
        { text: "(e.g human", bbox: [446, 199, 478, 205] },
        { text: "Extremely good", bbox: [247, 206, 292, 212] },
        { text: "good", bbox: [315, 206, 330, 212] },
        { text: "Neutral", bbox: [358, 206, 379, 212] },
        { text: "bad", bbox: [410, 206, 420, 212] },
        { text: "extinction)", bbox: [446, 206, 478, 212] },
        { text: "Chance HLMI has positive or negative", bbox: [115, 215, 235, 221] },
        { text: "long run impact on humanity", bbox: [115, 222, 207, 229] },
        { text: "20%", bbox: [264, 223, 275, 228] },
        { text: "25%", bbox: [317, 223, 328, 228] },
        { text: "20%", bbox: [363, 223, 374, 228] },
        { text: "10%", bbox: [410, 223, 421, 228] },
        { text: "5%", bbox: [458, 223, 466, 228] },
        { text: "(median answers)", bbox: [115, 230, 171, 237] },
        // Row 1: "(41-60%)" vs "(21-40%)" on same baseline with 21.9pt gap
        { text: "About even", bbox: [351, 367, 386, 373] },
        { text: "Unlikely", bbox: [403, 367, 427, 373] },
        { text: "(41-60%)", bbox: [356, 374, 381, 380] },
        { text: "(21-40%)", bbox: [403, 374, 427, 380] },
        { text: "Chance intelligence explosion", bbox: [115, 384, 209, 390] },
        { text: "21%", bbox: [363, 388, 374, 393] },
        { text: "24%", bbox: [410, 388, 421, 393] },
        { text: "argument is broadly correct", bbox: [115, 391, 204, 398] },
        // Row 2: merged adjacent line "Much less valuable Less valuable"
        { text: "Much less valuable Less valuable", bbox: [242, 489, 342, 495] },
        { text: "Value of working on this problem now,", bbox: [115, 498, 238, 505] },
        { text: "22%", bbox: [263, 502, 275, 508] },
        { text: "41%", bbox: [316, 502, 328, 508] },
        { text: "compared to other problems in the field", bbox: [115, 506, 239, 512] },
        // Post-table caption & page number footer
        { text: "Table S4: Median survey responses for AI progress and safety questions", bbox: [150, 725, 445, 734] },
        { text: "13", bbox: [293, 805, 303, 815] },
      ],
    },
  ];

  // Mock DOM table with an empty <thead> row (headerless Markdown table `|||||||`)
  const cell = (text: string) => ({ textContent: text });
  const row = (cells: string[]) => ({ cells: cells.map(cell) });
  const bodyRows = [
    row([
      "Chance HLMI has positive or negative long run impact on humanity (median answers)",
      "Extremely good 20%",
      "On balance good 25%",
      "Neutral 20%",
      "On balance bad 10%",
      "Extremely bad (e.g human extinction) 5%",
    ]),
    row(["Chance intelligence explosion argument is broadly correct", "", "", "About even (41-60%) 21%", "Unlikely (21-40%) 24%", ""]),
    row(["Value of working on this problem now, compared to other problems in the field", "Much less valuable 22%", "Less valuable 41%", "", "", ""]),
  ];
  const fakeTable = {
    tagName: "TABLE",
    tHead: { rows: [row(["", "", "", "", "", ""])] },
    tBodies: [{ rows: bodyRows }],
    rows: [row(["", "", "", "", "", ""])],
    closest: () => null,
  };
  const heading = { tagName: "H4", textContent: "S4: Survey responses on AI progress, intelligence explosions, and AI Safety", closest: () => null };
  const intro = { tagName: "P", textContent: "Three of the questions below concern Stuart Russell's argument.", closest: () => null };
  const caption = { tagName: "P", textContent: "Table S4: Median survey responses for AI progress and safety questions", closest: () => null };
  const root = { querySelectorAll: () => [heading, intro, fakeTable, caption] };

  const entries = targetsOf(root as never);
  const targets = entries.map((e) => e.target);
  const found = locate(pages, targets);

  const tbl = targets.find((t) => t.kind === "table")!;
  assert.ok(found.has(tbl.id), "headerless table itself must be located");
  assert.deepEqual(found.get(tbl.id), { page: 13, box: [115, 192, 483, 512] });

  const cells = targets.filter((t) => t.kind === "cell");
  assert.equal(cells.length, 12);
  for (const c of cells) {
    assert.ok(found.has(c.id), `cell r${c.row}c${c.col} (${c.text[0]}) must be located`);
    assert.equal(found.get(c.id)?.page, 13);
  }
  // Row 0 col 5 covers y=192..228 in x=441..483, distinct from col 2 & col 4.
  const r0c5 = cells.find((c) => c.row === 0 && c.col === 5)!;
  assert.deepEqual(found.get(r0c5.id)?.box, [441, 192, 483, 228]);
  // Row 1 col 3 ("About even (41-60%) 21%") must NOT bleed into col 4 ("Unlikely (21-40%) 24%").
  const r1c3 = cells.find((c) => c.row === 1 && c.col === 3)!;
  const r1c4 = cells.find((c) => c.row === 1 && c.col === 4)!;
  assert.ok((found.get(r1c3.id)?.box[2] ?? 999) < (found.get(r1c4.id)?.box[0] ?? 0));
  assert.deepEqual(found.get(r1c4.id)?.box, [403, 367, 427, 393]);
  // Row 2 merged line splits cleanly between col 1 and col 2 with no overlap.
  const r2c1 = cells.find((c) => c.row === 2 && c.col === 1)!;
  const r2c2 = cells.find((c) => c.row === 2 && c.col === 2)!;
  assert.ok((found.get(r2c1.id)?.box[2] ?? 999) <= (found.get(r2c2.id)?.box[0] ?? 0) + 1);
  // Caption after the table is found cleanly because cursor advanced past the table.
  const cap = targets.find((t) => t.kind === "block" && t.text[0]?.includes("Table S4:"))!;
  assert.deepEqual(found.get(cap.id), { page: 13, box: [150, 725, 445, 734] });

  // Standalone findTable (no cell targets) also finds a headerless table's first non-empty row.
  const standalone = locate(pages, [
    { id: "h", kind: "heading", text: ["S4: Survey responses on AI progress, intelligence explosions, and AI Safety"] },
    { id: "t", kind: "table", text: tbl.text, last: tbl.last },
  ]);
  assert.equal(standalone.get("t")?.page, 13);
  assert.equal(standalone.get("t")?.box[1], 192);
});

test("multi-page tables locate rows and cells across consecutive pages and exclude page-number footers", () => {
  const pages: PageLines[] = [
    {
      page: 14,
      lines: [
        { text: "S5: Description of AI Milestones", bbox: [85, 83, 278, 95] },
        { text: "Milestone Name", bbox: [98, 183, 180, 193] },
        { text: "Description", bbox: [237, 183, 295, 193] },
        { text: "n", bbox: [377, 183, 383, 193] },
        { text: "median", bbox: [455, 183, 491, 193] },
        { text: "(years)", bbox: [455, 195, 490, 205] },
        { text: "Translate (vs.", bbox: [98, 210, 159, 220] },
        { text: "amateur hu-", bbox: [170, 210, 225, 220] },
        { text: "Perform translation well.", bbox: [237, 210, 360, 220] },
        { text: "42", bbox: [377, 210, 387, 220] },
        { text: "8", bbox: [455, 210, 460, 220] },
        { text: "man)", bbox: [98, 222, 120, 232] },
        { text: "14", bbox: [293, 805, 303, 815] },
      ],
    },
    {
      page: 15,
      lines: [
        { text: "Make Novel Categories", bbox: [98, 93, 198, 103] },
        { text: "Correctly group images.", bbox: [237, 93, 350, 103] },
        { text: "29", bbox: [377, 93, 387, 103] },
        { text: "7.4", bbox: [455, 93, 470, 103] },
        { text: "15", bbox: [293, 805, 303, 815] },
      ],
    },
    {
      page: 16,
      lines: [
        { text: "Output Physical Laws of Vir-", bbox: [98, 598, 225, 608] },
        { text: "After spending time in a vir-", bbox: [237, 598, 365, 608] },
        { text: "52", bbox: [377, 598, 387, 608] },
        { text: "14.8", bbox: [455, 598, 473, 608] },
        { text: "tual World", bbox: [98, 610, 145, 620] },
        { text: "tual world, output equations.", bbox: [237, 610, 360, 620] },
        { text: "16", bbox: [293, 805, 303, 815] },
      ],
    },
    {
      page: 17,
      lines: [{ text: "Acknowledgments", bbox: [85, 83, 190, 95] }],
    },
  ];

  const targets: Target[] = [
    { id: "h5", kind: "heading", text: ["S5: Description of AI Milestones"] },
    { id: "tbl", kind: "table", text: ["Milestone Name", "Description", "n", "median (years)"], last: ["Output Physical Laws of Virtual World", "After spending time in a virtual world, output equations.", "52", "14.8"] },
    { id: "r0c0", kind: "cell", tableId: "tbl", row: 0, col: 0, text: ["Milestone Name"] },
    { id: "r0c1", kind: "cell", tableId: "tbl", row: 0, col: 1, text: ["Description"] },
    { id: "r0c2", kind: "cell", tableId: "tbl", row: 0, col: 2, text: ["n"] },
    { id: "r0c3", kind: "cell", tableId: "tbl", row: 0, col: 3, text: ["median (years)"] },
    { id: "r1c0", kind: "cell", tableId: "tbl", row: 1, col: 0, text: ["Translate (vs. amateur human)"] },
    { id: "r1c1", kind: "cell", tableId: "tbl", row: 1, col: 1, text: ["Perform translation well."] },
    { id: "r1c2", kind: "cell", tableId: "tbl", row: 1, col: 2, text: ["42"] },
    { id: "r1c3", kind: "cell", tableId: "tbl", row: 1, col: 3, text: ["8"] },
    { id: "r2c0", kind: "cell", tableId: "tbl", row: 2, col: 0, text: ["Make Novel Categories"] },
    { id: "r2c1", kind: "cell", tableId: "tbl", row: 2, col: 1, text: ["Correctly group images."] },
    { id: "r2c2", kind: "cell", tableId: "tbl", row: 2, col: 2, text: ["29"] },
    { id: "r2c3", kind: "cell", tableId: "tbl", row: 2, col: 3, text: ["7.4"] },
    { id: "r3c0", kind: "cell", tableId: "tbl", row: 3, col: 0, text: ["Output Physical Laws of Virtual World"] },
    { id: "r3c1", kind: "cell", tableId: "tbl", row: 3, col: 1, text: ["After spending time in a virtual world, output equations."] },
    { id: "r3c2", kind: "cell", tableId: "tbl", row: 3, col: 2, text: ["52"] },
    { id: "r3c3", kind: "cell", tableId: "tbl", row: 3, col: 3, text: ["14.8"] },
    { id: "ack", kind: "heading", text: ["Acknowledgments"] },
  ];

  const found = locate(pages, targets);
  // Page 14 table box must stop at y=232 and never include the footer "14" at y=805.
  assert.equal(found.get("tbl")?.page, 14);
  assert.ok((found.get("tbl")?.box[3] ?? 999) < 300);
  // Rows span pages 14, 15, and 16 cleanly.
  assert.equal(found.get("r1c0")?.page, 14);
  assert.deepEqual(found.get("r1c0")?.box, [98, 210, 225, 232]);
  assert.equal(found.get("r2c0")?.page, 15);
  assert.equal(found.get("r3c0")?.page, 16);
  assert.deepEqual(found.get("r3c0")?.box, [98, 598, 225, 620]);
  assert.equal(found.get("r3c3")?.page, 16);
  assert.equal(found.get("ack")?.page, 17);

  // HTML page block pairing ignores `cell` targets so HTML Compare continues linking whole tables.
  const htmlPairs = pairBlocks(targets, [
    { tag: "h4", text: "S5: Description of AI Milestones" },
    { tag: "table", text: "Milestone Name Description" },
  ]);
  assert.equal(htmlPairs.get("tbl"), 1);
  assert.equal(htmlPairs.has("r0c0"), false);
});

test("imagePages understands both <!-- page: N --> and <!-- Page number: N --> markers", () => {
  const md = "<!-- Page number: 2 -->\n\n![Figure](.markitai/assets/a.jpg)\n\n<!-- page: 5 -->\n\n![Chart](.markitai/assets/b.jpg)";
  assert.deepEqual([...imagePages(md)], [
    ["a.jpg", [2]],
    ["b.jpg", [5]],
  ]);
});

test("CompareView and PdfViewer separate hover highlighting from explicit activation across every view (#24)", () => {
  const compare = readFileSync(new URL("../components/compare-view.tsx", import.meta.url), "utf8");
  const pdf = readFileSync(new URL("../components/pdf-viewer.tsx", import.meta.url), "utf8");
  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  assert.match(compare, /const cell = raw\?\.closest\?\.\("td, th"\);/);
  assert.match(compare, /pickMarkdown\(event, true\)/);
  assert.match(compare, /const onOriginalActivate = \(id: string(?:, ids\?: readonly string\[\])?\) => \{[\s\S]*?setHover\(linkOf\(id, "original", true(?:, ids)?\)\);\s*\};/);
  assert.match(compare, /if \(!hover \|\| hover\.source !== "original" \|\| !hover\.focus\) return;\s*reveal\(hover\.id\);/);
  // Every original view gates scrolling on explicit `hover.focus` and propagates `onActivate` on click/tap.
  assert.match(compare, /if \(!hover \|\| hover\.source === "original" \|\| !hover\.focus\) return;/);
  assert.match(compare, /if \(hover\?\.source !== "original" && hover\?\.focus\)/);
  assert.match(compare, /hover && hover\.source !== "original" && hover\.focus \? pairs\.get\(hover\.id\)/);
  assert.match(compare, /if \(hot === undefined \|\| hover\?\.source === "original" \|\| !hover\?\.focus\) return;/);
  assert.match(compare, /onActivate=\{onOriginalActivate\}/);
  assert.match(compare, /onOutlinePick=\{onOutlinePick\}/);
  assert.match(compare, /reveal\(match\.target\.id, "top"\)/);
  assert.match(compare, /requestAnimationFrame\(\(\) =>\s*requestAnimationFrame\(/);
  assert.match(compare, /inline: "nearest"/);
  assert.match(pdf, /if \(!hover \|\| hover\.source === "original" \|\| !hover\.focus\) return;/);
  assert.match(pdf, /onClick=\{\(event\) => \{\s*event\.stopPropagation\(\);\s*if \(onActivate\) onActivate\(target\.id\);/);
  assert.match(pdf, /onOutlinePick\?\.\(\{ page, title, targetId \}\)/);
  assert.match(css, /\.omark\.is-table\s*\{\s*z-index:\s*1;/);
  assert.match(css, /\.omark\.is-cell\s*\{\s*z-index:\s*2;/);
});

test("Compare normalizes citation superscripts consistently across headings, tables, paragraphs, and preserves code (#25)", () => {
  type StubNode = {
    nodeType: number;
    nodeValue?: string;
    tagName?: string;
    id?: string;
    classList?: { contains: (cls: string) => boolean };
    childNodes?: StubNode[];
    cells?: StubNode[];
    rows?: StubNode[];
    tHead?: { rows: StubNode[] } | null;
    tBodies?: { rows: StubNode[] }[];
    getAttribute?: (name: string) => string | null;
    closest?: (selector: string) => StubNode | null;
    querySelector?: (selector: string) => StubNode | null;
    readonly textContent: string;
  };
  const txt = (value: string): StubNode => ({ nodeType: 3, nodeValue: value, textContent: value });
  const el = (
    tag: string,
    children: StubNode[] = [],
    opts: { cls?: string[]; id?: string; attrs?: Record<string, string>; closestMatch?: Set<string> } = {},
  ): StubNode => {
    const classes = new Set(opts.cls ?? []);
    const node: StubNode = {
      nodeType: 1,
      tagName: tag.toUpperCase(),
      id: opts.id ?? "",
      classList: { contains: (c: string) => classes.has(c) },
      childNodes: children,
      getAttribute: (name: string) => opts.attrs?.[name] ?? null,
      closest: (selector: string) => {
        for (const part of selector.split(",").map((s) => s.trim())) {
          if (opts.closestMatch?.has(part)) return node;
        }
        return null;
      },
      querySelector: () => null,
      get textContent() {
        return children.map((c) => c.textContent).join("");
      },
    };
    return node;
  };

  // Markdown heading with rendered footnote ref: `<h2>Intro<sup class="fn-ref"><a>1</a></sup></h2>`
  const mdHeading = el("h2", [txt("Intro"), el("sup", [el("a", [txt("1")])], { cls: ["fn-ref"] })]);
  // Markdown table cell with rendered footnote ref: `<td>Value<sup class="fn-ref"><a>2</a></sup></td>`
  const mdCell = el("td", [txt("Value"), el("sup", [el("a", [txt("2")])], { cls: ["fn-ref"] })]);
  const mdRow = { ...el("tr", [mdCell]), cells: [mdCell] };
  const mdTable = { ...el("table", [mdRow]), tHead: null, tBodies: [{ rows: [mdRow] }], rows: [mdRow] };
  // Paragraph with literal `[^1]` inside `<code>` and a footnote ref outside code
  const mdPara = el("p", [
    txt("Use "),
    el("code", [txt("[^1]")]),
    txt(" syntax"),
    el("sup", [el("a", [txt("1")])], { cls: ["fn-ref"] }),
  ]);
  // Code block `<pre><code>example [^1]</code></pre>` must preserve `[^1]` verbatim
  const mdPre = el("pre", [el("code", [txt("example [^1]")])]);
  // Inner paragraph inside `<div class="fn-def">` must be skipped as a Compare target
  const mdFnDefPara = el("p", [txt("1. Footnote body")], { closestMatch: new Set([".fn-def"]) });

  const mdTargets = targetsOf({
    querySelectorAll: () => [mdHeading, mdTable, mdPara, mdPre, mdFnDefPara],
  } as unknown as ParentNode);

  const headingTarget = mdTargets.find((t) => t.target.kind === "heading");
  const cellTarget = mdTargets.find((t) => t.target.kind === "cell");
  const blockTargets = mdTargets.filter((t) => t.target.kind === "block");
  assert.deepEqual(headingTarget?.target.text, ["Intro"]);
  assert.deepEqual(cellTarget?.target.text, ["Value"]);
  assert.deepEqual(
    blockTargets.map((b) => b.target.text[0]),
    ["Use [^1] syntax", "example [^1]"],
  );

  // Original HTML heading with Wikipedia `<sup class="reference">[1]</sup>` pairs cleanly in pageBlocks + pairBlocks.
  const origHeading = el("h2", [txt("Intro"), el("sup", [txt("[1]")], { cls: ["reference"] })]);
  const origPre = el("pre", [el("code", [txt("example [^1]")])]);
  const origBlocks = pageBlocks({
    querySelectorAll: () => [origHeading, origPre],
  } as unknown as ParentNode);
  assert.equal(origBlocks[0]?.block.text, "Intro");
  assert.equal(origBlocks[1]?.block.text, "example [^1]");
  const pairedFrame = pairBlocks(
    mdTargets.map((t) => t.target),
    origBlocks.map((b) => b.block),
  );
  assert.equal(pairedFrame.get(headingTarget!.target.id), 0);

  // Sanitized HtmlOriginal (classes/ids stripped -> `<h2>Intro<sup><span>[1]</span></sup></h2>`) also pairs cleanly in pairElements.
  const sanitizedHeading = el("h2", [txt("Intro"), el("sup", [el("span", [txt("[1]")])])]);
  assert.equal(textWithoutFootnotes(sanitizedHeading as unknown as Element), "Intro");
  const pairedHtml = pairElements(mdTargets, {
    querySelectorAll: (selector: string) => (selector.includes("h1") ? [sanitizedHeading] : []),
  } as unknown as ParentNode);
  assert.equal(pairedHtml.get(headingTarget!.target.id), sanitizedHeading as unknown as HTMLElement);
});

test("pairBlocks matches tables by header cells and cursor so extra diff/layout tables never shift downstream tables", () => {
  const targets: Target[] = [
    { id: "s1", kind: "block", text: ["Client Bundles"] },
    { id: "t1", kind: "table", text: ["File", "Size", "Delta"] },
    { id: "s2", kind: "block", text: ["Serverless Mode"] },
    { id: "t2", kind: "table", text: ["Route", "Duration", "Status"] },
  ];
  const blocks = [
    { tag: "table", text: "10 +const extra = diffTable();" }, // extra GitHub diff-table before content
    { tag: "summary", text: "Client Bundles" },
    { tag: "table", text: "File Size Delta main.js 12 kB +1 B" },
    { tag: "table", text: "22 -oldLine(); +newLine();" }, // extra diff-table between sections
    { tag: "summary", text: "Serverless Mode" },
    { tag: "table", text: "Route Duration Status /api 12ms OK" },
  ];
  const pairs = pairBlocks(targets, blocks);
  assert.equal(pairs.get("s1"), 1);
  assert.equal(pairs.get("t1"), 2);
  assert.equal(pairs.get("s2"), 4);
  assert.equal(pairs.get("t2"), 5);
});

test("split multi-paragraph pre-wrap blocks pair 1:1 per paragraph without matching the outer wrapper", () => {
  const makePara = (text: string) => ({
    tagName: "P",
    textContent: text,
    childNodes: [],
    closest: () => null,
    getAttribute: () => null,
    hasAttribute: (name: string) => name === "data-markitai-para",
  });
  const p1 = makePara("First paragraph about GPL licensing.");
  const p2 = makePara("Second paragraph about model weights.");
  const p3 = makePara("Third paragraph about court rulings.");
  const wrapper = {
    tagName: "DIV",
    textContent: `${p1.textContent}\n\n${p2.textContent}\n\n${p3.textContent}`,
    childNodes: [p1, p2, p3],
    closest: () => null,
    getAttribute: () => null,
    hasAttribute: (name: string) => name === "data-markitai-paras-split",
  };
  const blocks = pageBlocks({
    querySelectorAll: () => [wrapper, p1, p2, p3] as unknown as NodeListOf<Element>,
  } as unknown as ParentNode);
  assert.equal(blocks.length, 3);
  const targets: Target[] = [
    { id: "m1", kind: "block", text: ["First paragraph about GPL licensing."] },
    { id: "m2", kind: "block", text: ["Second paragraph about model weights."] },
    { id: "m3", kind: "block", text: ["Third paragraph about court rulings."] },
  ];
  const pairs = pairBlocks(targets, blocks.map((b) => b.block));
  assert.equal(blocks[pairs.get("m1")!]!.element, p1 as unknown as Element);
  assert.equal(blocks[pairs.get("m2")!]!.element, p2 as unknown as Element);
  assert.equal(blocks[pairs.get("m3")!]!.element, p3 as unknown as Element);
});

test("splitPreWrapParagraphs splits real pre-wrap DOM nodes while preserving svg, avoiding nested <p>, and skipping flex/code", () => {
  type MiniNode = {
    nodeType: number;
    tagName?: string;
    nodeValue?: string;
    childNodes: MiniNode[];
    dataset: Record<string, string>;
    attrs: Map<string, string>;
    style: { cssText: string };
    display: string;
    whiteSpace: string;
    appendChild(child: MiniNode): MiniNode;
    replaceChildren(...nodes: MiniNode[]): void;
    cloneNode(deep?: boolean): MiniNode;
    setAttribute(k: string, v: string): void;
    removeAttribute(k: string): void;
    hasAttribute(k: string): boolean;
    closest(sel: string): null;
    querySelector(sel: string): MiniNode | null;
    readonly textContent: string;
  };
  const makeText = (val: string): MiniNode => ({
    nodeType: 3,
    nodeValue: val,
    childNodes: [],
    dataset: {},
    attrs: new Map(),
    style: { cssText: "" },
    display: "",
    whiteSpace: "",
    appendChild(c) { return c; },
    replaceChildren() {},
    cloneNode() { return makeText(val); },
    setAttribute() {},
    removeAttribute() {},
    hasAttribute() { return false; },
    closest() { return null; },
    querySelector() { return null; },
    get textContent() { return val; },
  });
  const makeEl = (tag: string, children: MiniNode[] = [], display = "block", whiteSpace = "pre-wrap"): MiniNode => {
    const node: MiniNode = {
      nodeType: 1,
      tagName: tag,
      childNodes: [...children],
      dataset: {},
      attrs: new Map(),
      style: { cssText: "" },
      display,
      whiteSpace,
      appendChild(child) {
        if (child.nodeType === 11) node.childNodes.push(...child.childNodes);
        else node.childNodes.push(child);
        return child;
      },
      replaceChildren(...nodes) {
        node.childNodes = [];
        for (const n of nodes) node.appendChild(n);
      },
      cloneNode(deep = false) {
        return makeEl(tag, deep ? node.childNodes.map((c) => c.cloneNode(true)) : [], display, whiteSpace);
      },
      setAttribute(k, v) { node.attrs.set(k, v); },
      removeAttribute(k) { node.attrs.delete(k); },
      hasAttribute(k) { return node.attrs.has(k); },
      closest() { return null; },
      querySelector(sel: string) {
        const wanted = sel.split(",").map((s) => s.trim().toLowerCase());
        const find = (n: MiniNode): MiniNode | null => {
          for (const ch of n.childNodes) {
            if (ch.nodeType === 1) {
              if (wanted.includes((ch.tagName ?? "").toLowerCase())) return ch;
              const sub = find(ch);
              if (sub) return sub;
            }
          }
          return null;
        };
        return find(node);
      },
      get textContent() {
        return node.childNodes.map((c) => c.textContent).join("");
      },
    };
    return node;
  };
  const makeFrag = (): MiniNode => {
    const f = makeEl("#frag");
    f.nodeType = 11;
    return f;
  };

  // 1. Pre-wrap <div> with an SVG-only paragraph between text paragraphs keeps the SVG paragraph intact.
  const svgIcon = makeEl("svg", [makeEl("path")]);
  const divWithSvg = makeEl("DIV", [makeText("First para\n\n"), svgIcon, makeText("\n\nThird para")]);
  // 2. Pre-wrap <p> splits into <span data-markitai-para="1"> rather than invalid nested <p>.
  const paraContainer = makeEl("P", [makeText("Alpha\n\nBeta")]);
  // 3. Flex container and inline-<code> container are skipped completely.
  const flexContainer = makeEl("DIV", [makeText("Flex one\n\nFlex two")], "flex", "pre-wrap");
  const codeContainer = makeEl("DIV", [makeText("Before\n\n"), makeEl("CODE", [makeText("x\n\ny")])]);

  const fakeDoc = {
    defaultView: {
      getComputedStyle: (el: MiniNode) => ({
        display: el.display,
        visibility: "visible",
        whiteSpace: el.whiteSpace,
        fontSize: "15px",
        lineHeight: "20px",
      }),
    },
    body: {
      querySelectorAll: () => [divWithSvg, paraContainer, flexContainer, codeContainer],
    },
    createDocumentFragment: makeFrag,
    createTextNode: makeText,
    createElement: (tag: string) => makeEl(tag.toUpperCase()),
  };

  assert.equal(splitPreWrapParagraphs(fakeDoc as unknown as Document), true);
  assert.equal(divWithSvg.dataset.markitaiParasSplit, "1");
  assert.equal(divWithSvg.childNodes.length, 3);
  assert.equal(divWithSvg.childNodes[1]!.childNodes[0]!.tagName, "svg");
  assert.equal(paraContainer.dataset.markitaiParasSplit, "1");
  assert.equal(paraContainer.childNodes.length, 2);
  assert.equal(paraContainer.childNodes[0]!.tagName, "SPAN");
  assert.equal(paraContainer.childNodes[0]!.hasAttribute("data-markitai-para"), true);
  assert.equal(flexContainer.dataset.markitaiParasSplit, undefined);
  assert.equal(codeContainer.dataset.markitaiParasSplit, undefined);
});
