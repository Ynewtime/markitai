import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { entryAt, tocEntries } from "./toc.ts";
import { compareLines, foldRows } from "./diff.ts";
import { classifyTestText, testFailure } from "./model-test.ts";
import { collectFootnoteDefinitions, FN_TRUST_ATTR, FN_TRUST_TOKEN, fnSlug, footnoteExtensions } from "./footnote-syntax.ts";
import { countTableRows, emptyPlan, extendPlan, FOOTNOTE_ANCHOR_ID, headingLabel, isInternalAnchorId, PDF_ANCHOR_ID, planTokens, readPiece, renderChunk, splitMarkdown, type Libraries, type Token } from "./markdown.ts";
// The vendored parser the page loads as /ui/marked.js.
import * as markedModule from "../../../../../../../vendor/web/marked.js";
const { marked } = markedModule;

const lex = (markdown: string) => marked.lexer(markdown, { gfm: true }) as unknown as Token[] & { links?: unknown };
const html = (markdown: string) => marked.parse(markdown, { async: false, gfm: true }) as string;

/** A long document with everything a cut could break: fences and raw HTML with blank lines, loose lists, quotes, tables, indented code. */
function sample(sections = 60): string {
  const parts: string[] = [];
  for (let index = 1; index <= sections; index++) {
    parts.push(`## Section ${index}`, "", "长段落".repeat(40) + ` paragraph ${index}.`, "");
    if (index % 5 === 0) parts.push("```js", "const a = 1;", "", "", "const b = 2;", "```", "");
    if (index % 7 === 0) parts.push("1. first", "", "2. second", "", "   continued under the second item", "", "3. third", "");
    if (index % 9 === 0) parts.push("> quoted", "", "> still the same quote", "");
    if (index % 11 === 0) parts.push("| a | b |", "| - | -: |", "| 1 | 2 |", "", "    indented code", "", "    more of it", "");
    if (index % 13 === 0) parts.push("<!-- a comment", "", "that spans a blank line -->", "", "<pre>", "raw", "", "pre", "</pre>", "");
    if (index % 4 === 0) parts.push("Setext title", "------------", "");
  }
  return parts.join("\n");
}

test("a long document is cut only where every piece reads the same alone", () => {
  const markdown = sample();
  const pieces = splitMarkdown(markdown, { first: 600, size: 1200 });
  assert.ok(pieces.length > 8, `${pieces.length} pieces`);
  assert.equal(pieces.join(""), markdown);
  assert.equal(pieces.map(html).join(""), html(markdown));
  for (const piece of pieces.slice(1)) assert.match(piece, /^[^\s>*+\-\d|]/);
  // Reference definitions belong to the whole document: it is read at once.
  const referenced = `${markdown}\n[ref]: https://example.com\n`;
  assert.deepEqual(splitMarkdown(referenced, { first: 600, size: 1200 }), [referenced]);
  assert.deepEqual(splitMarkdown("short", { first: 600 }), ["short"]);
});

test("the plan cuts chunks near their size, before chapters, and lists the headings by chunk", () => {
  const markdown = sample(30);
  const plan = planTokens(lex(markdown), { first: 400, size: 1500 });
  assert.equal(plan.chunks.flat().map((token) => token.raw).join(""), markdown);
  assert.equal(plan.headings.filter((heading) => heading.depth === 2).length, 30 + 7);
  assert.ok(plan.chunks.length > 5);
  for (const [index, chunk] of plan.chunks.entries()) {
    assert.equal(plan.sizes[index], chunk.reduce((sum, token) => sum + token.raw.length, 0));
    // A chunk after the first starts at a chapter heading or once the previous one was full.
    if (index > 0) assert.ok(chunk[0]?.type === "heading" || (plan.sizes[index - 1] ?? 0) >= 1500);
  }
  for (const heading of plan.headings) assert.ok(plan.chunks[heading.chunk]?.some((token) => token.type === "heading" && token.raw.includes(heading.text)));
  assert.equal(plan.tables, countTableRows(markdown));
  // Read in pieces, the plan holds the same blocks and headings.
  const pieced = emptyPlan(countTableRows(markdown));
  for (const piece of splitMarkdown(markdown, { first: 400, size: 1500 })) extendPlan(pieced, lex(piece), { first: 400, size: 1500 });
  assert.deepEqual(pieced.headings.map((heading) => heading.text), plan.headings.map((heading) => heading.text));
  assert.equal(pieced.chunks.flat().map((token) => token.raw).join(""), markdown);
});

test("tables are counted from their delimiter rows outside code", () => {
  assert.equal(countTableRows("| a |\n| - |\n| 1 |\n\n```\n| x |\n|---|\n```\n\na | b\n:-- | --:\n"), 2);
  assert.equal(countTableRows("text\n---\n"), 0);
});

test("the diff stays exact on a long document with scattered edits and folds the rest", () => {
  const base = Array.from({ length: 3000 }, (_, index) => `line ${index}`);
  const llm = base.map((line, index) => (index % 97 === 5 ? `${line} (edited)` : line)).filter((_, index) => index % 401 !== 7);
  llm.splice(1500, 0, "inserted");
  const result = compareLines(base.join("\n"), llm.join("\n"));
  assert.equal(result.kind, "rows");
  if (result.kind !== "rows") return;
  // Both texts come back from the rows, with their own line numbers.
  assert.deepEqual(result.rows.filter((row) => row.type !== "add").map((row) => row.text), base);
  assert.deepEqual(result.rows.filter((row) => row.type !== "del").map((row) => row.text), llm);
  assert.deepEqual(result.rows.filter((row) => row.aNo !== null).map((row) => row.aNo), base.map((_, index) => index + 1));
  const edited = base.filter((_, index) => index % 97 === 5).length;
  const dropped = base.filter((_, index) => index % 401 === 7).length;
  assert.equal(result.removed, edited + dropped - base.filter((_, index) => index % 97 === 5 && index % 401 === 7).length);
  assert.equal(result.added, result.removed - dropped + 1);
  const segments = foldRows(result.rows);
  const shown = segments.filter((segment) => segment.kind === "rows").reduce((sum, segment) => sum + segment.rows.length, 0);
  assert.ok(shown < 600);
  assert.equal(segments.reduce((sum, segment) => sum + segment.rows.length, 0), result.rows.length);
  assert.deepEqual(foldRows(compareLines("a\nb", "a\nb").kind === "rows" ? [] : []), []);
  const same = compareLines(base.join("\n"), base.join("\n"));
  assert.equal(same.kind === "rows" && foldRows(same.rows).map((segment) => segment.kind).join(), "fold");
});

test("contents list the top three levels, skip a lone title, and follow the heading being read", () => {
  const headings = [
    { depth: 1, text: "Book", chunk: 0 },
    { depth: 2, text: "One", chunk: 0 },
    { depth: 3, text: "One.a", chunk: 0 },
    { depth: 2, text: "Two", chunk: 1 },
    { depth: 4, text: "Two.a.i", chunk: 1 },
    { depth: 5, text: "deep", chunk: 1 },
    { depth: 2, text: "", chunk: 2 },
    { depth: 2, text: "Three", chunk: 2 },
  ];
  const entries = tocEntries(headings);
  assert.deepEqual(entries.map((entry) => [entry.text, entry.level]), [["One", 0], ["One.a", 1], ["Two", 0], ["Two.a.i", 2], ["Three", 0]]);
  assert.equal(entryAt(entries, 5), 3);
  assert.equal(entryAt(entries, 0), -1);
  assert.deepEqual(tocEntries(headings.slice(0, 3)), []);
});

test("a failed model test is named by its category, from the server's reason or from its text", () => {
  // The server says it (Rust, contract v1.10).
  assert.deepEqual(testFailure({ detail: "DEEPSEEK_API_KEY is not set on the server", reason: "no_key", key_variable: "DEEPSEEK_API_KEY" }), {
    reason: "no_key",
    variable: "DEEPSEEK_API_KEY",
    detail: "DEEPSEEK_API_KEY is not set on the server",
  });
  assert.equal(testFailure({ detail: "Model connection returned HTTP 500 (server_error)", reason: "provider_error" }).reason, "provider_error");
  // An unknown reason falls back to the text.
  assert.equal(testFailure({ detail: "RateLimitError: x", reason: "something_new" }).reason, "rate_limited");
  // Python 1.3.0's LiteLLM texts, the owner's DeepSeek case first.
  const cases: [string, string][] = [
    ["AuthenticationError: litellm.AuthenticationError: AuthenticationError: DeepseekException - Authentication Fails (governor)", "key_rejected"],
    ['BadRequestError: litellm.BadRequestError: DeepseekException - {"error": {"message": "Authentication Fails (governor)"}}', "key_rejected"],
    ["NotFoundError: litellm.NotFoundError: OpenAIException - Model Not Exist", "model_not_found"],
    ["RateLimitError: litellm.RateLimitError: RateLimitError: OpenAIException - Rate limit reached for requests", "rate_limited"],
    ["InternalServerError: litellm.InternalServerError: InternalServerError: OpenAIException - Connection error.", "network"],
    ["Timeout: litellm.Timeout: Connection timed out after 30.0 seconds.", "timeout"],
    ["AuthenticationError: litellm.AuthenticationError: Missing API key. Set the GEMINI_API_KEY environment variable.", "no_key"],
    ["OPENAI_API_KEY is not set; set it with: export OPENAI_API_KEY=your_key", "no_key"],
    ["APIError: litellm.APIError: something else went wrong", "provider_error"],
  ];
  for (const [text, reason] of cases) assert.equal(classifyTestText(text), reason, text);
  assert.equal(testFailure({ detail: cases[7]?.[0] ?? "" }).variable, "OPENAI_API_KEY");
  assert.equal(testFailure({ detail: cases[0]?.[0] ?? "" }).variable, null);
});

test("peek PDF export tracks a monotonic generation invalidated on item/path change and unmount", () => {
  const peek = readFileSync(new URL("../components/peek.tsx", import.meta.url), "utf8");
  assert.match(peek, /const exportGen = useRef\(0\);/);
  assert.match(peek, /exportGen\.current \+= 1;\s*printing\.current\?\.cancel\(\);[\s\S]*?\}, \[item\.key, doc\.path\]\);/);
  assert.match(peek, /const gen = \+\+exportGen\.current;/);
  assert.match(peek, /await rendered\.current\.complete;\s*if \(exportGen\.current !== gen\) return;/);
  assert.match(peek, /await rendered\.current\.images\?\.all\(\);\s*if \(exportGen\.current !== gen\) return;/);
  assert.match(peek, /isCurrent: \(\) => exportGen\.current === gen,/);
  assert.ok(!/isCurrent: \(\) => path === doc\.path/.test(peek), "stale always-true isCurrent closure must be gone");
});

test("markdown view advances a monotonic headingCursor instead of rescanning all headings per chunk", () => {
  const view = readFileSync(new URL("../components/markdown-view.tsx", import.meta.url), "utf8");
  assert.match(view, /let headingCursor = 0;/);
  assert.match(view, /while \(headingCursor < plan\.headings\.length && \(plan\.headings\[headingCursor\] as Heading\)\.chunk === index\) headingCursor\+\+;/);
  assert.ok(!/plan\.headings\.map\([\s\S]*?\.filter\(/.test(view), "O(chunks * headings) scan must be gone");
});

test("PDF internal cross-reference anchors are tightly scoped and keep heading TOC labels clean", () => {
  assert.equal(PDF_ANCHOR_ID.test("pdf-cite-calo2015robotics"), true);
  assert.equal(PDF_ANCHOR_ID.test("pdf-p5-y588"), true);
  assert.equal(PDF_ANCHOR_ID.test("pdf-"), false);
  assert.equal(PDF_ANCHOR_ID.test("main"), false);
  assert.equal(PDF_ANCHOR_ID.test("pdf-Upper"), false);
  assert.equal(PDF_ANCHOR_ID.test("pdf-bad_char"), false);
  assert.equal(PDF_ANCHOR_ID.test(`pdf-${"a".repeat(81)}`), false);
  const tokens = lex('## <a id="pdf-section-13"></a>Survey Content\n\nSee \\[[5](#pdf-cite-5)\\].\n');
  const heading = tokens.find((tok) => tok.type === "heading");
  assert.ok(heading);
  assert.equal(headingLabel(heading), "Survey Content");
  const renderedHtml = html('See \\[[5](#pdf-cite-5)\\].\n\n<a id="pdf-cite-5"></a>\\[5\\] Ryan Calo.');
  assert.match(renderedHtml, /<a href="#pdf-cite-5">5<\/a>/);
  assert.match(renderedHtml, /<a id="pdf-cite-5"><\/a>\[5\] Ryan Calo\./);
  const view = readFileSync(new URL("../components/markdown-view.tsx", import.meta.url), "utf8");
  assert.match(view, /a\[href\^="#"\]/);
  assert.match(view, /drawUntil\.current\(/);
  assert.match(view, /highlightEl\.focus\(\{ preventScroll: true \}\)/);
  assert.match(view, /anchor-flash/);
  const md = readFileSync(new URL("./markdown.ts", import.meta.url), "utf8");
  assert.match(md, /seenAnchors\.has\(value\)/);
});

test("GFM footnotes render multi-block definitions, preserve link precedence, reserve IDs, and keep incremental lexing", () => {
  assert.equal(FOOTNOTE_ANCHOR_ID.test("fn-1"), true);
  assert.equal(FOOTNOTE_ANCHOR_ID.test("fnref-1"), true);
  assert.equal(isInternalAnchorId("CITEREFMichaelis-Jena1970"), true);
  const MarkedCtor = (markedModule as unknown as { Marked: new (opts: { gfm: boolean }) => typeof marked }).Marked;
  const fnMarked = new MarkedCtor({ gfm: true });
  fnMarked.use({ extensions: footnoteExtensions as never });

  // Basic nested footnotes render valid block containers and clickable jump/back links.
  const out = fnMarked.parse("Grimm brothers[^1].\n\n[^1]: Note text with nested[^2].\n\n[^2]: Source.\n") as string;
  assert.match(out, /<sup class="fn-ref"><a href="#fn-1" id="fnref-1"[^>]*>1<\/a><\/sup>/);
  assert.match(out, /<div class="fn-def" id="fn-1"[^>]*><p><span class="fn-num">1\.<\/span> Note text with nested<sup class="fn-ref"><a href="#fn-2" id="fnref-2"[^>]*>2<\/a><\/sup>\. <a class="fn-backref" href="#fnref-1"/);

  // #20: Blank-line-separated multi-block definitions preserve paragraphs, lists, code, and resolve forward reference links.
  const multi = [
    "Claim[^1].",
    "",
    "[^1]: para1",
    "",
    "    para2 with [forward][ref]",
    "",
    "    - item one",
    "    - item two",
    "",
    "[ref]: https://example.test/doc",
  ].join("\n");
  const multiHtml = fnMarked.parse(multi) as string;
  assert.match(multiHtml, /<div class="fn-def" id="fn-1"[^>]*><p><span class="fn-num">1\.<\/span> para1<\/p>\s*<p>para2 with <a href="https:\/\/example\.test\/doc">forward<\/a><\/p>\s*<ul>\s*<li>item one<\/li>\s*<li>item two<\/li>\s*<\/ul>\s*<p><a class="fn-backref" href="#fnref-1"/);

  // #21: Ordinary links/reflinks take precedence, mid-paragraph colons don't spawn false definitions,
  // and `Evidence[^1]: details` renders a valid citation followed by a colon.
  const precedence = [
    "Inline link [^1](https://example.test) and reflink [^1][r] and image ![^1](https://example.test/a.png).",
    "",
    "Evidence[^1]: details and a[^1]: more and undefined [^missing].",
    "",
    "[^1]: Real definition.",
    "",
    "[r]: https://example.test/ref",
  ].join("\n");
  const precHtml = fnMarked.parse(precedence) as string;
  assert.ok(precHtml.includes('<a href="https://example.test">^1</a>'), precHtml);
  assert.ok(precHtml.includes('<a href="https://example.test/ref">^1</a>'), precHtml);
  assert.ok(precHtml.includes('<img src="https://example.test/a.png" alt="^1">'), precHtml);
  assert.match(precHtml, /Evidence<sup class="fn-ref"><a href="#fn-1"[^>]*>1<\/a><\/sup>: details and a<sup class="fn-ref"><a href="#fn-1"[^>]*>1<\/a><\/sup>: more and undefined \[\^missing\]\./);
  assert.equal(precHtml.match(/class="fn-def"/g)?.length, 1, precHtml);

  // #31: Labels starting with `_` or `-` (and max-length labels) produce valid, collision-free FOOTNOTE_ANCHOR_IDs.
  const trickyLabels = ["_s", "-1", "x-1", "a_b", "_".repeat(64)];
  const slugs = new Set<string>();
  for (const label of trickyLabels) {
    const slug = fnSlug(label);
    assert.ok(!slugs.has(slug), `collision on ${label} -> ${slug}`);
    slugs.add(slug);
    assert.equal(FOOTNOTE_ANCHOR_ID.test(`fn-${slug}`), true, `fn-${slug}`);
    assert.equal(FOOTNOTE_ANCHOR_ID.test(`fnref-${slug}`), true, `fnref-${slug}`);
  }
  const underscoreOut = fnMarked.parse("See[^_s].\n\n[^_s]: Underscore note.\n") as string;
  const uSlug = fnSlug("_s");
  assert.ok(underscoreOut.includes(`href="#fn-${uSlug}" id="fnref-${uSlug}"`), underscoreOut);
  assert.ok(underscoreOut.includes(`class="fn-def" id="fn-${uSlug}"`), underscoreOut);

  // #23: Footnote definitions do not defeat splitMarkdown incremental lexing, and pre-indexed definitions resolve across pieces.
  const longWithFootnotes = `${sample(30)}\nSee final note[^end].\n\n${"Paragraph filler. ".repeat(80)}\n\n[^end]: Resolved across chunks.\n`;
  const fnPieces = splitMarkdown(longWithFootnotes, { first: 600, size: 1200 });
  assert.ok(fnPieces.length > 5, `expected incremental split, got ${fnPieces.length}`);
  const knownFootnotes = collectFootnoteDefinitions(longWithFootnotes);
  assert.equal(knownFootnotes.has("end"), true);
  assert.equal(collectFootnoteDefinitions("a[^fake]: mid-line\n\n```\n[^code]: inside fence\n```\n\n[^ok]: valid\n").size, 1);
  const fnPlan = emptyPlan(0);
  const libs = { marked: fnMarked as unknown as Libraries["marked"], purify: {} as Libraries["purify"] };
  for (const piece of fnPieces) readPiece(libs, fnPlan, piece, knownFootnotes);
  const joinedChunks = fnPlan.chunks.map((chunk) => fnMarked.parser(chunk as never, { ...fnMarked.defaults, async: false, gfm: true } as never)).join("");
  assert.match(joinedChunks, /See final note<sup class="fn-ref"><a href="#fn-end" id="fnref-end"[^>]*>end<\/a><\/sup>\./);
  assert.match(joinedChunks, /<div class="fn-def" id="fn-end"[^>]*><p><span class="fn-num">end\.<\/span> Resolved across chunks\./);
});

test("raw HTML anchors cannot hijack generated footnote destination IDs (#22)", () => {
  const MarkedCtor = (markedModule as unknown as { Marked: new (opts: { gfm: boolean }) => typeof marked }).Marked;
  const fnMarked = new MarkedCtor({ gfm: true });
  fnMarked.use({ extensions: footnoteExtensions as never });

  // Simulate DOMPurify hooks running over raw HTML `<a id="fn-1"></a>` followed by a real footnote definition.
  let beforeHook: ((node: Element) => void) | null = null;
  let attrHook: ((node: Element, data: { attrName: string; attrValue?: string; keepAttr: boolean }) => void) | null = null;
  const keptIds: { tag: string; id: string | null; anchor?: string | null; cls: string }[] = [];
  const fakeNodes: { entry: { tag: string; id: string | null; anchor?: string | null; cls: string }; attrs: Map<string, string> }[] = [];
  const fakePurify: Libraries["purify"] = {
    addHook(entry: string, fn: unknown) {
      if (entry === "beforeSanitizeAttributes") beforeHook = fn as (node: Element) => void;
      if (entry === "uponSanitizeAttribute") attrHook = fn as (node: Element, data: { attrName: string; attrValue?: string; keepAttr: boolean }) => void;
    },
    removeHooks() {
      beforeHook = null;
      attrHook = null;
    },
    sanitize(rawHtml: string) {
      // Real DOMPurify invokes `beforeSanitizeAttributes` on Text and Comment nodes too;
      // verify the hook safely ignores non-Element nodes that do not implement `getAttribute`.
      beforeHook?.({ nodeType: 3, textContent: "plain text" } as unknown as Element);
      beforeHook?.({ nodeType: 8, textContent: "comment" } as unknown as Element);
      // Parse tags in document order from the generated HTML and invoke the registered hooks on each element with `id`.
      const tagRe = /<(a|div|p)\b([^>]*)>/gi;
      let match: RegExpExecArray | null;
      while ((match = tagRe.exec(rawHtml)) !== null) {
        const tag = (match[1] ?? "").toUpperCase();
        const attrsStr = match[2] ?? "";
        const attrs = new Map<string, string>();
        for (const am of attrsStr.matchAll(/([a-z0-9-]+)="([^"]*)"/gi)) {
          attrs.set((am[1] ?? "").toLowerCase(), am[2] ?? "");
        }
        const node = {
          tagName: tag,
          namespaceURI: "http://www.w3.org/1999/xhtml",
          textContent: "",
          getAttribute: (name: string) => attrs.get(name.toLowerCase()) ?? null,
          hasAttribute: (name: string) => attrs.has(name.toLowerCase()),
          setAttribute: (name: string, val: string) => void attrs.set(name.toLowerCase(), val),
          removeAttribute: (name: string) => void attrs.delete(name.toLowerCase()),
        } as unknown as Element;
        beforeHook?.(node);
        if (attrs.has("id")) {
          const data = { attrName: "id", attrValue: attrs.get("id"), keepAttr: true };
          attrHook?.(node, data);
          if (!data.keepAttr) attrs.delete("id");
          const entry = { tag, id: attrs.get("id") ?? null, cls: attrs.get("class") ?? "" };
          keptIds.push(entry);
          fakeNodes.push({ entry, attrs });
        }
        // Trust attribute must always be stripped before reaching the live DOM.
        assert.equal(attrs.has(FN_TRUST_ATTR), false);
      }
      return {
        ownerDocument: { createElement: () => ({}) },
        querySelectorAll: () => [],
      } as unknown as DocumentFragment;
    },
  };

  const md = [
    '<a id="fn-1"></a><div class="fn-def" id="fn-1">spoof</div><a id="fnref-1"></a>',
    "",
    "Body[^1] and <a id=\"CITEREF2026\"></a>.",
    "",
    "[^1]: Real destination.",
  ].join("\n");
  const plan = planTokens(fnMarked.lexer(md, { ...fnMarked.defaults, gfm: true }) as unknown as Token[] & { links?: unknown });
  renderChunk(
    { marked: fnMarked as unknown as Libraries["marked"], purify: fakePurify },
    plan,
    0,
    {
      documentPath: "doc.md",
      artifacts: [],
      imageURL: () => null,
      fileURL: (p) => p,
      placeholder: (a) => a,
      fallbackAlt: "img",
      tableLabel: "Table",
      codeLabel: "Code",
      seenAnchors: new Set<string>(),
    },
    { offset: 0 },
  );

  // Raw HTML attempts on `fn-1` and `fnref-1` were rejected, so the real generated footnote keeps both IDs,
  // while non-footnote SAFE_ANCHOR_ID (`CITEREF2026`) is rewritten to `data-md-anchor` (no global DOM id clobbering).
  for (const item of fakeNodes) {
    if (item.attrs.has("data-md-anchor")) item.entry.anchor = item.attrs.get("data-md-anchor") ?? null;
  }
  assert.deepEqual(keptIds, [
    { tag: "A", id: null, cls: "" },
    { tag: "DIV", id: null, cls: "fn-def" },
    { tag: "A", id: null, cls: "" },
    { tag: "A", id: "fnref-1", cls: "" },
    { tag: "A", id: null, anchor: "CITEREF2026", cls: "" },
    { tag: "DIV", id: "fn-1", cls: "fn-def" },
  ]);
  assert.ok(FN_TRUST_TOKEN.length >= 16);
});

test("build.mjs publishFiles uses unique temporary filenames and survives concurrent publishes (#28)", async () => {
  const mod = (await import(new URL("../../build.mjs", import.meta.url).href)) as {
    publishFiles: (dir: string, outputs: Map<string, Uint8Array>) => void;
  };
  const encode = (text: string) => new TextEncoder().encode(text);
  const dir = mkdtempSync(join(tmpdir(), "markitai-build-test-"));
  try {
    const batchA = new Map<string, Uint8Array>([
      ["app.js.gz", encode("aaa")],
      ["index.html", encode("<html>A</html>")],
      ["manifest.json", encode('{"v":"A"}\n')],
    ]);
    const batchB = new Map<string, Uint8Array>([
      ["app.js.gz", encode("bbb")],
      ["index.html", encode("<html>B</html>")],
      ["manifest.json", encode('{"v":"B"}\n')],
    ]);
    // Interleave 20 back-to-back publishes and verify zero ENOENTs and zero leftover `.tmp` files.
    await Promise.all(
      Array.from({ length: 20 }, (_, i) =>
        Promise.resolve().then(() => mod.publishFiles(dir, i % 2 === 0 ? batchA : batchB)),
      ),
    );
    const files = readdirSync(dir).sort();
    assert.deepEqual(files, ["app.js.gz", "index.html", "manifest.json"]);
    assert.ok(!files.some((f) => f.endsWith(".tmp")));
    assert.ok(["aaa", "bbb"].includes(readFileSync(join(dir, "app.js.gz"), "utf8")));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
