// Behavioral and layout tests for Details inspector, unified KpiStrip, RequestStrip,
// and frontmatter property scrolling (updated for P1–P3: Excerpt removed from Details).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { h } from "preact";
import { withStubDom } from "../../tests/helpers/dom.ts";
import { ItemInspector, JobInspector, Overview, type InspectorContext, type ItemActionsApi, type JobActionsApi } from "../components/inspector.tsx";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { readRequestOpen, storeRequestOpen } from "./peek-pref.ts";
import { lineCount } from "./results.ts";
import { itemFromPayload, type SessionItem } from "./session.ts";
import type { ConvJob } from "./conversions.ts";

const read = (relative: string) => readFileSync(new URL(relative, import.meta.url), "utf8");

const stubCtx: InspectorContext = {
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

const stubItemActions: ItemActionsApi = {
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

const stubJobActions: JobActionsApi = {
  zip() {},
  retryFailed() {},
  stop() {},
  remove: async () => true,
  select() {},
};

function makeItem(over: Partial<SessionItem> = {}): SessionItem {
  return {
    ...itemFromPayload(
      "job-1",
      {
        item_id: "item-1",
        name: "report.pdf",
        kind: "file",
        status: "done",
        error: null,
        output: "report.md",
        output_name: "report.md",
        duration_ms: 1500,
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
    ...over,
  };
}

test("a line count matches the server's markdown_lines", () => {
  // the same cases as files.rs `a_line_count_counts_a_last_line_without_its_break`
  for (const [text, lines] of [["", 0], ["a", 1], ["a\n", 1], ["a\n\nb", 3], ["a\r\nb\r\n", 2]] as const) assert.equal(lineCount(text), lines, JSON.stringify(text));
});

test("the request options stay open or folded for the browser, and storage that throws changes nothing", () => {
  const store = new Map<string, string>();
  const storage = { getItem: (key: string) => store.get(key) ?? null, setItem: (key: string, value: string) => void store.set(key, value) };
  assert.equal(readRequestOpen(storage), false);
  storeRequestOpen(true, storage);
  assert.equal(store.get("markitai.request"), "open");
  assert.equal(readRequestOpen(storage), true);
  storeRequestOpen(false, storage);
  assert.equal(readRequestOpen(storage), false);
  const broken = {
    getItem: (): string | null => {
      throw new Error("denied");
    },
    setItem: (): void => {
      throw new Error("denied");
    },
  };
  assert.equal(readRequestOpen(broken), false);
  storeRequestOpen(true, broken); // does not throw
});

test("Details: ItemInspector, JobInspector and Overview share the unified KpiStrip and omit duplicate Excerpt", async () => {
  await withStubDom(async ({ host, renderView, flush }) => {
    const item = makeItem({
      warnings: ["model timeout"],
      options: {
        preset: null,
        llm: false,
        ocr: false,
        alt: false,
        desc: false,
        screenshot: false,
        screenshot_only: false,
        pure: false,
        no_cache: false,
        no_compress: false,
        profile: null,
        strategy: null,
        backend: null,
      },
    });
    const job: ConvJob = {
      jobId: "job-1",
      label: "report.pdf",
      status: "done",
      createdAt: "2026-12-25T10:00:00Z",
      finishedAt: "2026-12-25T10:00:02Z",
      origin: "web",
      options: item.options ?? null,
      settings: null,
      persistenceError: null,
      durationMs: 1500,
      costUsd: null,
      pricing: null,
    };

    renderView(h(ItemInspector, { ctx: stubCtx, item, job, actions: stubItemActions, peek: true }));
    await flush();

    // KpiStrip omits unrequested Cost cell (Status + Duration + Kept until = 3 cells), zero Excerpt!
    const kpiStrip = host.querySelector(".insp-kpis");
    assert.ok(kpiStrip, "ItemInspector renders KpiStrip");
    assert.equal(host.querySelectorAll(".insp-kpi").length, 3);
    assert.equal(host.querySelector(".insp-excerpt"), null, "Duplicate Excerpt is removed from Details (P3)");
    assert.ok(host.querySelector(".insp-card"), "ItemInspector renders property card");
    assert.ok(host.querySelector(".insp-card-req"), "ItemInspector embeds request disclosure");
    assert.ok(host.querySelector(".insp-diag.is-warn"), "ItemInspector wraps notices in a warning panel");

    // JobInspector renders ProgressStrip + KpiStrip + card + warning panel
    renderView(h(JobInspector, { ctx: stubCtx, job, items: [item], actions: stubJobActions, peek: true, onShowItems: () => {} }));
    await flush();
    assert.ok(host.querySelector(".insp-progress-card"), "JobInspector renders ProgressStrip");
    assert.ok(host.querySelector(".insp-kpis"), "JobInspector renders KpiStrip");
    assert.ok(host.querySelector(".insp-card-req"), "JobInspector embeds request disclosure");
    assert.ok(host.querySelector(".insp-diag.is-warn"), "JobInspector wraps notices");

    // Overview renders ProgressStrip + KpiStrip + warning panel, with zero stale selectHint
    renderView(h(Overview, { ctx: stubCtx, items: [item], onShowItems: () => {} }));
    await flush();
    assert.ok(host.querySelector(".insp-progress-card"), "Overview renders ProgressStrip");
    assert.ok(host.querySelector(".insp-kpis"), "Overview renders KpiStrip");
    assert.ok(host.querySelector(".insp-diag.is-warn"), "Overview wraps notices");
  });

  const css = read("../styles/app.css");
  const block = (selector: string) => css.slice(css.indexOf(`\n${selector} {`) + 1, css.indexOf("}", css.indexOf(`\n${selector} {`)));
  assert.match(block(".insp-kpis"), /grid-template-columns: repeat\(var\(--kpi-cols, 4\), minmax\(0, 1fr\)\);/);
  assert.match(block(".peek.is-summary"), /height: auto;/);
  assert.match(block(".peek.is-compact"), /height: auto;/);
  assert.ok(!css.includes(".insp-strategy-chip"), "fallback strategy popover chip CSS is removed");
  assert.match(block(".insp-val-strategy"), /min-width: 0;/);
  assert.match(block(".strategy-inline"), /flex-wrap: nowrap;/);
  assert.match(block(".strategy-inline"), /white-space: nowrap;/);
  assert.match(block(".strategy-inline"), /overflow: hidden;/);
  assert.match(block(".strategy-inline-step.is-ok"), /flex: none;/);
  assert.match(block(".strategy-inline-reason"), /text-overflow: ellipsis;/);
});

test("Details facts CSS: .facts keeps its scrolling label column rule", () => {
  const css = read("../styles/app.css");
  assert.match(css, /\n\.facts \{\n {2}display: grid;\n {2}\/\*[^*]*\*\/\n {2}grid-template-columns: fit-content\(120px\) minmax\(0, 1fr\);/);
  assert.match(css, /\n {2}\.facts \{\n {4}grid-template-columns: fit-content\(96px\) minmax\(0, 1fr\);/);
  assert.match(css, /\.front-key,\n\.front-cell,\n\.facts > dt \{\n {2}overflow-x: auto;\n {2}overflow-y: hidden;\n {2}overscroll-behavior-x: contain;\n {2}scrollbar-width: none;\n {2}white-space: nowrap;/);
});

test("properties: one fixed key column (120 px, 92 px on a phone); keys and values on one line that scrolls in its cell, no ellipsis", () => {
  const css = read("../styles/app.css");
  const rule = (selector: string, from = 0) => {
    const at = css.indexOf(`\n${selector} {`, from);
    assert.ok(at >= 0, selector);
    return css.slice(at + 1, css.indexOf("}", at));
  };
  assert.match(rule(".front-table"), /grid-template-columns: 120px minmax\(0, 1fr\);/);
  const phone = css.indexOf("@media (max-width: 760px) {\n  .front-table {");
  assert.match(css.slice(phone, css.indexOf("}\n}", phone)), /grid-template-columns: 92px minmax\(0, 1fr\);/);
  assert.ok(!/text-overflow: ellipsis/.test(rule(".front-table dt")), "a key is not cut with an ellipsis");
  assert.match(rule(".front-tags"), /width: max-content;/);
  assert.ok(!/flex-wrap: wrap/.test(rule(".front-tags")), "the tags stay on one line until the row is opened");
  assert.match(rule(".front-cell.is-open"), /overflow: visible;\n {2}white-space: normal;/);
  assert.match(rule(".front-cell.is-open .front-tags"), /flex-wrap: wrap;/);
  assert.match(rule('.front-more[aria-expanded="true"] svg'), /transform: rotate\(180deg\);/);
  // paper cannot scroll: keys, values and fact labels wrap again in print, without chevrons
  assert.match(css, /@media print \{\n {2}\.front-key,\n {2}\.front-cell,\n {2}\.facts > dt \{\n {4}overflow: visible;\n {4}white-space: normal;/);
  const card = read("../components/front-matter.tsx");
  assert.match(card, /<dt>\n\s+<span class="front-key" title=\{[^\n]*\}>\n\s+\{label\}\n\s+<\/span>\n\s+<\/dt>/);
  assert.ok(!/\.title = /.test(card), "no tooltip in place of the key");
  assert.match(card, /watchScrollCells\(target, "\.front-key, \.front-cell"/);
});

test("properties: a row whose value overflows gets a chevron that opens it (and folds it again), named for its key", () => {
  const card = read("../components/front-matter.tsx");
  assert.match(card, /const more = opened \|\| longKeys\.has\(row\.key\);/);
  assert.match(card, /\{more && \(\n\s+<button type="button" class="front-more" aria-expanded=\{opened\} aria-label=\{opened \? t\.frontCollapseRow\(label\) : t\.frontExpandRow\(label\)\}/);
  // a tap on the value opens it too, but not on its link or while selecting text
  assert.match(card, /if \(!more \|\| \(event\.target as Element\)\.closest\("a"\) \|\| getSelection\(\)\?\.toString\(\)\) return;/);
  assert.equal(zh.frontExpandRow("简介"), "展开简介");
  assert.equal(zh.frontCollapseRow("简介"), "收起简介");
  assert.equal(en.frontExpandRow("Summary"), "Expand Summary");
  assert.equal(ja.frontCollapseRow("概要"), "概要を折りたたむ");
  const cells = read("./scroll-cells.ts");
  assert.match(cells, /new ResizeObserver\(later\)/);
  assert.match(cells, /new MutationObserver\(later\)/);
});
