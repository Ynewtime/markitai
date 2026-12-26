import assert from "node:assert/strict";
import test from "node:test";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { groupNotices, noticeCodes, noticeEntries, rowEntries } from "./notices.ts";

const layout = "PDF layout refinement was skipped (timeout); the original page reader's output is retained.";
const merged = "Merged table cells are represented by their origin cell with empty covered cells in Markdown.";
const unknown = "Something new happened in a later release.";
const noModel = "No model succeeded for this document; the base Markdown was kept.";
const retried = "A model answer could not be used (invalid JSON); a later answer was used.";

const item = (warnings: string[], codes: string[] | null) => ({
  key: "i1",
  name: "notes.pdf",
  warnings,
  noticeCodes: codes ? noticeCodes(codes.map((code) => ({ code })), warnings) : [],
});

test("a warning no wording pattern knows is titled by its code in every language", () => {
  const groups = groupNotices(noticeEntries(item([layout, merged, layout], ["pdf.layout", "table.merged_cells", "pdf.layout"])));
  assert.deepEqual(groups.map((group) => [group.kind, group.count]), [["code:pdf.layout", 2], ["code:table.merged_cells", 1]]);
  const [first] = groups;
  assert.equal(en.noticeTitle(first!.kind, first!.count, first!.models, first!.sample, first!.pages), "PDF layout refinement was skipped; the page reader's output is kept");
  assert.match(zh.noticeTitle(first!.kind, first!.count, first!.models, first!.sample, first!.pages), /PDF 版面优化/);
  assert.match(ja.noticeTitle(first!.kind, first!.count, first!.models, first!.sample, first!.pages), /レイアウト/);
  // The server's own words stay behind Details.
  assert.deepEqual(first!.samples, [layout]);
});

test("without codes, or with an unknown code, the server's wording is shown while preserving code grouping", () => {
  for (const [codes, expectedKind] of [
    [null, "other"],
    [["other"], "other"],
    [["brand.new_code"], "code:brand.new_code"],
  ] as const) {
    const [group] = groupNotices(noticeEntries(item([unknown], codes ? [...codes] : null)));
    assert.equal(group!.kind, expectedKind);
    assert.equal(zh.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages), unknown);
  }
});

test("a code reaches a known kind when its wording changed, and the wording pattern still comes first", () => {
  const [changed] = groupNotices(noticeEntries(item(["Every model failed for this file."], ["llm.no_model_succeeded"])));
  assert.equal(changed!.kind, "no_model");
  const [known] = groupNotices(noticeEntries(item([noModel], ["other"])));
  assert.equal(known!.kind, "no_model");
  assert.deepEqual(groupNotices(noticeEntries(item(["Retried with another answer."], ["llm.answer_retried"]))), []);
  assert.deepEqual(groupNotices(noticeEntries(item([retried], null))), []);
});

test("codes are kept only when they pair one to one with the warnings", () => {
  assert.deepEqual(noticeCodes([{ code: "pdf.layout" }], [layout, merged]), []);
  assert.deepEqual(noticeCodes(undefined, [layout]), []);
  assert.deepEqual(noticeCodes([{ code: "office.page", items: ["3", 4 as unknown as string] }], ["Office page 3: x"]), [{ code: "office.page", items: ["3"] }]);
  // A row keeps the code of each warning it marks.
  const cost = "Cost is incomplete: 1 request to some-model has no reviewed price.";
  assert.deepEqual(rowEntries(item([cost, layout], ["llm.cost_incomplete", "pdf.layout"])).map((entry) => entry.code), ["pdf.layout"]);
});

test("browser.selector_timeout warning is localized in every language", () => {
  const warning = "Browser wait_for_selector timed out; extracted the available rendered page.";
  const [group] = groupNotices(noticeEntries(item([warning], ["browser.selector_timeout"])));
  assert.equal(group!.kind, "code:browser.selector_timeout");
  assert.equal(en.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages), "Waiting for the page content timed out; the page was extracted as loaded");
  assert.match(zh.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages), /超时/);
  assert.match(ja.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages), /タイムアウト/);
});

test("fetch.x_mirror_fallback warning is localized in every language", () => {
  const warning =
    "X gated this post behind a login prompt, so it was read via the public X mirror (api.vxtwitter.com). Set fetch.remote_consent: never or pass --no-remote-fetch to disable external fallbacks.";
  const [group] = groupNotices(noticeEntries(item([warning], ["fetch.x_mirror_fallback"])));
  assert.equal(group!.kind, "code:fetch.x_mirror_fallback");
  assert.equal(
    en.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages),
    "X required signing in; this post was read via the public X mirror (api.vxtwitter.com)",
  );
  assert.equal(
    zh.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages),
    "X 要求登录查看此帖子，已通过公开镜像（api.vxtwitter.com）读取正文与图片",
  );
  assert.equal(
    ja.noticeTitle(group!.kind, group!.count, group!.models, group!.sample, group!.pages),
    "X がログインを求めたため、公開ミラー（api.vxtwitter.com）から投稿を読み取りました",
  );
  assert.deepEqual(group!.samples, [warning]);
});

test("spreadsheet.cache_sheet, markup.preserved_source, and per-page pdf.hidden_text localize in every language", () => {
  const cacheWarn = 'Skipped veryHidden add-in cache sheet "_xlnm.Cache" containing internal XML/binary cache data.';
  const markupWarn = "TeX table with spans or unsupported structure preserved as source.";
  const pdfHiddenWarn =
    "PDF page 3: hidden-text inspection could not determine visibility for pattern fill; some hidden text may remain. This bounded inspection does not establish PDF security sanitization.";
  const groups = groupNotices(
    noticeEntries(item([cacheWarn, markupWarn, pdfHiddenWarn], ["spreadsheet.cache_sheet", "markup.preserved_source", "pdf.hidden_text"])),
  );
  assert.deepEqual(
    groups.map((g) => g.kind).sort(),
    ["code:markup.preserved_source", "code:pdf.hidden_text", "code:spreadsheet.cache_sheet"],
  );
  for (const group of groups) {
    for (const dict of [en, zh, ja]) {
      const title = dict.noticeTitle(group.kind, group.count, group.models, group.sample, group.pages);
      assert.notEqual(title, group.sample, `${group.kind} must use localized title`);
      assert.ok(!/[–—]/.test(title), `${group.kind} title must not contain dash separators`);
    }
  }
});
