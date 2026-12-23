// CJK strong emphasis adjacent to Unicode punctuation against the vendored marked parser.
import assert from "node:assert/strict";
import test from "node:test";
import { Marked } from "../../../../../../../vendor/web/marked.js";
import { cjkEmphasisExtensions } from "./cjk-emphasis.ts";
import { mathExtensions } from "./math-syntax.ts";

const parser = new Marked({ gfm: true });
parser.use({ extensions: cjkEmphasisExtensions });
const html = (markdown: string) => parser.parse(markdown, { async: false, gfm: true }).trim();

const combinedParser = new Marked({ gfm: true });
combinedParser.use({ extensions: [...mathExtensions, ...cjkEmphasisExtensions] });
const combinedHtml = (markdown: string) => combinedParser.parse(markdown, { async: false, gfm: true }).trim();

test("renders CJK strong spans wrapped around Chinese quotes and parentheses", () => {
  const md =
    "请严格采用**“传统/朴素视频制作” + “AI 与视频生成模型创作”**双轨协同视角，注重**精选与深度（每个细分板块精选 5-8 个业界公认最高口碑的标杆资源）**：";
  assert.equal(
    html(md),
    "<p>请严格采用<strong>“传统/朴素视频制作” + “AI 与视频生成模型创作”</strong>双轨协同视角，注重<strong>精选与深度（每个细分板块精选 5-8 个业界公认最高口碑的标杆资源）</strong>：</p>",
  );
});

test("renders quoted bold spans inside Deep Research prose and preserves inner code spans", () => {
  const md = "已全面转向**“最长 30 秒原生连续生成 + `SKILL.md` 控场”**；其三";
  assert.equal(
    html(md),
    "<p>已全面转向<strong>“最长 30 秒原生连续生成 + <code>SKILL.md</code> 控场”</strong>；其三</p>",
  );
});

test("handles ASCII-only quoted bold preceded by CJK text", () => {
  assert.equal(
    html('推荐使用**"Claude Code"**进行协作'),
    "<p>推荐使用<strong>&quot;Claude Code&quot;</strong>进行协作</p>",
  );
});

test("never triggers on escaped asterisks, inline code spans, or whitespace-padded markers", () => {
  const escaped = html("1. \\*\\*传统专业视频制作\\*\\*：");
  assert.equal(escaped.includes("<strong>"), false);
  assert.equal(escaped.includes("**传统专业视频制作**"), true);

  assert.equal(html("请看 `**“代码内不加粗”**` 效果"), "<p>请看 <code>**“代码内不加粗”**</code> 效果</p>");
  assert.equal(html("采用** “有空格不加粗” **继续").includes("<strong>"), false);
});

test("preserves valid strong links whose URLs contain asterisks (standalone and in tables)", () => {
  assert.equal(
    html("**[链接](a**b)**"),
    '<p><strong><a href="a**b">链接</a></strong></p>',
  );
  const tableHtml = html("| 列 |\n| --- |\n| **[链接](a**b)** |");
  assert.equal(tableHtml.includes('<strong><a href="a**b">链接</a></strong>'), true, tableHtml);
  // Strong span wrapping CJK punctuation + inline math containing `**` skips the math `**` cleanly
  // both standalone and when combined with mathExtensions (as in markdown.ts).
  assert.equal(
    html("公式**“$a**b$”**保持原样"),
    "<p>公式<strong>“$a**b$”</strong>保持原样</p>",
  );
  assert.equal(
    combinedHtml("公式**“$a**b$”**保持原样"),
    '<p>公式<strong>“<span class="math">$a**b$</span>”</strong>保持原样</p>',
  );
});
