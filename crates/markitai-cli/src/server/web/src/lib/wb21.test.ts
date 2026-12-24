import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildCompactDate, buildDate, versionLine } from "./build.ts";
import { shortenPath } from "./format.ts";
import { needsWrapToggle } from "./tables.ts";
import { mathTitle } from "./math-syntax.ts";
import { entryOnly, listEntry } from "./route.ts";

const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
const page = readFileSync(new URL("../components/conversions-page.tsx", import.meta.url), "utf8");

test("a history entry narrows the list only with a list of item keys", () => {
  assert.equal(listEntry(null), null);
  assert.equal(listEntry("dialog"), null);
  assert.deepEqual(entryOnly(listEntry({ wb: "only", only: ["a/i1", "b/i2"] })), ["a/i1", "b/i2"]);
  assert.equal(entryOnly(listEntry({ wb: "summary" })), null);
  assert.equal(entryOnly(listEntry({ only: ["a/i1", 3] })), null);
  assert.equal(entryOnly(null), null);
});

test("Show items narrows the list with a bar over it, not a chip in the filter row", () => {
  assert.ok(!css.includes(".subset-chip"));
  assert.match(css, /\n\.subset-bar \{/);
  // the bar counts the narrowed items still listed, not the keys it was given
  assert.match(page, /showingItems\(onlyLeft\)/);
  assert.ok(!page.includes("showingItems(props.only.length)"));
});

test("a row's notice mark stands on its name's line", () => {
  // a monospace figure rode ~3 px above the name; the Inter figure moves down the 1 px its smaller size leaves
  const mark = /\n\.warn-mark \{\n([^}]*)\}/.exec(css)?.[1] ?? "";
  assert.match(mark, /font-family: var\(--font-sans\);/);
  assert.match(/\n\.warn-wrap \{\n([^}]*)\}/.exec(css)?.[1] ?? "", /top: 1px;/);
});

test("contents entries keep to one line, the whole heading in their tooltip", () => {
  const text = /\n\.toc-text \{\n([^}]*)\}/.exec(css)?.[1] ?? "";
  assert.match(text, /white-space: nowrap;/);
  assert.match(text, /text-overflow: ellipsis;/);
  assert.ok(!text.includes("line-clamp"));
  assert.equal(mathTitle("The probability of getting $k$ heads when flipping $n$ coins"), "The probability of getting k heads when flipping n coins");
  assert.equal(mathTitle("Plain heading"), "Plain heading");
  assert.equal(mathTitle("Area $$\\pi r^2$$"), "Area \\pi r^2");
});

test("a submission's header takes a single item's columns: box, then chevron centred over the status marks", () => {
  const block = (selector: string) => new RegExp(`\\n${selector.replace(/[.]/g, "\\.")} \\{\\n([^}]*)\\}`).exec(css)?.[1] ?? "";
  const columns = (selector: string) => /grid-template-columns: ([^;]+);/.exec(block(selector))?.[1];
  assert.equal(columns(".group-head"), columns(".row"));
  assert.equal(columns(".conv-cols"), columns(".row"));
  assert.equal(columns(".group-head.has-check"), columns(".row.has-check"));
  assert.equal(columns(".conv-cols.has-check"), columns(".row.has-check"));
  assert.match(block(".group-caret"), /place-items: center;/);
  assert.match(block(".col-select-toggle"), /place-items: center;/);
});

test("the sidebar and the phone Settings list show the build's date and time in local time", () => {
  const built = new Date(2026, 9, 17, 19, 54, 7).toISOString();
  assert.equal(buildDate(built), "20261017 19:54");
  assert.equal(buildCompactDate(built), "20261017T1954");
  assert.equal(buildDate(new Date(2025, 0, 2, 3, 4).toISOString()), "20250102 03:04");
  assert.equal(buildCompactDate(new Date(2025, 0, 2, 3, 4).toISOString()), "20250102T0304");
  assert.equal(buildDate("not a time"), null);
  assert.equal(buildCompactDate("not a time"), null);
  const line = versionLine({ version: "2.0.0-dev", build: { version: "2.0.0-dev", commit: "3efaa92", built_at: built, dirty: false } });
  assert.equal(line?.parts.date, "20261017 19:54");
  assert.equal(line?.parts.compactDate, "20261017T1954");
  assert.equal(versionLine({ version: "2.0.0-dev" })?.parts.date, null);
  const shell = readFileSync(new URL("../components/shell.tsx", import.meta.url), "utf8");
  const settings = readFileSync(new URL("../components/settings-page.tsx", import.meta.url), "utf8");
  // the desktop main-column footer matches the phone Settings build disclosure's ISO compact timestamp ("Build 20261017T1954")
  assert.match(shell, /<p class="build-line" title=\{t\.buildTitle\(version\.parts\)\}>\s*<span class="build-copy">Build \{version\.parts\.compactDate\}<\/span>\s*\{updateCheck\}\s*<\/p>/);
  // the phone Settings page: human-readable version + update check, with collapsible compact ISO build disclosure underneath
  assert.ok(settings.indexOf('class="build-line is-index"') > settings.indexOf("</ul>"));
  assert.match(settings, /Markitai \{displayVersion\}[\s\S]*\{updateCheck\}[\s\S]*Build \{version\.parts\.compactDate\}[\s\S]*\{commit\}/);
  const block = (selector: string) => new RegExp(`\\n${selector.replace(/[.[\]]/g, "\\$&")} \\{\\n([^}]*)\\}`).exec(css)?.[1] ?? "";
  assert.match(block(".build-line"), /text-align: center;/);
  assert.ok(shell.indexOf('<p class="build-line"') > shell.indexOf("</main>"), "Build line sits at the bottom center of the main column");
});

test("shortenPath keeps head and tail of long paths and OptionsPanel resets openRequest once consumed", () => {
  assert.equal(shortenPath("/Users/alice/.markitai/config.json"), "/Users/alice/.markitai/config.json");
  assert.equal(
    shortenPath("/Users/alice/.gemini/antigravity/brain/810717ee-f687-418f/scratch/preview-home/markitai/config.json"),
    "/Users/alice/…/markitai/config.json",
  );
  assert.equal(
    shortenPath("C:\\Users\\alice\\AppData\\Local\\Temp\\deep\\workspace\\markitai\\config.json"),
    "C:\\Users\\…\\markitai\\config.json",
  );
  const panel = readFileSync(new URL("../components/options-panel.tsx", import.meta.url), "utf8");
  const app = readFileSync(new URL("../app.tsx", import.meta.url), "utf8");
  assert.match(panel, /onOpenRequestHandled\?\.\(\);/);
  assert.match(app, /onOpenRequestHandled=\{\(\) => setOptionsRequest\(0\)\}/);
});

test("the front matter's line is one button across the row", () => {
  const card = readFileSync(new URL("../components/front-matter.tsx", import.meta.url), "utf8");
  assert.match(card, /<button type="button" class="front-head" aria-expanded=\{open\}/);
  assert.match(/\n\.front-head \{\n([^}]*)\}/.exec(css)?.[1] ?? "", /width: 100%;/);
});

test("sidebar toggle stays pinned at a fixed top-left origin and eligible tables expose a wrap toggle", () => {
  const shell = readFileSync(new URL("../components/shell.tsx", import.meta.url), "utf8");
  const headStart = shell.indexOf('<div class="sidebar-head">');
  const head = shell.slice(headStart, shell.indexOf("</div>", headStart));
  assert.ok(head.indexOf('class="rail-toggle"') < head.indexOf('class="brand"'));
  assert.match(css, /:root\[data-rail\] \.sidebar \{\n  align-items: center;\n  padding: 14px 9px 12px 10px;/);
  const view = readFileSync(new URL("../components/markdown-view.tsx", import.meta.url), "utf8");
  assert.match(view, /btn\.className = "table-wrap-btn";/);
  assert.match(view, /btn\.append\(svg\);/);
  assert.match(view, /scroller\.classList\.toggle\("is-wrapped"\)/);
  assert.match(view, /syncTableWrapNeed\(frame\)/);
  assert.match(/\n\.table-wrap-btn \{\n([^}]*)\}/.exec(css)?.[1] ?? "", /border: 0;/);
  assert.match(/\n\.table-wrap-btn \{\n([^}]*)\}/.exec(css)?.[1] ?? "", /background: transparent;/);
  assert.match(css, /\.doc-body \.table-bar:not\(\.has-caption\) \{\n  position: absolute;/);
  assert.match(css, /\.doc-body \.table-wrap > \.table-scroll:not\(\.is-wrapped\) th,\n\.doc-body \.table-wrap > \.table-scroll:not\(\.is-wrapped\) td \{/);
  assert.match(css, /\.doc-body \.table-scroll\.is-tall\.is-wrapped th,\n\.doc-body \.table-scroll\.is-tall\.is-wrapped td \{/);
  // Wrapping changes layout when unwrapped width expands or wrapped height grows; identical tables stay hidden.
  assert.equal(needsWrapToggle(495, 520, 1400, 320), true);
  assert.equal(needsWrapToggle(493, 13851, 4429, 1902), true);
  assert.equal(needsWrapToggle(495, 220, 495, 220), false);
  assert.equal(needsWrapToggle(672, 140, 672, 140), false);
});
