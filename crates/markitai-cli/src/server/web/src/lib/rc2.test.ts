// Behavioral and CSS tests for OptionsDialog CLI disclosure, FrontCard button stability,
// and Peek preview key isolation (updated for P3 + P5).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { h } from "preact";
import { withStubDom } from "../../tests/helpers/dom.ts";
import { FrontCard } from "../components/front-matter.tsx";
import { OptionsDialog } from "../components/options-dialog.tsx";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { BUILTIN_DEFAULTS, initialComposer, readRemembered, type OptionKey } from "./options.ts";
import { parseFrontMatter } from "./frontmatter.ts";

const read = (relative: string) => readFileSync(new URL(relative, import.meta.url), "utf8");
const css = read("../styles/app.css");
const block = (selector: string) => new RegExp(`\\n${selector.replace(/[.[\]()"=:>]/g, "\\$&")} \\{\\n([^}]*)\\}`).exec(css)?.[1] ?? "";

test("the dialog's command disclosure expands a one-line scrolling command box", async () => {
  const line = block(".sheet-cli .cli-text");
  assert.match(line, /overflow-x: auto;/);
  assert.match(line, /scrollbar-width: none;/);
  assert.match(line, /white-space: nowrap;/);
  assert.ok(!/ellipsis|overflow: hidden/.test(line));
  assert.match(block(".sheet-cli .cli-text.is-more"), /mask-image: linear-gradient\(to right/);
  assert.match(block(".sheet-cli .icon-btn"), /flex: none;/);

  await withStubDom(async ({ host, renderView, flush }) => {
    renderView(
      h(OptionsDialog, {
        t: en,
        state: initialComposer(readRemembered(null)),
        onChange: () => {},
        onClose: () => {},
        llmReady: true,
        needsModel: en.advNeedsModel,
        localOnly: false,
        documentJson: false,
        pathsNote: false,
        announce: () => {},
        presets: undefined,
        cloudflare: undefined,
        command: "markitai convert report.pdf --ocr",
        changed: new Set<OptionKey>(),
        reference: BUILTIN_DEFAULTS,
        defaults: null,
        ocrLanguages: null,
        serverOcrLang: "en",
        textOnly: false,
        ocrAllPages: false,
        pageMarkers: false,
      }),
    );
    await flush();

    // Collapsed by default behind .sheet-cli-toggle (P5), keeping dialog footer compact.
    assert.equal(host.querySelector(".sheet-cli"), null);
    const toggle = host.querySelector(".sheet-cli-toggle");
    assert.ok(toggle, "CLI disclosure toggle renders");
    assert.equal(toggle!.getAttribute("aria-expanded"), "false");

    toggle!.click();
    await flush();
    assert.equal(toggle!.getAttribute("aria-expanded"), "true");
    const code = host.querySelector(".sheet-cli .cli-text");
    assert.ok(code, "expanded CLI code strip renders");
    assert.ok(code!.textContent.includes("markitai convert report.pdf --ocr"));
  });
});

test("the properties line is the same button folded and open, with no tags or Summary on it", async () => {
  for (const dict of [en, zh, ja]) assert.equal("frontSummary" in dict, false);
  assert.match(block('.front-head[aria-expanded="true"] > svg:last-child'), /transform: rotate\(180deg\);/);
  assert.ok(!/display|margin|gap|padding-top/.test(block(".front-meta.is-open")));

  await withStubDom(async ({ host, renderView, flush }) => {
    const fm = parseFrontMatter("title: Survey\nauthor: Alice\ntags:\n  - a\n  - b")!;
    renderView(h(FrontCard, { t: zh, front: fm }));
    await flush();

    const btnBefore = host.querySelector(".front-head");
    assert.ok(btnBefore);
    assert.equal(btnBefore!.getAttribute("aria-expanded"), "false");
    assert.ok(btnBefore!.textContent.includes(zh.frontProperties(2)));

    btnBefore!.click();
    await flush();
    const btnAfter = host.querySelector(".front-head");
    assert.equal(btnAfter, btnBefore, "same DOM button element across fold/open preserves focus");
    assert.equal(btnAfter!.getAttribute("aria-expanded"), "true");
  });
});

test("Peek keys PeekDocument by item key without stale cross-tab excerpt override", () => {
  const peek = read("../components/peek.tsx");
  assert.match(peek, /<PeekDocument key=\{invKey\}/);
  assert.match(peek, /docTools\?\.key === invKey \? docTools : null/);
  assert.ok(!peek.includes("takePreviewView"), "stale Excerpt->Preview view handoff removed (P3)");
});
