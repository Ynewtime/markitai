import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { jsonProblem } from "./config-text.ts";
import { compareLines } from "./diff.ts";
import { editorText, fileText, textLayout } from "./line-endings.ts";
import { readRemoteConsent, parseCostLimitDraft } from "../components/settings-config.tsx";

const CRLF_CONFIG = '{\r\n  "llm": {\r\n    "enabled": true,\r\n    "concurrency": 4\r\n  },\r\n  "output": {\r\n    "dir": "out"\r\n  }\r\n}\r\n';

/** What a textarea does to a value: CRLF and CR become LF. */
const textarea = (value: string) => value.replace(/\r\n|\r/g, "\n");

test("a CRLF file sent back unchanged is byte-identical", () => {
  const shown = editorText(CRLF_CONFIG);
  assert.equal(shown.includes("\r"), false);
  assert.equal(textarea(shown), shown);
  assert.equal(fileText(CRLF_CONFIG, textarea(shown)), CRLF_CONFIG);
  const layout = textLayout(CRLF_CONFIG);
  assert.equal(layout.kind, "crlf");
  assert.equal(layout.newline, "\r\n");
  assert.equal(layout.finalBreak, true);
});

test("Review shows only the line that changed, and only that line differs when saved", () => {
  const edited = editorText(CRLF_CONFIG).replace('"concurrency": 4', '"concurrency": 8');
  const diff = compareLines(editorText(CRLF_CONFIG), edited);
  assert.equal(diff.kind, "rows");
  if (diff.kind !== "rows") return;
  assert.deepEqual([diff.added, diff.removed], [1, 1]);
  const sent = fileText(CRLF_CONFIG, edited);
  assert.equal(sent, CRLF_CONFIG.replace('"concurrency": 4', '"concurrency": 8'));
  const before = CRLF_CONFIG.split("\r\n");
  const after = sent.split("\r\n");
  assert.equal(after.length, before.length);
  assert.deepEqual(
    after.flatMap((line, index) => (line === before[index] ? [] : [index])),
    [3],
  );
});

test("new lines get the file's ending, a removed trailing newline stays removed", () => {
  const added = editorText(CRLF_CONFIG).replace('"dir": "out"', '"dir": "out",\n    "allow_overwrite": true');
  assert.equal(fileText(CRLF_CONFIG, added), CRLF_CONFIG.replace('"dir": "out"', '"dir": "out",\r\n    "allow_overwrite": true'));
  assert.equal(fileText(CRLF_CONFIG, editorText(CRLF_CONFIG).replace(/\n$/, "")), CRLF_CONFIG.replace(/\r\n$/, ""));
  const bare = '{\r\n  "a": 1\r\n}';
  assert.equal(textLayout(bare).finalBreak, false);
  assert.equal(fileText(bare, editorText(bare)), bare);
  assert.equal(fileText(bare, editorText(bare) + "\n"), bare + "\r\n");
});

test("a mixed file keeps every untouched line's ending; new lines get the most common one", () => {
  const mixed = '{\r\n  "a": 1,\n  "b": 2,\r\n  "c": 3\r\n}\n';
  const layout = textLayout(mixed);
  assert.equal(layout.kind, "mixed");
  assert.deepEqual(layout.counts, { crlf: 3, lf: 2, cr: 0 });
  assert.equal(layout.newline, "\r\n");
  assert.equal(fileText(mixed, editorText(mixed)), mixed);
  // A changed line keeps the ending of the line it replaced.
  assert.equal(fileText(mixed, editorText(mixed).replace('"a": 1', '"a": 10')), mixed.replace('"a": 1', '"a": 10'));
  // A new line gets CRLF; the others are untouched.
  assert.equal(
    fileText(mixed, editorText(mixed).replace('"a": 1,\n', '"a": 1,\n  "z": 0,\n')),
    mixed.replace('"a": 1,\n', '"a": 1,\n  "z": 0,\r\n'),
  );
  // A change that adds lines pairs the changed line with its key.
  assert.equal(
    fileText(mixed, editorText(mixed).replace('  "b": 2,\n', '  "a2": 0,\n  "b": 20,\n')),
    mixed.replace('  "b": 2,\r\n', '  "a2": 0,\r\n  "b": 20,\r\n'),
  );
  const lfMiddle = '{\r\n  "x": {\r\n    "c": 3\n  }\r\n}\r\n';
  assert.equal(
    fileText(lfMiddle, editorText(lfMiddle).replace('    "c": 3\n', '    "u": 1,\n    "c": 4\n')),
    '{\r\n  "x": {\r\n    "u": 1,\r\n    "c": 4\n  }\r\n}\r\n',
  );
  // A removed line takes its ending with it.
  assert.equal(fileText(mixed, editorText(mixed).replace('  "b": 2,\n', "")), mixed.replace('  "b": 2,\r\n', ""));
  // On a tie, the first ending in the file.
  assert.equal(textLayout('{\n"a": 1\r\n}').newline, "\n");
  assert.equal(textLayout('{\r\n"a": 1\n}').newline, "\r\n");
});

test("LF files, single lines and old Mac CR files round trip too", () => {
  const lf = '{\n  "a": 1\n}\n';
  assert.equal(textLayout(lf).kind, "lf");
  assert.equal(fileText(lf, editorText(lf)), lf);
  assert.equal(fileText(lf, '{\n  "a": 2\n}\n'), '{\n  "a": 2\n}\n');
  assert.equal(textLayout("{}").kind, "none");
  assert.equal(fileText("{}", '{\n  "a": 1\n}'), '{\n  "a": 1\n}');
  const cr = '{\r  "a": 1\r}\r';
  assert.equal(textLayout(cr).kind, "cr");
  assert.equal(fileText(cr, editorText(cr)), cr);
  assert.equal(fileText(cr, editorText(cr).replace("1", "2")), cr.replace("1", "2"));
});

test("a byte order mark is hidden from the editor and the JSON check, and kept", () => {
  const bom = "\uFEFF" + CRLF_CONFIG;
  assert.equal(textLayout(bom).bom, true);
  assert.equal(editorText(bom).startsWith("\uFEFF"), false);
  const words = { configNotJson: () => "bad", configNotJsonAnywhere: "bad", configNotObject: "object" };
  assert.equal(jsonProblem(editorText(bom), words), null);
  assert.equal(fileText(bom, editorText(bom)), bom);
  assert.equal(fileText(bom, editorText(bom).replace("true", "false")), bom.replace("true", "false"));
});

test("a change too large to compare still keeps equal head and tail lines' endings", () => {
  const lines = Array.from({ length: 5000 }, (_, index) => `  "k${index}": ${index},`);
  const raw = `{\r\n${lines.join("\n")}\r\n  "end": 0\r\n}\r\n`;
  const edited = editorText(raw).replace(/: (\d+),/g, (_, n: string) => `: ${Number(n) + 1},`);
  const sent = fileText(raw, edited);
  assert.ok(sent.startsWith("{\r\n"));
  // The changed lines keep their own endings too, by their place in the change.
  assert.equal(sent, raw.replace(/: (\d+),/g, (_, n: string) => `: ${Number(n) + 1},`));
  assert.equal(editorText(sent), edited);
});

test("the Edit config page edits LF text and sends the file's endings", () => {
  const source = readFileSync(new URL("../components/settings-config.tsx", import.meta.url), "utf8");
  assert.match(source, /setText\(editorText\(value\.text/);
  assert.match(source, /saveConfigDocument\(doc\.revision, fileText\(raw, text\), scope\)/);
});

test("the admin Config page separates general settings from a default-collapsed configuration file section", () => {
  const source = readFileSync(new URL("../components/settings-config.tsx", import.meta.url), "utf8");
  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  assert.match(source, /const showGeneral = Boolean\(retentionEditable && !user && doc && doc\.text !== null && !doc\.read_only\);/);
  assert.match(source, /const fileOpen = user \|\| \(fileToggled \?\? !showGeneral\);/);
  assert.match(source, /class="config-section config-general"/);
  assert.match(source, /class="config-section config-safety"/);
  assert.match(source, /class="config-section config-browser-section"/);
  assert.match(source, /class="config-section config-file-section"/);
  assert.match(source, /class="config-file-toggle"[\s\S]*?aria-expanded=\{fileOpen\}/);
  assert.ok(source.indexOf("config-update-check-label") < source.indexOf("config-retention-label"), "update check should appear at the top of General settings");
  for (const id of [
    "config-update-check-label",
    "config-retention-label",
    "config-remote-consent-label",
    "config-llm-failure-label",
    "config-llm-cost-label",
    "config-pdf-sanitize-label",
  ]) {
    assert.ok(source.includes(id), id);
  }
  assert.match(css, /\.config-file-toggle\[aria-expanded="true"\] \.config-file-action > svg \{[^}]*transform: rotate\(180deg\);/);
});

test("config settings step LLM cost by $1, offer 3-way remote readers, fill browser grid width, and unify cursor", () => {
  const source = readFileSync(new URL("../components/settings-config.tsx", import.meta.url), "utf8");
  const settingsPage = readFileSync(new URL("../components/settings-page.tsx", import.meta.url), "utf8");
  const modelsPage = readFileSync(new URL("../components/settings-models.tsx", import.meta.url), "utf8");
  const compareView = readFileSync(new URL("../components/compare-view.tsx", import.meta.url), "utf8");
  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  assert.match(source, /id=\{costInputId\}[\s\S]*?step="1"/);
  assert.equal(/id=\{costInputId\}[\s\S]*?step="0\.1"/.test(source), false);
  assert.equal(/config-cost-hint/.test(source), false);
  assert.match(source, /value:\s*"never",\s*label:\s*t\.configRemoteConsentOff/);
  assert.match(source, /value:\s*"unset",\s*label:\s*t\.configRemoteConsentManual/);
  assert.match(source, /value:\s*"always",\s*label:\s*t\.configRemoteConsentAlways/);
  assert.match(source, /browser\.managed_installed \|\| \(browser\.available && browser\.source === "system"\)/);
  assert.match(source, /class="config-browser-local-row"[\s\S]*?class="config-browser-select"[\s\S]*?class="config-browser-input-row"/);
  assert.equal(/t\.configBrowserReadyLocal/.test(source), false);
  assert.equal(/config-browser-apps-label/.test(source), false);
  assert.match(source, /hintBookmarkletDrag\(\)/);
  assert.match(compareView, /const htmlFrame = !webPage && !frameFallback && descriptor\?\.kind === "html" && typeof descriptor\.view === "string";/);
  assert.match(css, /\.orig-head\s*\{[^}]*background:\s*var\(--surface-bar\);/);
  assert.match(css, /\.settings-page input\.config-cost-input::-webkit-inner-spin-button\s*\{[^}]*margin-left:\s*8px;/);
  assert.match(css, /\.config-browser\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\);/);
  assert.match(css, /\.config-browser\s*\{[^}]*justify-content:\s*stretch;/);
  assert.match(css, /\.config-browser-local-row\s*\{[^}]*display:\s*flex;/);
  assert.match(css, /:root\[data-shell\] \.btn,/);
  assert.equal(/\.config-bookmarklet-link\s*\{[^}]*cursor:\s*grab/.test(css), false);
  // All settings pages share the unified settings-section / settings-card layout.
  assert.match(settingsPage, /class="settings-body settings-sections"/);
  assert.match(settingsPage, /class="settings-body settings-sections access"/);
  assert.match(modelsPage, /class="settings-card models-card"/);
});

test("readRemoteConsent distinguishes unwritten config defaults from explicit values (#30)", () => {
  assert.equal(readRemoteConsent(""), "unset");
  assert.equal(readRemoteConsent("{}"), "unset");
  assert.equal(readRemoteConsent('{"fetch": {}}'), "unset");
  assert.equal(readRemoteConsent('{"fetch": {"remote_consent": "always"}}'), "always");
  assert.equal(readRemoteConsent('{"fetch": {"remote_consent": "ask"}}'), "ask");
  assert.equal(readRemoteConsent('{"fetch": {"remote_consent": "never"}}'), "never");
  assert.equal(readRemoteConsent('{"fetch": {"remote_consent": "bogus"}}'), "invalid");
  assert.equal(readRemoteConsent('{"fetch": "bad"}'), "invalid");
  assert.equal(readRemoteConsent("not json"), "invalid");
});

test("parseCostLimitDraft rejects blank and underflowing positive budgets while keeping explicit 0 and micro-dollar precision", () => {
  assert.equal(parseCostLimitDraft(""), null);
  assert.equal(parseCostLimitDraft("   "), null);
  assert.equal(parseCostLimitDraft("-1"), null);
  assert.equal(parseCostLimitDraft("abc"), null);
  assert.equal(parseCostLimitDraft("0"), 0);
  assert.equal(parseCostLimitDraft("0.00001"), 0.00001);
  assert.equal(parseCostLimitDraft("0.000001"), 0.000001);
  assert.equal(parseCostLimitDraft("0.0000001"), null);
  assert.equal(parseCostLimitDraft("12.5"), 12.5);
});
