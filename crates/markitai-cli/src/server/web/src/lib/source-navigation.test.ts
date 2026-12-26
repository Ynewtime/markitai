// Behavioral regression tests for Batch 4:
// - R21: default-collapsed batch groups, unified table column geometry, icon-only expand-all, neutral failed duration
// - R22: global "Open web pages in" preference & strict browse-intent isolation
// - R23: Peek/Compare single-action clarity & P2 keyboard/focus/filter invariants
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { dispatchSourcePageOpen, isForceSystemModifier, isNavigableSourceUrl, resolveSourceOpenTarget } from "./source-navigation.ts";
import { hasNonDefaultConfigPageSettings, RELAY_LIST_COLLAPSE_THRESHOLD, resetConfigPageDefaults } from "../components/settings-config.tsx";

const read = (relative: string) => readFileSync(new URL(relative, import.meta.url), "utf8");

test("R22: isNavigableSourceUrl allows http(s) and rejects unsafe or redacted URLs", () => {
  assert.equal(isNavigableSourceUrl("https://medium.com/@author/article"), true);
  assert.equal(isNavigableSourceUrl("http://example.com/page?a=1"), true);
  assert.equal(isNavigableSourceUrl("https://example.com/REDACTED/secret"), false);
  assert.equal(isNavigableSourceUrl("javascript:alert(1)"), false);
  assert.equal(isNavigableSourceUrl("file:///etc/passwd"), false);
  assert.equal(isNavigableSourceUrl("data:text/html,hi"), false);
  assert.equal(isNavigableSourceUrl(""), false);
  assert.equal(isNavigableSourceUrl(null), false);
});

test("R22: dispatchSourcePageOpen routes by mode, desktop availability, and modifier keys", () => {
  const inApp: string[] = [];
  const external: string[] = [];
  let prevented = false;

  // Desktop + in_app default: intercepts click and opens in right-side pane.
  const t1 = dispatchSourcePageOpen(
    "https://medium.com/@author/post",
    "in_app",
    {
      relayAvailable: true,
      openInApp: (u) => inApp.push(u),
      openExternal: (u) => external.push(u),
    },
    { preventDefault: () => { prevented = true; } },
  );
  assert.equal(t1, "in_app");
  assert.equal(prevented, true);
  assert.deepEqual(inApp, ["https://medium.com/@author/post"]);
  assert.deepEqual(external, []);

  // Cmd+click overrides in_app to open in system browser without preventing default anchor navigation.
  prevented = false;
  const t2 = dispatchSourcePageOpen(
    "https://medium.com/@author/post",
    "in_app",
    {
      relayAvailable: true,
      openInApp: (u) => inApp.push(u),
      openExternal: (u) => external.push(u),
    },
    { metaKey: true, preventDefault: () => { prevented = true; } },
  );
  assert.equal(t2, "system");
  assert.equal(prevented, false);
  assert.equal(inApp.length, 1);

  // Explicit system preference never calls openInApp; programmatic call opens externally.
  const t3 = dispatchSourcePageOpen("https://www.bilibili.com/opus/123", "system", {
    relayAvailable: true,
    openInApp: (u) => inApp.push(u),
    openExternal: (u) => external.push(u),
  });
  assert.equal(t3, "system");
  assert.equal(inApp.length, 1);
  assert.deepEqual(external, ["https://www.bilibili.com/opus/123"]);

  // Non-desktop browser always resolves to system even if mode is in_app.
  assert.equal(resolveSourceOpenTarget("https://example.com", "in_app", { relayAvailable: false }), "system");

  // Unsafe URL is blocked and prevents default navigation.
  prevented = false;
  const t4 = dispatchSourcePageOpen(
    "javascript:alert(1)",
    "in_app",
    {
      relayAvailable: true,
      openInApp: (u) => inApp.push(u),
      openExternal: (u) => external.push(u),
    },
    { preventDefault: () => { prevented = true; } },
  );
  assert.equal(t4, "blocked");
  assert.equal(prevented, true);
  assert.equal(inApp.length, 1);
  assert.equal(external.length, 1);
});

test("R22: force-system modifier helper recognizes Cmd, Ctrl, Shift, and middle click", () => {
  assert.equal(isForceSystemModifier({ metaKey: true }), true);
  assert.equal(isForceSystemModifier({ ctrlKey: true }), true);
  assert.equal(isForceSystemModifier({ shiftKey: true }), true);
  assert.equal(isForceSystemModifier({ button: 1 }), true);
  assert.equal(isForceSystemModifier({ button: 0 }), false);
  assert.equal(isForceSystemModifier(null), false);
});

test("R21: batches default to collapsed, toolbar expand-all is icon-only, and failed duration stays neutral", () => {
  const app = read("../app.tsx");
  const page = read("../components/conversions-page.tsx");
  const css = read("../styles/app.css");

  assert.match(app, /const \[expandedGroups, setExpandedGroups\] = useState<Set<string>>\(\(\) => new Set\(\)\);/);
  assert.ok(!app.includes("collapsedGroups"), "collapsedGroups inverted to expandedGroups so all batches start collapsed");
  assert.match(page, /const selecting = selectMode;/);
  // Expand-all button is icon-only (no inner label span).
  const toggleBtn = page.slice(page.indexOf("toolbar-toggle-groups"), page.indexOf("</button>", page.indexOf("toolbar-toggle-groups")));
  assert.ok(!toggleBtn.includes("<span>"), "toolbar expand-all button must be icon-only");
  // Duration & Completed column widths stay identical between normal and selection states.
  assert.match(css, /\.conv-cols \{\n  display: grid;\n  grid-template-columns: var\(--col-lead\) minmax\(0, 1fr\) var\(--col-dur\) var\(--col-time\);/);
  assert.match(css, /\.conv-cols\.has-check \{\n  grid-template-columns: var\(--col-check\) var\(--col-lead\) minmax\(0, 1fr\) var\(--col-dur\) var\(--col-time\);/);
  assert.match(css, /\.row\.is-failed \.row-dur \{\n  color: var\(--text-2\);/);
});

test("R23: Compare sync uses vertical scroll icon, ContextMenu details opens inspector, and Escape restores focus", () => {
  const compare = read("../components/compare-view.tsx");
  const page = read("../components/conversions-page.tsx");
  const ctxMenu = read("../components/context-menu.tsx");
  const list = read("../components/conversion-list.tsx");
  const shell = read("../components/shell.tsx");

  assert.match(compare, /<SyncScrollIcon size=\{15\} synced=\{sync\.value\} \/>/);
  assert.ok(!compare.includes('name={sync.value ? "PlugsConnected"'), "Compare scroll sync no longer uses PlugsConnected");
  assert.ok(!compare.includes('class="orig-size"'), "Original header omits floating byte-size clutter");
  assert.match(page, /run: \(\) => props\.onSelect\(item\.key, "pointer", "inspector"\)/);
  assert.match(page, /position=\{selectedItem && position >= 0 \? \{ index: position, total: order\.length \} : null\}/);
  assert.match(ctxMenu, /returnFocusTo\?:\s*\(\) => HTMLElement \| null;/);
  assert.match(list, /origin\?\.closest\?\.\("\.warn-wrap, \.group-rename-sizer, button, a, input, select, textarea"\)/);
  assert.match(shell, /version\.parts\.commit && !version\.parts\.dirty \? version\.parts\.commit : "dev"/);
});

test("R24: transient toasts auto-dismiss on action click, batch context menu offers reconvert, and WKWebView emits real Safari UA suffix", () => {
  const notes = read("../components/notes.tsx");
  const app = read("../app.tsx");
  const page = read("../components/conversions-page.tsx");
  const inspector = read("../components/inspector.tsx");
  const macApp = read("../../../../../../../desktop/native/macos/mw_macos_app.m");

  assert.match(notes, /const autoDismissAction = !note\.busy && !note\.sticky \? leave : undefined;/);
  assert.match(notes, /onInvoked=\{\s*autoDismissAction\s*\}/);
  assert.match(app, /const preserveUnsaved = routeRef\.current\.view === "settings" && hasUnsaved\(\);/);
  assert.match(app, /dismiss\("relay-staged"\);/);
  assert.match(page, /run: \(\) => props\.onReconvert\(members\)/);
  assert.match(inspector, /more\.push\(\{ key: "reconvert", label: t\.reconvert, icon: "Sliders", disabled: busy, run: \(\) => actions\.reconvert\?\.\(job\.jobId\) \}\)/);
  assert.match(macApp, /wcfg\.applicationNameForUserAgent = mw_system_safari_ua_suffix\(\);/);
  assert.match(macApp, /Version\/%@ Safari\/605\.1\.15/);
});

test("R25: Config reset restores all Config-page fields to defaults while preserving models and API keys, and >3 relay domains collapse by default", () => {
  const sample = JSON.stringify(
    {
      update: { check: false },
      history: { retention_days: 30 },
      fetch: {
        remote_consent: "never",
        playwright: {
          executable_path: "/Applications/Google Chrome.app",
          attach: "fallback",
          headless: true,
        },
      },
      llm: {
        enabled: true,
        on_failure: "fail",
        max_cost_per_document_usd: 2.5,
        model_list: [{ model_name: "default", litellm_params: { model: "openai/gpt-4o", api_key: "sk-test" } }],
      },
      security: { pdf_sanitize: "remove" },
      custom_key: "keep-me",
    },
    null,
    2,
  );
  assert.equal(hasNonDefaultConfigPageSettings(sample), true);
  const reset = resetConfigPageDefaults(sample);
  assert.ok(reset !== null);
  const parsed = JSON.parse(reset!);
  assert.equal(parsed.update, undefined);
  assert.equal(parsed.history, undefined);
  assert.equal(parsed.fetch?.remote_consent, undefined);
  assert.equal(parsed.fetch?.playwright?.executable_path, undefined);
  assert.equal(parsed.fetch?.playwright?.attach, undefined);
  assert.equal(parsed.fetch?.playwright?.headless, true);
  assert.equal(parsed.llm?.on_failure, undefined);
  assert.equal(parsed.llm?.max_cost_per_document_usd, undefined);
  assert.equal(parsed.llm?.enabled, true);
  assert.equal(parsed.llm?.model_list?.length, 1);
  assert.equal(parsed.security, undefined);
  assert.equal(parsed.custom_key, "keep-me");
  assert.equal(hasNonDefaultConfigPageSettings(reset!), false);
  assert.equal(hasNonDefaultConfigPageSettings(reset!, { desktopRelay: true, openWebPageMode: "system" }), true);
  assert.equal(hasNonDefaultConfigPageSettings(reset!, { desktopRelay: true, relayAutoFallback: false }), true);
  assert.equal(hasNonDefaultConfigPageSettings(reset!, { desktopRelay: true, relayAutoFallback: true }), false);
  assert.equal(hasNonDefaultConfigPageSettings(reset!, { desktopRelay: false, relayAutoFallback: false }), false);
  assert.equal(resetConfigPageDefaults("{invalid json"), null);

  const macApp = read("../../../../../../../desktop/native/macos/mw_macos_app.m");
  assert.match(macApp, /MarkitaiRelayAutoFallback/);
  assert.match(macApp, /@"relayAutoFallback": @\(autoFallback\)/);
  assert.match(macApp, /prefKey isEqualToString:@"relayAutoFallback"/);

  assert.equal(RELAY_LIST_COLLAPSE_THRESHOLD, 3);
  const cfgSrc = read("../components/settings-config.tsx");
  assert.match(cfgSrc, /relayDomainRows\.length > RELAY_LIST_COLLAPSE_THRESHOLD/);
  assert.match(cfgSrc, /const \[relayListOpen, setRelayListOpen\] = useState\(false\);/);
});

test("R26: macOS WKWebView handles file/folder pickers, sidebar Docs/GitHub respect openSourcePage, and Reset uses config-card layout", () => {
  const macApp = read("../../../../../../../desktop/native/macos/mw_macos_app.m");
  const openPanelMatches = macApp.match(/runOpenPanelWithParameters:\(WKOpenPanelParameters \*\)parameters/g) ?? [];
  assert.equal(openPanelMatches.length, 2, "both MWAppController and MWRelayController must implement WKUIDelegate file/folder picker");
  assert.match(macApp, /panel\.canChooseDirectories = parameters\.allowsDirectories;/);
  assert.match(macApp, /panel\.canChooseFiles = !parameters\.allowsDirectories;/);
  assert.match(macApp, /panel\.allowsMultipleSelection = parameters\.allowsMultipleSelection;/);

  const shell = read("../components/shell.tsx");
  const app = read("../app.tsx");
  assert.match(shell, /onOpenLink\?:\s*\(url: string, event\?: MouseEvent\) => void;/);
  assert.match(shell, /href=\{docsUrl\}[\s\S]*?onOpen=\{onOpenLink\}/);
  assert.match(shell, /href=\{sourceUrl\}[\s\S]*?onOpen=\{onOpenLink\}/);
  assert.match(app, /const openSourcePage = useCallback\(/);
  assert.match(app, /onOpenLink=\{openSourcePage\}/);

  const cfgSrc = read("../components/settings-config.tsx");
  const css = read("../styles/app.css");
  const zhSrc = read("../i18n/zh.ts");
  assert.match(cfgSrc, /class="config-section config-reset-section"[\s\S]*?<div class="config-card">[\s\S]*?<div class="setting">[\s\S]*?<\/button>\s*<\/div>\s*<ConfirmPopover/);
  assert.ok(!css.includes(".config-reset-row"), "reset section uses standard .config-card > .setting instead of custom .config-reset-row");
  assert.match(css, /\.config-browser-status \{\n  display: flex;\n  align-items: center;/);
  assert.match(css, /\.config-browser-status > svg \{\n  flex: none;\n  margin-top: 0;\n\}/);
  assert.match(zhSrc, /configOpenWebPageInApp: "内置浏览器"/);
  assert.match(zhSrc, /configRelaySessionImportBtn: "导入 Cookie"/);
  assert.match(zhSrc, /configRelaySessionOpenBtn: "打开内置浏览器"/);
  assert.ok(!cfgSrc.includes("configRelaySessionEmpty") && !css.includes(".config-relay-empty"), "relay session section omits empty-state hint when 0 domains are saved");
  assert.match(cfgSrc, /\(configuredAttach === "fallback" \|\| configuredAttach === "always"\) && \(/);
});
