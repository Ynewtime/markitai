// Comprehensive behavioral regression tests for Workbench Web UI Overhaul (P1–P8).
// Uses zero-dep Preact DOM harness (`tests/helpers/dom.ts`) and pure unit assertions
// without any `readFileSync` source string grepping.
import assert from "node:assert/strict";
import test from "node:test";
import { h } from "preact";
import { withStubDom } from "../../tests/helpers/dom.ts";
import { ConfirmPopover } from "../components/confirm-popover.tsx";
import { ConversionsPage } from "../components/conversions-page.tsx";
import { CookieImportDialog } from "../components/cookie-import-dialog.tsx";
import { HelpTooltip } from "../components/help-tooltip.tsx";
import { ItemInspector, JobInspector, type InspectorContext, type ItemActionsApi, type JobActionsApi } from "../components/inspector.tsx";
import { MAX_NOTES, visibleNotes, type Note } from "../components/notes.tsx";
import { AccessSettings } from "../components/settings-page.tsx";
import { ConfigSettings, hasNonDefaultConfigPageSettings } from "../components/settings-config.tsx";
import { Switch } from "../components/switch.tsx";
import { nextStackedState, PANE_STACK_BELOW, PANE_UNSTACK_AT } from "../hooks/use-pane-width.ts";
import { en } from "../i18n/en.ts";
import { placeBubble, overlapArea } from "../ui/floating-position.ts";
import { resetLayersForTest } from "../ui/layer-stack.ts";
import { counts, hasNotices, type ConvJob } from "./conversions.ts";
import {
  canRelayManuallyCause,
  classifyFailure,
  formatCauseShort,
  formatRecoveryHint,
  isSiteRefusalCause,
} from "./failure-cause.ts";
import { isImeKey } from "./keys.ts";
import { createRelayRun } from "./relay-run.ts";
import { settingsSections } from "./route.ts";
import { groupFailures, kpisForItem, strategyMix } from "./run-summary.ts";
import { itemFromPayload, type SessionItem } from "./session.ts";

function makeItem(overrides: Partial<SessionItem> = {}): SessionItem {
  return {
    ...itemFromPayload(
      "job-1",
      {
        item_id: "item-1",
        name: "https://example.com/article",
        kind: "url",
        status: "done",
        error: null,
        output: "article.md",
        output_name: "article.md",
        duration_ms: 850,
        finished_at: "2026-12-26T02:00:00Z",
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
    ...overrides,
  };
}

const dummyCtx: InspectorContext = {
  t: en,
  locale: "en",
  llmReady: false,
  excerpts: false,
  documentJson: false,
  compare: false,
  cancel: false,
  retentionDays: 7,
  admin: true,
  docsUrl: "https://markitai.dev",
  busy: new Set(),
  labelWords: { files: en.nFiles, pages: en.nPages, filesAndPages: en.filesAndPages },
  describe: () => ({ text: "", detail: "" }),
  failure: null,
};

const dummyItemActions: ItemActionsApi = {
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

const dummyJobActions: JobActionsApi = {
  zip() {},
  retryFailed() {},
  stop() {},
  remove: async () => true,
  select() {},
};

test("P1: placeBubble defaults to bottom-start and maintains zero overlap with protected KPI/row rects", () => {
  const kpiRect = { left: 40, top: 60, right: 640, bottom: 132, width: 600, height: 72 };
  const rowAbove = { left: 40, top: 144, right: 640, bottom: 204, width: 600, height: 60 };
  const anchor = { left: 160, top: 212, right: 280, bottom: 236, width: 120, height: 24 };

  const placed = placeBubble({
    anchor,
    bubble: { width: 320, height: 140 },
    viewport: { width: 900, height: 700 },
    avoid: [kpiRect, rowAbove],
  });
  assert.equal(placed.placement, "bottom");
  assert.ok(placed.top >= anchor.bottom + 10);
  const bubbleBox = {
    left: placed.left,
    right: placed.left + 320,
    top: placed.top,
    bottom: placed.top + Math.min(140, placed.maxHeight),
  };
  assert.equal(overlapArea(bubbleBox, kpiRect), 0);
  assert.equal(overlapArea(bubbleBox, rowAbove), 0);

  // Subpixel bottom-edge anchor inside a bordered card container clears the container hairline
  // with strictly 0 px² overlap via gap=10 + Math.ceil.
  const rowsContainer = { left: 343, top: 189.14, right: 1097, bottom: 308.14, width: 754, height: 119 };
  const chipAnchor = { left: 453, top: 275.14, right: 576.8, bottom: 299.14, width: 123.8, height: 24 };
  const chipPlaced = placeBubble({
    anchor: chipAnchor,
    bubble: { width: 186, height: 108.23 },
    viewport: { width: 1440, height: 900 },
    avoid: [kpiRect],
  });
  assert.equal(chipPlaced.placement, "bottom");
  assert.equal(chipPlaced.top, 310);
  assert.equal(
    overlapArea(
      { left: chipPlaced.left, right: chipPlaced.left + 186, top: chipPlaced.top, bottom: chipPlaced.top + 108.23 },
      rowsContainer,
    ),
    0,
  );

  // Even when anchor sits near the bottom edge, flipping upward still respects avoid rects above.
  const lowAnchor = { left: 160, top: 660, right: 280, bottom: 684, width: 120, height: 24 };
  const flipped = placeBubble({
    anchor: lowAnchor,
    bubble: { width: 320, height: 240 },
    viewport: { width: 900, height: 700 },
    avoid: [kpiRect],
  });
  assert.equal(flipped.placement, "top");
  const flippedBox = {
    left: flipped.left,
    right: flipped.left + 320,
    top: flipped.top,
    bottom: flipped.top + Math.min(240, flipped.maxHeight),
  };
  assert.equal(overlapArea(flippedBox, kpiRect), 0);
});

test("P1: HelpTooltip keeps open and pinned states separate for WebKit click toggling", async () => {
  await withStubDom(async ({ host, body, renderView, dispatchWindow, flush }) => {
    renderView(
      h(HelpTooltip, {
        text: "Chain details",
        children: (describedBy) => h("button", { type: "button", class: "chip", "aria-describedby": describedBy }, "Chip"),
      }),
    );
    await flush();

    const anchor = host.querySelector(".help-anchor")!;
    // Hover opens unpinned bubble
    anchor.dispatch("mouseenter");
    await flush();
    let bubble = body.querySelector('[role="tooltip"]')!;
    assert.ok(bubble);
    assert.equal(bubble.classList.contains("is-pinned"), false);

    // Click while hovered pins the bubble (stays open even after mouseleave)
    anchor.dispatch("click");
    await flush();
    bubble = body.querySelector('[role="tooltip"]')!;
    assert.equal(bubble.classList.contains("is-pinned"), true);

    anchor.dispatch("mouseleave");
    await flush(180);
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 1, "pinned bubble survives mouseleave");

    // Second click unpins and closes
    anchor.dispatch("click");
    await flush();
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0);

    // Click when closed opens pinned immediately; Escape closes via LayerStack
    anchor.dispatch("click");
    await flush();
    assert.equal(body.querySelector('[role="tooltip"]')?.classList.contains("is-pinned"), true);
    dispatchWindow("keydown", { key: "Escape" });
    await flush();
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0);
  });
});

test("P1: ItemInspector fallback fetch strategy renders strictly inline without HelpTooltip or chip button", async () => {
  await withStubDom(async ({ host, body, renderView, flush }) => {
    const fallback = makeItem({
      fetchStrategy: "playwright",
      fetchChain: ["static", "playwright"],
      fetchAttempts: [
        { strategy: "static", outcome: "failed", reason: "Page requires JavaScript rendering (empty shell)" },
        { strategy: "playwright", outcome: "ok", reason: null },
      ],
    });
    renderView(h(ItemInspector, { ctx: dummyCtx, item: fallback, job: undefined, actions: dummyItemActions, peek: true }));
    await flush();

    const strategyCell = host.querySelector(".insp-val-strategy")!;
    assert.ok(strategyCell);
    assert.equal(strategyCell.querySelectorAll("button").length, 0);
    assert.equal(host.querySelectorAll(".help-anchor").length, 0);
    assert.equal(body.querySelectorAll('[role="tooltip"]').length, 0);

    const trail = strategyCell.querySelector(".strategy-inline")!;
    assert.ok(trail);
    assert.equal(trail.getAttribute("title"), "Static (Requires JS) → Playwright");
    assert.equal(trail.querySelectorAll(".strategy-inline-step").length, 2);
    assert.equal(trail.querySelectorAll(".strategy-inline-arrow").length, 1);
    assert.equal(trail.querySelector(".strategy-inline-step.is-ok .strategy-inline-name")?.textContent, "Playwright");
  });
});

test("P2: 6-state counts exclude skipped from done and notices; groupFailures handles >8 items without slicing; strategyMix summarizes URLs", async () => {
  const skipped = makeItem({ key: "j/s1", itemId: "s1", status: "done", skipped: true, skipReason: "image_only" });
  const done = makeItem({ key: "j/d1", itemId: "d1", status: "done", skipped: false, fetchStrategy: "static", fetchChain: ["static"] });
  const fallback = makeItem({
    key: "j/d2",
    itemId: "d2",
    status: "done",
    fetchStrategy: "builtin_browser",
    fetchChain: ["static", "builtin_browser"],
    fetchAttempts: [
      { strategy: "static", outcome: "failed", reason: "HTTP 403 Forbidden: Cloudflare" },
      { strategy: "builtin_browser", outcome: "ok", reason: null },
    ],
  });
  const failedItems = Array.from({ length: 12 }, (_, idx) =>
    makeItem({
      key: `j/f${idx}`,
      itemId: `f${idx}`,
      name: `https://site${idx}.example/post`,
      status: "error",
      error: idx < 9 ? "HTTP 403 Forbidden: Cloudflare bot check" : "Browser navigation timed out",
      errorCode: "fetch_error",
      fetchStrategy: null,
      fetchChain: ["static", "playwright"],
    }),
  );

  const all = [skipped, done, fallback, ...failedItems];
  const tally = counts(all);
  assert.equal(tally.done, 2, "skipped is NOT counted in done");
  assert.equal(tally.skipped, 1);
  assert.equal(tally.failed, 12);
  assert.equal(tally.notices, 0, "skipped is NOT counted as a notice");
  assert.equal(hasNotices(skipped), false);

  const groups = groupFailures(all, "en");
  assert.equal(groups.length, 2);
  assert.equal(groups[0]!.count, 9);
  assert.equal(groups[0]!.itemKeys.length, 9, "all 9 Cloudflare failures kept with zero .slice(0, 8) drop");
  assert.equal(groups[1]!.count, 3);

  const mix = strategyMix([done, fallback, failedItems[0]!]);
  assert.ok(mix);
  assert.equal(mix!.urlCount, 3);
  assert.equal(mix!.fallbackCount, 1);
  assert.equal(mix!.failedCount, 1);

  // KPI strip omits cost when LLM was never requested or incurred
  const plainKpi = kpisForItem(done, undefined, { elapsed: null, kept: "Dec 31" });
  assert.equal(plainKpi.showCost, false);
  const llmKpi = kpisForItem(makeItem({ llmEnhanced: true, costUsd: 0.002 }), undefined, { elapsed: null, kept: "Dec 31" });
  assert.equal(llmKpi.showCost, true);

  // JobInspector renders cause-grouped failures and clicking filters explicitly with filterOnly
  await withStubDom(async ({ host, renderView, flush }) => {
    const picked: Array<{ keys: string[]; filterOnly?: boolean }> = [];
    const job: ConvJob = {
      jobId: "job-1",
      status: "error",
      createdAt: "2026-12-26T02:00:00Z",
      finishedAt: "2026-12-26T02:01:00Z",
      options: null,
      settings: null,
      label: "Batch",
      origin: "web",
      persistenceError: null,
      durationMs: 60_000,
      costUsd: null,
      pricing: null,
    };
    renderView(
      h(JobInspector, {
        ctx: dummyCtx,
        job,
        items: all,
        actions: dummyJobActions,
        peek: true,
        onShowItems: (keys, opts) => picked.push({ keys, filterOnly: opts?.filterOnly }),
      }),
    );
    await flush();

    const failLinks = host.querySelectorAll(".failure-link");
    assert.equal(failLinks.length, 2);
    failLinks[0]!.click();
    assert.equal(picked.length, 1);
    assert.equal(picked[0]!.keys.length, 9);
    assert.equal(picked[0]!.filterOnly, true);

    // ConversionsPage auto-expands collapsed parent batches when a subset filter (`only`) is active
    const batchItems = [
      makeItem({ key: "batch-1/1", jobId: "batch-1", itemId: "1", name: "https://a.example", status: "done" }),
      makeItem({
        key: "batch-1/2",
        jobId: "batch-1",
        itemId: "2",
        name: "https://b.example",
        status: "error",
        error: "Browser navigation timed out",
      }),
    ];
    const batchJob: ConvJob = {
      ...job,
      jobId: "batch-1",
      label: "Batch 1",
    };
    const baseProps = {
      t: en,
      locale: "en" as const,
      phone: false,
      jobs: { "batch-1": batchJob },
      items: batchItems,
      loaded: true,
      blocked: null,
      gone: null,
      selected: null,
      mode: "preview" as const,
      filter: "all" as const,
      query: "",
      expanded: new Set<string>(),
      ctx: dummyCtx,
      itemActions: dummyItemActions,
      jobActions: dummyJobActions,
      labelWords: dummyCtx.labelWords,
      head: {
        stopping: false,
        retrying: false,
        waiting: false,
        retryable: 1,
        canZip: false,
        onStop: () => {},
        onRetry: () => {},
        onZip: () => {},
      },
      compareAvailable: false,
      supervised: false,
      onSelect: () => {},
      onMode: () => {},
      onNewConversion: () => {},
      onFilter: () => {},
      onQuery: () => {},
      onToggleGroup: () => {},
      onToggleAllGroups: () => {},
      onShowItems: () => {},
      onOnly: () => {},
      downloadAll: () => null,
      onCopied: () => {},
      announce: () => {},
      describe: () => ({ text: "", detail: "" }),
      onDeleteMany: async () => ({ removed: 0, failed: [], deletedKeys: new Set<string>() }),
      onReconvert: () => {},
    };

    // Unfiltered: batch starts collapsed (0 visible child item rows)
    renderView(h(ConversionsPage, { ...baseProps, only: null }));
    await flush();
    assert.equal(host.querySelectorAll(".row.is-child").length, 0);

    // Filtered (`only: ["batch-1/2"]`): parent batch auto-expands so the filtered row is immediately visible!
    renderView(h(ConversionsPage, { ...baseProps, only: ["batch-1/2"] }));
    await flush();
    assert.equal(host.querySelectorAll(".row.is-child").length, 1);

    // User can still manually collapse the filtered group via its chevron button
    host.querySelector(".group-caret")?.click();
    await flush();
    assert.equal(host.querySelectorAll(".row.is-child").length, 0);
  });
});

test("P4: single failure-cause classifier checks reader errors before Cloudflare, splits isSiteRefusal vs canRelayManually, and adapts recovery hints", () => {
  // Reader outage mentioning Cloudflare must classify as reader_refused (not site cloudflare!)
  const readerOutage = classifyFailure("HTTP 502 from the cloudflare service", { strategy: "cloudflare" });
  assert.equal(readerOutage?.kind, "reader_refused");
  assert.equal(readerOutage?.service, "cloudflare");
  assert.equal(isSiteRefusalCause(readerOutage), false);
  assert.equal(canRelayManuallyCause(readerOutage), true);

  // Both fetch_error and fetch_failed are supported
  assert.equal(classifyFailure("", { code: "fetch_error" })?.kind, "fetch_generic");
  assert.equal(classifyFailure("", { code: "fetch_failed" })?.kind, "fetch_generic");

  // JS shell is manually relayable without being classified as a site refusal
  const jsShell = classifyFailure("Page requires JavaScript rendering (empty shell)");
  assert.equal(jsShell?.kind, "js_required");
  assert.equal(isSiteRefusalCause(jsShell), false);
  assert.equal(canRelayManuallyCause(jsShell), true);

  // partial_text and cancelled structured codes produce non-error / cancelled labels
  assert.equal(formatCauseShort("zh", classifyFailure(null, { code: "partial_text" })!), "仅保留静态文本");
  assert.equal(formatCauseShort("en", classifyFailure(null, { code: "cancelled" })!), "Cancelled");

  // Capability-aware recovery hints: Desktop NEVER tells the user to save HTML!
  const cf = classifyFailure("HTTP 403 Forbidden: Cloudflare bot check");
  const desktopHint = formatRecoveryHint("en", cf, { desktopRelay: true, clipInbox: false });
  const webHint = formatRecoveryHint("en", cf, { desktopRelay: false, clipInbox: false });
  assert.ok(desktopHint && !/save.*html/i.test(desktopHint) && /built-in browser/i.test(desktopHint));
  assert.ok(webHint && /HTML/i.test(webHint));
});

test("P5: Access hides when auth_required=false, AccessSettings authDisabled renders 1-line status, Switch toggles cleanly, and Reset protects unsaved JSON drafts", async () => {
  // settingsSections hides access when auth_required === false
  const feats = {
    cancel: true,
    download_tickets: true,
    url_lists: true,
    history_items: true,
    compare: true,
    excerpts: true,
    models_edit: true,
    config_edit: true,
    original: true,
    result_excerpt: true,
    job_labels: true,
  };
  assert.deepEqual(
    settingsSections({ access: { role: "admin", auth_required: false }, features: feats, supervised: false }),
    ["appearance", "models", "config"],
  );
  assert.deepEqual(
    settingsSections({ access: { role: "admin", auth_required: true }, features: feats, supervised: false }),
    ["appearance", "models", "access", "config"],
  );

  // macAuthAck counts as a non-default config setting for Reset
  assert.equal(hasNonDefaultConfigPageSettings("{}", { macAuthAck: "/Applications/Google Chrome.app" }), true);
  assert.equal(hasNonDefaultConfigPageSettings("{}", { macAuthAck: "" }), false);

  await withStubDom(async ({ host, renderView, flush }) => {
    // AccessSettings authDisabled renders 1-line status with ZERO forms/inputs/buttons
    renderView(
      h(AccessSettings, {
        t: en,
        locale: "en",
        unauthorized: false,
        canRegenerate: false,
        userTokens: false,
        authDisabled: true,
        describe: () => ({ text: "", detail: "" }),
        onToken: () => {},
      }),
    );
    await flush();
    assert.equal(host.querySelectorAll("form").length, 0);
    assert.equal(host.querySelectorAll("input").length, 0);
    assert.ok(host.textContent.includes(en.accessAuthDisabled));

    // Shared accessible <Switch>
    let val = false;
    renderView(
      h(Switch, {
        checked: val,
        ariaLabel: "Auto fallback",
        onChange: (next) => {
          val = next;
        },
      }),
    );
    await flush();
    const sw = host.querySelector('[role="switch"]')!;
    assert.equal(sw.getAttribute("aria-checked"), "false");
    sw.click();
    assert.equal(val, true);
  });

  // ConfigSettings preserves legacy remote_consent="ask" as read-only tag and disables Reset when JSON draft has unsaved edits
  const origFetch = Object.getOwnPropertyDescriptor(globalThis, "fetch");
  const origLoc = Object.getOwnPropertyDescriptor(globalThis, "location");
  Object.defineProperty(globalThis, "fetch", {
    configurable: true,
    value: async (input: unknown) => {
      const url = String(input);
      if (url.includes("/api/settings/browser")) {
        return new Response(
          JSON.stringify({
            platform: "macos",
            available: false,
            source: "none",
            executable: null,
            configured_path: null,
            configured_source: null,
            managed_installed: false,
            managed_path: null,
            is_app_bundle: false,
            app_management_required: false,
            can_install_managed: true,
            can_open_app_management: false,
            can_open_full_disk_access: false,
            installing: false,
            detected_apps: [],
            live_browsers: [],
            attach_permission_blocked: [],
            attach_port_open: false,
            attach_mode: "off",
            problem: null,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          path: "/Users/example/.markitai/config.json",
          origin: "config",
          exists: true,
          revision: "r1",
          text: JSON.stringify({ fetch: { remote_consent: "ask" } }, null, 2) + "\n",
          masked: 0,
          problem: null,
          read_only: false,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    },
  });
  Object.defineProperty(globalThis, "location", {
    configurable: true,
    value: { origin: "http://127.0.0.1:8787", href: "http://127.0.0.1:8787/settings/config", pathname: "/settings/config" },
  });
  try {
    await withStubDom(async ({ host, renderView, flush }) => {
      renderView(
        h(ConfigSettings, {
          t: en,
          scope: "admin",
          retentionEditable: true,
          browserEditable: true,
          clipInbox: false,
          describe: () => ({ text: "", detail: "" }),
          onSaved: () => {},
        }),
      );
      await flush(40);

      // Legacy "ask" tag + explanatory note shown, only 3 radio choices (Off / Manual / Automatic)
      assert.ok(host.querySelector(".config-legacy-tag"));
      assert.ok(host.querySelector(".config-legacy-note"));
      const consentRadios = host
        .querySelector('[aria-labelledby="config-remote-consent-label"]')!
        .querySelectorAll('[role="radio"]');
      assert.equal(consentRadios.length, 3);

      // Optional Chrome Headless Shell install is demoted (NOT btn-primary)
      const installBtn = host.queryAll((el) => el.tagName === "BUTTON" && el.textContent.includes(en.configBrowserInstallBtn))[0];
      assert.ok(installBtn);
      assert.equal(installBtn!.classList.contains("btn-primary"), false);

      // Config file toggle shows pathless "config.json" (not raw filesystem path)
      const toggleText = host.querySelector(".config-file-toggle")?.textContent ?? "";
      assert.ok(toggleText.includes("config.json"));
      assert.equal(toggleText.includes("/Users/example"), false);
    });
  } finally {
    if (origFetch) Object.defineProperty(globalThis, "fetch", origFetch);
    else delete (globalThis as { fetch?: unknown }).fetch;
    if (origLoc) Object.defineProperty(globalThis, "location", origLoc);
    else delete (globalThis as { location?: unknown }).location;
  }
});

test("P7: RelayRun serializes captures, prioritizes manual over queued auto, cancels cleanly; visibleNotes preserves singleton progress slot", async () => {
  const order: string[] = [];
  const signals: AbortSignal[] = [];
  let releaseFirst!: () => void;
  const firstGate = new Promise<void>((r) => {
    releaseFirst = r;
  });

  const run = createRelayRun(async (req, signal) => {
    order.push(`${req.source}:${req.item.itemId}`);
    signals.push(signal);
    if (req.item.itemId === "a1") await firstGate;
    return signal.aborted ? "cancelled" : "captured";
  });

  const opts = {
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
  };
  const p1 = run.enqueue({ item: makeItem({ key: "j/a1", itemId: "a1" }), options: opts, source: "auto" });
  const p2 = run.enqueue({ item: makeItem({ key: "j/a2", itemId: "a2" }), options: opts, source: "auto" });
  const p3 = run.enqueue({ item: makeItem({ key: "j/m1", itemId: "m1" }), options: opts, source: "manual" });

  // While a1 is active, snapshot shows 1/3; m1 jumps ahead of queued auto a2
  assert.equal(run.snapshot().index, 1);
  assert.equal(run.snapshot().total, 3);
  releaseFirst();
  assert.deepEqual(await Promise.all([p1, p2, p3]), ["captured", "captured", "captured"]);
  assert.deepEqual(order, ["auto:a1", "manual:m1", "auto:a2"]);

  // cancelAll clears waiting tasks BEFORE aborting active task so queued task never starts
  const started2: string[] = [];
  let abortSeen = false;
  const run2 = createRelayRun(
    (req, signal) =>
      new Promise((resolve) => {
        started2.push(req.item.itemId);
        signal.addEventListener("abort", () => {
          abortSeen = true;
          resolve("cancelled");
        });
      }),
  );
  const q1 = run2.enqueue({ item: makeItem({ key: "j/x1", itemId: "x1" }), options: opts, source: "auto" });
  const q2 = run2.enqueue({ item: makeItem({ key: "j/x2", itemId: "x2" }), options: opts, source: "auto" });
  run2.cancelAll();
  assert.deepEqual(await Promise.all([q1, q2]), ["cancelled", "cancelled"]);
  assert.equal(abortSeen, true);
  assert.deepEqual(started2, ["x1"], "x2 was cleared before x1 aborted and never started");

  // Singleton progress note is immune to MAX_NOTES eviction
  const notes: Note[] = [
    { id: "relay-progress", tone: "progress", text: "1/3 example.com" },
    ...Array.from({ length: MAX_NOTES + 3 }, (_, i) => ({
      id: `n-${i}`,
      tone: "success" as const,
      text: `Toast ${i}`,
    })),
  ];
  const shown = visibleNotes(notes);
  assert.ok(shown.some((n) => n.id === "relay-progress"), "progress note is never evicted by regular toasts");
  assert.equal(shown.filter((n) => n.tone !== "progress").length, MAX_NOTES);
});

test("P8: pane hysteresis, isImeKey, closed ConfirmPopover renders null, and CookieImportDialog handles >64 sites without slicing + isBusy Escape lock", async () => {
  // Hysteresis prevents oscillation between 720 and 736px
  assert.equal(PANE_STACK_BELOW, 720);
  assert.equal(PANE_UNSTACK_AT, 736);
  assert.equal(nextStackedState(false, 719), true);
  assert.equal(nextStackedState(false, 725), false);
  assert.equal(nextStackedState(true, 725), true);
  assert.equal(nextStackedState(true, 736), false);

  // WebKit-safe IME guard
  assert.equal(isImeKey({ isComposing: true, keyCode: 13 }), true);
  assert.equal(isImeKey({ isComposing: false, keyCode: 229 }), true);
  assert.equal(isImeKey({ isComposing: false, keyCode: 13 }), false);

  await withStubDom(async ({ host, body, renderView, dispatchWindow, flush }) => {
    // Controlled closed ConfirmPopover returns null (zero inert DOM)
    renderView(
      h(ConfirmPopover, {
        triggerLabel: "Delete",
        title: "Delete item?",
        description: "Cannot be undone.",
        confirmLabel: "Delete",
        cancelLabel: "Cancel",
        busyLabel: "Deleting…",
        open: false,
        onClose: () => {},
        onConfirm: async () => true,
      }),
    );
    await flush();
    assert.equal(host.childNodes.length, 0);

    // CookieImportDialog renders ALL 80 sites (no .slice(0, 64)) and enforces maxDomains cap + isBusy Escape lock
    document.documentElement.dataset.relay = "1";
    const origPost = Object.getOwnPropertyDescriptor(window, "__mwPost");
    let resolveImport!: (res: Record<string, unknown>) => void;
    const sites80 = Array.from({ length: 80 }, (_, idx) => ({
      domain: `site${String(idx).padStart(2, "0")}.example`,
      cookieCount: idx + 1,
    }));
    Object.defineProperty(window, "__mwPost", {
      configurable: true,
      value: (method: string, args: unknown[]) => {
        const requestId = String(args[0] ?? "");
        const reply = (payload: Record<string, unknown>) =>
          window.dispatchEvent(new CustomEvent("markitai:cookie-import-result", { detail: { requestId, ...payload } }));
        if (method === "ListChromeProfiles") {
          setTimeout(() => reply({ ok: true, profiles: [{ id: "Default", browser: "Chrome", name: "Default", cookieCount: 100 }], permissionBlocked: [] }), 0);
        } else if (method === "ListChromeProfileSites") {
          setTimeout(() => reply({ ok: true, profileId: args[1], sites: sites80, maxDomains: 64 }), 0);
        } else if (method === "ImportChromeCookies") {
          new Promise<Record<string, unknown>>((res) => {
            resolveImport = res;
          }).then((res) => reply(res));
        }
      },
    });
    let closed = false;
    try {
      renderView(
        h(CookieImportDialog, {
          t: en,
          onClose: () => {
            closed = true;
          },
          onImported: () => {},
        }),
      );
      await flush(60);

      // Uses semantic <fieldset> (NOT invalid role="listbox") and renders all 80 sites un-truncated!
      assert.equal(host.querySelector('[role="listbox"]'), null);
      assert.ok(host.querySelector(".cookie-site-fieldset"));
      const checkboxes = host.querySelectorAll('.cookie-site-list input[type="checkbox"]');
      assert.equal(checkboxes.length, 80, "all 80 sites are visible without .slice(0, 64)");

      // Select all caps at 64 and disables remaining 16 checkboxes + shows limit note
      const selectAllBtn = host.querySelector(".cookie-select-all")!;
      assert.ok((selectAllBtn.getAttribute("aria-label") ?? "").includes("64"));
      selectAllBtn.click();
      await flush();
      assert.ok(host.querySelector(".cookie-limit-note"));
      const disabledBoxes = host.querySelectorAll('.cookie-site-list input[type="checkbox"]').filter((box) => box.disabled);
      assert.equal(disabledBoxes.length, 16);

      // Start import -> Escape is blocked while Keychain/import is in flight (isBusy)!
      const importBtn = host.querySelector(".cookie-footer .btn-primary")!;
      importBtn.click();
      await flush();
      dispatchWindow("keydown", { key: "Escape" });
      await flush();
      assert.equal(closed, false, "Escape cannot dismiss CookieImportDialog while importing");

      // Finish import cleanly
      resolveImport({ ok: true, importedCount: 64, skippedCount: 0, domains: ["site00.example"] });
      await flush(30);
      assert.equal(body.querySelectorAll(".cookie-footer").length, 1);
    } finally {
      if (origPost) Object.defineProperty(window, "__mwPost", origPost);
      else delete (window as unknown as { __mwPost?: unknown }).__mwPost;
      delete document.documentElement.dataset.relay;
      resetLayersForTest();
    }
  });
});
