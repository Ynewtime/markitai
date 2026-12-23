import assert from "node:assert/strict";
import test from "node:test";
import { normalizeJobLabel } from "../api/client.ts";
import { buildControlPoints, focusOffset, mapScrollTop, placeCollapsedGroup, syncBidirectionalScrollTop, syncScrollTop } from "./compare-sync.ts";

test("pins top and bottom endpoints exactly", () => {
  const src = { top: 0, max: 2000, height: 600 };
  const dst = { top: 0, max: 1200, height: 600 };
  const srcA = [
    { id: "h1", top: 500 },
    { id: "h2", top: 1500 },
  ];
  const dstA = [
    { id: "h1", top: 100 },
    { id: "h2", top: 900 },
  ];
  assert.equal(syncScrollTop({ ...src, top: 0 }, dst, srcA, dstA), 0);
  assert.equal(syncScrollTop({ ...src, top: 0.5 }, dst, srcA, dstA), 0);
  assert.equal(syncScrollTop({ ...src, top: 2000 }, dst, srcA, dstA), 1200);
  assert.equal(syncScrollTop({ ...src, top: 1999.5 }, dst, srcA, dstA), 1200);
});

test("aligns paired blocks across asymmetric stripped chrome and interpolates smoothly", () => {
  // Left page has a 600px header/banner before h1; right Markdown starts h1 at y=100.
  const height = 600;
  const f = focusOffset(height); // 72
  const src = { max: 3000, height };
  const dst = { max: 2000, height };
  const srcA = [
    { id: "h1", top: 600 + f },
    { id: "h2", top: 1600 + f },
  ];
  const dstA = [
    { id: "h1", top: 100 + f },
    { id: "h2", top: 1100 + f },
  ];
  // When h1 hits the focus line on the left (scrollTop=600), h1 hits the focus line on the right (100).
  assert.equal(syncScrollTop({ ...src, top: 600 }, { ...dst, top: 0 }, srcA, dstA), 100);
  // Halfway between h1 (600) and h2 (1600) -> halfway between 100 and 1100 = 600.
  assert.equal(syncScrollTop({ ...src, top: 1100 }, { ...dst, top: 0 }, srcA, dstA), 600);
  // Halfway through the stripped 600px header -> halfway to h1's destination (50).
  assert.equal(syncScrollTop({ ...src, top: 300 }, { ...dst, top: 0 }, srcA, dstA), 50);
});

test("ignores isolated out-of-order sidebar/infobox anchors via LNDS", () => {
  const height = 500;
  const f = focusOffset(height); // 60
  const src = { max: 4000, height };
  const dst = { max: 3000, height };
  const srcA = [
    { id: "infobox_outlier", top: 200 + f }, // stray early element matched near the bottom
    { id: "s1", top: 500 + f },
    { id: "s2", top: 1500 + f },
    { id: "s3", top: 2500 + f },
  ];
  const dstA = [
    { id: "infobox_outlier", top: 2900 + f },
    { id: "s1", top: 400 + f },
    { id: "s2", top: 1200 + f },
    { id: "s3", top: 2000 + f },
  ];
  const points = buildControlPoints(srcA, dstA, src, dst);
  // The outlier must be discarded so s1, s2, s3 stay aligned.
  assert.equal(Math.round(mapScrollTop(500, points)), 400);
  assert.equal(Math.round(mapScrollTop(1500, points)), 1200);
  assert.equal(Math.round(mapScrollTop(2500, points)), 2000);
  // Strictly non-decreasing across the entire scroll range.
  let previous = -1;
  for (let y = 0; y <= 4000; y += 100) {
    const mapped = mapScrollTop(y, points);
    assert.ok(mapped >= previous, `expected monotonic scroll at y=${y}: ${mapped} < ${previous}`);
    previous = mapped;
  }
});

test("falls back smoothly to proportional scroll when no anchors are paired", () => {
  const dstTop = syncScrollTop({ top: 500, max: 2000, height: 600 }, { top: 0, max: 1000, height: 600 }, [], []);
  assert.equal(dstTop, 250);
});

test("handles non-scrollable panes safely", () => {
  assert.equal(syncScrollTop({ top: 0, max: 0, height: 600 }, { top: 0, max: 1000, height: 600 }, [], []), 0);
  assert.equal(syncScrollTop({ top: 500, max: 1000, height: 600 }, { top: 0, max: 0, height: 600 }, [], []), 0);
});

test("spreads collapsed <details> anchors across the visible summary bounds", () => {
  const height = 600;
  const f = focusOffset(height); // 72
  // Closed <details> spans leftY = [1000 + f, 1030 + f] while expanded right spans [2000 + f, 12000 + f].
  const collapsed = placeCollapsedGroup(["c1", "c2", "c3"], 1000 + f, 1030 + f);
  assert.deepEqual(collapsed, [
    { id: "c1", top: 1000 + f },
    { id: "c2", top: 1015 + f },
    { id: "c3", top: 1030 + f },
  ]);
  const srcA = [{ id: "before", top: 200 + f }, ...collapsed, { id: "after", top: 1200 + f }];
  const dstA = [
    { id: "before", top: 200 + f },
    { id: "c1", top: 2000 + f },
    { id: "c2", top: 7000 + f },
    { id: "c3", top: 12000 + f },
    { id: "after", top: 12500 + f },
  ];
  const src = { max: 2000, height };
  const dst = { max: 15000, height };
  // Left reaching the collapsed details lands on the start of its expanded block on the right.
  assert.equal(Math.round(syncScrollTop({ ...src, top: 1000 }, { ...dst, top: 0 }, srcA, dstA)), 2000);
  // Left passing the collapsed details lands on the end of its expanded block on the right.
  assert.equal(Math.round(syncScrollTop({ ...src, top: 1030 }, { ...dst, top: 0 }, srcA, dstA)), 12000);
  // Right scrolling inside the expanded block holds the left pane on the collapsed <details>.
  const leftMid = syncScrollTop({ ...dst, top: 7000 }, { ...src, top: 0 }, dstA, srcA);
  assert.ok(leftMid >= 1000 && leftMid <= 1030, `expected leftMid in [1000, 1030], got ${leftMid}`);
});

test("syncBidirectionalScrollTop uses one canonical chain so reversing direction does not jump on crossed anchors", () => {
  const height = 600;
  const f = focusOffset(height);
  const orig = { top: 0, max: 3000, height };
  const md = { top: 0, max: 3000, height };
  // Anchors a and b cross (different tie order in forward vs reverse LNDS without a canonical chain).
  const origA = [
    { id: "a", top: 400 + f },
    { id: "b", top: 1200 + f },
  ];
  const mdA = [
    { id: "a", top: 1200 + f },
    { id: "b", top: 400 + f },
  ];
  const mappedMd = syncBidirectionalScrollTop("original", { ...orig, top: 400 }, md, origA, mdA)!;
  const backOrig = syncBidirectionalScrollTop("markdown", orig, { ...md, top: mappedMd }, origA, mdA)!;
  assert.ok(Math.abs(backOrig - 400) <= 1, `expected roundtrip near 400, got ${backOrig} (mappedMd=${mappedMd})`);
});

test("does not overshoot into stripped trailing chrome such as Gemini Sources or comment drawers", () => {
  const height = 600;
  const f = focusOffset(height); // 72
  // Original report ends around y=33000, followed by ~7500px of stripped Sources pills & thinking UI.
  const orig = { top: 0, max: 40380, height };
  const md = { top: 0, max: 26890, height };
  const origA = [
    { id: "h1", top: 100 + f },
    { id: "mid", top: 16500 + f },
    { id: "last_section", top: 32500 + f },
  ];
  const mdA = [
    { id: "h1", top: 100 + f },
    { id: "mid", top: 13500 + f },
    { id: "last_section", top: 26400 + f },
  ];
  // Scrolling Markdown all the way to its bottom (last section) must stay aligned
  // near ~33100 on the original rather than warping +7000px into the Sources drawer.
  const atBottom = syncBidirectionalScrollTop("markdown", orig, { ...md, top: 26890 }, origA, mdA)!;
  assert.ok(atBottom >= 32500 && atBottom <= 33800, `expected original near 33100, got ${atBottom}`);

  // Manually scrolling the Original down into the stripped Sources drawer keeps Markdown calmly at its bottom.
  const mdAtSources = syncBidirectionalScrollTop("original", { ...orig, top: 39000 }, md, origA, mdA);
  assert.equal(mdAtSources, 26890);
});

test("partitioned multi-scroller sync tracks chat and report panels independently without cross-pane jumps", () => {
  const height = 800;
  const f = focusOffset(height); // 72
  const md = { top: 0, max: 22000, height };
  const mdA = [
    { id: "c1", top: 200 + f },
    { id: "c2", top: 5600 + f },
    { id: "r1", top: 6200 + f },
    { id: "r2", top: 14000 + f },
    { id: "r3", top: 21200 + f },
  ];
  const chat = { top: 0, max: 13000, height };
  const chatA = [
    { id: "c1", top: 100 + f },
    { id: "c2", top: 12400 + f },
  ];
  // Report pane has ~6500px of stripped Sources below r3.
  const report = { top: 0, max: 27000, height };
  const reportA = [
    { id: "r1", top: 20 + f },
    { id: "r2", top: 10000 + f },
    { id: "r3", top: 20200 + f },
  ];

  // Scrolling Markdown inside Conversation (y=2900): chat tracks midway, report stays parked at top (0).
  const chatMid = syncBidirectionalScrollTop("markdown", chat, { ...md, top: 2900 }, chatA, mdA, { partition: true })!;
  const repWhileChat = syncBidirectionalScrollTop("markdown", report, { ...md, top: 2900 }, reportA, mdA, { partition: true })!;
  assert.ok(chatMid > 5500 && chatMid < 7000, `expected chatMid near 6250, got ${chatMid}`);
  assert.ok(repWhileChat <= 40, `expected report parked near top while reading chat, got ${repWhileChat}`);

  // Scrolling Markdown into Research Report (y=14000): chat stays parked at its bottom, report tracks r2 (10000)!
  const chatWhileRep = syncBidirectionalScrollTop("markdown", chat, { ...md, top: 14000 }, chatA, mdA, { partition: true })!;
  const repAtR2 = syncBidirectionalScrollTop("markdown", report, { ...md, top: 14000 }, reportA, mdA, { partition: true })!;
  assert.ok(chatWhileRep >= 12400, `expected chat parked near bottom, got ${chatWhileRep}`);
  assert.ok(Math.abs(repAtR2 - 10000) <= 5, `expected report at 10000, got ${repAtR2}`);

  // Scrolling Markdown to bottom (22000): report stops near content end (~21200), NOT 27000 Sources!
  const repAtBottom = syncBidirectionalScrollTop("markdown", report, { ...md, top: 22000 }, reportA, mdA, { partition: true })!;
  assert.ok(repAtBottom >= 20200 && repAtBottom <= 21600, `expected report near 21200, got ${repAtBottom}`);

  // Scrolling the report panel directly from top -> 10000 maps directly to r2 (14000) without jumping to chat (0)!
  const mdFromRepStart = syncBidirectionalScrollTop("original", { ...report, top: 20 }, md, reportA, mdA, { partition: true })!;
  const mdFromRepMid = syncBidirectionalScrollTop("original", { ...report, top: 10000 }, md, reportA, mdA, { partition: true })!;
  assert.ok(Math.abs(mdFromRepStart - 6200) <= 5, `expected md at report start 6200, got ${mdFromRepStart}`);
  assert.ok(Math.abs(mdFromRepMid - 14000) <= 5, `expected md at r2 14000, got ${mdFromRepMid}`);

  // Unmatched partition (e.g. Source tab with empty mdA or disjoint IDs) MUST return null, never reset to 0!
  assert.equal(
    syncBidirectionalScrollTop("original", { ...report, top: 5000 }, { ...md, top: 9000 }, reportA, [], { partition: true }),
    null,
  );
  assert.equal(
    syncBidirectionalScrollTop("markdown", { ...report, top: 5000 }, { ...md, top: 9000 }, reportA, [], { partition: true }),
    null,
  );
  assert.equal(
    syncBidirectionalScrollTop("original", { ...report, top: 5000 }, { ...md, top: 9000 }, reportA, [{ id: "unrelated", top: 100 }], { partition: true }),
    null,
  );
});

test("normalizeJobLabel counts Unicode code points and never splits surrogate pairs", () => {
  const sixtyOneEmoji = "😀".repeat(61); // 122 UTF-16 code units, 61 Unicode code points
  assert.equal(normalizeJobLabel(sixtyOneEmoji), sixtyOneEmoji);
  const oneTwentyOneEmoji = "😀".repeat(121);
  const trimmed = normalizeJobLabel(oneTwentyOneEmoji);
  assert.ok(trimmed !== null);
  assert.equal([...trimmed].length, 120);
  assert.equal(trimmed, "😀".repeat(120));
});
