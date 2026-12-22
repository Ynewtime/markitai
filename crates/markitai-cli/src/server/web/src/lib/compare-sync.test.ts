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
  const mappedMd = syncBidirectionalScrollTop("original", { ...orig, top: 400 }, md, origA, mdA);
  const backOrig = syncBidirectionalScrollTop("markdown", orig, { ...md, top: mappedMd }, origA, mdA);
  assert.ok(Math.abs(backOrig - 400) <= 1, `expected roundtrip near 400, got ${backOrig} (mappedMd=${mappedMd})`);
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
