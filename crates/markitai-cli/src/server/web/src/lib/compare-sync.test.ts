import assert from "node:assert/strict";
import test from "node:test";
import { buildControlPoints, focusOffset, mapScrollTop, syncScrollTop } from "./compare-sync.ts";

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
