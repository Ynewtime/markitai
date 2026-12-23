// Where a heading, table or other block of the Markdown sits in its original.
// PDF pages report positioned text lines; a heading is the line (or two) that
// reads the same, a table is the run of lines from its header cells to its last
// row, a paragraph, list item or code block is the run of lines (or the part
// of a line) that spells its text, and a picture is the box its page draws it in
// (the page's pictures in reading order, when the page has as many as the
// Markdown places on it). Elements are matched in document order, each
// search starting after the previous match, so a repeated heading finds its own
// occurrence.

import type { CaptureQuality, OriginalDescriptor } from "../api/types.ts";

export type Box = [number, number, number, number];

export interface PageLines {
  page: number;
  lines: { text: string; bbox: Box }[];
  /** Where the page's pictures are drawn (servers that report them). */
  images?: Box[];
}

export interface Target {
  id: string;
  kind: "heading" | "table" | "block" | "image" | "cell";
  /** Heading text, a table's header/first-row cells, or a block/cell's text. */
  text: string[];
  /** A picture's page. */
  page?: number;
  /** A table's last row cells. */
  last?: string[];
  /** A picture's address as the Markdown wrote it. */
  src?: string;
  /** For `kind === "cell"`: enclosing table target id and 0-based grid coordinates. */
  tableId?: string;
  row?: number;
  col?: number;
}

export interface Located {
  page: number;
  box: Box;
}

/** CJK radicals that NFKC leaves alone, as the characters they stand for: an
 * extracted PDF's text sometimes spells 人民币 with the radical ⺠ (U+2EA0). */
const RADICALS: Record<string, string> = { "\u2EA0": "民", "\u2EB0": "纟", "\u2EC4": "西", "\u2EC5": "见", "\u2EC6": "角", "\u2EC8": "讠", "\u2EC9": "贝", "\u2ECB": "车", "\u2ED0": "钅", "\u2ED3": "长", "\u2ED4": "门", "\u2ED8": "青", "\u2ED9": "韦", "\u2EDA": "页", "\u2EDB": "风", "\u2EDC": "飞", "\u2EDD": "食", "\u2EE0": "饣", "\u2EE2": "马", "\u2EE5": "鱼", "\u2EE6": "鸟", "\u2EE7": "卤", "\u2EE8": "麦", "\u2EE9": "黄", "\u2EEA": "黾", "\u2EEC": "齐", "\u2EEE": "齿", "\u2EF0": "龙" };

/** Letters and digits only, lower case, compatibility forms folded (full-width digits, ligatures, Kangxi radicals). */
export function norm(text: string): string {
  return text
    .normalize("NFKC")
    .replace(/[\u2E80-\u2EFF]/g, (radical) => RADICALS[radical] ?? radical)
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "");
}

function union(boxes: Box[]): Box {
  return [
    Math.min(...boxes.map((box) => box[0])),
    Math.min(...boxes.map((box) => box[1])),
    Math.max(...boxes.map((box) => box[2])),
    Math.max(...boxes.map((box) => box[3])),
  ];
}

interface Cursor {
  pageIndex: number;
  line: number;
}

/** Walk lines in reading order from a cursor to the document's end. It never wraps back to the
 * start: a heading not found ahead (its page not read yet, or written otherwise) stays unlinked
 * rather than pairing with an earlier line that says the same (a running head, the contents). */
function* walk(pages: PageLines[], from: Cursor): Generator<Cursor> {
  let pageIndex = from.pageIndex;
  let line = from.line;
  for (;;) {
    while (pageIndex < pages.length && line >= (pages[pageIndex]?.lines.length ?? 0)) {
      pageIndex++;
      line = 0;
    }
    if (pageIndex >= pages.length) return;
    yield { pageIndex, line };
    line++;
  }
}

/** A line's text as `norm` gives it, worked out once: a long document is searched many times. */
const normed = new WeakMap<object, string>();
function normOf(line: { text: string } | undefined): string {
  if (!line) return "";
  let text = normed.get(line);
  if (text === undefined) {
    text = norm(line.text);
    normed.set(line, text);
  }
  return text;
}

const lineAt = (pages: PageLines[], at: Cursor) => pages[at.pageIndex]?.lines[at.line];

function findHeading(pages: PageLines[], wanted: string, from: Cursor): { at: Cursor; box: Box } | null {
  if (wanted.length < 2) return null;
  for (const at of walk(pages, from)) {
    const line = lineAt(pages, at);
    if (!line) continue;
    const text = normOf(line);
    if (!text) continue;
    if (text === wanted) return { at, box: line.bbox };
    // A heading wrapped over two lines, or set apart from a section number.
    if (wanted.startsWith(text) && text.length >= Math.min(8, wanted.length / 2)) {
      const next = pages[at.pageIndex]?.lines[at.line + 1];
      if (next && norm(line.text + next.text) === wanted) return { at, box: union([line.bbox, next.bbox]) };
    }
    if (text.endsWith(wanted) && wanted.length >= 4 && text.length - wanted.length <= 6) return { at, box: line.bbox };
  }
  return null;
}

const holds = (line: string, cell: string) =>
  cell.length > 0 &&
  (line === cell ||
    (cell.length >= 4 && (line.includes(cell) || (line.length >= 6 && cell.startsWith(line)))));

interface CellLineMatch {
  box: Box;
  minLine: number;
  maxLine: number;
  segments: { line: number; start: number; end: number }[];
}

function intervalOverlaps(used: readonly [number, number][] | undefined, start: number, end: number): boolean {
  if (!used) return false;
  return used.some(([a, b]) => start < b && end > a);
}

/** Raw whitespace-separated token boundaries mapped to normalized character offsets in `line.text`. */
function normTokenBounds(raw: string): { starts: number[]; ends: number[] } {
  const starts: number[] = [];
  const ends: number[] = [];
  let offset = 0;
  for (const part of raw.split(/\s+/)) {
    const piece = norm(part);
    if (!piece) continue;
    starts.push(offset);
    offset += piece.length;
    ends.push(offset);
  }
  return { starts, ends };
}

function matchCellInRange(
  lines: readonly { text: string; bbox: Box }[],
  wanted: string,
  startIdx: number,
  endIdx: number,
  options: {
    minX?: number;
    preferredY?: number;
    claimed?: Map<number, [number, number][]>;
    maxLineGap?: number;
  } = {},
): CellLineMatch | null {
  if (!wanted) return null;
  const { minX, preferredY, claimed, maxLineGap = 45 } = options;
  let best: { match: CellLineMatch; score: number } | null = null;
  const consider = (match: CellLineMatch, exactQuality: number) => {
    const midY = (match.box[1] + match.box[3]) / 2;
    const distY = preferredY !== undefined ? Math.abs(midY - preferredY) : match.minLine * 10;
    const score = exactQuality * 10_000 - distY * 4 - match.box[0] * 0.05;
    if (!best || score > best.score) best = { match, score };
  };

  for (let i = startIdx; i <= endIdx; i++) {
    const line = lines[i];
    if (!line) continue;
    const text = normOf(line);
    if (!text) continue;
    const used = claimed?.get(i);

    // Case 1: entire cell sits on a single line (exact line or token-bounded substring).
    if (text === wanted && !intervalOverlaps(used, 0, text.length)) {
      if (minX === undefined || line.bbox[0] >= minX) {
        consider({ box: line.bbox, minLine: i, maxLine: i, segments: [{ line: i, start: 0, end: text.length }] }, 4);
      }
      continue;
    }
    if (text.length > wanted.length) {
      const bounds = wanted.length <= 4 ? normTokenBounds(line.text) : null;
      for (let pos = text.indexOf(wanted); pos >= 0; pos = text.indexOf(wanted, pos + 1)) {
        const end = pos + wanted.length;
        if (intervalOverlaps(used, pos, end)) continue;
        if (bounds && (!bounds.starts.includes(pos) || !bounds.ends.includes(end))) continue;
        const box = part(line.bbox, pos, end, text.length);
        if (minX !== undefined && box[0] < minX) continue;
        consider({ box, minLine: i, maxLine: i, segments: [{ line: i, start: pos, end }] }, 3);
      }
    }

    // Case 2: cell wraps across multiple lines inside the same column x-band.
    if (wanted.length < 4) continue;
    const starts: { pos: number; segEnd: number }[] = [];
    if (wanted.startsWith(text) && !intervalOverlaps(used, 0, text.length)) {
      starts.push({ pos: 0, segEnd: text.length });
    } else if (wanted.length >= 6) {
      // A line that merges two adjacent columns (e.g. "Much less valuable Less valuable"):
      // try token-aligned prefixes or suffixes of the line that begin `wanted`.
      const bounds = normTokenBounds(line.text);
      const wantedFirst = wanted.charCodeAt(0);
      for (const s of bounds.starts) {
        if (s + 4 > text.length || text.charCodeAt(s) !== wantedFirst) continue;
        for (let eIdx = bounds.ends.length - 1; eIdx >= 0; eIdx--) {
          const e = bounds.ends[eIdx] as number;
          const len = e - s;
          if (len < 4) break;
          if (len > wanted.length) continue;
          if (intervalOverlaps(used, s, e)) continue;
          const slice = text.slice(s, e);
          if (wanted.startsWith(slice)) {
            starts.push({ pos: s, segEnd: e });
            break;
          }
        }
      }
    }

    for (const { pos, segEnd } of starts) {
      const b0 = part(line.bbox, pos, segEnd, text.length);
      if (minX !== undefined && b0[0] < minX) continue;
      const boxes: Box[] = [b0];
      const segments: { line: number; start: number; end: number }[] = [{ line: i, start: pos, end: segEnd }];
      let read = segEnd - pos;
      let colX0 = b0[0];
      let colX1 = b0[2];
      let lastBox = b0;
      let maxLine = i;

      for (let j = i + 1; j <= endIdx && read < wanted.length; j++) {
        const nextLine = lines[j];
        if (!nextLine) continue;
        if (nextLine.bbox[1] - lastBox[3] > maxLineGap) break;
        const more = normOf(nextLine);
        if (!more) continue;
        const lineHeight = Math.max(4, lastBox[3] - lastBox[1]);
        const sameBaseline = Math.abs(nextLine.bbox[1] - lastBox[1]) < 3;
        const coherent = sameBaseline
          ? nextLine.bbox[0] >= lastBox[2] - 2 && nextLine.bbox[0] <= lastBox[2] + Math.max(14, lineHeight * 1.6)
          : Math.min(colX1, nextLine.bbox[2]) > Math.max(colX0, nextLine.bbox[0]) - 2;
        if (!coherent) continue;

        const nextUsed = claimed?.get(j);
        const remaining = wanted.slice(read);
        let matched: { s: number; e: number; advance: number } | null = null;
        if (remaining.startsWith(more) && !intervalOverlaps(nextUsed, 0, more.length)) {
          matched = { s: 0, e: more.length, advance: more.length };
        } else if (more.startsWith(remaining) && !intervalOverlaps(nextUsed, 0, remaining.length)) {
          const okTail = remaining.length > 3 || normTokenBounds(nextLine.text).ends.includes(remaining.length);
          if (okTail) matched = { s: 0, e: remaining.length, advance: remaining.length };
        } else if (more.length >= 6 && !intervalOverlaps(nextUsed, 0, more.length)) {
          // Tolerate a small mid-cell extraction mismatch (e.g. a dropped symbol) within the same column.
          const skip = remaining.indexOf(more);
          if (skip > 0 && skip <= 36) matched = { s: 0, e: more.length, advance: skip + more.length };
        }
        if (!matched && more.length > remaining.length && remaining.length >= 2) {
          const bounds = normTokenBounds(nextLine.text);
          for (const s of bounds.starts) {
            const e = s + remaining.length;
            if (e <= more.length && bounds.ends.includes(e) && more.slice(s, e) === remaining && !intervalOverlaps(nextUsed, s, e)) {
              const subBox = part(nextLine.bbox, s, e, more.length);
              if (Math.min(colX1, subBox[2]) > Math.max(colX0, subBox[0]) - 2) {
                matched = { s, e, advance: remaining.length };
                break;
              }
            }
          }
        }
        if (!matched) continue;
        const subBox = part(nextLine.bbox, matched.s, matched.e, more.length);
        boxes.push(subBox);
        segments.push({ line: j, start: matched.s, end: matched.e });
        read += matched.advance;
        colX0 = Math.min(colX0, subBox[0]);
        colX1 = Math.max(colX1, subBox[2]);
        lastBox = subBox;
        maxLine = j;
      }

      const fullEnough =
        read >= wanted.length * 0.8 ||
        (maxLine >= endIdx && read >= Math.min(wanted.length, 12)) ||
        (boxes.length >= 2 && read >= Math.min(wanted.length, 18) && read >= wanted.length * 0.65);
      if (fullEnough) {
        const quality = read >= wanted.length ? 3 : 2;
        consider({ box: union(boxes), minLine: i, maxLine, segments }, quality);
      }
    }
  }
  return best ? (best as { match: CellLineMatch; score: number }).match : null;
}

function claimSegments(claimed: Map<number, [number, number][]>, segments: readonly { line: number; start: number; end: number }[]): void {
  for (const { line, start, end } of segments) {
    const list = claimed.get(line);
    if (list) list.push([start, end]);
    else claimed.set(line, [[start, end]]);
  }
}

function findTable(pages: PageLines[], header: string[], last: string[], from: Cursor): { at: Cursor; end: Cursor; box: Box } | null {
  const cells = header.map(norm).filter((cell) => cell.length > 0);
  const tail = last.map(norm).filter((cell) => cell.length > 0);
  if (!cells.length) return null;
  for (const at of walk(pages, from)) {
    const start = lineAt(pages, at);
    if (!start) continue;
    const text = normOf(start);
    if (!holds(text, cells[0] as string)) continue;
    // The header (or first non-empty row) must show at least half its cells nearby.
    const page = pages[at.pageIndex] as PageLines;
    const winStart = Math.max(0, at.line - 12);
    const winEnd = Math.min(page.lines.length, at.line + cells.length * 3 + 6);
    const windowLines = page.lines.slice(winStart, winEnd);
    const windowText = windowLines.map(normOf).join("|");
    const hitCount = cells.filter(
      (cell) =>
        windowText.includes(cell) ||
        (cell.length >= 6 && windowLines.some((l) => { const lt = normOf(l); return lt.length >= 6 && cell.startsWith(lt); })),
    ).length;
    if (hitCount < Math.ceil(cells.length / 2)) continue;
    let firstLine = at.line;
    // Headerless tables may have column labels sitting just above col 0 (e.g. Table S4).
    if (winStart < at.line) {
      for (let i = winStart; i < at.line; i++) {
        const lt = normOf(page.lines[i]);
        if (lt.length >= 4 && cells.slice(1).some((cell) => cell.startsWith(lt))) {
          firstLine = i;
          break;
        }
      }
    }
    // The table ends at the line that holds its last row's first cell (or the last non-footer line on the page).
    let end = page.lines.length - 1;
    // Exclude an isolated trailing page number line when the table reaches the bottom of the page.
    if (end > at.line && /^\d{1,4}$/.test(normOf(page.lines[end]))) end -= 1;
    if (tail.length) {
      const first = tail[0] as string;
      const tailMatch = matchCellInRange(page.lines, first, at.line + 1, end);
      if (tailMatch) {
        end = tailMatch.maxLine;
        const baseline = page.lines[end]?.bbox[3] ?? 0;
        while (end + 1 < page.lines.length && Math.abs((page.lines[end + 1]?.bbox[3] ?? 0) - baseline) < 2) end++;
      } else {
        for (let index = at.line + 1; index <= end; index++) {
          if (holds(normOf(page.lines[index]), first)) {
            end = index;
            const baseline = page.lines[index]?.bbox[3] ?? 0;
            while (end + 1 < page.lines.length && Math.abs((page.lines[end + 1]?.bbox[3] ?? 0) - baseline) < 2) end++;
            break;
          }
        }
      }
    } else end = Math.min(end, at.line + cells.length);
    return {
      at: { pageIndex: at.pageIndex, line: firstLine },
      end: { pageIndex: at.pageIndex, line: end },
      box: union(page.lines.slice(firstLine, end + 1).map((line) => line.bbox)),
    };
  }
  return null;
}

/** Locate a table together with every one of its cells across one or more pages. */
function locateTableCells(
  pages: PageLines[],
  table: Target,
  cells: Target[],
  from: Cursor,
  found: Map<string, Located>,
): Cursor | null {
  const byRow = new Map<number, { target: Target; col: number; wanted: string }[]>();
  for (const cell of cells) {
    const wanted = norm(cell.text.join(" "));
    if (!wanted) continue;
    const row = cell.row ?? 0;
    const list = byRow.get(row) ?? [];
    list.push({ target: cell, col: cell.col ?? list.length, wanted });
    byRow.set(row, list);
  }
  const rows = [...byRow.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, list]) => list.sort((a, b) => a.col - b.col));
  if (!rows.length) return null;

  const pickAnchor = (row: { target: Target; col: number; wanted: string }[]) => {
    const substantial = row.find((cell) => cell.wanted.length >= 8);
    if (substantial) return substantial;
    return row.reduce((best, cell) => (cell.wanted.length > best.wanted.length ? cell : best), row[0] as { target: Target; col: number; wanted: string });
  };

  interface AnchoredRow {
    row: { target: Target; col: number; wanted: string }[];
    anchor: { target: Target; col: number; wanted: string };
    pageIndex: number;
    match: CellLineMatch;
  }

  const anchored: AnchoredRow[] = [];
  let rowCursor = from;

  // Pass 1: anchor each row sequentially across pages.
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r] as { target: Target; col: number; wanted: string }[];
    const anchor = pickAnchor(row);
    let picked: { pageIndex: number; match: CellLineMatch } | null = null;
    const maxPage = anchored.length === 0 ? pages.length - 1 : Math.min(pages.length - 1, rowCursor.pageIndex + 2);
    for (let pageIndex = rowCursor.pageIndex; pageIndex <= maxPage; pageIndex++) {
      const pageLines = pages[pageIndex]?.lines ?? [];
      if (!pageLines.length) continue;
      const startLine = pageIndex === rowCursor.pageIndex ? rowCursor.line : 0;
      if (startLine >= pageLines.length) continue;
      // For the table's first anchored row, verify sibling cells or the next row also appear nearby
      // so a prose sentence mentioning a header label doesn't falsely anchor the table early.
      let probeStart = startLine;
      let probes = 0;
      while (probeStart < pageLines.length && probes < 8) {
        const candidate = matchCellInRange(pageLines, anchor.wanted, probeStart, pageLines.length - 1);
        if (!candidate) break;
        if (anchored.length === 0 && (row.length > 1 || rows.length > 1)) {
          const checkStart = Math.max(startLine, candidate.minLine - 16);
          const checkEnd = Math.min(pageLines.length - 1, candidate.maxLine + 24);
          const siblings = row.filter((c) => c !== anchor);
          const hasSibling = siblings.some((c) => matchCellInRange(pageLines, c.wanted, checkStart, checkEnd) !== null);
          const nextRowAnchor = rows[r + 1] ? pickAnchor(rows[r + 1] as { target: Target; col: number; wanted: string }[]) : null;
          const hasNext =
            nextRowAnchor !== null &&
            matchCellInRange(pageLines, nextRowAnchor.wanted, candidate.maxLine + 1, Math.min(pageLines.length - 1, candidate.maxLine + 80)) !== null;
          if (!hasSibling && !hasNext) {
            probes += 1;
            probeStart = candidate.minLine + 1;
            continue;
          }
        }
        picked = { pageIndex, match: candidate };
        break;
      }
      if (picked) break;
    }
    if (!picked) continue;
    anchored.push({ row, anchor, pageIndex: picked.pageIndex, match: picked.match });
    rowCursor = { pageIndex: picked.pageIndex, line: picked.match.maxLine + 1 };
  }

  if (!anchored.length) return null;

  // Pass 2: for each anchored row, determine its vertical band on its page and locate every cell left-to-right.
  const firstPageIndex = anchored[0]!.pageIndex;
  const firstPageBoxes: Box[] = [];
  let lastCursor: Cursor = { pageIndex: anchored[0]!.pageIndex, line: anchored[0]!.match.maxLine + 1 };
  let prevPageIndex = -1;
  let prevRowMaxY = 0;

  for (let i = 0; i < anchored.length; i++) {
    const entry = anchored[i]!;
    const page = pages[entry.pageIndex]!;
    const pageLines = page.lines;
    const prevSamePage = prevPageIndex === entry.pageIndex;
    const nextOnSamePage = anchored[i + 1]?.pageIndex === entry.pageIndex ? anchored[i + 1]! : null;

    // Lower y-bound: previous row's bottom on the same page, or strictly below the preceding cursor line.
    let bandTop: number;
    if (prevSamePage) {
      bandTop = prevRowMaxY - 2;
    } else {
      const priorLineY =
        entry.pageIndex === from.pageIndex && from.line > 0 && from.line - 1 < pageLines.length
          ? (pageLines[from.line - 1]?.bbox[3] ?? 0)
          : 0;
      bandTop = Math.max(priorLineY, entry.match.box[1] - 75);
    }
    // Upper y-bound: next row's anchor top on the same page, or end of page.
    const bandBottom = nextOnSamePage ? nextOnSamePage.match.box[1] + 2 : Number.POSITIVE_INFINITY;

    let startIdx = entry.pageIndex === from.pageIndex && !prevSamePage ? from.line : 0;
    while (startIdx < pageLines.length && (pageLines[startIdx]?.bbox[3] ?? 0) < bandTop) startIdx++;
    let endIdx = pageLines.length - 1;
    // Exclude an isolated trailing page number footer when this is the last row on the page.
    if (!nextOnSamePage && endIdx > entry.match.maxLine && /^\d{1,4}$/.test(normOf(pageLines[endIdx]))) endIdx--;
    while (endIdx > startIdx && (pageLines[endIdx]?.bbox[1] ?? 0) > bandBottom) endIdx--;
    if (startIdx > entry.match.minLine) startIdx = entry.match.minLine;
    if (endIdx < entry.match.maxLine) endIdx = entry.match.maxLine;

    const claimed = new Map<number, [number, number][]>();
    const preferredY = (entry.match.box[1] + entry.match.box[3]) / 2;
    let minX: number | undefined;
    let rowMaxY = entry.match.box[3];

    for (const cell of entry.row) {
      let cellMatch: CellLineMatch | null;
      if (cell === entry.anchor) {
        cellMatch = entry.match;
      } else {
        cellMatch = matchCellInRange(pageLines, cell.wanted, startIdx, endIdx, {
          minX,
          preferredY,
          claimed,
          maxLineGap: 45,
        });
        // Retry without minX constraint if an unusually wide/indented column slightly overlapped.
        if (!cellMatch && minX !== undefined) {
          cellMatch = matchCellInRange(pageLines, cell.wanted, startIdx, endIdx, {
            preferredY,
            claimed,
            maxLineGap: 45,
          });
        }
      }
      if (!cellMatch) continue;
      claimSegments(claimed, cellMatch.segments);
      found.set(cell.target.id, { page: page.page, box: cellMatch.box });
      if (entry.pageIndex === firstPageIndex) firstPageBoxes.push(cellMatch.box);
      minX = cellMatch.box[0] + 1;
      if (cellMatch.box[3] > rowMaxY) rowMaxY = cellMatch.box[3];
      if (
        entry.pageIndex > lastCursor.pageIndex ||
        (entry.pageIndex === lastCursor.pageIndex && cellMatch.maxLine + 1 > lastCursor.line)
      ) {
        lastCursor = { pageIndex: entry.pageIndex, line: cellMatch.maxLine + 1 };
      }
    }

    prevPageIndex = entry.pageIndex;
    prevRowMaxY = rowMaxY;
  }

  if (firstPageBoxes.length) {
    found.set(table.id, { page: pages[firstPageIndex]!.page, box: union(firstPageBoxes) });
  }
  return lastCursor;
}

/** Lines a block is looked for ahead of the previous match (blocks do not wrap around). */
const BLOCK_REACH = 240;

/** The part of a line from `start` to `end` (of `length` letters and digits), by proportion. */
function part(box: Box, start: number, end: number, length: number): Box {
  if (length <= 0 || (start <= 0 && end >= length)) return box;
  const width = box[2] - box[0];
  return [box[0] + (width * start) / length, box[1], box[0] + (width * end) / length, box[3]];
}

/** A block of text: the run of lines that spells it, starting in a line and possibly ending in one. */
function findBlock(pages: PageLines[], wanted: string, from: Cursor): { at: Cursor; end: Cursor; box: Box } | null {
  if (wanted.length < 2) return null;
  const probe = wanted.slice(0, Math.min(wanted.length, 6));
  let seen = 0;
  for (let pageIndex = from.pageIndex; pageIndex < pages.length && seen < BLOCK_REACH; pageIndex++) {
    const lines = pages[pageIndex]?.lines ?? [];
    for (let line = pageIndex === from.pageIndex ? from.line : 0; line < lines.length && seen < BLOCK_REACH; line++, seen++) {
      const text = normOf(lines[line]);
      // A short block is a line of its own; a longer one may start or sit inside a line.
      if (wanted.length < 4) {
        if (text === wanted) return { at: { pageIndex, line }, end: { pageIndex, line }, box: lines[line]?.bbox as Box };
        continue;
      }
      for (let start = text.indexOf(probe); start >= 0; start = text.indexOf(probe, start + 1)) {
        const rest = text.slice(start);
        const box = lines[line]?.bbox as Box;
        if (rest.startsWith(wanted)) {
          return { at: { pageIndex, line }, end: { pageIndex, line }, box: part(box, start, start + wanted.length, text.length) };
        }
        if (!wanted.startsWith(rest)) continue;
        const boxes = [part(box, start, text.length, text.length)];
        let read = rest.length;
        let next = line + 1;
        let last = line;
        while (read < wanted.length && next < lines.length) {
          const more = normOf(lines[next]);
          if (!more) {
            next++;
            continue;
          }
          const remaining = wanted.slice(read);
          if (remaining.startsWith(more)) {
            boxes.push(lines[next]?.bbox as Box);
            read += more.length;
          } else if (more.startsWith(remaining)) {
            boxes.push(part(lines[next]?.bbox as Box, 0, remaining.length, more.length));
            read = wanted.length;
          } else break;
          last = next++;
        }
        // Whole, or nearly; or cut by the page's end (it goes on over the page).
        if (read >= wanted.length * 0.85 || (next >= lines.length && read >= Math.min(wanted.length, 12))) {
          return { at: { pageIndex, line }, end: { pageIndex, line: last }, box: union(boxes) };
        }
      }
    }
  }
  return null;
}

/** Locate every target that can be found; the rest are absent from the map. */
export function locate(pages: PageLines[], targets: Target[]): Map<string, Located> {
  const found = new Map<string, Located>();
  // Pictures: the Markdown's pictures of a page, in order, are the page's own in reading order.
  const pictures = new Map<number, Target[]>();
  for (const target of targets) if (target.kind === "image" && target.page) pictures.set(target.page, [...(pictures.get(target.page) ?? []), target]);
  for (const [page, wanted] of pictures) {
    const boxes = [...(pages.find((layer) => layer.page === page)?.images ?? [])].sort((a, b) => (Math.abs(a[1] - b[1]) > 4 ? a[1] - b[1] : a[0] - b[0]));
    if (boxes.length !== wanted.length) continue;
    for (const [index, target] of wanted.entries()) found.set(target.id, { page, box: boxes[index] as Box });
  }
  let cursor: Cursor = { pageIndex: 0, line: 0 };
  const cellsByTable = new Map<string, Target[]>();
  for (const target of targets) {
    if (target.kind === "cell" && target.tableId) {
      const list = cellsByTable.get(target.tableId);
      if (list) list.push(target);
      else cellsByTable.set(target.tableId, [target]);
    }
  }
  for (const target of targets) {
    if (target.kind === "image" || target.kind === "cell") continue;
    if (target.kind === "block") {
      const match = findBlock(pages, norm(target.text.join(" ")), cursor);
      if (!match) continue;
      found.set(target.id, { page: pages[match.at.pageIndex]?.page ?? 1, box: match.box });
      // The next block may start in the same line.
      cursor = match.end.line > match.at.line ? match.end : match.at;
      continue;
    }
    if (target.kind === "table") {
      const tableCells = cellsByTable.get(target.id);
      if (tableCells && tableCells.length) {
        const nextCursor = locateTableCells(pages, target, tableCells, cursor, found);
        if (nextCursor) {
          cursor = nextCursor;
          continue;
        }
      }
      const match = findTable(pages, target.text, target.last ?? [], cursor);
      if (!match) continue;
      found.set(target.id, { page: pages[match.at.pageIndex]?.page ?? 1, box: match.box });
      cursor = { pageIndex: match.end.pageIndex, line: match.end.line + 1 };
      continue;
    }
    const match = findHeading(pages, norm(target.text.join(" ")), cursor);
    if (!match) continue;
    found.set(target.id, { page: pages[match.at.pageIndex]?.page ?? 1, box: match.box });
    cursor = { pageIndex: match.at.pageIndex, line: match.at.line + 1 };
  }
  return found;
}

/** The elements Compare links: headings, tables and the text blocks between them. */
export const TARGET_SELECTOR = "h1, h2, h3, h4, h5, h6, table, p, li, pre, dt, dd, img";
/** What a list item says itself, without the lists, paragraphs and code it holds (those are their own blocks). */
const OWN_SKIP = new Set(["UL", "OL", "P", "PRE", "TABLE", "BLOCKQUOTE", "DL"]);

/** A picture file's name as both versions of a result write it (`.markitai/assets/3f…9a.jpg` → `3f…9a.jpg`):
 * a PDF's pictures are named by their content, so the Base and LLM Markdown name each one alike. */
export function assetName(path: string): string {
  const bare = path.trim().replace(/^<|>$/g, "").split(/[?#]/)[0] ?? "";
  const name = bare.slice(bare.lastIndexOf("/") + 1);
  try {
    return decodeURIComponent(name);
  } catch {
    return name;
  }
}

const PAGE_MARK = /<!--\s*(?:page|Page number):\s*(\d{1,5})\s*-->/;
const PAGE_SHOT = /!\[Page (\d{1,5})\]\([^)]*\)/;
const PICTURE = /!\[([^\]]*)\]\(\s*(<[^>]*>|[^)\s]+)[^)]*\)/g;

/** The page of each picture a PDF's Markdown shows, by file name, in the order the pictures come
 * (one file may stand on several pages: identical pictures share it). A Base alt (`Image on page 3`)
 * or a page-numbered name says it; otherwise the page marker or page screenshot before it does
 * (`<!-- page: 3 -->`, `<!-- ![Page 3](…) -->`); null when nothing does. The LLM version's alt
 * texts are the model's, so its pictures often take their pages from the Base version. */
export function imagePages(markdown: string): Map<string, (number | null)[]> {
  const pages = new Map<string, (number | null)[]>();
  let page: number | null = null;
  for (const line of markdown.split("\n")) {
    const marked = PAGE_MARK.exec(line) ?? PAGE_SHOT.exec(line);
    if (marked) page = Number(marked[1]);
    for (const [whole, alt, path] of line.matchAll(PICTURE)) {
      if (PAGE_SHOT.test(whole)) continue;
      const name = assetName(path ?? "");
      if (!name) continue;
      const own = /^(?:Image|Chart) on page (\d{1,5})$/.exec((alt ?? "").trim()) ?? /\.pdf-(\d{1,5})-\d+\.[a-z0-9]+$/i.exec(name);
      pages.set(name, [...(pages.get(name) ?? []), own ? Number(own[1]) : page]);
    }
  }
  return pages;
}

/** How many of a version's pictures it gives no page (see imagePages). */
export function unplacedPictures(pages: Map<string, (number | null)[]>): number {
  let count = 0;
  for (const list of pages.values()) count += list.filter((page) => page === null).length;
  return count;
}

/** Gives each rendered picture without a page (`data-page`) the page `pages` names for its file, in
 * order; `fallback` (the Base version's) fills the ones `pages` leaves open. */
export function placePictures(root: ParentNode, pages: Map<string, (number | null)[]>, fallback?: Map<string, (number | null)[]>): void {
  const seen = new Map<string, number>();
  for (const image of root.querySelectorAll<HTMLElement>("img[data-asset]")) {
    const name = assetName(image.dataset.asset ?? "");
    const index = seen.get(name) ?? 0;
    seen.set(name, index + 1);
    if (image.dataset.page) continue;
    const page = pages.get(name)?.[index] ?? fallback?.get(name)?.[index] ?? null;
    if (page !== null && page >= 1) image.dataset.page = String(page);
  }
}

const RAW_FOOTNOTE_REF = /\[\^[A-Za-z0-9_-]{1,64}\]/g;
const BRACKETED_CITE_TEXT = /^\[(?:\d+|note\s*\d+|註\s*\d+|注\s*\d+|[a-z])\]$/i;

function isFootnoteSup(node: Element): boolean {
  if (node.getAttribute?.("role") === "doc-noteref") return true;
  if (node.tagName !== "SUP") return false;
  if (
    (node.classList?.contains?.("fn-ref") ?? false) ||
    (node.classList?.contains?.("reference") ?? false) ||
    (node.id?.startsWith("cite_ref") ?? false) ||
    (node.id?.startsWith("fnref") ?? false)
  ) {
    return true;
  }
  if (typeof node.querySelector === "function") {
    const link = node.querySelector('a[href^="#fn"], a[href^="#cite_note"], a[role="doc-noteref"]');
    if (link) return true;
  }
  const text = (node.textContent ?? "").trim();
  return BRACKETED_CITE_TEXT.test(text);
}

/** Element text excluding footnote/citation superscript markers (`[^1]`, `[註 1]`, `[1]`),
 * while preserving literal footnote-like text inside `<code>` and `<pre>` elements,
 * so Wikipedia and academic headings, paragraphs, lists and table cells match cleanly
 * between original HTML and rendered Markdown. */
export function textWithoutFootnotes(element: Element, ownOnly = false): string {
  if (element.tagName === "PRE" || element.tagName === "CODE") {
    return element.textContent ?? "";
  }
  if (!element.childNodes || element.childNodes.length === 0) {
    return (element.textContent ?? "").replace(RAW_FOOTNOTE_REF, "");
  }
  const parts: string[] = [];
  const walkNode = (parent: Node, inCode: boolean) => {
    for (const node of parent.childNodes ?? []) {
      if (node.nodeType === 3) {
        const value = node.nodeValue ?? "";
        parts.push(inCode ? value : value.replace(RAW_FOOTNOTE_REF, ""));
      } else if (node.nodeType === 1) {
        const el = node as Element;
        if (ownOnly && OWN_SKIP.has(el.tagName)) continue;
        if (!inCode && isFootnoteSup(el)) continue;
        const nextCode = inCode || el.tagName === "CODE" || el.tagName === "PRE";
        if (nextCode && (!el.childNodes || el.childNodes.length === 0)) {
          parts.push(el.textContent ?? "");
        } else {
          walkNode(el, nextCode);
        }
      }
    }
  };
  walkNode(element, false);
  return parts.join("");
}

/** Headings, tables and text blocks of a rendered Markdown body, in document order, with stable ids. */
export function targetsOf(root: ParentNode): { element: HTMLElement; target: Target }[] {
  const result: { element: HTMLElement; target: Target }[] = [];
  let index = 0;
  for (const element of root.querySelectorAll<HTMLElement>(TARGET_SELECTOR)) {
    if (element.tagName === "TABLE") {
      const table = element as HTMLTableElement;
      const headRows = table.tHead ? [...table.tHead.rows] : [];
      const bodyRows = [...table.tBodies].flatMap((body) => [...body.rows]);
      const allRows = headRows.length || bodyRows.length ? [...headRows, ...bodyRows] : [...table.rows];
      const rowTexts = (row: HTMLTableRowElement | undefined) => (row ? [...row.cells].map((cell) => textWithoutFootnotes(cell)) : []);
      const hasContent = (cells: string[]) => cells.some((cell) => norm(cell).length > 0);
      const nonEmptyRows = allRows.filter((row) => hasContent(rowTexts(row)));
      const firstRow = nonEmptyRows[0] ?? allRows[0];
      const lastRow = nonEmptyRows[nonEmptyRows.length - 1] ?? bodyRows[bodyRows.length - 1];
      const tableId = `t${index++}`;
      result.push({
        element,
        target: {
          id: tableId,
          kind: "table",
          text: rowTexts(firstRow),
          last: rowTexts(lastRow),
        },
      });
      for (const [rowIndex, row] of nonEmptyRows.entries()) {
        for (const [colIndex, cell] of [...row.cells].entries()) {
          const text = textWithoutFootnotes(cell);
          if (!norm(text)) continue;
          result.push({
            element: cell,
            target: {
              id: `t${index++}`,
              kind: "cell",
              text: [text],
              tableId,
              row: rowIndex,
              col: colIndex,
            },
          });
        }
      }
    } else if (/^H[1-6]$/.test(element.tagName)) result.push({ element, target: { id: `t${index++}`, kind: "heading", text: [textWithoutFootnotes(element)] } });
    else if (element.tagName === "IMG") {
      const page = Number(element.dataset.page);
      const src = element.getAttribute("src") ?? "";
      result.push({ element, target: { id: `t${index++}`, kind: "image", text: [element.getAttribute("alt") ?? ""], ...(page >= 1 ? { page } : {}), ...(/^https:/i.test(src) ? { src } : {}) } });
    }
    else {
      // A block inside a table or footnote definition is not a standalone body block.
      if (element.closest?.("table")) continue;
      if (element.classList?.contains?.("fn-def") || element.closest?.(".fn-def")) continue;
      const text = element.tagName === "LI" ? textWithoutFootnotes(element, true) : textWithoutFootnotes(element);
      if (norm(text).length < 2) continue;
      result.push({ element, target: { id: `t${index++}`, kind: "block", text: [text] } });
    }
  }
  return result;
}

/** HTML originals: headings pair by text in order, tables by position. */
export function pairElements(markdown: { element: HTMLElement; target: Target }[], original: ParentNode): Map<string, HTMLElement> {
  const pairs = new Map<string, HTMLElement>();
  const headings = [...original.querySelectorAll<HTMLElement>("h1, h2, h3, h4, h5, h6")];
  const tables = [...original.querySelectorAll<HTMLElement>("table")];
  let headingFrom = 0;
  let tableIndex = 0;
  for (const { target } of markdown) {
    if (target.kind === "block" || target.kind === "image" || target.kind === "cell") continue;
    if (target.kind === "table") {
      const table = tables[tableIndex++];
      if (table) pairs.set(target.id, table);
      continue;
    }
    const wanted = norm(target.text.join(" "));
    if (!wanted) continue;
    for (let index = headingFrom; index < headings.length; index++) {
      const heading = headings[index];
      if (heading && norm(textWithoutFootnotes(heading)) === wanted) {
        pairs.set(target.id, heading);
        headingFrom = index + 1;
        break;
      }
    }
  }
  return pairs;
}

/** One element of a framed web page, as the matcher reads it. */
export interface PageBlock {
  /** Lower-case tag name. */
  tag: string;
  /** The words it shows itself (a list item without its nested lists). */
  text: string;
  /** A picture's resolved address. */
  src?: string;
  /** A picture too small to stand for one of the Markdown's (an icon, an avatar). */
  small?: boolean;
}

/** Pictures narrower or lower than this (CSS pixels) are a page's furniture, not its content. */
const SMALL_PICTURE = 48;

/** A picture's size as the page states it, when it does. */
function statedSmall(element: Element): boolean {
  const width = Number(element.getAttribute("width"));
  const height = Number(element.getAttribute("height"));
  return (width > 0 && width < SMALL_PICTURE) || (height > 0 && height < SMALL_PICTURE);
}

/** Blocks read in the page when its screenshots were taken (contract v1.14 `…/original/blocks`). */
export function shotBlocks(blocks: { tag: string; text: string; src?: string; bbox: Box }[]): PageBlock[] {
  return blocks.map(({ tag, text, src, bbox }) => {
    const small = tag === "img" && (bbox[2] - bbox[0] < SMALL_PICTURE || bbox[3] - bbox[1] < SMALL_PICTURE);
    return { tag, text, ...(src !== undefined ? { src } : {}), ...(small ? { small } : {}) };
  });
}

/** One box of the page (CSS pixels) on the screenshots it was cut into, top to bottom: the
 * screenshot it starts on and the box there, in that screenshot's pixels, clipped to it. */
export function onShots(box: Box, pageWidth: number, shots: { width: number; height: number }[]): Located | null {
  const first = shots[0];
  if (!first || pageWidth <= 0) return null;
  const scale = first.width / pageWidth;
  let top = 0;
  for (const [index, shot] of shots.entries()) {
    const bottom = top + shot.height;
    const y0 = box[1] * scale;
    if (y0 < bottom) {
      return {
        page: index + 1,
        box: [box[0] * scale, Math.max(0, y0 - top), Math.min(shot.width, box[2] * scale), Math.min(shot.height, box[3] * scale - top)],
      };
    }
    top = bottom;
  }
  return null;
}

/** The frame's elements a block of the Markdown can stand for, in document order. */
export const PAGE_BLOCKS = "h1, h2, h3, h4, h5, h6, p, li, pre, dt, dd, td, th, blockquote, figcaption, caption, summary, table, img, div, section, article";
/** Containers count only for the words they hold directly (a page that writes paragraphs as `<div>`s). */
const CONTAINERS = new Set(["div", "section", "article", "blockquote", "td", "th", "li", "dd"]);

/** A framed page's candidate blocks; `limit` bounds the work on a huge page. */
export function pageBlocks(root: ParentNode, limit = 20_000): { element: Element; block: PageBlock }[] {
  const result: { element: Element; block: PageBlock }[] = [];
  const bare: { element: Element; block: PageBlock }[] = [];
  for (const element of root.querySelectorAll(`${PAGE_BLOCKS}, [data-markitai-para]`)) {
    if (result.length >= limit) break;
    const rawTag = element.tagName.toLowerCase();
    const tag = element.hasAttribute?.("data-markitai-para") ? "p" : rawTag;
    if (tag === "img") {
      const block: PageBlock = { tag, text: element.getAttribute("alt") ?? "", src: (element as HTMLImageElement).src || element.getAttribute("src") || "" };
      if (statedSmall(element)) block.small = true;
      result.push({ element, block });
      continue;
    }
    // Text in a hidden part of the page (menus, templates) is no match for what the reader sees.
    if (element.closest("script, style, template, noscript, [hidden], nav, header > nav")) continue;
    // A multi-paragraph `white-space: pre-wrap` container normalized into per-paragraph
    // `<p data-markitai-para>` blocks is represented by those individual paragraphs.
    if (element.hasAttribute?.("data-markitai-paras-split")) continue;
    const text =
      CONTAINERS.has(tag) && tag !== "td" && tag !== "th"
        ? textWithoutFootnotes(element, true)
        : textWithoutFootnotes(element);
    if (tag === "div" || tag === "section" || tag === "article") {
      // Only a container whose own words make a block (no block children holding them).
      if (norm(text).length < 8) continue;
    }
    result.push({ element, block: { tag, text } });
    if (tag === "td" || tag === "th") for (const run of bareRuns(element)) bare.push({ element: run.element, block: { tag: "p", text: run.text } });
  }
  if (!bare.length) return result;
  // In document order again: a run stands between the blocks around it.
  return [...result, ...bare].sort((a, b) => (a.element === b.element ? 0 : a.element.compareDocumentPosition(b.element) & 4 ? -1 : 1));
}

/** What ends a run of bare text in a cell that lays out blocks. */
export const BLOCK_CHILDREN = "h1, h2, h3, h4, h5, h6, p, ul, ol, dl, pre, blockquote, table, details, figure, hr, div, section, article";

/** Text a layout cell holds directly between its blocks (a comment that ends in a bare line after a
 * `</details>`), each run standing at its first inline element. Without it the Markdown's paragraph
 * would pair with a later one that reads the same, and all that follows with it. */
function bareRuns(cell: Element): { element: Element; text: string }[] {
  const isBlock = (node: Node) => node.nodeType === 1 && ((node as Element).matches(BLOCK_CHILDREN) || (node as Element).querySelector(BLOCK_CHILDREN) !== null);
  const nodes = [...cell.childNodes];
  if (!nodes.some(isBlock)) return [];
  const runs: { element: Element; text: string }[] = [];
  let element: Element | null = null;
  let text = "";
  const end = () => {
    if (element && norm(text).length >= 8) runs.push({ element, text });
    element = null;
    text = "";
  };
  for (const node of nodes) {
    if (isBlock(node)) end();
    else if (node.nodeType === 3) text += node.nodeValue ?? "";
    else if (node.nodeType === 1) {
      element ??= node as Element;
      text += textWithoutFootnotes(node as Element);
    }
  }
  end();
  return runs;
}

const HEADING = /^h[1-6]$/;

/**
 * Pair the Markdown's targets with a framed web page's blocks, in document order: a heading with a
 * heading that reads the same, a paragraph, list item or code block with the block that spells it
 * (the same words, or the page's block holding them, or the start of them when the page splits a
 * paragraph), a table with the page's tables in order, a picture with the page's picture of the same
 * address (else the same description). Each search starts after the previous match and falls back to
 * the whole page once, so one block the page moved does not lose the rest. Returns target id → block index.
 */
export function pairBlocks(targets: Target[], blocks: PageBlock[]): Map<string, number> {
  const pairs = new Map<string, number>();
  const words = blocks.map((block) => (block.tag === "img" ? "" : norm(block.text)));
  const used = new Set<number>();
  let cursor = 0;
  const search = (test: (index: number) => boolean): number => {
    for (const [from, to] of [
      [cursor, blocks.length],
      [0, cursor],
    ] as const) {
      for (let index = from; index < to; index++) if (!used.has(index) && test(index)) return index;
    }
    return -1;
  };
  for (const target of targets) {
    if (target.kind === "cell") continue;
    let found = -1;
    if (target.kind === "table") {
      const cells = target.text.map(norm).filter((cell) => cell.length >= 2);
      if (cells.length > 0) {
        found = search((index) => blocks[index]?.tag === "table" && cells.every((cell) => (words[index] ?? "").includes(cell)));
      }
      if (found < 0) found = search((index) => blocks[index]?.tag === "table");
    } else if (target.kind === "image") {
      const src = target.src;
      const alt = norm(target.text.join(" "));
      found = src ? search((index) => blocks[index]?.tag === "img" && blocks[index]?.src === src) : -1;
      if (found < 0 && alt.length >= 2) found = search((index) => blocks[index]?.tag === "img" && norm(blocks[index]?.text ?? "") === alt);
    } else {
      const wanted = norm(target.text.join(" "));
      if (wanted.length < 2) continue;
      const heading = target.kind === "heading";
      // The same words; for a heading a heading first.
      if (heading) found = search((index) => HEADING.test(blocks[index]?.tag ?? "") && words[index] === wanted);
      if (found < 0) found = search((index) => words[index] === wanted);
      // The smallest block that holds them (the page wraps a paragraph with more, or sets two of
      // the Markdown's list items in one paragraph, or puts a multi-paragraph post inside a single
      // `white-space: pre-wrap` div such as X's `tweetText`): allow a higher cap for leaf text
      // blocks while still preventing a huge `<section>`/`<article>` wrapper from matching.
      if (found < 0 && wanted.length >= 6) {
        let best = -1;
        const baseMost = wanted.length * 4 + 400;
        for (const [from, to] of [
          [Math.max(0, cursor - 1), blocks.length],
          [0, Math.max(0, cursor - 1)],
        ] as const) {
          for (let index = from; index < to; index++) {
            const text = words[index] ?? "";
            const tag = blocks[index]?.tag ?? "";
            const leafText = tag === "div" || tag === "p" || tag === "pre";
            const most = leafText ? Math.max(baseMost, 3200) : baseMost;
            if (text.length < wanted.length || text.length > most || !text.includes(wanted)) continue;
            if (best < 0 || text.length < (words[best] ?? "").length) best = index;
            if (text.length < wanted.length * 1.5) break;
          }
          if (best >= 0) break;
        }
        found = best;
      }
      // The block the paragraph starts with (the page split it in two).
      if (found < 0 && wanted.length >= 12) found = search((index) => (words[index]?.length ?? 0) >= Math.max(8, wanted.length / 2) && wanted.startsWith(words[index] ?? "\u0000"));
    }
    if (found < 0) continue;
    pairs.set(target.id, found);
    used.add(found);
    if (found >= cursor) cursor = found + 1;
  }
  // Pictures the Markdown names otherwise (a downloaded copy, a description a model wrote): the
  // page's own pictures, in order, between the blocks paired before and after them.
  const anchor = (from: number, step: number): number | undefined => {
    for (let index = from; index >= 0 && index < targets.length; index += step) {
      const target = targets[index] as Target;
      const at = target.kind === "table" ? undefined : pairs.get(target.id);
      if (at !== undefined) return at;
    }
    return undefined;
  };
  for (const [position, target] of targets.entries()) {
    if (target.kind !== "image" || pairs.has(target.id)) continue;
    const low = anchor(position - 1, -1) ?? -1;
    const high = anchor(position + 1, 1) ?? blocks.length;
    for (let index = low + 1; index < high; index++) {
      const block = blocks[index];
      if (block?.tag !== "img" || block.small || used.has(index)) continue;
      pairs.set(target.id, index);
      used.add(index);
      break;
    }
  }
  return pairs;
}

/** What a web page's Compare can show (contract v1.14 `capture`): the kept page, its screenshots, or
 * neither; `failed` says why nothing usable was kept (a check page, a blank page) when that is known. */
export interface WebViews {
  page: boolean;
  shot: boolean;
  failed: CaptureQuality | null;
}

const usable = (quality: CaptureQuality | null | undefined) => !quality || quality.state === "ok";

export function webViews(descriptor: Pick<OriginalDescriptor, "kind" | "view" | "page_count" | "capture">): WebViews {
  const kept = descriptor.kind === "html" && typeof descriptor.view === "string";
  const shots = descriptor.page_count > 0 && (descriptor.kind === "html" || descriptor.kind === "screenshots");
  const page = kept && usable(descriptor.capture?.page);
  const shot = shots && usable(descriptor.capture?.screenshot);
  const quality = descriptor.capture ?? null;
  const failed = page || shot ? null : ((kept && !usable(quality?.page) ? quality?.page : null) ?? (shots && !usable(quality?.screenshot) ? quality?.screenshot : null) ?? null);
  return { page, shot, failed };
}

/** Whether Compare should auto-capture a URL's web preview snapshot on demand. */
export function shouldAutoCaptureOriginal(
  url: string | null,
  descriptor: Pick<OriginalDescriptor, "kind" | "reason"> | null,
  supported: boolean,
  attempted: boolean,
): boolean {
  return (
    url !== null &&
    supported &&
    !attempted &&
    descriptor !== null &&
    descriptor.kind === "none" &&
    descriptor.reason === "not_kept"
  );
}
