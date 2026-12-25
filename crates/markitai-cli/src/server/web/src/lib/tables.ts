// Large tables. Parsing and drawing a 20,000-row table blocks the page for
// seconds, so the preview parses only the first rows of every long GFM table:
// the Markdown is cut before it reaches the parser, a marker paragraph takes
// the place of the rest, and the renderer turns the marker into a caption with
// "Show all rows". The download and the Source tab keep every row.

export const ROW_LIMIT = 500;
/** Rows drawn per step when the reader asks for the whole table. */
export const ROW_CHUNK = 250;
export const MARKER = "markitai-table-cap-";

export interface CappedTable {
  /** Header, delimiter and every data row, as written. */
  head: string[];
  rows: string[];
  /** Data rows in the whole table. */
  total: number;
}

const DELIMITER = /^\s{0,3}\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const FENCE = /^\s{0,3}(`{3,}|~{3,})/;

const hasPipe = (line: string) => line.includes("|");

/** Characters that end a line for the parser's row pattern but not for its line splitting: inside a row they
 * end the table there and the rest of it becomes one paragraph (U+2028, U+2029). Vertical tab and NEL are a
 * manual line break in some exports; they all read as a line break inside a cell. */
const CELL_BREAK = /[\u2028\u2029\u000b\u0085]/g;

/** The cells a table row holds: its unescaped pipes outside code spans, less the outer ones. */
export function rowCells(line: string): number {
  const text = line.trim();
  let pipes = 0;
  let code = 0;
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    if (char === "\\") index++;
    else if (char === "`") {
      let run = 1;
      while (text[index + run] === "`") run++;
      code = code === 0 ? run : code === run ? 0 : code;
      index += run - 1;
    } else if (char === "|" && code === 0) pipes++;
  }
  const leading = text.startsWith("|") ? 1 : 0;
  const trailing = text.length > 1 && text.endsWith("|") && !text.endsWith("\\|") ? 1 : 0;
  return pipes - leading - trailing + 1;
}

/**
 * A table that a line break inside a cell broke, put back together for the parser (v1.16): converters should
 * write `<br>` there, but a raw break still reaches it. Inside a table a line separator becomes `<br>`; in a table
 * whose rows start with `|`, a row that is still open (fewer cells than its header, or no closing `|` where the
 * header has one) takes the lines that follow and do not start with `|` as the rest of its last cell, joined by
 * `<br>` (one blank line between them too, when the line after it closes the row). The following rows then stay
 * rows of the same table. Fenced code is left alone; the Source view keeps the text as written.
 */
export function repairTables(markdown: string): string {
  if (!markdown.includes("|")) return markdown;
  const lines = markdown.split("\n");
  const out: string[] = [];
  let fence: string | null = null;
  let changed = false;
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index] as string;
    const opened = FENCE.exec(line);
    if (fence !== null) {
      out.push(line);
      if (opened && opened[1]?.[0] === fence[0] && (opened[1]?.length ?? 0) >= fence.length) fence = null;
      continue;
    }
    if (opened) {
      fence = opened[1] ?? "```";
      out.push(line);
      continue;
    }
    const next = lines[index + 1];
    if (!hasPipe(line) || next === undefined || !DELIMITER.test(next) || !hasPipe(next)) {
      out.push(line);
      continue;
    }
    const clean = (text: string) => {
      const value = text.replace(CELL_BREAK, "<br>");
      if (value !== text) changed = true;
      return value;
    };
    const head = clean(line);
    const columns = rowCells(head);
    const leading = head.trim().startsWith("|");
    const closing = head.trim().endsWith("|");
    out.push(head, next);
    let at = index + 2;
    while (at < lines.length) {
      let row = lines[at] as string;
      if (row.trim() === "" || !hasPipe(row)) break;
      row = clean(row);
      at++;
      if (leading) {
        const open = () => rowCells(row) < columns || (closing && !row.trim().endsWith("|"));
        while (open() && at < lines.length) {
          const following = lines[at] as string;
          if (following.trim() !== "" && !following.trimStart().startsWith("|")) {
            row = `${row.trimEnd()}<br>${clean(following.trim())}`;
            at++;
            changed = true;
            continue;
          }
          const after = lines[at + 1];
          if (following.trim() === "" && after !== undefined && after.trim() !== "" && !after.trimStart().startsWith("|") && (after.trimEnd().endsWith("|") || (lines[at + 2] ?? "").trimStart().startsWith("|"))) {
            row = `${row.trimEnd()}<br>${clean(after.trim())}`;
            at += 2;
            changed = true;
            continue;
          }
          break;
        }
      }
      out.push(row);
    }
    index = at - 1;
  }
  return changed ? out.join("\n") : markdown;
}

/** Cut every table over `limit` data rows; returns the cut Markdown and the tables, by marker index. */
export function capTables(markdown: string, limit = ROW_LIMIT): { markdown: string; tables: CappedTable[] } {
  // Fast path: short documents cannot hold a long table.
  if (markdown.length < limit * 4) return { markdown, tables: [] };
  const lines = markdown.split("\n");
  const out: string[] = [];
  const tables: CappedTable[] = [];
  let fence: string | null = null;
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index] as string;
    const opened = FENCE.exec(line);
    if (fence !== null) {
      out.push(line);
      if (opened && opened[1]?.[0] === fence[0] && (opened[1]?.length ?? 0) >= fence.length) fence = null;
      continue;
    }
    if (opened) {
      fence = opened[1] ?? "```";
      out.push(line);
      continue;
    }
    const next = lines[index + 1];
    if (!hasPipe(line) || next === undefined || !DELIMITER.test(next) || !hasPipe(next)) {
      out.push(line);
      continue;
    }
    // A table: header, delimiter, then rows until a blank line or a line without a pipe.
    let end = index + 2;
    while (end < lines.length && (lines[end] as string).trim() !== "" && hasPipe(lines[end] as string)) end++;
    const rows = lines.slice(index + 2, end);
    if (rows.length > limit) {
      out.push(line, next, ...rows.slice(0, limit), "", `${MARKER}${tables.length}`, "");
      tables.push({ head: [line, next], rows, total: rows.length });
    } else out.push(line, next, ...rows);
    index = end - 1;
  }
  return { markdown: out.join("\n"), tables };
}

/** The Markdown of one slice of a capped table's rows, with its header, for drawing in steps. */
export function tableSlice(table: CappedTable, from: number, to: number): string {
  return [...table.head, ...table.rows.slice(from, to)].join("\n");
}

/** A cell that reads as a number: right-aligned in tabular figures. */
export const NUMERIC = /^[-+−]?(?:[$€£¥]\s?)?\d[\d,.\s]*(?:%|[kKmMbB])?$/;

/** Keep the columns as wide as they are now, so adding rows lays out only the new ones. */
export function freezeColumns(table: HTMLTableElement): void {
  const head = table.tHead?.rows[0] ?? table.rows[0];
  if (!head || table.classList.contains("is-frozen")) return;
  const widths = [...head.cells].map((cell) => cell.getBoundingClientRect().width);
  widths.forEach((width, index) => {
    const cell = head.cells[index];
    if (cell) cell.style.width = `${Math.ceil(width)}px`;
  });
  table.style.width = `${Math.ceil(table.getBoundingClientRect().width)}px`;
  table.classList.add("is-frozen");
}

/** Release frozen column widths so wrapped cells can reflow cleanly to the viewport. */
export function unfreezeColumns(table: HTMLTableElement): void {
  if (!table.classList.contains("is-frozen")) return;
  table.classList.remove("is-frozen");
  table.style.removeProperty("width");
  const head = table.tHead?.rows[0] ?? table.rows[0];
  if (head) for (const cell of head.cells) cell.style.removeProperty("width");
}

/** True when switching between wrapped and single-line cells measurably changes a table's layout. */
export function needsWrapToggle(wrapW: number, wrapH: number, nowrapW: number, nowrapH: number): boolean {
  return nowrapW > wrapW + 2 || wrapH > nowrapH + 2;
}

/** Measure whether this table's wrap toggle changes its layout at its current container width. */
export function syncTableWrapNeed(frame: HTMLElement): void {
  const scroller = frame.querySelector<HTMLElement>(":scope > .table-scroll");
  const table = scroller?.querySelector<HTMLTableElement>(":scope > table");
  if (!scroller || !table) return;
  const width = Math.round(scroller.clientWidth);
  if (width <= 0) return;
  if (frame.dataset.wrapWidth === String(width)) return;
  frame.dataset.wrapWidth = String(width);

  const wasWrapped = scroller.classList.contains("is-wrapped");
  if (table.classList.contains("is-frozen")) {
    frame.classList.toggle("can-wrap", scroller.scrollWidth > scroller.clientWidth + 2);
    return;
  }
  if (!wasWrapped && scroller.scrollWidth <= scroller.clientWidth + 2) {
    frame.classList.remove("can-wrap");
    return;
  }

  const prevScrollLeft = scroller.scrollLeft;
  const prevScrollTop = scroller.scrollTop;
  let wrapW: number;
  let wrapH: number;
  let nowrapW: number;
  let nowrapH: number;
  if (wasWrapped) {
    wrapW = table.scrollWidth;
    wrapH = table.scrollHeight;
    scroller.classList.remove("is-wrapped");
    nowrapW = table.scrollWidth;
    nowrapH = table.scrollHeight;
    scroller.classList.add("is-wrapped");
  } else {
    nowrapW = table.scrollWidth;
    nowrapH = table.scrollHeight;
    scroller.classList.add("is-wrapped");
    wrapW = table.scrollWidth;
    wrapH = table.scrollHeight;
    scroller.classList.remove("is-wrapped");
  }
  scroller.scrollLeft = prevScrollLeft;
  scroller.scrollTop = prevScrollTop;

  frame.classList.toggle("can-wrap", needsWrapToggle(wrapW, wrapH, nowrapW, nowrapH));
}

interface PlacedCell {
  cell: HTMLTableCellElement;
  col: number;
  colSpan: number;
}

function readSpan(cell: HTMLTableCellElement, attr: "colspan" | "rowspan", allowZero: boolean): number {
  const rawAttr = typeof cell.getAttribute === "function" ? cell.getAttribute(attr) : null;
  if (rawAttr !== null) {
    const parsed = Number.parseInt(rawAttr, 10);
    if (Number.isFinite(parsed)) {
      if (allowZero && parsed === 0) return 0;
      if (parsed >= 1) return parsed;
    }
  }
  const prop = attr === "colspan" ? cell.colSpan : cell.rowSpan;
  if (typeof prop === "number" && Number.isFinite(prop)) {
    if (allowZero && prop === 0) return 0;
    if (prop >= 1) return Math.floor(prop);
  }
  return 1;
}

/** Map each row's cells to their true visual grid column range across `rowspan`/`colspan`. */
function placeSection(rows: readonly HTMLTableRowElement[]): { placed: PlacedCell[][]; width: number } {
  const occupied: boolean[][] = [];
  const placed: PlacedCell[][] = [];
  let width = 0;
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r]!;
    const gridRow = (occupied[r] ??= []);
    const rowPlaced: PlacedCell[] = [];
    let col = 0;
    for (const cell of [...row.cells]) {
      while (gridRow[col]) col++;
      const colSpan = readSpan(cell, "colspan", false);
      const rawRowSpan = readSpan(cell, "rowspan", true);
      const rowSpan = rawRowSpan === 0 ? rows.length - r : Math.min(rawRowSpan, rows.length - r);
      rowPlaced.push({ cell, col, colSpan });
      for (let dr = 0; dr < rowSpan; dr++) {
        const occ = (occupied[r + dr] ??= []);
        for (let dc = 0; dc < colSpan; dc++) occ[col + dc] = true;
      }
      col += colSpan;
    }
    if (col > width) width = col;
    placed.push(rowPlaced);
  }
  return { placed, width };
}

/** Mark the visual columns whose filled data cells are all numeric (respecting `rowspan`/`colspan`). */
export function markNumericColumns(table: HTMLTableElement, sample = 200): void {
  const bodySections = [...table.tBodies].map((body) => placeSection([...body.rows]));
  const bodyRows = bodySections.flatMap((section) => section.placed);
  if (!bodyRows.length) return;
  const sampled = bodyRows.slice(0, sample);
  const width = Math.max(0, ...bodySections.map((section) => section.width));
  const filled = new Array<number>(width).fill(0);
  const numbers = new Array<number>(width).fill(0);
  for (const row of sampled) {
    for (const { cell, col, colSpan } of row) {
      if (colSpan !== 1 || cell.tagName === "TH") continue;
      const text = cell.textContent?.trim() ?? "";
      if (!text) continue;
      filled[col] = (filled[col] ?? 0) + 1;
      if (NUMERIC.test(text)) numbers[col] = (numbers[col] ?? 0) + 1;
    }
  }
  const numeric = filled.map((count, col) => count > 0 && numbers[col] === count);
  const allNumeric = (col: number, colSpan: number): boolean => {
    for (let c = col; c < col + colSpan; c++) {
      if (!numeric[c]) return false;
    }
    return colSpan > 0;
  };
  const markPlaced = (rows: readonly PlacedCell[][], isHeaderSection: boolean) => {
    for (const row of rows) {
      for (const { cell, col, colSpan } of row) {
        if (!allNumeric(col, colSpan)) continue;
        if (!isHeaderSection && colSpan > 1 && cell.tagName !== "TH") {
          const text = cell.textContent?.trim() ?? "";
          if (text && !NUMERIC.test(text)) continue;
        }
        cell.classList.add("num");
      }
    }
  };
  if (table.tHead?.rows.length) markPlaced(placeSection([...table.tHead.rows]).placed, true);
  for (const section of bodySections) markPlaced(section.placed, false);
  if (table.tFoot?.rows.length) markPlaced(placeSection([...table.tFoot.rows]).placed, false);
}
