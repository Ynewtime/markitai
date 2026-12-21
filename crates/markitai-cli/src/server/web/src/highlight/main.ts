// Code highlighting for the preview, built as its own file (`/ui/highlight.js`)
// and loaded only when a rendered result contains code blocks. A small
// tokenizer per language family colours comments, strings, numbers, keywords,
// types and calls; the text itself is never reparsed as HTML (spans are built
// with textContent), so highlighting cannot change what the sanitizer allowed.

interface ScanState {
  noBracketUntil: number;
  noParenUntil: number;
}
type Matcher = RegExp | ((text: string, index: number, state: ScanState) => number);
type Rule = [cls: string, pattern: Matcher];

const MAX_LINK_SPAN = 512;

/** Bounded, linear-time Markdown inline link scanner (`[label](target)`).
 * Rejects nested unclosed `[` and records line-end bounds when no `]` or `)` exists
 * on the current line so adversarial inputs like `[[[[...` or `[a]([a](...` stay O(n). */
function matchMarkdownLink(text: string, index: number, state: ScanState): number {
  if (text.charCodeAt(index) !== 91 /* [ */) return 0;
  if (index < state.noBracketUntil) return 0;
  const labelLimit = Math.min(text.length, index + 1 + MAX_LINK_SPAN);
  let closeBracket = -1;
  for (let i = index + 1; i < labelLimit; i++) {
    const ch = text.charCodeAt(i);
    if (ch === 10 /* \n */) {
      state.noBracketUntil = i;
      return 0;
    }
    if (ch === 91 /* [ */) return 0;
    if (ch === 93 /* ] */) {
      closeBracket = i;
      break;
    }
  }
  if (closeBracket <= index + 1) return 0;
  if (text.charCodeAt(closeBracket + 1) !== 40 /* ( */) return 0;
  const targetStart = closeBracket + 2;
  if (targetStart < state.noParenUntil) return 0;
  const targetLimit = Math.min(text.length, targetStart + MAX_LINK_SPAN);
  let parenDepth = 0;
  for (let j = targetStart; j < targetLimit; j++) {
    const ch = text.charCodeAt(j);
    if (ch === 10 /* \n */) {
      state.noParenUntil = j;
      return 0;
    }
    if (ch === 40 /* ( */) {
      parenDepth++;
      if (parenDepth > 2) return 0;
    } else if (ch === 41 /* ) */) {
      if (parenDepth === 0) {
        return j > targetStart ? j - index + 1 : 0;
      }
      parenDepth--;
    }
  }
  return 0;
}

const words = (list: string) => new RegExp(`\\b(?:${list.trim().split(/\s+/).join("|")})\\b`, "y");

const NUMBER: Rule = ["n", /\b(?:0x[\da-f_]+|0b[01_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:e[+-]?\d+)?)[a-z]*\b/iy];
const DQ: Rule = ["s", /"(?:[^"\\\n]|\\.)*"?/y];
const SQ: Rule = ["s", /'(?:[^'\\\n]|\\.)*'?/y];
const BT: Rule = ["s", /`(?:[^`\\]|\\[\s\S])*`?/y];
const SLASH_COMMENT: Rule = ["c", /\/\/[^\n]*/y];
const BLOCK_COMMENT: Rule = ["c", /\/\*[\s\S]*?(?:\*\/|$)/y];
const HASH_COMMENT: Rule = ["c", /#[^\n]*/y];
const CALL: Rule = ["f", /\b[a-z_$][\w$]*(?=\s*\()/iy];
const TYPE: Rule = ["t", /\b[A-Z][\w$]*\b/y];
const CONST: Rule = ["k", /\b(?:true|false|null|undefined|None|True|False|nil|NaN)\b/y];

const C_LIKE = words(`
  abstract as async await break case catch class const continue default defer delete do else enum export extends
  final finally fn for func function go if impl implements import in instanceof interface let loop match mod move
  mut new package private protected pub public readonly return static struct super switch this throw throws trait
  try type typeof unsafe use var void where while with yield chan select range map goto sizeof typedef union
  extern inline virtual override namespace template typename using auto char int long short float double bool
  unsigned signed string self Self crate dyn ref val fun object when is internal open lateinit`);
const PYTHON = words(`
  and as assert async await break class continue def del elif else except finally for from global if import in is
  lambda nonlocal not or pass raise return try while with yield match case self cls print`);
const SHELL = words(`
  if then else elif fi for in do done while until case esac function return local export readonly declare set unset
  source echo exit cd sudo apt npm npx pip uv cargo git curl wget cat grep sed awk mkdir rm cp mv ls chmod docker`);
const SQL = new RegExp(
  `\\b(?:${"select from where and or not insert into values update set delete create table drop alter add index primary key foreign references join left right inner outer on group by order having limit offset as distinct union all case when then else end null is in like between exists view returning with desc asc default unique"
    .split(" ")
    .join("|")})\\b`,
  "iy",
);

const LANGS: Record<string, Rule[]> = {
  clike: [SLASH_COMMENT, BLOCK_COMMENT, DQ, SQ, BT, NUMBER, CONST, ["k", C_LIKE], TYPE, CALL],
  python: [["s", /(?:[rbuf]{0,2})("""|''')[\s\S]*?(?:\1|$)/iy], HASH_COMMENT, ["s", /[rbuf]{0,2}"(?:[^"\\\n]|\\.)*"?/iy], ["s", /[rbuf]{0,2}'(?:[^'\\\n]|\\.)*'?/iy], ["t", /@[\w.]+/y], NUMBER, CONST, ["k", PYTHON], TYPE, CALL],
  shell: [HASH_COMMENT, DQ, SQ, ["t", /\$\{[^}\n]*\}|\$[\w@#?*!$-]+/y], ["k", SHELL], ["f", /(?<=\s|^)--?[\w-]+/y], NUMBER],
  sql: [["c", /--[^\n]*/y], BLOCK_COMMENT, SQ, DQ, NUMBER, ["k", SQL], CALL],
  json: [["p", /"(?:[^"\\\n]|\\.)*"(?=\s*:)/y], DQ, NUMBER, CONST],
  yaml: [HASH_COMMENT, ["p", /[\w.-]+(?=\s*:(?:\s|$))/y], DQ, SQ, NUMBER, CONST, ["k", /^\s*-(?=\s)/my]],
  toml: [HASH_COMMENT, ["t", /^\s*\[[^\]\n]*\]/my], ["p", /[\w.-]+(?=\s*=)/y], DQ, SQ, NUMBER, CONST],
  markup: [["c", /<!--[\s\S]*?(?:-->|$)/y], ["k", /<\/?[\w:-]+|\/?>/y], ["p", /\b[\w:-]+(?==)/y], DQ, SQ],
  css: [BLOCK_COMMENT, DQ, SQ, ["p", /[\w-]+(?=\s*:[^;{}]*[;}])/y], ["t", /[.#][\w-]+/y], ["k", /@[\w-]+/y], ["n", /#[\da-f]{3,8}\b|\b\d+(?:\.\d+)?(?:px|em|rem|%|vh|vw|s|ms|deg)?\b/iy]],
  diff: [["s", /^\+[^\n]*/my], ["d", /^-[^\n]*/my], ["c", /^@@[^\n]*/my]],
  markdown: [
    ["f", /^ {0,3}#{1,6}[ \t]+[^\n]*/my],
    ["c", /^ {0,3}>[^\n]*/my],
    ["s", /`[^`\n]+`/y],
    ["n", /^ {0,3}(?:\d+\.|[-*+])(?=[ \t])/my],
    ["k", /\*\*[^*\n]+\*\*|__[^_\n]+__/y],
    ["t", matchMarkdownLink],
  ],
};

const ALIASES: Record<string, string> = {
  js: "clike", javascript: "clike", jsx: "clike", ts: "clike", typescript: "clike", tsx: "clike", mjs: "clike",
  java: "clike", c: "clike", h: "clike", cpp: "clike", "c++": "clike", cc: "clike", cs: "clike", csharp: "clike",
  go: "clike", golang: "clike", rust: "clike", rs: "clike", swift: "clike", kotlin: "clike", kt: "clike",
  scala: "clike", php: "clike", dart: "clike", zig: "clike", groovy: "clike", objc: "clike", "objective-c": "clike",
  py: "python", python: "python", python3: "python", ipython: "python",
  sh: "shell", bash: "shell", zsh: "shell", shell: "shell", console: "shell", powershell: "shell", ps1: "shell", fish: "shell",
  sql: "sql", mysql: "sql", postgresql: "sql", sqlite: "sql",
  json: "json", jsonc: "json", json5: "json", ipynb: "json",
  yaml: "yaml", yml: "yaml", toml: "toml", ini: "toml", cfg: "toml",
  html: "markup", xml: "markup", svg: "markup", xhtml: "markup", vue: "markup",
  css: "css", scss: "css", less: "css",
  diff: "diff", patch: "diff",
  md: "markdown", markdown: "markdown", mdx: "markdown",
};

/** A language family from the code's class, else from its first lines. */
export function family(code: Element): string | null {
  const named = /\blanguage-([\w+#-]+)/.exec(code.className)?.[1]?.toLowerCase();
  if (named) return ALIASES[named] ?? (named === "text" || named === "plaintext" || named === "txt" ? null : "clike");
  const text = (code.textContent ?? "").slice(0, 400).trimStart();
  if (/^[[{]/.test(text) && /"\s*:/.test(text)) return "json";
  if (/^<[!?\w]/.test(text)) return "markup";
  if (/^(?:\$ |#!\/|(?:sudo|npm|pip|uv|cargo|git|curl|cd|export) )/m.test(text)) return "shell";
  if (/^(?:def |class \w+.*:$|import \w|from \w+ import)/m.test(text)) return "python";
  if (/^\s*(?:select|insert|update|create|with)\b/i.test(text)) return "sql";
  if (/^(?:diff |--- |\+\+\+ |@@ )/m.test(text)) return "diff";
  if (/^ {0,3}#{1,6} \S/m.test(text) && !/^#!\//m.test(text) && !/^(?:def |class |import |from )/m.test(text)) return "markdown";
  if (/[;{}]\s*$/m.test(text) || /^(?:fn|function|const|let|var|func|package|use|#include|public|import)\b/m.test(text)) return "clike";
  return null;
}

const WORD = /[\w$]+|\s+|./y;
const BUDGET_CHECK_STEP = 256;

interface TokenizeCursor {
  text: string;
  rules: Rule[];
  index: number;
  plain: string;
  out: [string, string][];
  state: ScanState;
}

function advanceTokenize(cursor: TokenizeCursor, deadline?: number): boolean {
  const { text, rules, out, state } = cursor;
  let { index, plain } = cursor;
  let ops = 0;
  outer: while (index < text.length) {
    if (deadline !== undefined && (++ops & (BUDGET_CHECK_STEP - 1)) === 0 && performance.now() >= deadline) {
      cursor.index = index;
      cursor.plain = plain;
      return false;
    }
    for (const [cls, pattern] of rules) {
      let matchedLen = 0;
      if (typeof pattern === "function") {
        matchedLen = pattern(text, index, state);
      } else {
        pattern.lastIndex = index;
        const match = pattern.exec(text);
        if (match) matchedLen = match[0].length;
      }
      if (matchedLen > 0) {
        if (plain) out.push(["", plain]);
        plain = "";
        out.push([cls, text.slice(index, index + matchedLen)]);
        index += matchedLen;
        continue outer;
      }
    }
    // Copy a whole word at once so a keyword never matches inside an identifier.
    WORD.lastIndex = index;
    const piece = WORD.exec(text)?.[0] ?? text[index] ?? "";
    plain += piece;
    index += piece.length;
  }
  if (plain) out.push(["", plain]);
  cursor.index = index;
  cursor.plain = "";
  return true;
}

/** Split text into [class, text] runs; unmatched text has class "". */
export function tokenize(text: string, rules: Rule[]): [string, string][] {
  const cursor: TokenizeCursor = {
    text,
    rules,
    index: 0,
    plain: "",
    out: [],
    state: { noBracketUntil: -1, noParenUntil: -1 },
  };
  advanceTokenize(cursor);
  return cursor.out;
}

/** Larger blocks stay plain: tokenizing them would hold the page. */
const MAX_BLOCK = 120_000;
const MAX_TOTAL = 1_500_000;

/** Highlight every unhighlighted code block under `root`, yielding cleanly within the frame budget. */
export function highlightAll(root: ParentNode, done?: () => void): () => void {
  const blocks = [...root.querySelectorAll<HTMLElement>("pre > code:not([data-hl])")];
  let budget = MAX_TOTAL;
  let index = 0;
  let stopped = false;
  let active: { code: HTMLElement; cursor: TokenizeCursor } | null = null;
  const step = () => {
    const until = performance.now() + 12;
    while (!stopped && performance.now() < until) {
      if (!active) {
        if (index >= blocks.length) break;
        const code = blocks[index++] as HTMLElement;
        code.setAttribute("data-hl", "");
        const text = code.textContent ?? "";
        const lang = family(code);
        if (lang === null || text.length > MAX_BLOCK || text.length > budget) continue;
        budget -= text.length;
        active = {
          code,
          cursor: {
            text,
            rules: LANGS[lang] ?? [],
            index: 0,
            plain: "",
            out: [],
            state: { noBracketUntil: -1, noParenUntil: -1 },
          },
        };
      }
      if (!advanceTokenize(active.cursor, until)) break;
      const { code, cursor } = active;
      active = null;
      if (stopped || code.isConnected === false) continue;
      const fragment = document.createDocumentFragment();
      for (const [cls, piece] of cursor.out) {
        if (!cls) {
          fragment.append(piece);
          continue;
        }
        const span = document.createElement("span");
        span.className = `tok-${cls}`;
        span.textContent = piece;
        fragment.append(span);
      }
      code.replaceChildren(fragment);
    }
    if (stopped) return;
    if (active || index < blocks.length) setTimeout(step, 0);
    else done?.();
  };
  step();
  return () => {
    stopped = true;
  };
}

export { LANGS };
