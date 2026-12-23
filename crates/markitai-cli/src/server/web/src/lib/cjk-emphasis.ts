// CommonMark flanking delimiter rules reject `**` when a CJK character sits
// directly beside Unicode punctuation (e.g. `采用**“双轨”**视角` or
// `注重**精选（5-8个）**：`), leaving raw asterisks or mis-pairing bold runs.
// This inline tokenizer extension handles balanced `**…**` spans that touch
// edge punctuation in CJK context while protecting escaped `\*\*`, code spans,
// inline links/images `[...](...)`, autolinks/HTML tags `<...>`, and math spans.

const CJK = /[\u2E80-\u9FFF\uF900-\uFAFF\u3040-\u30FF\uAC00-\uD7AF]/;
const EDGE_PUNCT = /(?![*`\\])[\p{P}\p{S}]/u;

interface InlineToken {
  type: string;
  raw: string;
  text?: string;
  tokens?: InlineToken[];
}

interface TokenizerContext {
  lexer: {
    inlineTokens(src: string): InlineToken[];
  };
}

interface RendererContext {
  parser: {
    parseInline(tokens: InlineToken[]): string;
  };
}

function isEscaped(src: string, index: number): boolean {
  let slashes = 0;
  for (let i = index - 1; i >= 0 && src[i] === "\\"; i -= 1) slashes += 1;
  return slashes % 2 === 1;
}

/** Skip a balanced inline backtick code span starting at `index`; returns the
 * index after the closing run, or `-1` if no matching closing run exists. */
function skipCodeSpan(src: string, index: number): number {
  let ticks = 0;
  while (src[index + ticks] === "`") ticks += 1;
  let j = index + ticks;
  while (j < src.length) {
    if (src[j] === "`") {
      let run = 0;
      while (src[j + run] === "`") run += 1;
      if (run === ticks) return j + run;
      j += run;
    } else {
      j += 1;
    }
  }
  return -1;
}

/** Skip a balanced inline math span (`$...$` or `$$...$$`) starting at `index`. */
function skipMathSpan(src: string, index: number): number {
  const dbl = src[index + 1] === "$";
  const delim = dbl ? "$$" : "$";
  let j = index + delim.length;
  if (!dbl && (j >= src.length || /\s/.test(src[j] ?? ""))) return -1;
  while (j < src.length) {
    if (src[j] === "\\") {
      j += 2;
      continue;
    }
    if (src[j] === "\n" && src[j + 1] === "\n") return -1;
    if (dbl ? src[j] === "$" && src[j + 1] === "$" : src[j] === "$" && src[j + 1] !== "$") {
      if (!dbl && /\s/.test(src[j - 1] ?? "")) return -1;
      return j + delim.length;
    }
    j += 1;
  }
  return -1;
}

/** Skip an inline Markdown link or image `[label](dest)` / `![alt](dest)`
 * starting at `[` (or `!`), so `**` inside link destinations such as
 * `**[链接](a**b)**` never falsely closes the outer strong span. */
function skipLinkOrImage(src: string, index: number): number {
  let j = src[index] === "!" ? index + 1 : index;
  if (src[j] !== "[") return -1;
  let depth = 0;
  while (j < src.length) {
    const ch = src[j];
    if (ch === "\\") {
      j += 2;
      continue;
    }
    if (ch === "`") {
      const after = skipCodeSpan(src, j);
      j = after > j ? after : j + 1;
      continue;
    }
    if (ch === "[") depth += 1;
    else if (ch === "]") {
      depth -= 1;
      if (depth === 0) {
        j += 1;
        break;
      }
    }
    if (ch === "\n" && src[j + 1] === "\n") return -1;
    j += 1;
  }
  if (depth !== 0 || src[j] !== "(") return -1;
  j += 1;
  let parenDepth = 1;
  let quote: string | null = null;
  while (j < src.length && parenDepth > 0) {
    const ch = src[j];
    if (ch === "\\") {
      j += 2;
      continue;
    }
    if (ch === "\n" && src[j + 1] === "\n") return -1;
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "(") {
      parenDepth += 1;
    } else if (ch === ")") {
      parenDepth -= 1;
    }
    j += 1;
  }
  return parenDepth === 0 ? j : -1;
}

/** Skip an inline autolink or HTML tag `<...>` starting at `<`. */
function skipAngleSpan(src: string, index: number): number {
  let j = index + 1;
  if (j >= src.length || /\s/.test(src[j] ?? "")) return -1;
  let quote: string | null = null;
  while (j < src.length) {
    const ch = src[j];
    if (ch === "\n") return -1;
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ">") {
      return j + 1;
    }
    j += 1;
  }
  return -1;
}

/** Skip any protected inline construct at `index`, returning next index or `-1`. */
function skipProtectedInline(src: string, index: number): number {
  const ch = src[index];
  if (ch === "`") return skipCodeSpan(src, index);
  if (ch === "$") return skipMathSpan(src, index);
  if (ch === "[" || (ch === "!" && src[index + 1] === "[")) return skipLinkOrImage(src, index);
  if (ch === "<") return skipAngleSpan(src, index);
  return -1;
}

/** Find the closing `**` for an opening `**` at `open`, skipping escapes,
 * code spans, links/images, autolinks/tags, and math spans, and stopping at
 * blank lines. Returns `-1` if unclosed. */
function findClosingStrong(src: string, open: number): number {
  let j = open + 2;
  if (j >= src.length || /\s/.test(src[j] ?? "")) return -1;
  while (j < src.length - 1) {
    const ch = src[j];
    if (ch === "\\") {
      j += 2;
      continue;
    }
    const skipped = skipProtectedInline(src, j);
    if (skipped > j) {
      j = skipped;
      continue;
    }
    if (ch === "\n" && (src[j + 1] === "\n" || (src[j + 1] === "\r" && src[j + 2] === "\n"))) {
      return -1;
    }
    if (ch === "*" && src[j + 1] === "*") {
      // Do not split `***` or `****` runs.
      if (src[j - 1] === "*" || src[j + 2] === "*") {
        while (src[j] === "*") j += 1;
        continue;
      }
      if (j > open + 2 && !/\s/.test(src[j - 1] ?? "")) {
        return j;
      }
      return -1;
    }
    j += 1;
  }
  return -1;
}

function qualifiesCjkStrong(src: string, open: number, close: number, prevChar: string): boolean {
  const inner = src.slice(open + 2, close);
  if (!inner) return false;
  const first = Array.from(inner)[0] ?? "";
  const last = Array.from(inner).at(-1) ?? "";
  if (!EDGE_PUNCT.test(first) && !EDGE_PUNCT.test(last)) return false;
  const nextChar = src[close + 2] ?? "";
  return CJK.test(inner) || CJK.test(prevChar) || CJK.test(nextChar);
}

/** marked inline extension for CJK strong emphasis adjacent to punctuation. */
export const cjkEmphasisExtensions = [
  {
    name: "cjkStrong",
    level: "inline" as const,
    start(src: string): number {
      let i = 0;
      while (i < src.length - 3) {
        const ch = src[i];
        if (ch === "\\") {
          i += 2;
          continue;
        }
        const skipped = skipProtectedInline(src, i);
        if (skipped > i) {
          i = skipped;
          continue;
        }
        if (ch === "*" && src[i + 1] === "*") {
          if (src[i + 2] === "*" || (i > 0 && src[i - 1] === "*")) {
            while (src[i] === "*") i += 1;
            continue;
          }
          if (!isEscaped(src, i)) {
            const close = findClosingStrong(src, i);
            const prevChar = i > 0 ? (src[i - 1] ?? "") : "";
            if (close > i && qualifiesCjkStrong(src, i, close, prevChar)) {
              return i;
            }
          }
          i += 2;
          continue;
        }
        i += 1;
      }
      return -1;
    },
    tokenizer(this: TokenizerContext, src: string, tokens: InlineToken[]): InlineToken | undefined {
      if (!src.startsWith("**") || src.startsWith("***")) return undefined;
      const close = findClosingStrong(src, 0);
      if (close < 0) return undefined;
      const prevRaw = tokens.at(-1)?.raw ?? "";
      const prevChar = prevRaw ? (Array.from(prevRaw).at(-1) ?? "") : "";
      if (!qualifiesCjkStrong(src, 0, close, prevChar)) return undefined;
      const inner = src.slice(2, close);
      const raw = src.slice(0, close + 2);
      return {
        type: "cjkStrong",
        raw,
        text: inner,
        tokens: this.lexer.inlineTokens(inner),
      };
    },
    renderer(this: RendererContext, token: InlineToken): string {
      return `<strong>${this.parser.parseInline(token.tokens ?? [])}</strong>`;
    },
  },
];
