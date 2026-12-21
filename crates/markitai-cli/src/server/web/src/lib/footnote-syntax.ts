// GitHub Flavored Markdown footnotes (`[^id]` inline references and `[^id]: …`
// definitions) for the rendered preview. Each reference links to its definition
// (`#fn-<slug>`) and each definition ends with a back-link (`#fnref-<slug>`) so
// clicking either jumps smoothly inside the Markdown pane.

const FN_DEF_HEAD = /^ {0,3}\[\^([A-Za-z0-9_-]{1,64})\]:(?:[ \t]+([^\n]*)|[ \t]*)$/;
const FN_REF = /^\[\^([A-Za-z0-9_-]{1,64})\](?![(\[])/;
const INDENTED_LINE = /^(?: {2,}|\t)/;
const FENCE_LINE = /^ {0,3}(`{3,}|~{3,})/;
const RAW_BLOCK = /^ {0,3}<(pre|script|style|textarea)[\s>]|^ {0,3}<!--/i;
const HEADING_OR_HR = /^ {0,3}(?:#{1,6}(?:[ \t]|$)|(?:[-*_][ \t]*){3,}$)/;

const escapeHtml = (text: string) =>
  text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const randomToken = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return `${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`;
};

/** Runtime-unguessable attribute emitted only by our footnote renderer so DOMPurify
 * can reserve `fn-*` / `fnref-*` anchor IDs against raw HTML hijacking. */
export const FN_TRUST_ATTR = "data-markitai-fn";
export const FN_TRUST_TOKEN = randomToken();

const BASE32 = "abcdefghijklmnopqrstuvwxyz234567";
function encodeBase32(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let out = "";
  let bits = 0;
  let value = 0;
  for (const byte of bytes) {
    value = (value << 8) | byte;
    bits += 8;
    while (bits >= 5) {
      out += BASE32[(value >>> (bits - 5)) & 31];
      bits -= 5;
    }
  }
  if (bits > 0) out += BASE32[(value << (5 - bits)) & 31];
  return out;
}

/** Map any accepted footnote label (`[A-Za-z0-9_-]{1,64}`) collision-free into a valid
 * lowercase anchor slug starting with `[a-z0-9]` that always satisfies `FOOTNOTE_ANCHOR_ID`. */
export function fnSlug(label: string): string {
  const key = label.toLowerCase();
  if (!key) return "";
  if (/^[a-z0-9][a-z0-9-]{0,63}$/.test(key) && !key.startsWith("x-")) return key;
  return `x-${encodeBase32(key)}`;
}

/** Collect all footnote definition labels in a document in a single O(n) pass,
 * respecting fenced code, raw HTML blocks, and genuine block boundaries. */
export function collectFootnoteDefinitions(markdown: string): Set<string> {
  const defs = new Set<string>();
  let fence: string | null = null;
  let raw: RegExp | null = null;
  let atBlockBoundary = true;
  let inFootnote = false;
  let at = 0;
  const len = markdown.length;
  while (at < len) {
    const nl = markdown.indexOf("\n", at);
    const end = nl < 0 ? len : nl + 1;
    const rawLine = markdown.slice(at, nl < 0 ? len : nl);
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    at = end;
    if (fence !== null) {
      const opened = FENCE_LINE.exec(line);
      if (opened && opened[1]?.[0] === fence[0] && (opened[1]?.length ?? 0) >= fence.length && !line.trim().slice(opened[1]?.length ?? 0).trim()) {
        fence = null;
        atBlockBoundary = true;
      }
      continue;
    }
    if (raw !== null) {
      if (raw.test(line)) {
        raw = null;
        atBlockBoundary = true;
      }
      continue;
    }
    if (line.trim() === "") {
      atBlockBoundary = true;
      continue;
    }
    if (inFootnote) {
      if (INDENTED_LINE.test(line) && !FN_DEF_HEAD.test(line)) {
        continue;
      }
      inFootnote = false;
      atBlockBoundary = true;
    }
    const defMatch = atBlockBoundary ? FN_DEF_HEAD.exec(line) : null;
    if (defMatch) {
      defs.add((defMatch[1] ?? "").toLowerCase());
      inFootnote = true;
      atBlockBoundary = false;
      continue;
    }
    const opened = FENCE_LINE.exec(line);
    if (opened) {
      fence = opened[1] ?? "```";
      atBlockBoundary = false;
      continue;
    }
    const html = RAW_BLOCK.exec(line);
    if (html) {
      const close = html[1] ? new RegExp(`</${html[1]}>`, "i") : /-->/;
      if (!close.test(line.slice(html.index + 4))) raw = close;
      atBlockBoundary = raw === null;
      continue;
    }
    atBlockBoundary = HEADING_OR_HR.test(line);
  }
  return defs;
}

/** Per-lexer record of footnote definitions parsed during the block phase. */
const lexerDefs = new WeakMap<object, Set<string>>();

interface FootnoteDefToken {
  type: "footnoteDef";
  raw: string;
  label: string;
  slug: string;
  tokens: unknown[];
}

interface FootnoteRefToken {
  type: "footnoteRef";
  raw: string;
  label: string;
  slug: string;
}

interface LexerLike {
  state?: { top?: boolean; inLink?: boolean };
  tokens?: { links?: Record<string, unknown> };
  options?: { knownFootnotes?: ReadonlySet<string> };
  blockTokens(src: string, tokens?: unknown[]): unknown[];
}

interface TokenizerThis {
  lexer: LexerLike;
}

interface RendererThis {
  parser: { parse(tokens: unknown[]): string };
}

export const footnoteExtensions = [
  {
    name: "footnoteDef",
    level: "block" as const,
    childTokens: ["tokens"],
    tokenizer(this: TokenizerThis, source: string, tokens?: readonly { type: string }[]): FootnoteDefToken | undefined {
      const prev = tokens && tokens.length > 0 ? tokens[tokens.length - 1] : undefined;
      if (prev && (prev.type === "paragraph" || prev.type === "text")) return undefined;

      const nl = source.indexOf("\n");
      const firstLine = nl < 0 ? source : source.slice(0, nl);
      const head = FN_DEF_HEAD.exec(firstLine);
      if (!head) return undefined;

      const label = head[1] ?? "";
      const slug = fnSlug(label);
      if (!slug) return undefined;

      const bodyLines: string[] = [];
      const firstContent = head[2] ?? "";
      if (firstContent) bodyLines.push(firstContent);

      let pos = nl < 0 ? source.length : nl + 1;
      let rawEnd = pos;
      let pendingBlanks: string[] = [];

      while (pos < source.length) {
        const nextNl = source.indexOf("\n", pos);
        const lineEnd = nextNl < 0 ? source.length : nextNl + 1;
        const line = source.slice(pos, nextNl < 0 ? source.length : nextNl);
        if (line.trim() === "") {
          pendingBlanks.push("");
          pos = lineEnd;
          continue;
        }
        if (INDENTED_LINE.test(line) && !FN_DEF_HEAD.test(line)) {
          if (bodyLines.length > 0 && pendingBlanks.length > 0) {
            bodyLines.push(...pendingBlanks);
          }
          pendingBlanks = [];
          bodyLines.push(line.replace(/^(?:\t| {1,4})/, ""));
          rawEnd = lineEnd;
          pos = lineEnd;
          continue;
        }
        break;
      }

      let defs = lexerDefs.get(this.lexer);
      if (!defs) {
        defs = new Set<string>();
        lexerDefs.set(this.lexer, defs);
      }
      defs.add(label.toLowerCase());

      const body = bodyLines.join("\n");
      const bodyTokens: unknown[] = [];
      if (body.trim()) {
        const prevTop = this.lexer.state?.top;
        if (this.lexer.state) this.lexer.state.top = true;
        try {
          this.lexer.blockTokens(body, bodyTokens);
        } finally {
          if (this.lexer.state && prevTop !== undefined) this.lexer.state.top = prevTop;
        }
      }

      return {
        type: "footnoteDef",
        raw: source.slice(0, rawEnd),
        label,
        slug,
        tokens: bodyTokens,
      };
    },
    renderer(this: RendererThis, token: FootnoteDefToken) {
      const defId = `fn-${token.slug}`;
      const refId = `fnref-${token.slug}`;
      const safeLabel = escapeHtml(token.label);
      const numHtml = `<span class="fn-num">${safeLabel}.</span>`;
      const backHtml = `<a class="fn-backref" href="#${refId}" title="Back to reference ${safeLabel}">↩</a>`;
      let bodyHtml = this.parser.parse(token.tokens);
      if (bodyHtml.startsWith("<p>")) {
        bodyHtml = `<p>${numHtml} ${bodyHtml.slice(3)}`;
      } else if (bodyHtml) {
        bodyHtml = `<p>${numHtml}</p>\n${bodyHtml}`;
      } else {
        bodyHtml = `<p>${numHtml}</p>\n`;
      }
      if (/<\/p>\s*$/.test(bodyHtml)) {
        bodyHtml = bodyHtml.replace(/<\/p>(\s*)$/, ` ${backHtml}</p>$1`);
      } else {
        bodyHtml = `${bodyHtml}<p>${backHtml}</p>\n`;
      }
      return `<div class="fn-def" id="${defId}" ${FN_TRUST_ATTR}="${FN_TRUST_TOKEN}">${bodyHtml}</div>\n`;
    },
  },
  {
    name: "footnoteRef",
    level: "inline" as const,
    start(source: string): number {
      let from = 0;
      while (from < source.length) {
        const idx = source.indexOf("[^", from);
        if (idx < 0) return -1;
        // Never split `![^label](img)` between `!` and `[`.
        if (idx > 0 && source.charCodeAt(idx - 1) === 33) {
          from = idx + 2;
          continue;
        }
        return idx;
      }
      return -1;
    },
    tokenizer(this: TokenizerThis, source: string): FootnoteRefToken | undefined {
      if (this.lexer.state?.inLink) return undefined;
      const match = FN_REF.exec(source);
      if (!match) return undefined;
      const label = match[1] ?? "";
      const key = label.toLowerCase();
      const links = this.lexer.tokens?.links;
      if (links && Object.hasOwn(links, `^${key}`)) return undefined;
      const defined = lexerDefs.get(this.lexer)?.has(key) || this.lexer.options?.knownFootnotes?.has(key);
      if (!defined) return undefined;
      const slug = fnSlug(label);
      if (!slug) return undefined;
      return { type: "footnoteRef", raw: match[0], label, slug };
    },
    renderer: (token: FootnoteRefToken) =>
      `<sup class="fn-ref"><a href="#fn-${token.slug}" id="fnref-${token.slug}" ${FN_TRUST_ATTR}="${FN_TRUST_TOKEN}">${escapeHtml(token.label)}</a></sup>`,
  },
];
