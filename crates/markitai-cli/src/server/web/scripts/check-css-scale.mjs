// Guard the stylesheet's visual scale: one type ladder, one radius family,
// three durations (plus the spinner loops), two shadows, and the reset.
// Values come from the token block itself; a new value needs a token first.
//
//   bun scripts/check-css-scale.mjs [path/to/app.css]
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const webDir = fileURLToPath(new URL("..", import.meta.url));
const file = process.argv[2] ?? fileURLToPath(new URL("../src/styles/app.css", import.meta.url));
const source = readFileSync(file, "utf8");
const css = source.replace(/\/\*[\s\S]*?\*\//g, (comment) => comment.replace(/[^\n]/g, " "));

const tokens = new Map([...css.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)].map((match) => [match[1], match[2].trim()]));
const family = (prefix) => new Set([...tokens].filter(([name]) => name.startsWith(prefix)).map(([, value]) => value));

const TYPE = new Set([...family("--text-"), "9px"]);
for (const value of TYPE) if (!/px$/.test(value) && value !== "9px") TYPE.delete(value);
const DISPLAY = new Set(["30px", "44px"]);
const PRINT = new Set(["8pt", "9pt", "10.5pt", "12pt", "18pt"]);
const RELATIVE = new Set(["1em", "inherit"]);
const RADII = new Set([...family("--r-"), "0", "2px", "999px", "50%", "inherit"]);
const DURATIONS = new Set(family("--dur-"));
const LOOPS = new Set(["700ms", "1500ms"]);
const SHADOWS = new Set([...family("--shadow-"), "none"]);

const problems = [];
const lineOf = (index) => css.slice(0, index).split("\n").length;
const declared = new Set(tokens.keys());

for (const match of css.matchAll(/(?<![\w-])([a-z-]+)\s*:\s*([^;{}]+);/g)) {
  const [, property, raw] = match;
  const value = raw.trim().replace(/\s+/g, " ");
  const at = `${file}:${lineOf(match.index ?? 0)}`;
  for (const reference of value.matchAll(/var\((--[\w-]+)/g)) {
    if (!declared.has(reference[1])) problems.push(`${at}: ${property} uses undeclared ${reference[1]}`);
  }
  if (property === "font-size") {
    const clamp = /^clamp\(([^,]+),[^,]+,([^)]+)\)$/.exec(value);
    const ok =
      value.startsWith("var(--text-") ||
      (clamp !== null && DISPLAY.has(clamp[1].trim()) && DISPLAY.has(clamp[2].trim())) ||
      TYPE.has(value) ||
      PRINT.has(value) ||
      RELATIVE.has(value);
    if (!ok) problems.push(`${at}: font-size ${value} is off the type scale`);
  }
  if (property === "border-radius") {
    for (const part of value.split(" ")) {
      if (!part.startsWith("var(--r-") && !RADII.has(part)) problems.push(`${at}: border-radius ${part} is off the radius scale`);
    }
  }
  if (property === "box-shadow" && !value.startsWith("var(--shadow-") && !SHADOWS.has(value) && !/^(inset |0 0 0 )/.test(value)) {
    problems.push(`${at}: box-shadow "${value}" is not a shadow token`);
  }
  if (!property.startsWith("--")) {
    for (const time of value.matchAll(/(?<![\w.-])(\d*\.?\d+)(ms|s)\b/g)) {
      const ms = time[2] === "ms" ? `${Number(time[1])}ms` : `${Number(time[1]) * 1000}ms`;
      const allowed = property === "animation" || property === "animation-duration" ? LOOPS : DURATIONS;
      if (!allowed.has(ms)) problems.push(`${at}: ${property} duration ${time[0]} is off the motion scale`);
    }
  }
}

if (/@apply\b|@import\s+["']tailwindcss|@tailwind\b/.test(css)) problems.push(`${file}: utility-framework directives are not allowed`);
const reset = /(?:^|\})\s*\*\s*,[^{]*\{([^}]*)\}/m.exec(css);
if (!reset || !/box-sizing:\s*border-box/.test(reset[1]) || !/margin:\s*0/.test(reset[1])) {
  problems.push(`${file}: the universal reset (box-sizing and margin on *) is missing`);
}
for (const [pattern, label] of [
  [/\bhr\s*\{[^}]*border-top-width/, "hr rules"],
  [/\bsummary\s*\{[^}]*display:\s*list-item/, "the <summary> marker"],
  [/::placeholder\s*\{[^}]*opacity:\s*1/, "::placeholder opacity"],
  [/\[hidden\]\s*\{[^}]*display:\s*none/, "[hidden]"],
]) {
  if (!pattern.test(css)) problems.push(`${file}: the reset is missing ${label}`);
}

// Guard 1 (P8/P9): Viewport width `@media` breakpoints must stay locked to 760px / 761px ONLY.
for (const m of css.matchAll(/@media\s+([^{]+)\{/g)) {
  const prelude = m[1];
  for (const w of prelude.matchAll(/(?:min|max)-width\s*:\s*(\d+)px/g)) {
    const px = Number(w[1]);
    if (px !== 760 && px !== 761) {
      problems.push(`${file}:${lineOf(m.index ?? 0)}: viewport @media breakpoint ${px}px is outside the single 760px/761px shell tier`);
    }
  }
}

// Guard 2 (P8/P9): Forbid `container-type` / `container:` on scrolling panes (WebKit scroll reset bug).
const FORBIDDEN_CONTAINER_SEL = /(?:\.main-col|#main|\.pane|\.peek-details)(?=[\s,{:.#[]|$)/;
for (const m of css.matchAll(/([^{}@]+)\{([^{}]+)\}/g)) {
  const selector = m[1].trim();
  const body = m[2];
  if (!/\bcontainer(?:-type)?\s*:/.test(body)) continue;
  if (FORBIDDEN_CONTAINER_SEL.test(selector)) {
    problems.push(`${file}:${lineOf(m.index ?? 0)}: container-type is forbidden on scrolling pane selector "${selector}"`);
  }
}

// Guard 3 (P6/P9): Dead CSS class detector against production web sources (`src/`, `public/`).
if (process.argv[2] === undefined) {
  function walkProd(dir, out = []) {
    for (const name of readdirSync(dir)) {
      const full = join(dir, name);
      if (statSync(full).isDirectory()) {
        walkProd(full, out);
        continue;
      }
      if (name.endsWith(".test.ts") || name.endsWith(".css")) continue;
      if (/\.(ts|tsx|js|mjs|html)$/.test(name)) out.push(full);
    }
    return out;
  }
  const prodCorpus = [
    ...walkProd(join(webDir, "src")),
    ...walkProd(join(webDir, "public")),
  ]
    .map((f) => readFileSync(f, "utf8"))
    .join("\n");

  const DYNAMIC_CLASS_PREFIXES = [
    "is-",
    "has-",
    "legend-",
    "strip-",
    "json-",
    "tok-",
    "katex",
    "pele",
    "hljs",
    "mermaid",
    "callout",
    "language-",
    "task-list",
    "footnote",
    "math-",
    "pdfv-",
    "status-",
    "tone-",
    "md-",
  ];
  const ALLOWED_RUNTIME_CLASSES = new Set([
    "sr-only",
    "print-host",
    "print-page",
    "print-head",
    "print-foot",
    "print-body",
    "print-title",
    "print-source",
    "table-wrap",
    "table-scroll",
    "code-block",
    "code-wrap",
    "code-head",
    "code-lang",
    "code-copy",
    "diagram",
    "diagram-svg",
    "diagram-note",
    "diagram-err",
    "diagram-code",
    "anchor",
    "mark-hit",
    "find-mark",
    "find-mark-active",
    "skip-link",
  ]);

  const seenDead = new Set();
  for (const m of css.matchAll(/([^{}@]+)\{/g)) {
    const sel = m[1].trim();
    if (!sel || sel.startsWith("@")) continue;
    for (const cm of sel.matchAll(/\.([a-z][a-z0-9_-]*)/g)) {
      const cls = cm[1];
      if (seenDead.has(cls)) continue;
      if (ALLOWED_RUNTIME_CLASSES.has(cls)) continue;
      if (DYNAMIC_CLASS_PREFIXES.some((p) => cls.startsWith(p))) continue;
      const re = new RegExp(`(?<![\\w-])${cls.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\w-])`);
      if (!re.test(prodCorpus)) {
        seenDead.add(cls);
        problems.push(`${file}:${lineOf(m.index ?? 0)}: unused CSS class ".${cls}" (not referenced in src/ or public/)`);
      }
    }
  }
}

if (problems.length) {
  console.error(`CSS scale check failed:\n  ${problems.join("\n  ")}`);
  process.exit(1);
}
console.log(`CSS scale check passed (${TYPE.size} type sizes, ${RADII.size} radii, ${DURATIONS.size} durations, ${SHADOWS.size} shadows)`);
