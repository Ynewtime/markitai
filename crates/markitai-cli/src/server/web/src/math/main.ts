// Mathematics for the preview, built as its own file (`/ui/math.js`, with the
// stylesheet `/ui/math.css` and the KaTeX fonts) and loaded only when a
// rendered result holds a formula. KaTeX builds its output as DOM nodes, so
// the page's policy (no inline style markup) is never in play, and the
// formula's text is read from the node, never reparsed as HTML.
import katex from "katex";

function hasUnescapedDollar(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    if (value[i] === "\\") i++;
    else if (value[i] === "$") return true;
  }
  return false;
}

/** KaTeX parses `\tag{...}` in text mode, rejecting math-mode payloads like `\tag{\star}`.
 * Wrap math-mode `\tag{...}` / `\tag*{...}` payloads in `$...$` while leaving plain text
 * tags (`\tag{1}`, `\tag{A.2}`) and already-wrapped tags (`\tag{$\star$}`) untouched. */
export function normalizeMathTags(tex: string): string {
  if (!tex.includes("\\tag")) return tex;
  let out = "";
  let i = 0;
  let changed = false;
  while (i < tex.length) {
    if (tex[i] === "\\") {
      const rest = tex.slice(i);
      const match = /^\\tag\*?[ \t]*\{/.exec(rest);
      if (match) {
        const prefix = match[0];
        let j = i + prefix.length;
        let depth = 1;
        while (j < tex.length && depth > 0) {
          if (tex[j] === "\\") {
            j += 2;
            continue;
          }
          if (tex[j] === "{") depth++;
          else if (tex[j] === "}") depth--;
          j++;
        }
        if (depth === 0) {
          const payload = tex.slice(i + prefix.length, j - 1);
          const trimmed = payload.trim();
          if (trimmed && !hasUnescapedDollar(trimmed) && (trimmed.includes("\\") || trimmed.includes("_") || trimmed.includes("^"))) {
            out += `${prefix}$${trimmed}$}`;
            changed = true;
          } else {
            out += tex.slice(i, j);
          }
          i = j;
          continue;
        }
      }
      out += tex.slice(i, i + 2);
      i += 2;
      continue;
    }
    out += tex[i];
    i++;
  }
  return changed ? out : tex;
}

/** Draw every untouched `.math` element below `root`: its text is `$…$` or `$$…$$`. */
export function typesetAll(root: ParentNode): void {
  for (const node of root.querySelectorAll<HTMLElement>(".math:not([data-typeset])")) {
    node.setAttribute("data-typeset", "");
    const source = node.textContent ?? "";
    const display = source.startsWith("$$");
    const tex = source.slice(display ? 2 : 1, source.length - (display ? 2 : 1)).trim();
    const opts = { displayMode: display, throwOnError: true, strict: "ignore" as const, trust: false, maxExpand: 1000 };
    try {
      // Drawn aside, then swapped in: a formula that does not parse leaves its source as it was.
      const drawn = document.createElement("span");
      katex.render(tex, drawn, opts);
      node.replaceChildren(...drawn.childNodes);
      node.classList.add("is-typeset");
    } catch {
      const normalized = normalizeMathTags(tex);
      if (normalized !== tex) {
        try {
          const drawn = document.createElement("span");
          katex.render(normalized, drawn, opts);
          node.replaceChildren(...drawn.childNodes);
          node.classList.add("is-typeset");
          continue;
        } catch {
          // Fall through to mark as invalid.
        }
      }
      node.classList.add("is-invalid");
    }
  }
}
