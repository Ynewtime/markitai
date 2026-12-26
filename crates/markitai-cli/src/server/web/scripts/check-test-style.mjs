// Guard test style ratchet (P9):
// Prevent new tests from grepping component source strings with `readFileSync`
// instead of exercising rendered Preact behavior via `tests/helpers/dom.ts`.
//
//   bun scripts/check-test-style.mjs
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const webDir = fileURLToPath(new URL("..", import.meta.url));
const srcDir = join(webDir, "src");

// Committed ratchet ceiling (lowered as legacy source-string tests migrate to DOM tests).
const MAX_CALLS = 101;
const MAX_FILES = 41;

function walkTests(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) {
      walkTests(full, out);
      continue;
    }
    if (name.endsWith(".test.ts")) out.push(full);
  }
  return out;
}

let totalCalls = 0;
let filesWithCalls = 0;
const offenders = [];

for (const file of walkTests(srcDir)) {
  const source = readFileSync(file, "utf8");
  const stripped = source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  // Match actual `readFileSync(` invocations (not import statements).
  const calls = [...stripped.matchAll(/\breadFileSync\s*\(/g)].length;
  if (calls > 0) {
    totalCalls += calls;
    filesWithCalls += 1;
    offenders.push({ file: relative(webDir, file).replaceAll("\\", "/"), calls });
  }
}

offenders.sort((a, b) => b.calls - a.calls || a.file.localeCompare(b.file));

const problems = [];
if (totalCalls > MAX_CALLS) {
  problems.push(`readFileSync() call count ${totalCalls} exceeds ratchet ceiling ${MAX_CALLS}`);
}
if (filesWithCalls > MAX_FILES) {
  problems.push(`test files using readFileSync() (${filesWithCalls}) exceeds ratchet ceiling ${MAX_FILES}`);
}

if (problems.length > 0) {
  console.error(
    `Test style check failed:\n  ${problems.join("\n  ")}\nTop files:\n  ${offenders
      .slice(0, 10)
      .map((o) => `${o.file}: ${o.calls}`)
      .join("\n  ")}`,
  );
  process.exit(1);
}
console.log(`Test style check passed (${totalCalls}/${MAX_CALLS} readFileSync calls across ${filesWithCalls}/${MAX_FILES} test files)`);
