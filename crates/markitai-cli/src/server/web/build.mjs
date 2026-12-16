// Build the embedded workbench into dist/ (committed; `cargo build` never runs Node).
//
//   node build.mjs            write dist/
//   node build.mjs --check    rebuild in memory and fail when dist/ differs
//
// Outputs: app.js.gz, app.css.gz, highlight.js.gz, brands.js.gz, math.js.gz / math.css.gz,
// mermaid.js.gz and the i18n-zh.js.gz / i18n-ja.js.gz language packs (minified and gzipped;
// highlight.js loads only when a preview shows code, brands.js (the
// provider marks) only on the models settings, math.js (KaTeX, with math.css
// and the vendored KaTeX fonts) only when a preview holds a formula, mermaid.js
// (Pele, the Mermaid renderer) only when a preview holds a diagram, a pack
// only for a reader of that language), gzip copies
// of the vendored marked/DOMPurify modules, the static shell files, and
// manifest.json (sizes, SHA-256, tool versions and a digest of the sources,
// which scripts/test_web_dist.py checks without Node).
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync, gzipSync } from "node:zlib";
import * as esbuild from "esbuild";

const here = dirname(fileURLToPath(import.meta.url));
const vendor = join(here, "../../../../../vendor/web");
const dist = join(here, "dist");
const check = process.argv.includes("--check");
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
// Browsers this targets: Safari 17+ (aligned with macOS 14.0 minimumSystemVersion),
// Chromium 111+, Firefox 121+ (color-mix(), :has(), container queries, <dialog>, Popover API).
const target = ["es2022", "chrome111", "edge111", "firefox121", "safari17.0"];

/** Deterministic gzip: zlib level 9, zero mtime, "unknown" OS byte. */
function gzip(bytes) {
  const out = gzipSync(bytes, { level: 9 });
  out[9] = 0xff;
  return out;
}

/** Files whose content decides the build output, in a fixed order. */
export function sourceFiles() {
  const files = [];
  const walk = (directory) => {
    for (const name of readdirSync(directory).sort()) {
      const path = join(directory, name);
      if (statSync(path).isDirectory()) walk(path);
      else if (!name.endsWith(".test.ts")) files.push(path);
    }
  };
  walk(join(here, "src"));
  walk(join(here, "public"));
  for (const name of ["build.mjs", "package-lock.json", "tsconfig.json"]) files.push(join(here, name));
  return files;
}

/** SHA-256 over each source's relative path and bytes (scripts/test_web_dist.py repeats this). */
export function sourceDigest() {
  const hash = createHash("sha256");
  for (const path of sourceFiles()) {
    hash.update(relative(here, path).split("\\").join("/"));
    hash.update("\0");
    hash.update(readFileSync(path));
    hash.update("\0");
  }
  return hash.digest("hex");
}

async function bundle(entry, extra = {}) {
  const result = await esbuild.build({
    entryPoints: [join(here, entry)],
    bundle: true,
    write: false,
    minify: true,
    target,
    charset: "utf8",
    legalComments: "none",
    logLevel: "warning",
    external: ["/ui/*"],
    outdir: dist,
    ...extra,
  });
  const [file] = result.outputFiles;
  return Buffer.from(file.contents);
}

/** KaTeX's stylesheet: one woff2 file per face, served at /ui/KaTeX_*.woff2 (the fonts are in vendor/web). */
async function mathStyles() {
  const css = readFileSync(join(here, "node_modules/katex/dist/katex.css"), "utf8");
  const faces = css.replace(/src: url\(fonts\/([\w-]+\.woff2)\) format\("woff2"\)[^;]*;/g, 'src: url(/ui/$1) format("woff2");');
  if (/url\(fonts\//.test(faces)) throw new Error("katex.css has a font face this build does not map");
  const result = await esbuild.transform(faces, { loader: "css", minify: true, target, legalComments: "none" });
  return Buffer.from(result.code);
}

async function buildAppSplit() {
  const result = await esbuild.build({
    entryPoints: { app: join(here, "src/main.tsx") },
    bundle: true,
    splitting: true,
    write: false,
    minify: true,
    metafile: true,
    format: "esm",
    jsx: "automatic",
    jsxImportSource: "preact",
    target,
    charset: "utf8",
    legalComments: "none",
    logLevel: "warning",
    external: ["/ui/*"],
    outdir: dist,
  });
  const rawFiles = new Map();
  for (const file of result.outputFiles) {
    rawFiles.set(relative(dist, file.path).split("\\").join("/"), Buffer.from(file.contents).toString("utf8"));
  }
  const outputsMeta = result.metafile.outputs;
  const norm = (p) => relative(dist, join(here, p)).split("\\").join("/");
  // Classify each emitted chunk by its role so dist/ and web.rs use stable,
  // deterministic filenames without content hashes.
  const rename = new Map();
  let appRaw = null, settingsRaw = null, viewersRaw = null;
  for (const name of rawFiles.keys()) {
    if (name === "app.js") { appRaw = name; rename.set(name, "app.js"); }
    else if (name.startsWith("settings-")) { settingsRaw = name; rename.set(name, "settings.js"); }
    else if (name.startsWith("viewers-")) { viewersRaw = name; rename.set(name, "viewers.js"); }
  }
  if (!appRaw || !settingsRaw || !viewersRaw) {
    throw new Error(`expected app, settings, viewers chunks; got ${[...rawFiles.keys()].join(", ")}`);
  }
  const importedBy = (target) => {
    const owners = [];
    for (const [label, owner] of [["app", appRaw], ["settings", settingsRaw], ["viewers", viewersRaw]]) {
      const meta = outputsMeta[`dist/${owner}`] ?? outputsMeta[relative(here, join(dist, owner)).split("\\").join("/")];
      if (meta?.imports?.some((imp) => !imp.external && norm(imp.path) === target)) owners.push(label);
    }
    return owners.join("+");
  };
  const roleNames = {
    "app+settings+viewers": "shared.js",
    "settings+viewers": "shared-lazy.js",
    "app+viewers": "shared-jobs.js",
    "app+settings": "shared-settings.js",
  };
  for (const name of [...rawFiles.keys()].sort()) {
    if (rename.has(name)) continue;
    const role = importedBy(name);
    const stable = roleNames[role];
    if (!stable) throw new Error(`unexpected split chunk ${name} imported by [${role}]`);
    rename.set(name, stable);
  }
  const files = new Map();
  for (const [rawName, text] of rawFiles) {
    let rewritten = text;
    for (const [from, to] of rename) {
      if (from !== to) rewritten = rewritten.replaceAll(`./${from}`, `./${to}`);
    }
    files.set(rename.get(rawName), Buffer.from(rewritten, "utf8"));
  }
  return files;
}

async function build() {
  const bundles = new Map();
  const splitFiles = await buildAppSplit();
  const splitNames = [...splitFiles.keys()].sort();
  for (const name of splitNames) bundles.set(name, splitFiles.get(name));
  bundles.set("app.css", await bundle("src/styles/app.css", { loader: { ".css": "css" } }));
  bundles.set("pdf-viewer.css", await bundle("src/styles/pdf-viewer.css", { loader: { ".css": "css" } }));
  bundles.set("highlight.js", await bundle("src/highlight/main.ts", { format: "esm" }));
  bundles.set("brands.js", await bundle("src/components/brand-marks.ts", { format: "esm" }));
  // Mathematics: KaTeX's renderer, and its stylesheet with the fonts read from /ui/ (woff2 only).
  bundles.set("math.js", await bundle("src/math/main.ts", { format: "esm" }));
  bundles.set("math.css", await mathStyles());
  // Mermaid diagrams: Pele, whose SVG lib/diagram.ts rebuilds from an allowlist.
  bundles.set("mermaid.js", await bundle("src/mermaid/main.ts", { format: "esm" }));
  // Language packs: data only, loaded for a reader of that language.
  for (const locale of ["zh", "ja"]) bundles.set(`i18n-${locale}.js`, await bundle(`src/i18n/pack-${locale}.ts`, { format: "esm" }));
  // Commit only the gzipped bundles (web.rs embeds .gz and decompresses once on
  // demand for plain clients; package.mjs gunzips them for Python markitai).
  const outputs = new Map();
  for (const [name, bytes] of bundles) outputs.set(`${name}.gz`, gzip(bytes));
  for (const name of ["index.html", "boot.js", "logo.svg"]) outputs.set(name, readFileSync(join(here, "public", name)));
  for (const name of ["marked.js", "purify.js"]) outputs.set(`${name}.gz`, gzip(readFileSync(join(vendor, name))));
  const version = (name) => JSON.parse(readFileSync(join(here, "node_modules", name, "package.json"), "utf8")).version;
  const manifest = {
    note: "Generated by build.mjs; do not edit.",
    source_digest: sourceDigest(),
    tools: { esbuild: version("esbuild"), katex: version("katex"), pele: version("pele"), preact: version("preact"), typescript: version("typescript") },
    vendor: Object.fromEntries(["marked.js", "purify.js"].map((name) => [name, sha256(readFileSync(join(vendor, name)))])),
    files: Object.fromEntries(
      [...outputs.keys()].sort().map((name) => [name, { bytes: outputs.get(name).length, sha256: sha256(outputs.get(name)) }]),
    ),
  };
  outputs.set("manifest.json", Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`));
  return outputs;
}

const outputs = await build();
if (check) {
  const stale = [];
  for (const [name, bytes] of outputs) {
    let current;
    try {
      current = readFileSync(join(dist, name));
    } catch {
      stale.push(`${name} (missing)`);
      continue;
    }
    // Compressed twins are compared by content: zlib builds may encode differently.
    const same = name.endsWith(".gz") ? gunzipSync(current).equals(gunzipSync(bytes)) : current.equals(bytes);
    if (!same && name !== "manifest.json") stale.push(name);
  }
  if (existsSync(dist)) {
    for (const name of readdirSync(dist).sort()) {
      if (!outputs.has(name)) stale.push(`${name} (extra)`);
    }
  }
  const manifest = JSON.parse(readFileSync(join(dist, "manifest.json"), "utf8"));
  if (manifest.source_digest !== sourceDigest()) stale.push("manifest.json (source digest)");
  if (stale.length) {
    console.error(`dist/ is stale; run \`node build.mjs\`:\n  ${stale.join("\n  ")}`);
    process.exit(1);
  }
  console.log(`dist/ matches the sources (${outputs.size} files)`);
} else {
  mkdirSync(dist, { recursive: true });
  for (const name of readdirSync(dist)) {
    if (!outputs.has(name)) unlinkSync(join(dist, name));
  }
  for (const [name, bytes] of outputs) writeFileSync(join(dist, name), bytes);
  const size = (name) => `${name} ${outputs.get(name).length} B`;
  console.log([...outputs.keys()].filter((k) => k.endsWith(".js") || k.endsWith(".js.gz") || k.endsWith(".css") || k.endsWith(".css.gz")).sort().map(size).join(" · "));
}
