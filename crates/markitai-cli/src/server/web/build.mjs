// Build the embedded workbench into dist/ using Bun's native bundler
// (committed; `cargo build` never runs Bun).
//
//   bun build.mjs            write dist/
//   bun build.mjs --check    rebuild in memory and fail when dist/ differs
//   bun build.mjs --watch    watch src/ and public/ and atomically refresh dist/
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
// which scripts/test_web_dist.py checks without Bun).
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, unlinkSync, watch, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const vendor = join(here, "../../../../../vendor/web");
const dist = join(here, "dist");
const check = process.argv.includes("--check");
const watchMode = process.argv.includes("--watch");
const sha256 = (bytes) => new Bun.CryptoHasher("sha256").update(bytes).digest("hex");

/** Deterministic gzip via Bun's native zlib: level 9, zero mtime, "unknown" OS byte. */
function gzip(bytes) {
  const out = Buffer.from(Bun.gzipSync(bytes, { level: 9 }));
  out[4] = 0;
  out[5] = 0;
  out[6] = 0;
  out[7] = 0;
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
  for (const name of ["build.mjs", "bun.lock", "tsconfig.json"]) files.push(join(here, name));
  return files;
}

/** SHA-256 over each source's relative path and bytes (scripts/test_web_dist.py repeats this). */
export function sourceDigest() {
  const hash = new Bun.CryptoHasher("sha256");
  for (const path of sourceFiles()) {
    hash.update(relative(here, path).split("\\").join("/"));
    hash.update("\0");
    hash.update(readFileSync(path));
    hash.update("\0");
  }
  return hash.digest("hex");
}

function assertBuild(result, label) {
  if (!result.success) {
    const detail = result.logs.map((log) => log.message || String(log)).join("\n");
    throw new Error(`Bun.build failed for ${label}:\n${detail}`);
  }
  return result;
}

async function bundle(entry, extra = {}) {
  const result = assertBuild(
    await Bun.build({
      entrypoints: [join(here, entry)],
      target: "browser",
      minify: true,
      external: ["/ui/*"],
      ...extra,
    }),
    entry,
  );
  return Buffer.from(await result.outputs[0].arrayBuffer());
}

/** KaTeX's stylesheet: one woff2 file per face, served at /ui/KaTeX_*.woff2 (the fonts are in vendor/web). */
async function mathStyles() {
  const css = readFileSync(join(here, "node_modules/katex/dist/katex.css"), "utf8");
  const faces = css.replace(/src: url\(fonts\/([\w-]+\.woff2)\) format\("woff2"\)[^;]*;/g, 'src: url(/ui/$1) format("woff2");');
  if (/url\(fonts\//.test(faces)) throw new Error("katex.css has a font face this build does not map");
  const result = assertBuild(
    await Bun.build({
      entrypoints: ["/virtual/math.css"],
      files: { "/virtual/math.css": faces },
      target: "browser",
      minify: true,
      external: ["/ui/*"],
    }),
    "math.css",
  );
  return Buffer.from(await result.outputs[0].arrayBuffer());
}

async function buildAppSplit() {
  const result = assertBuild(
    await Bun.build({
      entrypoints: [join(here, "src/main.tsx")],
      target: "browser",
      format: "esm",
      splitting: true,
      minify: true,
      metafile: true,
      external: ["/ui/*"],
    }),
    "src/main.tsx",
  );
  const normKey = (p) => p.replace(/^\.\//, "").split("\\").join("/");
  const rawFiles = new Map();
  for (const output of result.outputs) {
    rawFiles.set(normKey(output.path), await output.text());
  }
  const outputsMeta = new Map(
    Object.entries(result.metafile.outputs).map(([key, value]) => [normKey(key), value]),
  );
  // Classify each emitted chunk by its role so dist/ and web.rs use stable,
  // deterministic filenames without content hashes.
  const rename = new Map();
  let appRaw = null, settingsRaw = null, viewersRaw = null;
  for (const name of rawFiles.keys()) {
    const entryPoint = outputsMeta.get(name)?.entryPoint?.split("\\").join("/") ?? "";
    if (entryPoint.endsWith("src/main.tsx")) { appRaw = name; rename.set(name, "app.js"); }
    else if (entryPoint.endsWith("src/chunks/settings.ts")) { settingsRaw = name; rename.set(name, "settings.js"); }
    else if (entryPoint.endsWith("src/chunks/viewers.ts")) { viewersRaw = name; rename.set(name, "viewers.js"); }
  }
  if (!appRaw || !settingsRaw || !viewersRaw) {
    throw new Error(`expected app, settings, viewers chunks; got ${[...rawFiles.keys()].join(", ")}`);
  }
  const importedBy = (target) => {
    const owners = [];
    for (const [label, owner] of [["app", appRaw], ["settings", settingsRaw], ["viewers", viewersRaw]]) {
      const meta = outputsMeta.get(owner);
      if (meta?.imports?.some((imp) => !imp.external && normKey(imp.path) === target)) owners.push(label);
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
  const [splitFiles, appCss, pdfViewerCss, highlightJs, brandsJs, mathJs, mathCss, mermaidJs, zhJs, jaJs] = await Promise.all([
    buildAppSplit(),
    bundle("src/styles/app.css"),
    bundle("src/styles/pdf-viewer.css"),
    bundle("src/highlight/main.ts", { format: "esm" }),
    bundle("src/components/brand-marks.ts", { format: "esm" }),
    // Mathematics: KaTeX's renderer, and its stylesheet with the fonts read from /ui/ (woff2 only).
    bundle("src/math/main.ts", { format: "esm" }),
    mathStyles(),
    // Mermaid diagrams: Pele, whose SVG lib/diagram.ts rebuilds from an allowlist.
    bundle("src/mermaid/main.ts", { format: "esm" }),
    // Language packs: data only, loaded for a reader of that language.
    bundle("src/i18n/pack-zh.ts", { format: "esm" }),
    bundle("src/i18n/pack-ja.ts", { format: "esm" }),
  ]);
  for (const name of [...splitFiles.keys()].sort()) bundles.set(name, splitFiles.get(name));
  bundles.set("app.css", appCss);
  bundles.set("pdf-viewer.css", pdfViewerCss);
  bundles.set("highlight.js", highlightJs);
  bundles.set("brands.js", brandsJs);
  bundles.set("math.js", mathJs);
  bundles.set("math.css", mathCss);
  bundles.set("mermaid.js", mermaidJs);
  bundles.set("i18n-zh.js", zhJs);
  bundles.set("i18n-ja.js", jaJs);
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
    tools: { bun: Bun.version, katex: version("katex"), pele: version("pele"), preact: version("preact"), typescript: version("typescript") },
    vendor: Object.fromEntries(["marked.js", "purify.js"].map((name) => [name, sha256(readFileSync(join(vendor, name)))])),
    files: Object.fromEntries(
      [...outputs.keys()].sort().map((name) => [name, { bytes: outputs.get(name).length, sha256: sha256(outputs.get(name)) }]),
    ),
  };
  outputs.set("manifest.json", Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`));
  return outputs;
}

/** Atomically publish `outputs` into `targetDir` using unique per-write temporary files
 * so concurrent builds (e.g. `--watch` + one-shot build) never race on shared `.tmp` names
 * or leave stale temporary files behind. Publishes `manifest.json` last. */
export function publishFiles(targetDir, outputs) {
  mkdirSync(targetDir, { recursive: true });
  for (const name of readdirSync(targetDir)) {
    if (!outputs.has(name) && !name.endsWith(".tmp")) {
      try {
        unlinkSync(join(targetDir, name));
      } catch (error) {
        if (error?.code !== "ENOENT") throw error;
      }
    }
  }
  const ordered = [...outputs.entries()].sort(([a], [b]) => {
    if (a === "manifest.json") return 1;
    if (b === "manifest.json") return -1;
    return a.localeCompare(b);
  });
  for (const [name, bytes] of ordered) {
    const tmp = join(targetDir, `.${name}.${process.pid}.${randomBytes(6).toString("hex")}.tmp`);
    let renamed = false;
    try {
      writeFileSync(tmp, bytes, { flag: "wx" });
      renameSync(tmp, join(targetDir, name));
      renamed = true;
    } finally {
      if (!renamed) {
        try {
          unlinkSync(tmp);
        } catch {
          /* ignore if never created or already moved */
        }
      }
    }
  }
}

function writeOutputs(outputs) {
  publishFiles(dist, outputs);
  const size = (name) => `${name} ${outputs.get(name).length} B`;
  console.log([...outputs.keys()].filter((k) => k.endsWith(".js") || k.endsWith(".js.gz") || k.endsWith(".css") || k.endsWith(".css.gz")).sort().map(size).join(" · "));
}

if (import.meta.main) {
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
      const same = name.endsWith(".gz")
        ? Buffer.from(Bun.gunzipSync(current)).equals(Buffer.from(Bun.gunzipSync(bytes)))
        : current.equals(bytes);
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
      console.error(`dist/ is stale; run \`bun build.mjs\`:\n  ${stale.join("\n  ")}`);
      process.exit(1);
    }
    console.log(`dist/ matches the sources (${outputs.size} files)`);
  } else {
    writeOutputs(outputs);
    if (watchMode) {
      let timer = null;
      let running = false;
      let dirty = false;
      const rebuild = async () => {
        if (running) {
          dirty = true;
          return;
        }
        running = true;
        dirty = false;
        try {
          const started = performance.now();
          writeOutputs(await build());
          console.log(`[watch] rebuilt in ${Math.round(performance.now() - started)} ms`);
        } catch (error) {
          console.error(`[watch] build failed: ${error instanceof Error ? error.message : String(error)}`);
        } finally {
          running = false;
          if (dirty) void rebuild();
        }
      };
      const trigger = (_event, filename) => {
        if (typeof filename === "string" && filename.endsWith(".test.ts")) return;
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => {
          timer = null;
          void rebuild();
        }, 60);
      };
      watch(join(here, "src"), { recursive: true }, trigger);
      watch(join(here, "public"), { recursive: true }, trigger);
      console.log(`[watch] watching src/ and public/ -> ${dist}`);
    }
  }
}
