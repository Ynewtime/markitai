// Enforce single-source token parity across app.css (light + auto dark + explicit dark),
// public/index.html theme-color, and the native desktop shells' first-frame colors.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { CORE_TOKENS, NATIVE_WINDOW_BG } from "./tokens.ts";

const webRoot = new URL("../../", import.meta.url);
const repoRoot = new URL("../../../../../../../", import.meta.url);
const read = (path: string, base = webRoot) => readFileSync(new URL(path, base), "utf8");

function tokenBlock(css: string, selector: string): Map<string, string> {
  const clean = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const at = clean.indexOf(`${selector} {`);
  assert.ok(at >= 0, `missing ${selector} in app.css`);
  const start = clean.indexOf("{", at) + 1;
  const body = clean.slice(start, clean.indexOf("}", start));
  return new Map([...body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)].map((m) => [m[1]!, m[2]!.trim().replace(/\s+/g, " ")]));
}

test("app.css light, automatic dark, and explicit dark blocks agree with tokens.ts", () => {
  const css = read("src/styles/app.css");
  const light = tokenBlock(css, ":root");
  const autoDark = tokenBlock(css, ':root:not([data-theme="light"])');
  const explicitDark = tokenBlock(css, ':root[data-theme="dark"]');

  for (const [name, spec] of Object.entries(CORE_TOKENS)) {
    assert.equal(light.get(name), spec.light, `light ${name}`);
    const expectedDark = spec.dark;
    const autoVal = autoDark.get(name) ?? light.get(name);
    const explicitVal = explicitDark.get(name) ?? light.get(name);
    assert.equal(autoVal, expectedDark, `auto dark ${name}`);
    assert.equal(explicitVal, expectedDark, `explicit dark ${name}`);
  }
});

test("index.html and all native desktop shells stay synced with NATIVE_WINDOW_BG and core tokens", () => {
  const html = read("public/index.html");
  assert.ok(html.includes(`content="${NATIVE_WINDOW_BG.light}"`), "index.html light theme-color");
  assert.ok(html.includes(`content="${NATIVE_WINDOW_BG.dark}"`), "index.html dark theme-color");

  const mwView = read("desktop/native/core/mw_view.c", repoRoot);
  for (const key of ["--bg", "--surface", "--text-1", "--text-2", "--hairline", "--accent", "--accent-contrast"] as const) {
    assert.ok(mwView.includes(`${key}: ${CORE_TOKENS[key].light}`), `mw_view.c light ${key}`);
    assert.ok(mwView.includes(`${key}: ${CORE_TOKENS[key].dark}`), `mw_view.c dark ${key}`);
  }

  const macos = read("desktop/native/macos/mw_macos_app.m", repoRoot);
  assert.ok(macos.includes("0x09 / 255.0") && macos.includes("0x0b / 255.0"), "mw_macos_app.m dark window bg (#09090b)");
  assert.ok(macos.includes("0xfa / 255.0"), "mw_macos_app.m light window bg (#fafafa)");

  const windows = read("desktop/native/windows/mw_windows_app.c", repoRoot);
  assert.ok(windows.includes("0x09, 0x09, 0x0b") && windows.includes("0xfa, 0xfa, 0xfa"), "mw_windows_app.c window bg");

  const linux = read("desktop/native/linux/mw_linux_app.c", repoRoot);
  assert.ok(linux.includes("0x09 / 255.0") && linux.includes("0xfa / 255.0"), "mw_linux_app.c window bg");
});
