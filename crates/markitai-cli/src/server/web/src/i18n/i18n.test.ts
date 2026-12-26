import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import { en } from "./en.ts";
import { apiErrorText, isUnsupported, itemErrorText, message, MESSAGES, MESSAGES_EN, persistenceText, producibleKeys, registerMessages, serviceNote } from "./errors.ts";
import { ja as jaMessages } from "./errors-ja.ts";
import { zh as zhMessages } from "./errors-zh.ts";
import { ja } from "./ja.ts";
import { detectLocale } from "./locale.ts";
import { formatAttemptReason } from "../lib/fetch-strategy.ts";
import { zh } from "./zh.ts";

// The browser loads these packs on demand; the tests register them directly.
registerMessages("zh", zhMessages);
registerMessages("ja", jaMessages);

const placeholders = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
const server = new URL("../../../", import.meta.url);
const read = (relative: string, base: URL = server) => readFileSync(new URL(relative, base), "utf8");

test("every interface language defines the same entries with the same shapes", () => {
  for (const table of [zh, ja]) {
    assert.deepEqual(Object.keys(table).sort(), Object.keys(en).sort());
    for (const [key, value] of Object.entries(en)) {
      const other = (table as Record<string, unknown>)[key];
      assert.equal(typeof other, typeof value, key);
      if (typeof value === "function") assert.equal((other as () => unknown).length, value.length, key);
      else assert.ok((other as string).length > 0, key);
    }
  }
});

test("visible copy keeps the voice: no dashes as separators", () => {
  for (const table of [en, zh, ja]) {
    for (const [key, value] of Object.entries(table)) {
      if (typeof value === "string") assert.ok(!/[–—]/.test(value), key);
    }
  }
  assert.equal(en.summaryDone(3, 4, 1, 0, 0), "3 of 4 converted, 1 failed.");
  assert.equal(en.modelsToAdd(2), "Add 2 models");
  assert.equal(en.modelsToRemove(1), "Remove 1 model");
  assert.equal(zh.retryFailedN(3), "重试失败项（3）");
});

test("service messages exist in every language with the same placeholders", () => {
  for (const locale of ["zh", "ja"] as const) {
    assert.deepEqual(Object.keys(MESSAGES[locale]).sort(), Object.keys(MESSAGES_EN).sort());
    for (const [key, text] of Object.entries(MESSAGES_EN)) {
      assert.deepEqual(placeholders(MESSAGES[locale][key as keyof typeof MESSAGES_EN] ?? ""), placeholders(text), `${locale} ${key}`);
    }
  }
  const keys = producibleKeys();
  assert.ok(keys.length > 70, `only ${keys.length}`);
  for (const key of keys) assert.ok(key in MESSAGES_EN, key);
});

test("an explicit language wins, otherwise the browser language decides", () => {
  assert.equal(detectLocale("zh", "en-US"), "zh");
  assert.equal(detectLocale("en", "zh-CN"), "en");
  assert.equal(detectLocale(null, "zh-TW"), "zh");
  assert.equal(detectLocale(null, "ja-JP"), "ja");
  assert.equal(detectLocale("ja", "en-US"), "ja");
  assert.equal(detectLocale("fr", "de-DE"), "en");
  // Node answers navigator.language with the host's language (zh-CN on a
  // Chinese system), so the test removes it to see a page that has none.
  const host = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { value: undefined, configurable: true });
  try {
    assert.equal(detectLocale(null, undefined), "en");
  } finally {
    if (host) Object.defineProperty(globalThis, "navigator", host);
    else delete (globalThis as { navigator?: unknown }).navigator;
  }
});

test("every reason the Rust service sends and every core error code has localized text", () => {
  const rust = [
    "http.rs",
    "types.rs",
    "security.rs",
    "files.rs",
    "store.rs",
    "rerun.rs",
    "jobs.rs",
    "providers.rs",
    "tickets.rs",
    "original.rs",
    "retention.rs",
    "settings.rs",
    "update.rs",
    ...readdirSync(new URL("settings/", server)).map((name) => `settings/${name}`),
  ]
    .map((name) => read(name))
    .join("\n");
  const reasons = new Set([...rust.matchAll(/(?:ApiError|Self)::(?:new|structured)\(\s*\d+,\s*"([a-z_]+)"/g)].map((match) => match[1]));
  for (const reason of ["request_too_large", "invalid_multipart"]) {
    assert.ok(rust.includes(`"${reason}"`), reason);
    reasons.add(reason);
  }
  assert.ok(reasons.size > 50, `only ${reasons.size} reasons found`);
  // Routing and startup errors keep the generic status wording by design.
  const generic = new Set(["route_not_found", "method_not_allowed", "invalid_allowed_host"]);
  for (const reason of reasons) {
    if (generic.has(reason ?? "")) continue;
    assert.notEqual(apiErrorText("en", { detail: "service words", reason })?.text, "service words", `unmapped reason ${reason}`);
  }
  const core = read("../../../markitai-core/src/types.rs");
  const codes = new Set(
    [...core.slice(core.indexOf("pub fn code"), core.indexOf("pub type Result")).matchAll(/=> "([a-z_]+)"/g)].map((match) => match[1]),
  );
  assert.ok(codes.size >= 9, [...codes].join());
  for (const code of ["cancelled", "shutdown", "internal_error", "enhancement_failed", "no_output", "output_conflict", "file_not_found", "output_identity_conflict"]) {
    assert.ok(rust.includes(`"${code}"`), code);
    codes.add(code);
  }
  for (const code of codes) {
    assert.notEqual(itemErrorText("en", { error: "opaque words", error_code: code }).text, "opaque words", `unmapped code ${code}`);
  }
});

test("the English phrases recognized here are still the ones the core and the service write", () => {
  const tree = (relative: string) =>
    readdirSync(new URL(relative, server), { recursive: true })
      .filter((name) => name.endsWith(".rs"))
      .map((name) => read(`${relative}${name}`))
      .join("\n");
  const rust = tree("../../../markitai-core/src/") + tree("../../../markitai-vision/src/") + tree("./");
  for (const phrase of [
    "No model configured",
    "Unsupported file format: ",
    " Supported extensions: ",
    "Local OCR requires macOS",
    "{BACKEND_VARIABLE}=vision selects macOS Vision",
    "unset it or choose paddle",
    "{BACKEND_VARIABLE} must be vision or paddle",
    "Local OCR needs the model {}",
    "which is not installed: {}",
    "Local OCR download of {} failed ({cause})",
    "Local OCR models: {message}",
    "to replace this damaged managed model; ordinary OCR will not overwrite it",
    "managed home must be owned by this user and not writable by others",
    "managed installation directory must be owned by this user and private",
    "installation file is a link, junction or special file",
    "installation file must be private, owned by this user and have one hard link",
    "installation directory changed or is unsafe",
    "installation directory is a link, junction or special file",
    "installation file changed while it was held",
    "installation lock was replaced",
    "the download of {} does not match its published size and SHA-256; nothing was installed",
    "Local OCR: {message}",
    "PDF page media: {message}",
    "local OCR failed on page {}: {error}",
    "Vision stopped responding: a text recognition never returned",
    "Vision stopped responding: a text recognition did not finish in up to {} tries",
    "Vision text recognition failed: {detail}",
    "LLM returned HTTP {status}",
    "the model is not available in this region",
    "the account's quota or billing does not allow this request",
    "the model is unavailable",
    "LLM request timed out",
    "LLM request failed",
    "HTTP {}",
    "served a verification page",
    "served a login page",
    "instead of the content",
    "HTML challenge page cannot be extracted",
    "Cloudflare bot check",
    "open the page in your browser and save it",
    "No running local browser with remote debugging enabled was found",
    "Live browser connection was rejected or timed out",
    "Cannot connect to local browser debugging port",
    "Remote fetching is disabled by policy",
    "URL returned no extractable content",
    "Model connection test timed out",
    "Model connection request failed",
    "Model connection returned HTTP {status}",
    "An API endpoint is required",
    "{} responded",
    "Model credentials or endpoint configuration are invalid or unavailable",
    "This model provider is not supported by the native runtime",
    "Model connection test failed",
    "Model discovery failed; check endpoint",
    "Refresh failed; showing previously discovered models",
    "Model discovery wait timed out",
    "Too many model discovery requests are active",
    "cancelled (stopped by request)",
    "cancelled (server shutdown)",
    "LLM enhancement did not produce an enhanced result",
    "history could not be persisted; completed artifacts remain available until shutdown",
    "output rollback failed; restart to recover the previous result",
    "item deletion rollback failed; restart to recover",
  ]) {
    assert.ok(rust.includes(phrase), `no Rust source writes "${phrase}" any more`);
  }
});

test("item errors are localized by code or shape, keeping the original wording", () => {
  const cases: [Parameters<typeof itemErrorText>[1], string][] = [
    [{ error: "cancelled (stopped by request)", error_code: "cancelled" }, "Stopped before conversion · retry to convert it"],
    [{ error: "No model configured; set MODEL", error_code: "no_model_configured" }, MESSAGES_EN.errNoModel],
    [{ error: "HTTP 404 for https://example.com/a: gone", kind: "url", error_code: "fetch_error" }, "The page was not found (HTTP 404)."],
    [{ error: "HTTP 429", kind: "url" }, "The website is limiting requests (HTTP 429). Try again later."],
    [{ error: "operation timed out", kind: "url" }, "Fetching this page took too long."],
    [{ error: "Office export timed out", kind: "file" }, "The conversion took too long and was stopped."],
    [{ error: "LLM returned HTTP 403: the model is not available in this region" }, MESSAGES_EN.errModelRegion.replace("{status}", "403")],
    [
      { error: "LLM returned HTTP 403: the model is not available in this region (deployment openrouter/test at openrouter.ai)" },
      MESSAGES_EN.errModelRegion.replace("{status}", "403"),
    ],
    [
      { error: "LLM returned HTTP 500 (server_error): The server had an error. (deployment openai/test at api.openai.com)" },
      MESSAGES_EN.errModelServer.replace("{status}", "500"),
    ],
    [{ error: "LLM request failed: connection refused (deployment openai/test at 127.0.0.1:9)" }, MESSAGES_EN.probeUnreachable],
    [{ error: "LLM request timed out: no response within 3 s (deployment openai/test at 127.0.0.1:9)" }, MESSAGES_EN.errModelTimeout],
    [{ error: "error sending request: tcp connect error: Connection refused", kind: "url" }, MESSAGES_EN.errUnreachable],
    [{ error: "Input exceeds the 500 MiB limit", error_code: "invalid_input" }, "The input is larger than a supported limit (500 MiB)."],
    [{ error: "Malformed XML", error_code: "conversion_error" }, "The document could not be converted. Check that the original file opens correctly, then review the error details."],
  ];
  for (const [item, text] of cases) {
    const result = itemErrorText("en", item);
    assert.equal(result.text, text, String(item.error));
    assert.equal(result.detail, item.error, String(item.error));
  }
  assert.equal(itemErrorText("en", { error: "cancelled (stopped by request)" }).hint, true);
  assert.deepEqual(itemErrorText("en", { error: "something entirely new" }), { text: "something entirely new", detail: "", hint: false, formats: "" });
  const unsupported = itemErrorText("en", { error: "Unsupported file format: '.xyz'. Supported extensions: .csv .docx.", error_code: "unsupported" });
  assert.equal(unsupported.text, "This file type is not supported: '.xyz'.");
  assert.equal(unsupported.formats, ".csv .docx");
  assert.equal(itemErrorText("zh", { error: "HTTP 404", kind: "url" }).text, "网页不存在（HTTP 404）。");
  assert.equal(itemErrorText("zh", { error: "x", error_code: "conversion_error" }).text, "无法转换这个文档。请确认原文件能正常打开，具体原因见错误详情。");
});

test("site verification, login, Cloudflare, and anti-bot fetch refusals show actionable localized messages", () => {
  const cases: [string, keyof typeof MESSAGES_EN, Record<string, string>?][] = [
    [
      "Bilibili served a verification page instead of the content: it shows a captcha to clients that do not run its scripts; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file",
      "errPageVerification",
    ],
    [
      "HTML challenge page cannot be extracted; browser challenge fallback is not implemented",
      "errPageVerification",
    ],
    [
      "X served a login page instead of the content: it requires signing in to view restricted posts; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file",
      "errPageLogin",
    ],
    [
      "HTTP 403 for https://medium.com/@a/b: Medium refuses automated clients behind a Cloudflare bot check; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file",
      "errPageCloudflare",
      { status: "403" },
    ],
    [
      "HTTP 403 for https://www.zhihu.com/question/1: Zhihu refuses automated clients; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file",
      "errPageAntiBotHttp",
      { status: "403" },
    ],
    [
      "Medium refuses automated clients behind a Cloudflare bot check; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file; the remote services tried failed (HTTP 502)",
      "errPageAntiBot",
    ],
    [
      "HTTP 403 for https://example.com/private: the site refused access; it may block automated clients or need a login",
      "errPageDenied",
      { status: "403" },
    ],
    [
      "No running local browser with remote debugging enabled was found; open chrome://inspect/#remote-debugging in Chrome (or Edge) and enable remote debugging, then retry",
      "errLiveBrowserMissing",
    ],
    [
      "Local browser remote-debugging permission denied: port 9222 is listening locally, but the OS denied reading DevToolsActivePort for Google Chrome; if macOS privacy controls blocked access, grant Full Disk Access to Markitai in System Settings → Privacy & Security (toggle off and back on after updates), then retry",
      "errLiveBrowserPermission",
    ],
    [
      "Live browser connection was rejected or timed out; click Allow in the browser's remote debugging prompt and verify chrome://inspect/#remote-debugging is enabled",
      "errLiveBrowserRejected",
    ],
  ];
  for (const [error, key, values] of cases) {
    for (const locale of ["en", "zh", "ja"] as const) {
      const result = itemErrorText(locale, { error, error_code: "fetch_error", kind: "url" });
      assert.equal(result.text, message(locale, key, values), `${locale}: ${error}`);
      assert.equal(result.detail, error, `${locale}: detail kept`);
      assert.notEqual(result.text, MESSAGES[locale].errFetch, `${locale}: must not fall back to generic errFetch`);
    }
  }
});

test("current portable OCR errors explain the right recovery and keep the original detail", () => {
  const model = "ppocrv6-det-small";
  const path = "C:\\Markitai state\\models\\ocr\\ppocrv6-det-small-12345678\\model.onnx";
  const remedy = `run \`markitai doctor --fix\` where the network is reachable, or download https://example.test/model.onnx (SHA-256 ${"a".repeat(64)}, 9929594 bytes) to ${path}`;
  const repair = "; run `markitai doctor --fix` to replace this damaged managed model; ordinary OCR will not overwrite it";
  const cases: [string, string, keyof typeof MESSAGES_EN][] = [
    ["MARKITAI_OCR_BACKEND=vision selects macOS Vision, which needs macOS 11 or later; unset it or choose paddle", "unsupported", "errOcrVisionSelection"],
    ["MARKITAI_OCR_BACKEND must be vision or paddle", "config_error", "errOcrBackendSetting"],
    // A model that is missing or whose download failed is `fetch_error`; an older server says `unsupported`.
    [`Local OCR needs the model ${model}, which is not installed: ${remedy}`, "fetch_error", "errOcrModelMissing"],
    [`Local OCR needs the model ${model}, which is not installed: ${remedy}`, "unsupported", "errOcrModelMissing"],
    [`Local OCR download of ${model} failed (official download could not be reached); any existing damaged file was kept: ${remedy}`, "fetch_error", "errOcrModelDownload"],
    [`Local OCR download of ${model} failed (official download could not be reached); any existing damaged file was kept: ${remedy}`, "unsupported", "errOcrModelDownload"],
    [`Local OCR download of ${model} failed (official download was interrupted: timed out); any existing damaged file was kept: ${remedy}`, "fetch_error", "errOcrModelDownload"],
    [`Local OCR download of ${model} failed (official download was interrupted: timed out); any existing damaged file was kept: ${remedy}`, "unsupported", "errOcrModelDownload"],
    [`Local OCR models: ${path} has 10 bytes instead of its published 9929594 bytes${repair}`, "conversion_error", "errOcrModelCorrupt"],
    [`Local OCR models: ${path} does not match its published SHA-256${repair}`, "conversion_error", "errOcrModelCorrupt"],
    [`Local OCR models: the download of ${model} does not match its published size and SHA-256; nothing was installed`, "conversion_error", "errOcrModelPreparation"],
  ];
  for (const [error, error_code, key] of cases) {
    for (const locale of ["en", "zh"] as const) {
      const result = itemErrorText(locale, { error, error_code, kind: "file" });
      assert.equal(result.text, MESSAGES[locale][key], error);
      assert.equal(result.detail, error, error);
      assert.equal(result.hint, false);
      assert.notEqual(result.text, MESSAGES[locale].errOcrUnavailable, error);
    }
  }
});

const VISION_STOPPED =
  "Local OCR: Vision stopped responding: a text recognition did not finish in up to 6 tries. Run the program again, or read with the portable engine (MARKITAI_OCR_BACKEND=paddle)";
const OCR_LOCALES = ["en", "zh", "ja"] as const;

test("a reading that failed says text recognition failed, in every language", () => {
  assert.equal(MESSAGES.en.errOcrFailed, "Text recognition (OCR) failed. Retry, and check the details if it happens again.");
  assert.equal(MESSAGES.zh.errOcrFailed, "OCR 文字识别失败。请重试；如再次出现，请查看错误详情。");
  const failures = [
    // Every reader stopped, and the reading in process that never returned.
    VISION_STOPPED,
    "Local OCR: Vision stopped responding: a text recognition never returned, and it reads nothing more in this process. Run the program again, or read with the portable engine (MARKITAI_OCR_BACKEND=paddle)",
    "Local OCR: Vision text recognition failed: Vision reported failure without an error",
    "Local OCR: a Vision text recognition took more than 900 seconds and was cancelled",
    "Local OCR: recognition model returned invalid probabilities",
    // The reader's own words, which must not read as a conversion that took too long.
    "Local OCR: Vision text recognition failed: The operation timed out",
    "PDF page media: local OCR failed on page 3: Local OCR: Vision text recognition failed: The operation timed out",
    "Conversion failed: OCRError: OCR failed on 1 of 1 page(s) of scan.pdf (pages 1): operation timed out",
    // Pixels the core made itself are not the file's failure, though they read like one.
    "Local OCR: cannot decode prepared OCR image",
    "Local OCR: enlarged OCR image exceeds 32 million pixels",
    // A scanned page, in Rust whatever stopped the reading, and in Python.
    `PDF page media: local OCR failed on page 3: ${VISION_STOPPED}`,
    "PDF page media: local OCR failed on page 3: PDF page media: a recognition thread failed",
    "PDF page media: local OCR failed on page 3: Local OCR: cannot decode image",
    "Conversion failed: OCRError: OCR failed on 5 of 5 page(s) of scan.pdf (pages 1-5): boom",
    "Conversion failed: OCRError: OCR failed for scan.png:",
    // Python's single image, whose longer cause keeps the OCRError, and its engine's own.
    "Conversion failed: OCRError: OCR failed for english.png: Failed to download https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
    "Conversion failed: RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Conv node. std::bad_alloc",
  ];
  for (const error of failures) {
    for (const locale of OCR_LOCALES) {
      const result = itemErrorText(locale, { error, error_code: "conversion_error", kind: "file" });
      assert.equal(result.text, MESSAGES[locale].errOcrFailed, error);
      assert.equal(result.detail, error, error);
      assert.equal(result.hint, false, error);
    }
    assert.equal(isUnsupported({ error, error_code: "conversion_error" }), false, error);
  }
});

test("a scanned page keeps the way out its cause names", () => {
  const model = "ppocrv6-det-small";
  const causes: [string, keyof typeof MESSAGES_EN][] = [
    [`Local OCR needs the model ${model}, which is not installed: run \`markitai doctor --fix\``, "errOcrModelMissing"],
    [`Local OCR download of ${model} failed (official download could not be reached); any existing damaged file was kept: run \`markitai doctor --fix\``, "errOcrModelDownload"],
    ["Local OCR models: /state/model.onnx has 10 bytes instead of its published 99 bytes; run `markitai doctor --fix` to replace this damaged managed model; ordinary OCR will not overwrite it", "errOcrModelCorrupt"],
    ["Local OCR models: /state/install.lock: installation lock was replaced", "errOcrModelPath"],
    ["Local OCR models: cannot stage a download", "errOcrModelPreparation"],
    ["Local OCR requires macOS 11 or later; no local OCR backend is available on this platform", "errOcrUnavailable"],
    ["MARKITAI_OCR_BACKEND must be vision or paddle", "errOcrBackendSetting"],
    ["ocr.lang is not a language the portable OCR models read (tlh); use en", "errOcrLanguage"],
    ["ocr.lang is not supported by the installed macOS Vision text recognizer (tlh); it reads en-US", "errOcrLanguage"],
    ["Conversion failed: OCRLanguageError: Unsupported ocr.lang 'xx': use en, zh", "errOcrLanguage"],
  ];
  for (const [cause, key] of causes) {
    const error = `PDF page media: local OCR failed on page 12: ${cause}`;
    for (const locale of OCR_LOCALES) {
      const page = itemErrorText(locale, { error, error_code: "conversion_error", kind: "file" });
      assert.equal(page.text, MESSAGES[locale][key], error);
      assert.equal(page.detail, error, error);
      assert.equal(page.text, itemErrorText(locale, { error: cause, kind: "file" }).text, error);
    }
  }
});

test("an image turned down as given and other conversion failures do not blame text recognition", () => {
  const generic: [string, keyof typeof MESSAGES_EN, Record<string, string>?][] = [
    // The core's refusals of an image, each checked below against its source.
    ["Local OCR: cannot identify image encoding", "errConversion"],
    ["Local OCR: cannot decode TIFF image", "errConversion"],
    ["Local OCR: cannot decode image", "errConversion"],
    ["Local OCR: decoded image exceeds 32 million pixels", "errConversion"],
    ["Local OCR: cannot read image orientation", "errConversion"],
    ["Local OCR: cannot decode image pixels", "errConversion"],
    ["Local OCR: RGB image byte length overflow", "errConversion"],
    ["Local OCR: RGB image byte length does not match its dimensions", "errConversion"],
    ["Local OCR: cannot prepare bounded OCR image", "errConversion"],
    // Goes on to the size-limit shape.
    ["Local OCR: image input is empty or exceeds 64 MiB", "errTooLarge", { limit: "64 MiB" }],
    // The same media step, with no reading in it.
    ["PDF page media: renderer and extractor disagree on page count", "errConversion"],
    ["PDF page media: rendered page exceeds the 32-million-pixel limit", "errConversion"],
    // Python's SVG with nothing to render, its damaged image, which a retry cannot
    // read either, and a single image's cause that arrives alone.
    ["Conversion failed: OCRError: scan.svg has nothing to render", "errConversion"],
    ["Conversion failed: OCRError: OCR failed for truncated.png: image file is truncated", "errConversion"],
    ["Conversion failed: RuntimeError: boom", "errConversion"],
    // Nothing is wrong with the file, whichever library ran out.
    ["Conversion failed: MemoryError: (736, 2016, 3)", "errOutOfMemory"],
    ["Conversion failed: _ArrayMemoryError: Unable to allocate 4.00 GiB", "errOutOfMemory"],
    // Set up without its OCR extra, as its README's server install is.
    [
      'Conversion failed: --ocr requires the optional OCR backend (RapidOCR), which is not installed. uv tool install "markitai[ocr]" --force',
      "errOcrUnavailable",
    ],
    ["Malformed XML", "errConversion"],
  ];
  for (const [error, key, values] of generic) {
    for (const locale of OCR_LOCALES) {
      const result = itemErrorText(locale, { error, error_code: "conversion_error", kind: "file" });
      assert.equal(result.text, message(locale, key, values), error);
      assert.notEqual(result.text, MESSAGES[locale].errOcrFailed, error);
      assert.equal(result.detail, error, error);
    }
  }
  const pixels = read("../../../markitai-core/src/ocr/pixels.rs") + read("../../../markitai-vision/src/pixels.rs");
  for (const [error] of generic) {
    if (!error.startsWith("Local OCR: ")) continue;
    const phrase = `"${error.replace("Local OCR: ", "")}"`;
    assert.ok(pixels.includes(phrase), `pixels.rs no longer turns an image down with ${phrase}`);
  }
});

test("only missing-model and download OCR errors can retry an unsupported item", () => {
  for (const error of [
    "Local OCR needs the model ppocrv6-det-small, which is not installed: run `markitai doctor --fix` where the network is reachable",
    "Local OCR download of ppocrv6-det-small failed (official download could not be reached); any existing damaged file was kept: run `markitai doctor --fix`",
    "Chromium is not installed; run 'markitai doctor --fix' to install Chrome Headless Shell",
    "The page needs JavaScript, and no local browser (Chrome or Chromium) was found; install one or set MARKITAI_BROWSER_EXECUTABLE (see 'markitai doctor')",
    "fetch.playwright.executable_path is /Applications/Missing.app, which is not an executable file; point it at Chrome",
  ]) {
    assert.equal(isUnsupported({ error, error_code: "unsupported" }), false, error);
  }
  for (const error of [
    "Unsupported file format: '.xyz'.",
    "MARKITAI_OCR_BACKEND=vision selects macOS Vision, which needs macOS 11 or later; unset it or choose paddle",
    "Local OCR requires macOS 11 or later; no local OCR backend is available on this platform",
    "Unknown unsupported capability",
    "Local OCR needs something else",
    "Local OCR download was not requested",
    "",
  ]) {
    assert.equal(isUnsupported({ error, error_code: "unsupported" }), true, error);
  }
  assert.equal(isUnsupported({ error: "Unsupported file format: '.xyz'." }), true);
  assert.equal(isUnsupported({ error: "ordinary conversion error", error_code: "conversion_error" }), false);
  // The service's own code for a download that failed, on an image and on a scanned page.
  for (const error of [
    "Local OCR download of ppocrv6-det-small failed (official download could not be reached); any existing damaged file was kept: run `markitai doctor --fix`",
    "PDF page media: local OCR failed on page 2: Local OCR download of ppocrv6-det-small failed (official download could not be reached); any existing damaged file was kept: run `markitai doctor --fix`",
  ]) {
    assert.equal(isUnsupported({ error, error_code: "fetch_error" }), false, error);
    assert.equal(itemErrorText("en", { error, error_code: "fetch_error", kind: "file" }).text, MESSAGES.en.errOcrModelDownload, error);
  }
});

test("unsafe portable OCR paths require inspection, never blind automatic repair", () => {
  const reasons = [
    "installation file is a link, junction or special file",
    "installation file must be private, owned by this user and have one hard link",
    "managed home must be owned by this user and not writable by others",
    "managed installation directory must be owned by this user and private",
    "installation directory is a link, junction or special file",
    "installation directory changed or is unsafe",
    "installation file changed while it was held",
    "installation lock was replaced",
  ];
  for (const reason of reasons) {
    // Preflight reports once; an unsafe state returned by install can retain a nested prefix.
    for (const prefix of ["Local OCR models: ", "Local OCR models: Local OCR models: "]) {
      const error = `${prefix}C:\\Markitai state\\models\\ocr\\install.lock: ${reason}`;
      for (const locale of ["en", "zh"] as const) {
        const result = itemErrorText(locale, { error, error_code: "conversion_error" });
        assert.equal(result.text, MESSAGES[locale].errOcrModelPath, error);
        assert.equal(result.detail, error);
        assert.ok(result.text.includes("markitai doctor"), locale);
        assert.ok(!result.text.includes("doctor --fix"), locale);
      }
    }
  }
});

test("API refusals are read by reason, then structured code, then status code", () => {
  const keyless = "a connection with a key cannot become one without a key at another address; add a new connection for that server instead";
  assert.deepEqual(apiErrorText("en", { detail: keyless, code: "invalid_request", reason: "invalid_settings_request" }), { text: MESSAGES_EN.errKeylessMove, detail: keyless });
  assert.deepEqual(apiErrorText("en", { detail: "file exceeds upload limit", code: "payload_too_large", reason: "file_too_large" }), {
    text: MESSAGES_EN.errFileTooLarge,
    detail: "file exceeds upload limit",
  });
  assert.equal(apiErrorText("en", { detail: { code: "stale_revision", current_revision: "r2" }, code: "conflict" })?.text, MESSAGES_EN.errStaleRevision);
  assert.equal(apiErrorText("zh", { detail: "x", code: "rate_limited" })?.text, MESSAGES.zh.errBusy);
  assert.deepEqual(apiErrorText("en", { detail: "plain words" }), { text: "plain words", detail: "" });
  assert.equal(apiErrorText("en", null), null);
});

test("a cloud login refused an address is one template, label and credential filled in", () => {
  // Python markitai 1.3.0's and Rust's detail, verbatim (contract v1.9).
  const refusal = (label: string, credential: string) =>
    `api_base: ${label} models send the server's own ${credential} to any address, so here they can only use ${label}'s own endpoint; set another address in the config file`;
  const body = (detail: string) => ({ detail, code: "invalid_request", reason: "invalid_settings_request" });
  const vertex = refusal("Vertex AI", "Google credentials");
  assert.deepEqual(apiErrorText("zh", body(vertex)), {
    text: "Vertex AI 模型会把这台服务器自己的 Google 凭据发送到给它的任何地址，所以这里只能使用 Vertex AI 自己的接口。其他地址请在配置文件中设置。",
    detail: vertex,
  });
  assert.deepEqual(apiErrorText("ja", body(vertex)), {
    text: "Vertex AI のモデルは、このサーバー自身の Google の認証情報を指定されたどのアドレスにも送信するため、ここでは Vertex AI 自身のエンドポイントしか使えません。別のアドレスは設定ファイルで指定してください。",
    detail: vertex,
  });
  assert.equal(
    apiErrorText("en", body(vertex))?.text,
    "Vertex AI models would send this server's own Google credentials to any address they are given, so here they can only use Vertex AI's own endpoint. Set another address in the config file.",
  );
  // A token variable is named as it is; the label is whatever the server sends.
  for (const [label, credential] of [
    ["watsonx", "WATSONX_TOKEN"],
    ["GigaChat", "GIGACHAT_ACCESS_TOKEN"],
    ["Some Cloud", "SOME_CLOUD_TOKEN"],
  ]) {
    for (const locale of ["en", "zh", "ja"] as const) {
      const result = apiErrorText(locale, body(refusal(label, credential)));
      const word = locale === "en" ? credential : ` ${credential} `;
      assert.equal(result?.text, MESSAGES[locale].errCloudLoginAddress!.replaceAll("{label}", label).replace("{credential}", word));
      assert.equal(result?.detail, refusal(label, credential));
    }
  }
  // Two different labels are not this message; it falls back to the reason.
  const mixed = "api_base: Vertex AI models send the server's own Google credentials to any address, so here they can only use watsonx's own endpoint; set another address in the config file";
  assert.equal(apiErrorText("zh", body(mixed))?.text, MESSAGES.zh.errSettingsInvalid);
});

test("probe and discovery phrases are translated; unknown text is kept", () => {
  assert.deepEqual(serviceNote("en", "openai/gpt-x responded"), { text: "openai/gpt-x responded.", detail: "openai/gpt-x responded" });
  assert.equal(serviceNote("en", "Model connection test timed out").text, MESSAGES_EN.errModelTimeout);
  assert.equal(serviceNote("zh", "Model connection returned HTTP 401").text, "服务商拒绝了凭据（HTTP 401）。请检查 API key。");
  assert.equal(serviceNote("en", "Model connection request failed: connection refused").text, MESSAGES_EN.probeUnreachable);
  const refused = serviceNote("zh", "Model connection returned HTTP 401 (invalid_request_error/invalid_api_key)");
  assert.equal(refused.text, "服务商拒绝了凭据（HTTP 401）。请检查 API key。");
  assert.equal(refused.detail, "Model connection returned HTTP 401 (invalid_request_error/invalid_api_key)");
  assert.deepEqual(serviceNote("en", "A brand new phrase"), { text: "A brand new phrase", detail: "" });
  assert.deepEqual(serviceNote("en", undefined), { text: "", detail: "" });
  assert.equal(
    persistenceText("en", "history could not be persisted; completed artifacts remain available until shutdown").text,
    MESSAGES_EN.errHistoryNotSaved,
  );
  assert.deepEqual(persistenceText("en", "new failure"), { text: "new failure", detail: "" });
});

test("Cloudflare consent shows only nonzero scope and uses prospective fee wording", () => {
  assert.equal(en.cloudflareScopeCounts(1, 0, 0, 0), "1 URL");
  assert.equal(zh.cloudflareScopeCounts(1, 0, 0, 0), "1 个网址");
  assert.equal(en.cloudflareScopeCounts(0, 0, 0, 2), "2 files keep the native reader");
  assert.equal(zh.cloudflareScopeCounts(0, 0, 0, 2), "2 个文件保留原生读取");
  assert.equal(en.cloudflareScopeCounts(0, 2, 0, 0), "Up to 2 selected files may be sent");
  assert.equal(zh.cloudflareScopeCounts(0, 2, 0, 0), "最多发送 2 个选定文件");
  assert.equal(en.cloudflareScopeCounts(1, 2, 1, 0), "1 URL · Up to 2 selected files may be sent (1 name matches supported formats)");
  assert.equal(zh.cloudflareScopeCounts(1, 2, 1, 0), "1 个网址 · 最多发送 2 个选定文件（1 个名称符合支持格式）");
  assert.match(en.cloudflareCharges, /may charge/);
  assert.match(zh.cloudflareCharges, /可能收取费用/);
  assert.ok(!en.cloudflareCharges.includes("records a request"));
  assert.ok(!zh.cloudflareCharges.includes("记录请求"));
  assert.match(en.cloudflareReason("incompatible_strategy"), /cannot be combined/);
  assert.match(zh.cloudflareReason("incompatible_strategy"), /不能.*搭配/);
});


test("URL-only requests with a file backend do not claim Cloudflare transmission", () => {
  assert.equal(en.cloudflareScopeCounts(0, 0, 0, 0), "These sources do not use Cloudflare with the current options.");
  assert.equal(zh.cloudflareScopeCounts(0, 0, 0, 0), "当前选项下，这些来源不使用 Cloudflare。");
  assert.equal(en.cloudflareLocalTitle, "Continue with these options?");
  assert.equal(zh.cloudflareContinue, "继续转换");
});

test("sidebar Config item uses concise labels distinct from the Settings heading", () => {
  assert.equal(en.navConfig, "Config");
  assert.equal(en.navConfigUser, "Config");
  assert.equal(zh.navConfig, "配置");
  assert.equal(zh.navConfigUser, "配置");
  assert.equal(ja.navConfig, "設定ファイル");
  assert.equal(ja.navConfigUser, "設定ファイル");
  for (const dict of [en, zh, ja]) {
    assert.notEqual(dict.navConfig, dict.settingsTitle);
    assert.notEqual(dict.navConfigUser, dict.settingsTitle);
  }
});

test("sidebar Access item uses concise labels while keeping the Access page H1 explicit", () => {
  assert.equal(en.navAccess, "Access");
  assert.equal(zh.navAccess, "访问");
  assert.equal(ja.navAccess, "アクセス");
  assert.equal(en.accessTitle, "Access token");
  assert.equal(zh.accessTitle, "访问令牌");
  assert.equal(ja.accessTitle, "アクセストークン");
  const settingsPage = read("../components/settings-page.tsx", new URL(import.meta.url));
  assert.match(settingsPage, /<h1 id="access-title">\{t\.accessTitle\}<\/h1>/);
  const shell = read("../components/shell.tsx", new URL(import.meta.url));
  assert.match(shell, /access: t\.navAccess/);
});

test("conversion strategy and built-in browser auto-fallback copy is localized in en, zh, and ja", () => {
  assert.equal(en.factStrategy, "Strategy");
  assert.equal(zh.factStrategy, "转换策略");
  assert.equal(ja.factStrategy, "変換方式");
  assert.equal(en.strategyChainHeading, "Fetch strategy");
  assert.equal(zh.strategyChainHeading, "转换策略");
  assert.equal(zh.strategyChainFailedHeading, "已尝试策略");
  assert.equal(en.strategyChainFailedHeading, "Attempted strategies");
  assert.equal(en.configRelayAutoFallbackTitle, "Built-in browser auto-fallback");
  assert.equal(zh.configRelayAutoFallbackTitle, "内置浏览器自动回退");
  assert.equal(ja.configRelayAutoFallbackTitle, "内蔵ブラウザーへの自動フォールバック");
  for (const dict of [en, zh, ja]) {
    assert.ok(!/[–—]/.test(dict.strategyChainHeading));
    assert.ok(!/[–—]/.test(dict.strategyChainFallbackHeading));
    assert.ok(!/[–—]/.test(dict.strategyChainFailedHeading));
  }
  for (const locale of ["en", "zh", "ja"] as const) {
    for (const sample of [
      "Page requires JavaScript rendering (empty shell)",
      "HTTP 403 Forbidden: Cloudflare bot check",
      "HTTP 401 Unauthorized",
      "HTTP 429 Too Many Requests",
      "HTTP 502 Bad Gateway",
      "Browser navigation timed out",
      "connection refused",
      "No local browser was found",
    ]) {
      const label = formatAttemptReason(locale, sample);
      assert.ok(label && label.length > 0 && !/[–—]/.test(label), `${locale}: ${sample} -> ${label}`);
    }
  }
});
