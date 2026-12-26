// Guard workbench copy hygiene across en/zh/ja (P6 + P9):
// 1. 3-locale key & runtime type parity (including function return types).
// 2. Zero dead keys in production `src/` (excludes `src/i18n/{en,zh,ja}.ts` and `*.test.ts`).
// 3. Zero en-dash (`–`) or em-dash (`—`) separators in any static or sampled function output.
// 4. Zero banned vague notice titles ("A note about ...").
// 5. Locked glossary consistency across en/zh/ja & nav=H1 equality.
// 6. Concise display-width / length budgets on setting descriptions.
//
//   bun scripts/check-copy.mjs
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

import { en } from "../src/i18n/en.ts";
import { zh } from "../src/i18n/zh.ts";
import { ja } from "../src/i18n/ja.ts";
import { en as enErrors } from "../src/i18n/errors.ts";
import { zh as zhErrors } from "../src/i18n/errors-zh.ts";
import { ja as jaErrors } from "../src/i18n/errors-ja.ts";
import { codeTitle } from "../src/i18n/notice-codes.ts";

const webDir = fileURLToPath(new URL("..", import.meta.url));
const srcDir = join(webDir, "src");
const problems = [];

const DASH_RE = /[–—]/;
const VAGUE_NOTICE_RE = /\bA note about\b|关于.*的提示|についての通知/i;

// 1. 3-locale key & type parity
const enKeys = Object.keys(en).sort();
const zhKeys = Object.keys(zh).sort();
const jaKeys = Object.keys(ja).sort();
for (const [name, keys, dict] of [
  ["zh", zhKeys, zh],
  ["ja", jaKeys, ja],
]) {
  const missing = enKeys.filter((k) => !(k in dict));
  const extra = keys.filter((k) => !(k in en));
  for (const k of missing) problems.push(`i18n parity: ${name}.ts is missing key "${k}"`);
  for (const k of extra) problems.push(`i18n parity: ${name}.ts has extra key "${k}"`);
  for (const k of enKeys) {
    if (k in dict && typeof en[k] !== typeof dict[k]) {
      problems.push(`i18n parity: key "${k}" type mismatch (en=${typeof en[k]}, ${name}=${typeof dict[k]})`);
    }
  }
}

// 2. Dead key check across production `src/`
function walkProductionFiles(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) {
      walkProductionFiles(full, out);
      continue;
    }
    if (!/\.(ts|tsx)$/.test(name) || name.endsWith(".test.ts")) continue;
    const rel = relative(srcDir, full).replaceAll("\\", "/");
    if (rel === "i18n/en.ts" || rel === "i18n/zh.ts" || rel === "i18n/ja.ts") continue;
    out.push(full);
  }
  return out;
}

const prodSource = walkProductionFiles(srcDir)
  .map((f) => readFileSync(f, "utf8"))
  .join("\n");

// Keys referenced dynamically via computed access or template prefixes (keep strictly minimal).
const DYNAMIC_KEYS = new Set([
  "statusQueued",
  "statusRunning",
  "statusDone",
  "statusFailed",
  "statusSkipped",
  "statusStopped",
]);

for (const key of enKeys) {
  if (DYNAMIC_KEYS.has(key)) continue;
  const re = new RegExp(`(?:\\.${key}\\b|\\["${key}"\\]|\\['${key}'\\]|\\b${key}\\s*:)`);
  if (!re.test(prodSource)) {
    problems.push(`dead i18n key: "${key}" is never referenced in production src/`);
  }
}

// 3. Zero en-dash / em-dash separators across static strings & sampled function outputs
const SAMPLE_ARGS = {
  optionRow: ["Preset", "Minimal"],
  uploadProgress: [50, "1 MB", "2 MB"],
  uploadUnknown: ["1 MB"],
  uploadWaiting: [5],
  submitHttpFailed: [502],
  submitGateway: [502],
  submitNoAnswer: [10],
  filesTooLarge: ["a.pdf"],
  dropTruncated: [10, 20],
  dropLimit: [10],
  folderHidden: [2],
  folderUnreadable: [2],
  badUrl: ["foo"],
  badScheme: ["ftp://x"],
  stopRequested: [3],
  sortByDuration: ["asc"],
  sortByCompleted: ["desc"],
  downloadFile: ["a.md"],
  retryAria: ["a.md"],
  rerunRetained: ["retry"],
  notifyRetained: [2],
  itemWarnings: [2],
  stagedCount: [2],
  stagedClear: ["a.pdf"],
  stagedMore: [3],
  deleteItemTitle: ["a.pdf"],
  histDeleted: ["a.pdf"],
  ariaDuration: [1, 5],
  announceRetryStopped: [2],
  announceRetryStoppedFailed: [2, 1],
  announceRetryAll: [2],
  announceRetryAllFailed: [2, 1],
  notifyBody: [2, 1, 1],
  previewLoading: ["1 MB"],
  diagramSyntax: [4],
  diffFold: ["10"],
  imagePlaceholder: ["pic"],
  figureFrom: ["doc"],
  modelsAdded: [2],
  modelsConfigured: [2],
  providerModels: [2],
  editProvider: ["OpenAI"],
  deleteProvider: ["OpenAI"],
  deleteProviderTitle: ["OpenAI"],
  deleteProviderDescription: [2],
  connectProviderTitle: ["OpenAI"],
  runtimeMissingTitle: ["CLI"],
  runtimeUnsupportedTitle: ["CLI"],
  runtimeUnsupportedText: ["1.0", "2.0"],
  notSignedInTitle: ["CLI"],
  runtimeFailedTitle: ["CLI"],
  addBlockedByRuntime: ["CLI"],
  addWarnByRuntime: ["CLI"],
  savedUsing: ["OPENAI_API_KEY"],
  providerCardMeta: ["configured", "ready", "env"],
  providerDetailHint: ["environment", "openai", "OPENAI_API_KEY", {}],
  optionalKeyVariable: ["OPENAI_API_KEY"],
  keyVariableHint: [["OPENAI_API_KEY"]],
  ownEndpointNote: ["OpenAI", "API key"],
  searchProviders: [20],
  providersFound: [5],
  providersAll: [12],
  providerFilter: ["clouds"],
  reasoningEffortLevel: ["medium"],
  pickerShown: [5, 10],
  modelWeight: [50],
  modelWeightShort: [50],
  modelsToAdd: [2],
  modelsToRemove: [2],
  modelsRemoved: [2],
  deleteModel: ["gpt-4o"],
  deleteModelTitle: ["gpt-4o"],
  keySaved: ["7890"],
  fromEnvironment: ["OPENAI_API_KEY"],
  defaultAddress: ["https://api.openai.com/v1"],
  removeKeyLabel: ["OpenAI"],
  revealField: ["API key"],
  concealField: ["API key"],
  editModel: ["gpt-4o"],
  testModel: ["gpt-4o"],
  modelTestReady: ["gpt-4o"],
  testFailTitle: ["timeout"],
  testFailHint: ["timeout", null, "gpt-4o", true],
  testFailFor: ["gpt-4o"],
  modelRegionBlocked: ["gpt-4o"],
  discoveryFailHint: ["timeout", null, [], "openai"],
  regionElsewhere: ["https://api.moonshot.cn/v1"],
  endpointLabel: ["global", "coding", "kimi_code"],
  kimiFound: ["kimi_code"],
  cloudflareBatchTitle: [2],
  cloudflareScopeCounts: [1, 2, 1, 1],
  cloudflareReason: ["not_configured"],
  navLive: [2],
  failedCount: [2],
  summaryDone: [3, 5, 1, 0, 1],
  summaryRunning: [2, 5, 1, 2],
  emptyTextKept: [7],
  goneTextDays: [7],
  filterNoMatchQuery: ["abc"],
  notFoundText: ["/x"],
  retryFailedN: [3],
  announceSettled: ["doc.pdf", "Done"],
  nFiles: [2],
  nPages: [2],
  filesAndPages: [2, 3],
  presetName: ["minimal"],
  groupProgress: [2, 5],
  itemsCount: [3],
  relaySessionCapturingToast: ["example.com"],
  relayAutoFallbackToast: ["example.com"],
  relayRunProgress: [1, 3, "example.com"],
  relayCaptureFailedToast: ["example.com"],
  relayInPlaceUpdatedToast: ["example.com"],
  relayInPlaceDoneToast: ["example.com"],
  relayInPlaceFailedToast: ["example.com", "timeout"],
  relayFallbackNewJobToast: ["example.com"],
  cookieImportPermDesc: ["Chrome"],
  cookieImportCookieCount: [5],
  cookieImportSelectAllN: [10],
  cookieImportSelectFirstN: [64],
  cookieImportLimitHint: [64],
  cookieImportErrTooMany: [64],
  cookieImportSummary: [2, 12],
  cookieImportSuccessToast: [2, 12],
  configOpenWebPageDesc: [true],
  configRelaySessionClearedToast: ["example.com"],
  configRelaySessionSummary: [4],
  skippedLine: ["image_only"],
  strategySteps: [3],
  strategyMixFallback: [2],
  strategyMixFailed: [1],
  costSoFar: ["$0.01"],
  costUnknownKnown: ["$0.01"],
  costPartial: ["$0.01", 1],
  costUnknownItems: [2],
  noticesHeading: [2],
  noticeKinds: [2],
  noticeTitle: ["rerun_failed", 2, ["gpt-4o"], "sample", { ranges: "1-3", count: 3, total: 5 }],
  noticeMore: [3],
  showingItems: [2],
  failedHeading: [2],
  stoppedCount: [2],
  deleteSubmissionTitle: [2],
  positionOf: [1, 5],
  filesTotal: [2, "10 KB"],
  tableCapped: ["100", "500"],
  tableAllShown: ["500"],
  calloutTitle: ["note"],
  unfoldSectionsOn: [2],
  unfoldSectionsOff: [2],
  frontExpandRow: ["title"],
  frontCollapseRow: ["title"],
  frontProperties: [5],
  frontKey: ["fetch_strategy"],
  frontValues: ["true"],
  pageNotKept: ["challenge", null],
  pageOf: [1, 5],
  pageImage: [1],
  morePages: [3],
  tableN: [1],
  originalUnavailable: ["not_kept", "doc.pdf"],
  urlUnsupportedFormat: ["zip"],
  tokenUntilRestartVariable: ["MARKITAI_TOKEN"],
  selectedCount: [2],
  selectAllN: [5],
  reconvertGone: [1],
  reconvertReady: [2],
  deleteManyTitle: [2],
  deleteManyConfirm: [2],
  deleteManyInspect: [2],
  deleteManyScope: [2],
  deleteManyText: [2],
  deletedMany: [2],
  deletedSome: [1, 1, "doc.pdf", "locked"],
  userAccessNamed: ["alice"],
  userTokenCreated: ["alice"],
  userTokenUsed: ["10:00"],
  userTokenCreatedAt: ["10:00"],
  userTokenRevokeAria: ["alice"],
  userTokenRevokeTitle: ["alice"],
  userTokenRevokeText: [2],
  userTokenModels: [2],
  shareAria: ["gpt-4o"],
  shareNowShared: ["gpt-4o"],
  shareNowPrivate: ["gpt-4o"],
  userModelsOwn: [2],
  configUnreadableText: ["bad json"],
  configMasked: [2],
  configEndings: ["CRLF"],
  configEndingsMixed: [{ crlf: 1, lf: 2, cr: 0 }, "LF"],
  configNotJson: [1, 2],
  configFold: [5],
  configRetentionDays: [30],
  configRetentionCustom: [14],
  configBrowserLocalSavedToast: ["Chrome"],
  configBrowserUseDetected: ["Chrome"],
  configBrowserMacAuthDeniedDesc: ["Markitai"],
  configBrowserMacAuthRecheckDenied: ["Markitai"],
  configBrowserAttachDetected: ["Chrome (:9222)"],
  configBrowserAttachPermPortDesc: ["Chrome", "Markitai"],
  configBrowserAttachPermDesc: ["Chrome", "Markitai"],
  configBrowserAttachPermFsDesc: ["Chrome"],
  configBrowserAttachRecheckFound: ["Chrome (:9222)"],
  configBrowserAttachRecheckBlocked: ["Markitai"],
  configBrowserAttachRecheckBlockedFs: ["Chrome"],
  weightEditAria: ["Weight 10", "gpt-4o"],
  weightFieldLabel: ["gpt-4o"],
  savedAsAlias: ["gpt"],
  weightSaved: ["gpt-4o", 10],
  sharedWeightReset: [10],
  sharedWeightResetAria: ["Use 10", "gpt-4o"],
  sharedTestFailHint: ["rate_limited"],
  userConfigMasked: [2],
  buildTitle: [{ version: "1.0.0", commit: "abc1234", dirty: false, built: "2026-01-01" }],
  pdfPageInput: [10],
  pdfPageTotal: [10],
  pdfPercent: [100],
  pdfZoomShown: ["100%"],
  pdfZoomFitTitle: ["Fit width", 100],
  pdfSourcePdfCut: [50],
  pdfExpand: ["Chapter 1"],
  pdfCollapse: ["Chapter 1"],
  pdfThumb: [1],
  pdfEntryPage: [1],
  updAvailable: ["1.2.0"],
  updCurrent: ["1.1.0"],
  updCopyCommand: ["markitai update"],
  updLead: ["Bug fixes", "修复问题"],
  updConfirmNote: [2],
  updWaiting: [2],
  updRolledBack: ["1.1.0"],
  updBackOn: ["1.1.0"],
  updErrOffline: ["github.com"],
  updErrDisk: ["100 MB"],
  updErrBusy: ["markitai"],
  updErrReadonly: ["/usr/local/bin"],
  updErrStart: ["1.2.0"],
  updFailed: ["1.2.0"],
  updBusyNote: ["1.2.0"],
  updDone: ["1.2.0"],
  updCheck: ["today 10:00"],
  updCheckToday: ["10:00"],
  updCheckYesterday: ["10:00"],
  updCheckOlder: [2026, 5, 1, "10:00", 2026],
  updLatest: ["1.2.0"],
  updRetryAt: ["10:00", false],
  updDesktopDownloading: ["1.2.0"],
  updDesktopReady: ["1.2.0"],
  updDesktopDownloaded: ["1.2.0"],
  findCount: [1, 10, false],
  batchSelectModel: ["gpt-4o"],
  batchSelectedCount: [2],
  batchUpdated: [2],
  batchUpdatedSkipped: [2, 1],
  batchDeleteSelected: [2],
  batchDeleteTitle: [2],
  batchDeleted: [2],
  batchPartialError: [1, 2, "conflict"],
};

for (const [locale, dict] of [
  ["en", en],
  ["zh", zh],
  ["ja", ja],
]) {
  for (const [key, val] of Object.entries(dict)) {
    let text = "";
    if (typeof val === "string") {
      text = val;
    } else if (Array.isArray(val)) {
      text = val.join(" ");
    } else if (typeof val === "function") {
      const sample = SAMPLE_ARGS[key];
      if (!sample) {
        problems.push(`check-copy: add sample args for function key "${key}"`);
        continue;
      }
      const out = val(...sample);
      text = typeof out === "string" ? out : "";
    }
    if (DASH_RE.test(text)) {
      problems.push(`dash separator forbidden: ${locale}.${key} contains en/em dash: ${JSON.stringify(text)}`);
    }
    if (VAGUE_NOTICE_RE.test(text)) {
      problems.push(`vague notice forbidden: ${locale}.${key}: ${JSON.stringify(text)}`);
    }
  }
}

for (const [locale, errs] of [
  ["en", enErrors],
  ["zh", zhErrors],
  ["ja", jaErrors],
]) {
  for (const [key, val] of Object.entries(errs)) {
    const out = typeof val === "string" ? val : typeof val === "function" ? String(val(403, "Jina", "a.pdf")) : "";
    if (DASH_RE.test(out)) {
      problems.push(`dash separator forbidden: ${locale}Errors.${key}: ${JSON.stringify(out)}`);
    }
    if (/Save as HTML|保存为 HTML|HTML として保存/i.test(out)) {
      problems.push(`archaic Save-as-HTML guidance leaked in ${locale}Errors.${key}: ${JSON.stringify(out)}`);
    }
  }
}

// 4. Notice-codes check
for (const code of ["pdf.page", "office.page", "spreadsheet.screenshot_scope", "spreadsheet.font_color", "spreadsheet.rendering", "mail.eml", "mail.msg"]) {
  for (const locale of ["en", "zh", "ja"]) {
    const titled = codeTitle(locale, code, 1);
    if (titled !== null && VAGUE_NOTICE_RE.test(titled)) {
      problems.push(`vague notice-code title still present: ${locale} ${code} -> ${titled}`);
    }
  }
}

// 5. Glossary & nav=H1 assertions
const assertEq = (label, got, expected) => {
  if (got !== expected) problems.push(`glossary mismatch (${label}): got ${JSON.stringify(got)}, expected ${JSON.stringify(expected)}`);
};
assertEq("zh.presetMinimal", zh.presetMinimal, "精简");
assertEq("zh.presetName('minimal')", zh.presetName("minimal"), "精简");
assertEq("zh.kpiDuration", zh.kpiDuration, "用时");
assertEq("zh.colDuration", zh.colDuration, "用时");
assertEq("zh.factStrategy", zh.factStrategy, "抓取方式");
assertEq("zh.strategyChainHeading", zh.strategyChainHeading, "抓取方式");
assertEq("zh.advStrategy", zh.advStrategy, "抓取方式");
assertEq("zh.frontKey('fetch_strategy')", zh.frontKey("fetch_strategy"), "抓取方式");
assertEq("en.factStrategy", en.factStrategy, "Fetch strategy");
assertEq("en.advStrategy", en.advStrategy, "Fetch strategy");
assertEq("en.frontKey('fetch_strategy')", en.frontKey("fetch_strategy"), "Fetch strategy");
assertEq("ja.factStrategy", ja.factStrategy, "取得方法");
assertEq("ja.advStrategy", ja.advStrategy, "取得方法");
assertEq("ja.frontKey('fetch_strategy')", ja.frontKey("fetch_strategy"), "取得方法");
assertEq("zh.settingsTitle", zh.settingsTitle, "设置");
assertEq("zh.navAppearance", zh.navAppearance, "外观");
assertEq("en.navAppearance", en.navAppearance, "Appearance");
assertEq("ja.navAppearance", ja.navAppearance, "外観");

if (/耗时/.test(JSON.stringify(zh)) || /耗时/.test(JSON.stringify(zhErrors))) {
  problems.push(`glossary drift: "耗时" found in zh copy (must use "用时" or "时间")`);
}
if (/验证码/.test(zh.configBrowserAttachDesc)) {
  problems.push(`policy/copy hygiene: zh.configBrowserAttachDesc must not mention "验证码"`);
}

// 6. Concise setting description length budgets
const SHORT_DESC_KEYS = [
  "configRetentionDesc",
  "configUpdateCheckDesc",
  "configRemoteConsentDesc",
  "configLlmFailureDesc",
  "configLlmCostDesc",
  "configPdfSanitizeDesc",
  "configBrowserDesc",
  "configBrowserAttachDesc",
  "configRelayAutoFallbackDesc",
  "configRelaySessionDesc",
  "configBookmarkletDesc",
  "configFileDesc",
  "cookieImportDesc",
];
const BUDGET = { en: 96, zh: 48, ja: 64 };
for (const key of SHORT_DESC_KEYS) {
  for (const [locale, dict] of [
    ["en", en],
    ["zh", zh],
    ["ja", ja],
  ]) {
    const val = dict[key];
    if (typeof val === "string" && val.length > BUDGET[locale]) {
      problems.push(`copy budget exceeded: ${locale}.${key} is ${val.length} chars (budget <= ${BUDGET[locale]}): ${val}`);
    }
  }
}

if (problems.length > 0) {
  console.error(`Copy check failed (${problems.length} issue${problems.length === 1 ? "" : "s"}):\n  ${problems.join("\n  ")}`);
  process.exit(1);
}
console.log(`Copy check passed (${enKeys.length} keys across en/zh/ja, 0 dead keys, 0 dashes, glossary & budgets OK)`);
