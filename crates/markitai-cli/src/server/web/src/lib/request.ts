// What a conversion was asked to do, for its Details: the equivalent command
// line, and the settings it ran with that no flag sets, as `key: value` chips.
// A backend that records what a job ran with (`settings`, contract v1.22)
// gives the whole picture, server configuration included; otherwise the
// request's own options are all that is known, and nothing else is claimed.
import type { JobOptions, JobSettings, Preset } from "../api/types.ts";
import { inputWord, namedPreset, requestFlags, shellQuote } from "./cli.ts";
import { BUILTIN_PRESETS, type PresetTable } from "./options.ts";

export interface RequestChip {
  key: string;
  value: string;
}

export interface RequestView {
  command: string;
  /** The command's words, each quoted for the shell (`command` is them joined by spaces). */
  words: string[];
  chips: RequestChip[];
}

const NAME = /^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+){1,3}$/;
const CONTROL_CHARS = /[\u0000-\u001f\u007f]/;

/** Only dotted keys with plain values: anything else a backend sends is left out. */
export function publicSettings(raw: unknown): JobSettings | null {
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) return null;
  const settings: JobSettings = {};
  for (const [key, value] of Object.entries(raw as Record<string, unknown>).slice(0, 64)) {
    if (!NAME.test(key)) continue;
    if (typeof value === "boolean" || (typeof value === "number" && Number.isFinite(value)) || value === null) settings[key] = value;
    else if (typeof value === "string" && value.length <= 80) settings[key] = value;
  }
  return settings;
}

const on = (settings: JobSettings, key: string) => settings[key] === true;

/** The flags a job's settings stand for, and the keys they used. */
function settingsFlags(settings: JobSettings, options: JobOptions | null, url: boolean, table: PresetTable): { words: string[]; used: Set<string> } {
  const used = new Set<string>();
  const take = (key: string) => {
    used.add(key);
    return settings[key];
  };
  const features = {
    llm: on(settings, "llm.enabled"),
    ocr: on(settings, "ocr.enabled"),
    alt: on(settings, "image.alt_enabled"),
    desc: on(settings, "image.desc_enabled"),
    screenshot: on(settings, "screenshot.enabled"),
  };
  for (const key of ["llm.enabled", "ocr.enabled", "image.alt_enabled", "image.desc_enabled", "screenshot.enabled"]) used.add(key);
  const words: string[] = [];
  // The preset the request named, while the job's five switches still equal it.
  const preset = (options?.preset ?? null) as Preset | null;
  const named = namedPreset({ ...(options ?? ({} as JobOptions)), ...features }, preset, table);
  if (named !== null && preset !== null) words.push("--preset", shellQuote(preset));
  else for (const [key, value] of Object.entries(features)) if (value) words.push(`--${key}`);
  if (take("llm.keep_base") === true) words.push("--keep-base");
  if (take("llm.pure") === true) words.push("--pure");
  if (take("screenshot.screenshot_only") === true) words.push("--screenshot-only");
  const profile = take("output.profile");
  if (typeof profile === "string") words.push("--profile", shellQuote(profile));
  if (take("output.format") === "json") words.push("-f", "json");
  if (take("output.page_markers") === true) words.push("--page-markers");
  if (take("output.text_only") === true) words.push("--text-only");
  if (take("cache.no_cache") === true) words.push("--no-cache");
  if (take("image.compress") === false) words.push("--no-compress");
  // The URL strategy says nothing about a file.
  const strategy = take("fetch.strategy");
  if (url && typeof strategy === "string") words.push("--strategy", shellQuote(strategy));
  if (take("fetch.cloudflare.convert_enabled") === true) words.push("--backend", "cloudflare");
  // A run kept off remote services (`--no-remote-fetch`, `fetch.remote_consent: never`) says so, or
  // a copied `--strategy jina` would send the URL out; `ask` has no flag and stays a chip.
  if (settings["fetch.remote_consent"] === "never") {
    take("fetch.remote_consent");
    words.push("--no-remote-fetch");
  }
  return { words, used };
}

/** The words as the line wraps them: a flag stays with the value it takes (`-o output/`, `--preset rich`). */
export function wrapUnits(words: string[]): string[] {
  const units: string[] = [];
  for (let index = 0; index < words.length; index++) {
    const word = words[index] as string;
    const next = words[index + 1];
    if (word.startsWith("-") && next !== undefined && !next.startsWith("-")) {
      units.push(`${word} ${next}`);
      index++;
    } else units.push(word);
  }
  return units;
}

const shown = (value: string | number | boolean | null) => (value === null ? "null" : String(value));

/** Options and settings as text that is the same however their keys are ordered. */
const told = (item: RanWith): string =>
  JSON.stringify([item.options ?? null, item.settings ?? null], (_key, value: unknown) =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
      : value,
  );

type RanWith = { options?: JobOptions | null; settings?: JobSettings | null };

/** What a submission's items last ran with, when they all ran with the same. A retry or an
 * enhancement runs an item with its own options and settings, while the job goes on telling what
 * was asked at first: once every item was run again alike, that is no longer how any of them ran.
 * Null when the items differ, there are none, or the backend tells nothing of an item's own. */
export function sharedRun(items: readonly RanWith[]): { options: JobOptions; settings: JobSettings | null } | null {
  const first = items[0];
  if (!first?.options) return null;
  const same = told(first);
  return items.every((item) => item.options && told(item) === same) ? { options: first.options, settings: first.settings ?? null } : null;
}

/** Whether a submission's items last ran with options or settings that differ from one another:
 * a retry or an enhancement ran some of them with other ones, so the request the summary shows,
 * what was first asked for, is not how those ran. Items a backend tells nothing of are left out. */
export function ranApart(items: readonly RanWith[]): boolean {
  return new Set(items.filter((item) => item.options).map(told)).size > 1;
}

/** `inputs`: what was converted, as names or URLs; `url`: the item is a URL. Null when nothing is known. */
export function requestView(
  inputs: string[],
  options: JobOptions | null | undefined,
  settings: JobSettings | null | undefined,
  url: boolean,
  table: PresetTable = BUILTIN_PRESETS,
): RequestView | null {
  if (inputs.some((input) => CONTROL_CHARS.test(input))) return null;
  const words = ["markitai", ...(inputs.length ? inputs.map(inputWord) : ["<files-or-urls>"]), "-o", "output/"];
  const chips: RequestChip[] = [];
  if (settings) {
    const flags = settingsFlags(settings, options ?? null, url, table);
    words.push(...flags.words);
    for (const [key, value] of Object.entries(settings)) if (!flags.used.has(key)) chips.push({ key, value: shown(value) });
  } else if (options) {
    const flags = requestFlags(options, table);
    words.push(...flags.words);
    if (typeof flags.ocr.lang === "string") chips.push({ key: "ocr.lang", value: flags.ocr.lang });
    if (flags.ocr.per_page_routing === false) chips.push({ key: "ocr.per_page_routing", value: "false" });
  } else return null;
  return { command: words.join(" "), words, chips };
}

/** A directly copy-paste-runnable POSIX shell command for a batch job.
 * Every submitted target is individually POSIX-quoted in a `for` loop —
 * never clobbering a local `urls.urls` file, never letting a display label
 * drop or add unrelated inputs, and rejecting inputs with control characters
 * (such as embedded newlines) at the copy boundary. */
export function batchRequestView(
  items: readonly { name: string; kind: "file" | "url" }[],
  _label: string | null | undefined,
  options: JobOptions | null | undefined,
  settings: JobSettings | null | undefined,
  table: PresetTable = BUILTIN_PRESETS,
): RequestView | null {
  if (items.length === 0) return null;
  const targets: string[] = [];
  for (const entry of items) {
    if (!entry.name || CONTROL_CHARS.test(entry.name)) return null;
    targets.push(entry.name);
  }
  const hasUrl = items.some((entry) => entry.kind === "url");
  const hasFile = items.some((entry) => entry.kind === "file");
  if (targets.length === 1) return requestView([targets[0]!], options, settings, hasUrl, table);
  const base = requestView(["__MARKITAI_TARGET__"], options, settings, hasUrl, table);
  if (!base) return null;
  const run = ["markitai", '"$target"', ...base.words.slice(2)].join(" ");
  const quoted = targets.map((target) => `  ${inputWord(target)}`).join(" \\\n");
  const note = hasFile ? "# Uploaded file names may need local path edits if they came from subfolders.\n" : "";
  const command = `${note}for target in \\\n${quoted}\ndo\n  ${run}\ndone`;
  return { command, words: base.words, chips: base.chips };
}
